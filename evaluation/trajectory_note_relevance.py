#!/usr/bin/env python
"""
Trajectory-level note relevance evaluation.

This evaluator measures direct set overlap between note-derived diagnosis
categories and the diagnosis categories present in a real or synthetic
trajectory parquet.

Primary metric:
    recall = |E_note ∩ T_traj| / |E_note|

where:
    E_note = note-derived ICD10CM category set for the visit
    T_traj = ICD10CM category set found in the freely observed trajectory

Precision is also reported as a supporting metric:
    precision = |E_note ∩ T_traj| / |T_traj|

F1 is reported as the per-case harmonic mean of precision and recall:
    f1 = 2 * precision * recall / (precision + recall)

Usage:
    python -m evaluation.trajectory_note_relevance \
        --data_path output/2026-03-24_11_12_54/tokenized_sequences/test.parquet \
        --mapping_json output/artifacts/note_to_icd10cm/map_terms_to_icd10cm-two-step-llm-qwen3-4b.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from evaluation.treatment_relation_fidelity import infer_log_dir, load_sequences
from model.local_tokenizer import LocalTokenizer


ICD10CM_PREFIX = "ICD10CM_"
ICD10CM_NODX = "ICD10CM_NoDx"


def icd10cm_code_to_category(code: str) -> str:
    return code[:3] if len(code) >= 3 else code


def default_output_dir(data_path: Path) -> Path:
    if data_path.is_dir():
        return data_path / "trajectory_note_relevance"
    return data_path.parent / f"{data_path.stem}_trajectory_note_relevance"


def stream_note_targets_for_keys(
    mapping_json_path: str,
    needed_visit_keys: set[tuple[int, int]] | None = None,
    needed_subject_ids: set[int] | None = None,
) -> dict[tuple[int, int], set[str]]:
    """Stream the large mapping JSON and keep only note ICD category unions we need.

    This avoids loading the entire ~hundreds-of-MB mapping file into memory.
    Assumes the top-level file is a JSON object pretty-printed one entry at a time.
    """
    if needed_visit_keys is None and needed_subject_ids is None:
        raise ValueError("Provide needed_visit_keys or needed_subject_ids")

    targets: dict[tuple[int, int], set[str]] = {}
    current_key: str | None = None
    value_lines: list[str] = []
    brace_balance = 0

    key_pattern = re.compile(r'^\s*"([^"]+)":\s*\{\s*$')
    visit_key_pattern = re.compile(r"subject_(\d+)_visit_(\d+)")

    with open(mapping_json_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.rstrip("\n")
            stripped = line.strip()
            if not stripped:
                continue

            if current_key is None:
                if stripped in {"{", "}"}:
                    continue
                match = key_pattern.match(line)
                if not match:
                    continue
                current_key = match.group(1)
                value_lines = ["{"]
                brace_balance = 1
                continue

            value_lines.append(line)
            brace_balance += line.count("{") - line.count("}")

            if brace_balance == 0:
                value_str = "\n".join(value_lines)
                if value_str.endswith(","):
                    value_str = value_str[:-1]

                key_match = visit_key_pattern.fullmatch(current_key)
                if key_match:
                    subject_id = int(key_match.group(1))
                    visit_id = int(key_match.group(2))
                    keep = (
                        (needed_visit_keys is not None and (subject_id, visit_id) in needed_visit_keys)
                        or (needed_subject_ids is not None and subject_id in needed_subject_ids)
                    )
                    if keep:
                        entry = json.loads(value_str)
                        icd_candidates = entry.get("icd10cm_category_candidates", {})
                        note_categories: set[str] = set()
                        for term in entry.get("chief_complaint_terms", []):
                            note_categories.update(icd_candidates.get(term, []))
                        for term in entry.get("pmh_terms", []):
                            note_categories.update(icd_candidates.get(term, []))
                        if note_categories:
                            targets[(subject_id, visit_id)] = note_categories

                current_key = None
                value_lines = []
                brace_balance = 0

    return targets


def extract_icd_categories_from_sequence(
    token_ids: list[int],
    tokenizer: LocalTokenizer,
) -> set[str]:
    categories: set[str] = set()
    for tid in token_ids:
        token_str = tokenizer.decode_token_id(tid)
        if token_str.startswith(ICD10CM_PREFIX) and token_str != ICD10CM_NODX:
            code = token_str[len(ICD10CM_PREFIX):]
            categories.add(icd10cm_code_to_category(code))
    return categories


def f1_from_precision_recall(precision: float | None, recall: float) -> float:
    if precision is None:
        return 0.0
    denominator = precision + recall
    if denominator <= 0:
        return 0.0
    return 2 * precision * recall / denominator


def evaluate_visit_level_data(
    df: pl.DataFrame,
    sequence_col: str,
    tokenizer: LocalTokenizer,
    note_targets: dict[tuple[int, int], set[str]],
    max_cases: int | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in df.iter_rows(named=True):
        sid = row.get("subject_id")
        vid = row.get("visit_id")
        if sid is None or vid is None:
            continue
        key = (int(sid), int(vid))
        note_categories = note_targets.get(key)
        if not note_categories:
            continue

        traj_categories = extract_icd_categories_from_sequence(row[sequence_col], tokenizer)
        intersection = note_categories & traj_categories
        recall = len(intersection) / len(note_categories)
        precision = len(intersection) / len(traj_categories) if traj_categories else None

        rows.append(
            {
                "subject_id": int(sid),
                "visit_id": int(vid),
                "match_mode": "visit_level",
                "n_note_categories": len(note_categories),
                "n_trajectory_categories": len(traj_categories),
                "n_intersection": len(intersection),
                "recall": recall,
                "precision": precision,
                "f1": f1_from_precision_recall(precision, recall),
                "note_categories": "|".join(sorted(note_categories)),
                "trajectory_categories": "|".join(sorted(traj_categories)),
                "intersection": "|".join(sorted(intersection)),
            }
        )
        if max_cases is not None and len(rows) >= max_cases:
            break
    return rows


def evaluate_subject_level_data(
    df: pl.DataFrame,
    sequence_col: str,
    tokenizer: LocalTokenizer,
    note_targets: dict[tuple[int, int], set[str]],
    max_cases: int | None = None,
) -> list[dict[str, Any]]:
    targets_by_subject: dict[int, list[tuple[int, set[str]]]] = defaultdict(list)
    for (sid, vid), note_categories in note_targets.items():
        if note_categories:
            targets_by_subject[int(sid)].append((int(vid), note_categories))

    rows: list[dict[str, Any]] = []
    for row in df.iter_rows(named=True):
        sid = row.get("subject_id")
        if sid is None:
            continue
        sid = int(sid)
        subject_targets = targets_by_subject.get(sid, [])
        if not subject_targets:
            continue

        traj_categories = extract_icd_categories_from_sequence(row[sequence_col], tokenizer)
        for vid, note_categories in subject_targets:
            intersection = note_categories & traj_categories
            recall = len(intersection) / len(note_categories)
            precision = len(intersection) / len(traj_categories) if traj_categories else None
            rows.append(
                {
                    "subject_id": sid,
                    "visit_id": vid,
                    "match_mode": "subject_level_broadcast",
                    "n_note_categories": len(note_categories),
                    "n_trajectory_categories": len(traj_categories),
                    "n_intersection": len(intersection),
                    "recall": recall,
                    "precision": precision,
                    "f1": f1_from_precision_recall(precision, recall),
                    "note_categories": "|".join(sorted(note_categories)),
                    "trajectory_categories": "|".join(sorted(traj_categories)),
                    "intersection": "|".join(sorted(intersection)),
                }
            )
            if max_cases is not None and len(rows) >= max_cases:
                return rows
    return rows


def build_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "total_cases": 0,
            "precision_eligible_cases": 0,
        }

    recall_values = np.array([row["recall"] for row in rows], dtype=float)
    precision_values = np.array(
        [row["precision"] for row in rows if row["precision"] is not None],
        dtype=float,
    )
    f1_values = np.array([row["f1"] for row in rows], dtype=float)
    trajectory_sizes = np.array(
        [row["n_trajectory_categories"] for row in rows],
        dtype=float,
    )
    note_sizes = np.array(
        [row["n_note_categories"] for row in rows],
        dtype=float,
    )

    return {
        "total_cases": len(rows),
        "precision_eligible_cases": int(precision_values.size),
        "mean_recall": float(recall_values.mean()),
        "std_recall": float(recall_values.std(ddof=0)),
        "q25_recall": float(np.quantile(recall_values, 0.25)),
        "median_recall": float(np.median(recall_values)),
        "q75_recall": float(np.quantile(recall_values, 0.75)),
        "p90_recall": float(np.quantile(recall_values, 0.90)),
        "mean_precision": float(precision_values.mean()) if precision_values.size else None,
        "std_precision": float(precision_values.std(ddof=0)) if precision_values.size else None,
        "q25_precision": (
            float(np.quantile(precision_values, 0.25)) if precision_values.size else None
        ),
        "median_precision": float(np.median(precision_values)) if precision_values.size else None,
        "q75_precision": (
            float(np.quantile(precision_values, 0.75)) if precision_values.size else None
        ),
        "mean_f1": float(f1_values.mean()),
        "std_f1": float(f1_values.std(ddof=0)),
        "q25_f1": float(np.quantile(f1_values, 0.25)),
        "median_f1": float(np.median(f1_values)),
        "q75_f1": float(np.quantile(f1_values, 0.75)),
        "mean_n_note_categories": float(note_sizes.mean()),
        "mean_n_trajectory_categories": float(trajectory_sizes.mean()),
        "zero_recall_rate": float(np.mean(recall_values == 0.0)),
        "full_recall_rate": float(np.mean(recall_values == 1.0)),
    }


def main():
    ap = argparse.ArgumentParser(description="Trajectory-level note relevance evaluation")
    ap.add_argument(
        "--data_path",
        required=True,
        help="Parquet file path, or a directory containing synthetic_data.parquet",
    )
    ap.add_argument(
        "--mapping_json",
        required=True,
        help="Path to note-to-ICD mapping JSON.",
    )
    ap.add_argument(
        "--log_dir",
        default=None,
        help="Optional LOG_DIR override. Defaults to inferring from the data path.",
    )
    ap.add_argument(
        "--output_dir",
        default=None,
        help="Directory to write outputs. Defaults to a trajectory_note_relevance folder next to the input parquet.",
    )
    ap.add_argument(
        "--max_cases",
        type=int,
        default=None,
        help="Optional cap on the number of evaluated cases.",
    )
    args = ap.parse_args()

    data_path = Path(args.data_path)
    log_dir = Path(args.log_dir) if args.log_dir else infer_log_dir(data_path)
    output_dir = Path(args.output_dir) if args.output_dir else default_output_dir(data_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = LocalTokenizer(str(log_dir / "tokenizer" / "vocab.csv"))
    df, sequence_col = load_sequences(data_path)

    if "visit_id" in df.columns:
        if args.max_cases is not None:
            df = df[:args.max_cases]
        needed_visit_keys = {
            (int(row["subject_id"]), int(row["visit_id"]))
            for row in df.iter_rows(named=True)
            if row.get("subject_id") is not None and row.get("visit_id") is not None
        }
        note_targets = stream_note_targets_for_keys(
            args.mapping_json,
            needed_visit_keys=needed_visit_keys,
        )
        rows = evaluate_visit_level_data(
            df=df,
            sequence_col=sequence_col,
            tokenizer=tokenizer,
            note_targets=note_targets,
            max_cases=args.max_cases,
        )
        match_mode = "visit_level"
    else:
        if args.max_cases is not None:
            df = df[:args.max_cases]
        needed_subject_ids = {
            int(row["subject_id"])
            for row in df.iter_rows(named=True)
            if row.get("subject_id") is not None
        }
        note_targets = stream_note_targets_for_keys(
            args.mapping_json,
            needed_subject_ids=needed_subject_ids,
        )
        rows = evaluate_subject_level_data(
            df=df,
            sequence_col=sequence_col,
            tokenizer=tokenizer,
            note_targets=note_targets,
            max_cases=args.max_cases,
        )
        match_mode = "subject_level_broadcast"

    case_df = pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()
    if rows:
        case_df.write_parquet(output_dir / "per_case_scores.parquet")
        case_df.write_csv(output_dir / "per_case_scores.csv")

    summary = build_summary(rows)
    result = {
        "config": {
            "data_path": str(data_path),
            "mapping_json": args.mapping_json,
            "log_dir": str(log_dir),
            "sequence_col": sequence_col,
            "match_mode": match_mode,
            "max_cases": args.max_cases,
            "output_dir": str(output_dir),
        },
        "summary": summary,
    }
    with open(output_dir / "evaluation.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("Trajectory note relevance complete")
    print(f"  Data path: {data_path}")
    print(f"  Output dir: {output_dir}")
    print(f"  Match mode: {match_mode}")
    print(f"  Evaluated cases: {summary.get('total_cases')}")
    print("  Precision:")
    if summary.get("mean_precision") is not None:
        print(
            f"    {summary.get('mean_precision'):.2f} "
            f"(SD: {summary.get('std_precision'):.2f})"
        )
        print(
            f"    {summary.get('median_precision'):.2f} "
            f"(IQI: {summary.get('q25_precision'):.2f}-{summary.get('q75_precision'):.2f})"
        )
    print("  Recall:")
    print(
        f"    {summary.get('mean_recall'):.2f} "
        f"(SD: {summary.get('std_recall'):.2f})"
    )
    print(
        f"    {summary.get('median_recall'):.2f} "
        f"(IQI: {summary.get('q25_recall'):.2f}-{summary.get('q75_recall'):.2f})"
    )
    print("  F1:")
    print(
        f"    {summary.get('mean_f1'):.2f} "
        f"(SD: {summary.get('std_f1'):.2f})"
    )
    print(
        f"    {summary.get('median_f1'):.2f} "
        f"(IQI: {summary.get('q25_f1'):.2f}-{summary.get('q75_f1'):.2f})"
    )


if __name__ == "__main__":
    main()
