#!/usr/bin/env python
"""
Parquet-driven realism fidelity summary.

This evaluator is intentionally simple: given a single parquet file containing
real or synthetic trajectories, it computes structural summary metrics in the
same spirit as ``evaluation/fidelity.py`` and writes them to ``evaluation.json``.

Usage:
    python -m evaluation.realism_fidelity \
        --data_path output/2026-03-24_11_12_54/tokenized_sequences/test.parquet
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.metrics import r2_score

from evaluation.fidelity import calculate_code_probabilities, fidelity_evaluation
from evaluation.treatment_relation_fidelity import (
    extract_visits_from_sequence,
    infer_log_dir,
    load_sequences,
)
from evaluation.utils import transform_data_matrix
from model.local_tokenizer import LocalTokenizer


log = logging.getLogger(__name__)

PADDING_TOKEN = "PADDING"
SPECIAL_BOUNDARY_TOKENS = {
    "START_RECORD",
    "START_VISIT",
    "END_VISIT",
    "END_RECORD",
}
TOKEN_TYPE_ORDER = (
    "demographic",
    "diagnosis",
    "procedure",
    "medication",
    "lab",
    "lab_value",
    "temporal",
    "mortality",
    "special",
    "other",
)
CLINICAL_EXCLUDED_TOKEN_TYPES = {"padding", "special"}
ALL_NONPAD_EXCLUDED_TOKEN_TYPES = {"padding"}


def calculate_mean_lengths(data: list[dict[str, Any]]) -> dict[str, float]:
    record_lengths = [len(patient["visits"]) for patient in data]
    visit_lengths = [len(visit) for patient in data for visit in patient["visits"]]
    return {
        "mean_record_length": float(np.mean(record_lengths)),
        "std_record_length": float(np.std(record_lengths)),
        "mean_visit_length": float(np.mean(visit_lengths)),
        "std_visit_length": float(np.std(visit_lengths)),
    }


def default_output_dir(data_path: Path) -> Path:
    if data_path.is_dir():
        return data_path / "realism_fidelity"
    return data_path.parent / f"{data_path.stem}_realism_fidelity"


def infer_token_type(token: str) -> str:
    """Map a CLiPS vocabulary token to a coarse event category.

    The mapping follows ``configs/coogee.yaml``: AGE/SEX/RACE/MARITAL/YEAR are
    the demographic prefix, ICD10CM are diagnoses, ICD10PCS are procedures, ATC
    are medications, LAB and _Q are laboratory events, and underscore-prefixed
    non-quantile tokens are within-visit temporal gaps.
    """
    token = str(token)
    if token == PADDING_TOKEN:
        return "padding"
    if token in SPECIAL_BOUNDARY_TOKENS:
        return "special"
    if token.startswith(("AGE_", "SEX_", "RACE_", "MARITAL_STATUS_", "YEAR_")):
        return "demographic"
    if token.startswith("ICD10CM_"):
        return "diagnosis"
    if token.startswith("ICD10PCS_"):
        return "procedure"
    if token.startswith("ATC_"):
        return "medication"
    if token.startswith("LAB_"):
        return "lab"
    if token.startswith("_Q"):
        return "lab_value"
    if token.startswith("_"):
        return "temporal"
    if token == "DEATH":
        return "mortality"
    return "other"


def js_divergence(p: list[float] | np.ndarray, q: list[float] | np.ndarray, eps: float = 1e-12) -> float:
    """Jensen-Shannon divergence with base-2 logs, bounded in [0, 1]."""
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    p_arr = p_arr / (p_arr.sum() + eps)
    q_arr = q_arr / (q_arr.sum() + eps)
    m_arr = 0.5 * (p_arr + q_arr)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2((a[mask] + eps) / (b[mask] + eps))))

    return float(0.5 * kl(p_arr, m_arr) + 0.5 * kl(q_arr, m_arr))


def _is_special_token_id(token_id: int, tokenizer: LocalTokenizer) -> bool:
    token = tokenizer.decode_token_id(int(token_id))
    return token in SPECIAL_BOUNDARY_TOKENS or token == PADDING_TOKEN


def extract_counted_token_ids_from_sequence(
    token_ids: list[int],
    tokenizer: LocalTokenizer,
    n_visits: int,
    demographic_prefix_len: int = 6,
) -> list[int]:
    """Return the token stream corresponding to the visits kept for evaluation.

    ``build_structured_records`` can stop early when ``--max_visits`` cuts a
    multi-visit row. This helper keeps the demographic prefix and the first
    ``n_visits`` non-empty visit segments so token-type counts use the same
    evaluated sample as the existing realism metrics.
    """
    if n_visits <= 0:
        return []

    token_ids = [int(tid) for tid in token_ids]
    prefix = token_ids[:demographic_prefix_len]
    body = token_ids[demographic_prefix_len:]

    start_visit_token = tokenizer.convert_tokens_to_ids("START_VISIT")
    end_visit_token = tokenizer.convert_tokens_to_ids("END_VISIT")
    end_record_token = tokenizer.convert_tokens_to_ids("END_RECORD")
    if start_visit_token is None or end_visit_token is None or end_record_token is None:
        return token_ids

    selected_body: list[int] = []
    visits_added = 0
    last_end_idx: int | None = None
    idx = 0
    while idx < len(body) and visits_added < n_visits:
        if int(body[idx]) != start_visit_token:
            idx += 1
            continue

        start_idx = idx
        idx += 1
        while idx < len(body) and int(body[idx]) not in {end_visit_token, end_record_token}:
            idx += 1

        end_idx = idx if idx < len(body) else len(body) - 1
        visit_codes = [
            int(tid)
            for tid in body[start_idx + 1:end_idx]
            if not _is_special_token_id(int(tid), tokenizer)
        ]
        if visit_codes:
            selected_body.extend(int(tid) for tid in body[start_idx:end_idx + 1])
            visits_added += 1
            last_end_idx = end_idx

        if idx >= len(body) or int(body[idx]) == end_record_token:
            break
        idx += 1

    if selected_body:
        if (
            last_end_idx is not None
            and last_end_idx + 1 < len(body)
            and int(body[last_end_idx + 1]) == end_record_token
        ):
            selected_body.append(int(body[last_end_idx + 1]))
        return prefix + selected_body

    fallback = [
        int(tid)
        for tid in body
        if not _is_special_token_id(int(tid), tokenizer)
    ]
    return prefix + fallback if fallback else []


def build_structured_records(
    df: pl.DataFrame,
    sequence_col: str,
    tokenizer: LocalTokenizer,
    max_records: int | None = None,
    max_visits: int | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    visits_seen = 0
    for row_idx, row in enumerate(df.iter_rows(named=True)):
        token_ids = row[sequence_col]
        visits = extract_visits_from_sequence(token_ids, tokenizer)
        if not visits:
            continue

        if max_visits is not None:
            remaining = max_visits - visits_seen
            if remaining <= 0:
                break
            visits = visits[:remaining]
            if not visits:
                break

        records.append(
            {
                "subject_id": row.get("subject_id"),
                "visit_id": row.get("visit_id"),
                "source_row_index": row_idx,
                "visits": visits,
                "token_ids": extract_counted_token_ids_from_sequence(
                    token_ids=token_ids,
                    tokenizer=tokenizer,
                    n_visits=len(visits),
                ),
            }
        )
        visits_seen += len(visits)
        if max_records is not None and len(records) >= max_records:
            break
        if max_visits is not None and visits_seen >= max_visits:
            break
    return records


def count_code_prefixes(records: list[dict[str, Any]], tokenizer: LocalTokenizer) -> dict[str, int]:
    counts = {
        "ICD10CM": 0,
        "ATC": 0,
        "ICD10PCS": 0,
        "LAB": 0,
        "other": 0,
    }
    for record in records:
        for visit in record["visits"]:
            for tid in visit:
                token_str = tokenizer.decode_token_id(tid)
                if token_str.startswith("ICD10CM_"):
                    counts["ICD10CM"] += 1
                elif token_str.startswith("ATC_"):
                    counts["ATC"] += 1
                elif token_str.startswith("ICD10PCS_"):
                    counts["ICD10PCS"] += 1
                elif token_str.startswith("LAB_"):
                    counts["LAB"] += 1
                else:
                    counts["other"] += 1
    return counts


def count_observed_code_patterns(records: list[dict[str, Any]]) -> dict[str, int]:
    unigram_codes: set[int] = set()
    same_visit_bigrams: set[tuple[int, int]] = set()
    sequential_bigrams: set[tuple[int, int]] = set()

    for record in records:
        visits = [list(map(int, visit)) for visit in record["visits"]]
        for visit in visits:
            unique_visit = sorted(set(visit))
            unigram_codes.update(unique_visit)
            for i in range(len(unique_visit)):
                for j in range(i + 1, len(unique_visit)):
                    same_visit_bigrams.add((unique_visit[i], unique_visit[j]))
        for visit_a, visit_b in zip(visits[:-1], visits[1:]):
            unique_a = sorted(set(visit_a))
            unique_b = sorted(set(visit_b))
            for code_a in unique_a:
                for code_b in unique_b:
                    sequential_bigrams.add((code_a, code_b))

    return {
        "n_observed_unigram_codes": len(unigram_codes),
        "n_observed_same_visit_bigrams": len(same_visit_bigrams),
        "n_observed_sequential_bigrams": len(sequential_bigrams),
    }


def compare_distribution_r2(
    reference_probs: dict[Any, float],
    candidate_probs: dict[Any, float],
) -> float:
    all_keys = list(set(reference_probs.keys()).union(candidate_probs.keys()))
    if not all_keys:
        return 1.0
    if len(all_keys) == 1:
        key = all_keys[0]
        return float(reference_probs.get(key, 0.0) == candidate_probs.get(key, 0.0))
    reference_values = np.array([reference_probs.get(k, 0.0) for k in all_keys], dtype=float)
    candidate_values = np.array([candidate_probs.get(k, 0.0) for k in all_keys], dtype=float)
    return float(r2_score(reference_values, candidate_values))


def build_distribution_fidelity(
    reference_records: list[dict[str, Any]],
    candidate_records: list[dict[str, Any]],
) -> dict[str, float]:
    reference_unigrams, reference_same_bigrams, _ = calculate_code_probabilities(reference_records)
    candidate_unigrams, candidate_same_bigrams, _ = calculate_code_probabilities(candidate_records)
    return {
        "unigram_probability_r2": compare_distribution_r2(reference_unigrams, candidate_unigrams),
        "same_visit_bigram_probability_r2": compare_distribution_r2(
            reference_same_bigrams,
            candidate_same_bigrams,
        ),
    }


def build_dimwise_fidelity(
    reference_records: list[dict[str, Any]],
    candidate_records: list[dict[str, Any]],
    code_vocab_size: int,
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for matrix_type in ("binary", "count", "probability"):
        reference_matrix = transform_data_matrix(reference_records, code_vocab_size, matrix_type)
        candidate_matrix = transform_data_matrix(candidate_records, code_vocab_size, matrix_type)
        metrics.update(fidelity_evaluation(reference_matrix, candidate_matrix, matrix_type))
    return {f"dimwise_{key}": float(value) for key, value in metrics.items()}


def count_token_types(
    records: list[dict[str, Any]],
    tokenizer: LocalTokenizer,
    excluded_token_types: set[str],
) -> Counter[str]:
    counts: Counter[str] = Counter()
    for record in records:
        token_ids = record.get("token_ids")
        if token_ids is None:
            token_ids = [
                int(tid)
                for visit in record["visits"]
                for tid in visit
            ]
        for tid in token_ids:
            token = tokenizer.decode_token_id(int(tid))
            token_type = infer_token_type(token)
            if token_type in excluded_token_types:
                continue
            counts[token_type] += 1
    return counts


def _ordered_token_type_keys(*counters: Counter[str]) -> list[str]:
    observed = set().union(*(counter.keys() for counter in counters))
    keys = [key for key in TOKEN_TYPE_ORDER if key in observed]
    keys.extend(sorted(observed.difference(TOKEN_TYPE_ORDER)))
    return keys


def _counter_distribution(counter: Counter[str], keys: list[str]) -> dict[str, float]:
    total = float(sum(counter.values()))
    if total <= 0:
        return {key: 0.0 for key in keys}
    return {key: float(counter.get(key, 0)) / total for key in keys}


def _counter_jsd(reference_counts: Counter[str], candidate_counts: Counter[str]) -> tuple[float, dict[str, float], dict[str, float]]:
    keys = _ordered_token_type_keys(reference_counts, candidate_counts)
    reference_distribution = _counter_distribution(reference_counts, keys)
    candidate_distribution = _counter_distribution(candidate_counts, keys)
    reference_values = [reference_distribution[key] for key in keys]
    candidate_values = [candidate_distribution[key] for key in keys]
    return (
        js_divergence(reference_values, candidate_values),
        reference_distribution,
        candidate_distribution,
    )


def build_token_type_fidelity(
    reference_records: list[dict[str, Any]],
    candidate_records: list[dict[str, Any]],
    tokenizer: LocalTokenizer,
) -> dict[str, Any]:
    real_clinical_counts = count_token_types(
        reference_records,
        tokenizer,
        excluded_token_types=CLINICAL_EXCLUDED_TOKEN_TYPES,
    )
    synthetic_clinical_counts = count_token_types(
        candidate_records,
        tokenizer,
        excluded_token_types=CLINICAL_EXCLUDED_TOKEN_TYPES,
    )
    clinical_jsd, real_clinical_dist, synthetic_clinical_dist = _counter_jsd(
        real_clinical_counts,
        synthetic_clinical_counts,
    )

    real_all_counts = count_token_types(
        reference_records,
        tokenizer,
        excluded_token_types=ALL_NONPAD_EXCLUDED_TOKEN_TYPES,
    )
    synthetic_all_counts = count_token_types(
        candidate_records,
        tokenizer,
        excluded_token_types=ALL_NONPAD_EXCLUDED_TOKEN_TYPES,
    )
    all_nonpad_jsd, real_all_dist, synthetic_all_dist = _counter_jsd(
        real_all_counts,
        synthetic_all_counts,
    )

    log.info("Real clinical token-type distribution: %s", real_clinical_dist)
    log.info("Synthetic clinical token-type distribution: %s", synthetic_clinical_dist)
    log.info("Clinical token-type JSD: %.6f", clinical_jsd)
    log.info("All non-padding token-type JSD: %.6f", all_nonpad_jsd)

    return {
        "clinical_token_type_jsd": clinical_jsd,
        "all_nonpad_token_type_jsd": all_nonpad_jsd,
        "real_clinical_token_type_distribution": real_clinical_dist,
        "synthetic_clinical_token_type_distribution": synthetic_clinical_dist,
        "real_all_nonpad_token_type_distribution": real_all_dist,
        "synthetic_all_nonpad_token_type_distribution": synthetic_all_dist,
    }


def build_summary(
    records: list[dict[str, Any]],
    tokenizer: LocalTokenizer,
    reference_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if not records:
        return {
            "n_records": 0,
            "n_visits": 0,
        }

    mean_length_stats = calculate_mean_lengths(records)
    record_lengths = np.array([len(r["visits"]) for r in records], dtype=float)
    visit_lengths = np.array(
        [len(visit) for record in records for visit in record["visits"]],
        dtype=float,
    )
    total_codes = int(visit_lengths.sum())
    unique_code_ids = {
        int(tid)
        for record in records
        for visit in record["visits"]
        for tid in visit
    }

    q25_visit_length = float(np.quantile(visit_lengths, 0.25))
    q75_visit_length = float(np.quantile(visit_lengths, 0.75))

    summary = {
        "n_records": len(records),
        "n_visits": int(sum(len(r["visits"]) for r in records)),
        "n_total_codes": total_codes,
        "n_unique_code_ids": len(unique_code_ids),
        **mean_length_stats,
        "median_record_length": float(np.median(record_lengths)),
        "p90_record_length": float(np.quantile(record_lengths, 0.90)),
        "median_visit_length": float(np.median(visit_lengths)),
        "q25_visit_length": q25_visit_length,
        "q75_visit_length": q75_visit_length,
        "iqr_visit_length": float(q75_visit_length - q25_visit_length),
        "p90_visit_length": float(np.quantile(visit_lengths, 0.90)),
    }
    if reference_records:
        summary["distribution_fidelity"] = build_distribution_fidelity(reference_records, records)
        summary["dimwise_fidelity"] = build_dimwise_fidelity(
            reference_records,
            records,
            code_vocab_size=tokenizer.vocab_size,
        )
        summary["token_type_fidelity"] = build_token_type_fidelity(
            reference_records,
            records,
            tokenizer=tokenizer,
        )
    return summary


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    ap = argparse.ArgumentParser(description="Parquet-driven realism fidelity summary")
    ap.add_argument(
        "--data_path",
        required=True,
        help="Parquet file path, or a directory containing synthetic_data.parquet",
    )
    ap.add_argument(
        "--log_dir",
        default=None,
        help="Optional LOG_DIR override. Defaults to inferring from the data path.",
    )
    ap.add_argument(
        "--reference_data_path",
        default=None,
        help="Optional parquet path for the realism reference set. Defaults to LOG_DIR/tokenized_sequences/test.parquet.",
    )
    ap.add_argument(
        "--output_dir",
        default=None,
        help="Directory to write evaluation.json. Defaults to a realism_fidelity folder next to the input parquet.",
    )
    ap.add_argument(
        "--max_records",
        type=int,
        default=None,
        help="Optional cap on the number of parquet rows to process.",
    )
    ap.add_argument(
        "--max_visits",
        type=int,
        default=None,
        help="Optional cap on the number of extracted visits to evaluate.",
    )
    args = ap.parse_args()

    data_path = Path(args.data_path)
    log_dir = Path(args.log_dir) if args.log_dir else infer_log_dir(data_path)
    reference_data_path = (
        Path(args.reference_data_path)
        if args.reference_data_path
        else log_dir / "tokenized_sequences" / "test.parquet"
    )
    output_dir = Path(args.output_dir) if args.output_dir else default_output_dir(data_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = LocalTokenizer(str(log_dir / "tokenizer" / "vocab.csv"))
    df, sequence_col = load_sequences(data_path)
    records = build_structured_records(
        df=df,
        sequence_col=sequence_col,
        tokenizer=tokenizer,
        max_records=args.max_records,
        max_visits=args.max_visits,
    )
    reference_df, reference_sequence_col = load_sequences(reference_data_path)
    reference_records = build_structured_records(
        df=reference_df,
        sequence_col=reference_sequence_col,
        tokenizer=tokenizer,
        max_records=args.max_records,
        max_visits=args.max_visits,
    )
    summary = build_summary(records, tokenizer, reference_records=reference_records)

    result = {
        "config": {
            "data_path": str(data_path),
            "log_dir": str(log_dir),
            "reference_data_path": str(reference_data_path),
            "sequence_col": sequence_col,
            "reference_sequence_col": reference_sequence_col,
            "max_records": args.max_records,
            "max_visits": args.max_visits,
            "output_dir": str(output_dir),
        },
        "summary": summary,
    }

    with open(output_dir / "evaluation.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("Realism fidelity complete")
    print(f"  Data path: {data_path}")
    print(f"  Output dir: {output_dir}")
    print(f"  Records: {summary.get('n_records')}")
    print(f"  Visits: {summary.get('n_visits')}")
    print("  Visit density:")
    print(
        f"    {summary.get('mean_visit_length'):.2f} "
        f"(SD: {summary.get('std_visit_length'):.2f})"
    )
    print(
        f"    {summary.get('median_visit_length'):.2f} "
        f"(IQI: {summary.get('q25_visit_length'):.2f}-{summary.get('q75_visit_length'):.2f})"
    )
    if summary.get("distribution_fidelity"):
        print("  Structural fidelity vs reference:")
        print(
            "    "
            f"Unigram probability R²: "
            f"{summary['distribution_fidelity']['unigram_probability_r2']:.4f}"
        )
        print(
            "    "
            f"Same-visit bigram probability R²: "
            f"{summary['distribution_fidelity']['same_visit_bigram_probability_r2']:.4f}"
        )
    if summary.get("dimwise_fidelity"):
        print("  Dimwise fidelity vs reference:")
        print(
            "    "
            f"Binary R²: {summary['dimwise_fidelity']['dimwise_binary_r2_score']:.4f}, "
            f"MMD: {summary['dimwise_fidelity']['dimwise_binary_mmd']:.4f}"
        )
        print(
            "    "
            f"Count R²: {summary['dimwise_fidelity']['dimwise_count_r2_score']:.4f}, "
            f"MMD: {summary['dimwise_fidelity']['dimwise_count_mmd']:.4f}"
        )
        print(
            "    "
            f"Probability R²: {summary['dimwise_fidelity']['dimwise_probability_r2_score']:.4f}, "
            f"MMD: {summary['dimwise_fidelity']['dimwise_probability_mmd']:.4f}"
        )


if __name__ == "__main__":
    main()
