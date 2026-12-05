#!/usr/bin/env python
"""
Build a curated candidate pool for Stage-2 SFT from the real train split.

Pipeline:
  A. Structural / content sufficiency filter on the current visit
  B. Relevance ranking using existing note-trajectory recall / precision
  C. Weak treatment-coherence veto on extreme high-contradiction visits
  D. Save ranked branch pools and subset-feasibility reports
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from tqdm import tqdm

# Allow running as either:
#   python clips_add_scripts/build_curated_sft_dataset.py
# or
#   python -m clips_add_scripts.build_curated_sft_dataset
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.trajectory_note_relevance import (
    extract_icd_categories_from_sequence,
    stream_note_targets_for_keys,
)
from evaluation.treatment_relation_fidelity import (
    extract_visits_from_sequence,
    load_relation_library,
    score_visit,
)
from model.local_tokenizer import LocalTokenizer


ICD_PREFIX = "ICD10CM_"
ATC_PREFIX = "ATC_"
LAB_PREFIX = "LAB_"
PROCEDURE_PREFIXES = ("ICD10PCS_",)


def parse_float_list(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


def parse_int_list(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def default_output_dir(log_dir: Path) -> Path:
    return log_dir / "curated_sft_dataset"


def quantile_label(value: float) -> str:
    percentile = value * 100.0
    formatted = f"{percentile:.4f}".rstrip("0").rstrip(".")
    return f"q{formatted.replace('.', 'p')}"


def token_family_counts(visit_token_ids: list[int], tokenizer: LocalTokenizer) -> dict[str, int]:
    counts = {
        "visit_rows": len(visit_token_ids),
        "n_icd_rows": 0,
        "n_atc_rows": 0,
        "n_lab_rows": 0,
        "n_procedure_rows": 0,
        "n_non_icd_clinical_rows": 0,
    }
    for tid in visit_token_ids:
        token_str = tokenizer.id_to_token.get(int(tid), "")
        if token_str.startswith(ICD_PREFIX) and token_str != "ICD10CM_NoDx":
            counts["n_icd_rows"] += 1
        elif token_str.startswith(ATC_PREFIX):
            counts["n_atc_rows"] += 1
            counts["n_non_icd_clinical_rows"] += 1
        elif token_str.startswith(LAB_PREFIX):
            counts["n_lab_rows"] += 1
            counts["n_non_icd_clinical_rows"] += 1
        elif token_str.startswith(PROCEDURE_PREFIXES):
            counts["n_procedure_rows"] += 1
            counts["n_non_icd_clinical_rows"] += 1
    return counts


def summarize_numeric(values: list[float] | list[int]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "median": None}
    arr = np.array(values, dtype=float)
    return {"mean": float(arr.mean()), "median": float(np.median(arr))}


def format_float(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "NA"
    return f"{value:.{digits}f}"


def build_candidate_rows(
    df: pl.DataFrame,
    tokenizer: LocalTokenizer,
    note_targets: dict[tuple[int, int], set[str]],
    relation_library: dict[str, dict[str, set[str]]],
) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    no_visit_rows = 0
    iterator = df.iter_rows(named=True)
    for source_row_index, row in enumerate(tqdm(iterator, total=df.height, desc="Scoring train visits")):
        subject_id = int(row["subject_id"])
        visit_id = int(row["visit_id"])
        token_ids = row["concept_token_ids"]
        visits = extract_visits_from_sequence(token_ids, tokenizer)
        if not visits:
            no_visit_rows += 1
            continue

        final_visit = visits[-1]
        family_counts = token_family_counts(final_visit, tokenizer)
        note_categories = note_targets.get((subject_id, visit_id), set())
        traj_categories = extract_icd_categories_from_sequence(token_ids, tokenizer)
        intersection = note_categories & traj_categories
        relevance_recall = (
            len(intersection) / len(note_categories) if note_categories else None
        )
        relevance_precision = (
            len(intersection) / len(traj_categories) if note_categories and traj_categories else None
        )

        coherence = score_visit(
            subject_id=subject_id,
            visit_id=visit_id,
            source_row_index=source_row_index,
            extracted_visit_index=len(visits) - 1,
            n_visits_in_row=len(visits),
            visit_token_ids=final_visit,
            tokenizer=tokenizer,
            relation_library=relation_library,
        )

        rows.append(
            {
                "subject_id": subject_id,
                "visit_id": visit_id,
                "source_row_index": source_row_index,
                "seq_length": int(row.get("seq_length") or len(token_ids)),
                "n_visits_in_sequence": len(visits),
                "current_visit_rows": family_counts["visit_rows"],
                "n_icd_rows": family_counts["n_icd_rows"],
                "n_atc_rows": family_counts["n_atc_rows"],
                "n_lab_rows": family_counts["n_lab_rows"],
                "n_procedure_rows": family_counts["n_procedure_rows"],
                "n_non_icd_clinical_rows": family_counts["n_non_icd_clinical_rows"],
                "has_icd": family_counts["n_icd_rows"] >= 1,
                "has_atc": family_counts["n_atc_rows"] >= 1,
                "has_lab": family_counts["n_lab_rows"] >= 1,
                "has_procedure": family_counts["n_procedure_rows"] >= 1,
                "has_non_icd_clinical": family_counts["n_non_icd_clinical_rows"] >= 1,
                "note_target_available": bool(note_categories),
                "n_note_categories": len(note_categories),
                "n_trajectory_categories": len(traj_categories),
                "relevance_recall": relevance_recall,
                "relevance_precision": relevance_precision,
                "treatment_metric_available": bool(coherence["eligible_for_treatment_metric"]),
                "n_atc_mapped": int(coherence["n_atc_mapped"]),
                "tcs": coherence["treatment_contradiction_score"],
                "high_contradiction": bool(coherence["high_contradiction_tcs_ge_0_50"])
                if coherence["high_contradiction_tcs_ge_0_50"] is not None
                else None,
                "visit_key": coherence["visit_key"],
            }
        )
    return rows, no_visit_rows


def branch_label_from_fraction(fraction: float) -> str:
    return f"top{int(round(fraction * 100))}"


def build_step_a_mask(df: pl.DataFrame, visit_rows_threshold: int) -> pl.Expr:
    return (
        (pl.col("current_visit_rows") >= visit_rows_threshold)
        & (pl.col("n_icd_rows") >= 1)
        & (pl.col("n_non_icd_clinical_rows") >= 1)
    )


def subset_feasibility(n_rows: int, subset_sizes: list[int]) -> dict[str, bool]:
    return {str(size): n_rows >= size for size in subset_sizes}


def materialize_sequence_rows(
    selected_df: pl.DataFrame,
    indexed_train_df: pl.DataFrame,
    sequence_columns: list[str],
) -> pl.DataFrame:
    """Recover the original tokenized train rows for a ranked subset.

    The curated metadata tables keep scoring/ranking fields only. For SFT we
    also export the underlying train-schema rows so training can reuse the same
    data-loading path as pretraining.
    """
    if selected_df.height == 0:
        return indexed_train_df.head(0).select(sequence_columns)

    selected_with_order = selected_df.select("source_row_index").with_row_index("__row_order")
    return (
        selected_with_order
        .join(indexed_train_df, on="source_row_index", how="left")
        .sort("__row_order")
        .select(sequence_columns)
    )


def build_report_markdown(
    log_dir: Path,
    output_dir: Path,
    summary: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# Curated SFT Candidate Dataset Report")
    lines.append("")
    lines.append(f"- `LOG_DIR`: `{log_dir}`")
    lines.append(f"- Output dir: `{output_dir}`")
    lines.append(f"- Step-A quantile label: `{summary['config']['step_a_quantile_label']}`")
    lines.append(f"- Train parquet: `{summary['config']['train_path']}`")
    lines.append(f"- Mapping JSON: `{summary['config']['mapping_json']}`")
    lines.append(f"- Relation JSON: `{summary['config']['relation_json']}`")
    lines.append(f"- Branch metadata dir: `{summary['artifacts']['branch_metadata_dir']}`")
    lines.append(f"- Subset metadata dir: `{summary['artifacts']['subset_metadata_dir']}`")
    lines.append(f"- Branch SFT-ready dir: `{summary['artifacts']['branch_ready_dir']}`")
    lines.append(f"- Subset SFT-ready dir: `{summary['artifacts']['subset_ready_dir']}`")
    lines.append("")
    lines.append("## Step A")
    lines.append("")
    lines.append(f"- Total train visit examples: `{summary['step_counts']['total_train_visits']}`")
    lines.append(f"- Rows with no extracted visit: `{summary['step_counts']['rows_with_no_extracted_visit']}`")
    lines.append(f"- `p25` current-visit rows: `{summary['step_counts']['p25_train_visit_rows']}`")
    lines.append(f"- `p50` current-visit rows: `{summary['step_counts']['p50_train_visit_rows']}`")
    lines.append(f"- `p75` current-visit rows: `{summary['step_counts']['p75_train_visit_rows']}`")
    lines.append(f"- Configured Step-A quantile: `{summary['step_counts']['step_a_quantile']}`")
    lines.append(
        f"- Current-visit rows at configured quantile: "
        f"`{summary['step_counts']['selected_quantile_visit_rows']}`"
    )
    lines.append(
        f"- Step-A threshold `max(15, q={summary['step_counts']['step_a_quantile']})`: "
        f"`{summary['step_counts']['step_a_visit_row_threshold']}`"
    )
    lines.append(f"- Visits after Step A: `{summary['step_counts']['after_step_a']}`")
    lines.append(
        f"- Visits after Step A with `max(15, p50)`: "
        f"`{summary['step_counts']['after_step_a_with_p50_threshold']}`"
    )
    lines.append(
        f"- Visits after Step A with `max(15, p75)`: "
        f"`{summary['step_counts']['after_step_a_with_p75_threshold']}`"
    )
    lines.append("")
    step_a_diag = summary["diagnostics"]["step_a"]
    lines.append("### Step-A diagnostics")
    lines.append("")
    lines.append(f"- Mean current-visit rows: `{format_float(step_a_diag['visit_rows_mean'])}`")
    lines.append(f"- Median current-visit rows: `{format_float(step_a_diag['visit_rows_median'])}`")
    lines.append(f"- Fraction with ICD present: `{format_float(step_a_diag['fraction_has_icd'])}`")
    lines.append(f"- Fraction with ATC present: `{format_float(step_a_diag['fraction_has_atc'])}`")
    lines.append(f"- Fraction with LAB present: `{format_float(step_a_diag['fraction_has_lab'])}`")
    lines.append(f"- Fraction with procedure present: `{format_float(step_a_diag['fraction_has_procedure'])}`")
    lines.append("")
    lines.append("## Step B / Step C branches")
    lines.append("")
    for branch in summary["branches"]:
        lines.append(f"### `{branch['branch_label']}`")
        lines.append("")
        lines.append(f"- Top fraction: `{branch['top_fraction']}`")
        lines.append(f"- Step-A rows with relevance metric available: `{branch['step_b_input_with_relevance']}`")
        lines.append(f"- Visits after Step B: `{branch['after_step_b']}`")
        lines.append(f"- Visits after Step C: `{branch['after_step_c']}`")
        lines.append(
            f"- Step-B boundary recall / precision: "
            f"`{format_float(branch['step_b_boundary']['recall'])}` / "
            f"`{format_float(branch['step_b_boundary']['precision'])}`"
        )
        lines.append("")
        lines.append("Step-B diagnostics:")
        lines.append(f"- Mean recall: `{format_float(branch['step_b_diagnostics']['mean_recall'])}`")
        lines.append(f"- Median recall: `{format_float(branch['step_b_diagnostics']['median_recall'])}`")
        lines.append(f"- Mean precision: `{format_float(branch['step_b_diagnostics']['mean_precision'])}`")
        lines.append(f"- Median precision: `{format_float(branch['step_b_diagnostics']['median_precision'])}`")
        lines.append("")
        lines.append("Step-C diagnostics:")
        lines.append(
            f"- Fraction with treatment metric available: "
            f"`{format_float(branch['step_c_diagnostics']['fraction_treatment_metric_available'])}`"
        )
        lines.append(
            f"- Fraction vetoed by Step C: "
            f"`{format_float(branch['step_c_diagnostics']['fraction_vetoed'])}`"
        )
        lines.append(
            f"- Mean `n_atc_mapped`: `{format_float(branch['step_c_diagnostics']['mean_n_atc_mapped'])}`"
        )
        lines.append(
            f"- Median `n_atc_mapped`: `{format_float(branch['step_c_diagnostics']['median_n_atc_mapped'])}`"
        )
        lines.append(f"- Mean `tcs`: `{format_float(branch['step_c_diagnostics']['mean_tcs'])}`")
        lines.append(f"- Median `tcs`: `{format_float(branch['step_c_diagnostics']['median_tcs'])}`")
        lines.append(
            f"- Mean high-contradiction rate: "
            f"`{format_float(branch['step_c_diagnostics']['mean_high_contradiction_rate'])}`"
        )
        lines.append("")
        lines.append("Subset feasibility:")
        for subset_size, feasible in branch["subset_feasibility"].items():
            lines.append(f"- `{subset_size}`: `{'yes' if feasible else 'no'}`")
        lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- Step A and Step C are computed on the final visit in each train example.")
    lines.append("- Step B reuses the existing note-to-trajectory relevance metric on the stored sequence for each `(subject_id, visit_id)` example.")
    lines.append("- Procedure-like rows currently use the available prefix family: `ICD10PCS_`.")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a curated Stage-2 SFT candidate pool from train.parquet")
    ap.add_argument("--log_dir", default="output/2026-04-16_11_12_00")
    ap.add_argument("--train_path", default=None)
    ap.add_argument(
        "--mapping_json",
        default="output/artifacts/note_to_icd10cm/map_terms_to_icd10cm-two-step-llm-qwen3-4b.json",
    )
    ap.add_argument(
        "--relation_json",
        default="output/artifacts/primekg/icd10cm_category_to_atc_relations.json",
    )
    ap.add_argument("--top_fractions", default="0.2,0.25,0.3")
    ap.add_argument("--subset_sizes", default="2500,5000,10000")
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--max_rows", type=int, default=None)
    ap.add_argument("--step_a_quantile", type=float, default=0.25)
    args = ap.parse_args()

    log_dir = Path(args.log_dir)
    train_path = Path(args.train_path) if args.train_path else log_dir / "tokenized_sequences" / "train.parquet"
    output_dir = Path(args.output_dir) if args.output_dir else default_output_dir(log_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    branch_dir = output_dir / "branches"
    subset_dir = output_dir / "subsets"
    branch_ready_dir = output_dir / "branches_ready"
    subset_ready_dir = output_dir / "subsets_ready"
    branch_dir.mkdir(exist_ok=True)
    subset_dir.mkdir(exist_ok=True)
    branch_ready_dir.mkdir(exist_ok=True)
    subset_ready_dir.mkdir(exist_ok=True)

    top_fractions = parse_float_list(args.top_fractions)
    subset_sizes = parse_int_list(args.subset_sizes)
    if not (0.0 < args.step_a_quantile <= 1.0):
        raise ValueError("--step_a_quantile must be in (0, 1].")
    step_a_quantile_label = quantile_label(args.step_a_quantile)

    tokenizer = LocalTokenizer(str(log_dir / "tokenizer" / "vocab.csv"))
    relation_library = load_relation_library(Path(args.relation_json))
    train_df = pl.read_parquet(train_path)
    if args.max_rows is not None:
        train_df = train_df.head(args.max_rows)
    needed_visit_keys = {
        (int(row["subject_id"]), int(row["visit_id"]))
        for row in train_df.select(["subject_id", "visit_id"]).iter_rows(named=True)
    }
    note_targets = stream_note_targets_for_keys(
        args.mapping_json,
        needed_visit_keys=needed_visit_keys,
    )

    candidate_rows, no_visit_rows = build_candidate_rows(
        df=train_df,
        tokenizer=tokenizer,
        note_targets=note_targets,
        relation_library=relation_library,
    )
    candidate_df = pl.DataFrame(candidate_rows)
    indexed_train_df = train_df.with_row_index("source_row_index")
    sequence_columns = train_df.columns

    visit_rows_all = candidate_df["current_visit_rows"].to_numpy()
    p25_train_visit_rows = int(np.ceil(np.quantile(visit_rows_all, 0.25))) if len(visit_rows_all) else 0
    p50_train_visit_rows = int(np.ceil(np.quantile(visit_rows_all, 0.50))) if len(visit_rows_all) else 0
    p75_train_visit_rows = int(np.ceil(np.quantile(visit_rows_all, 0.75))) if len(visit_rows_all) else 0
    selected_quantile_visit_rows = (
        int(np.ceil(np.quantile(visit_rows_all, args.step_a_quantile)))
        if len(visit_rows_all) else 0
    )
    step_a_threshold = max(15, selected_quantile_visit_rows)
    step_a_threshold_p50 = max(15, p50_train_visit_rows)
    step_a_threshold_p75 = max(15, p75_train_visit_rows)

    step_a_df = candidate_df.filter(build_step_a_mask(candidate_df, step_a_threshold))
    step_a_df_p50 = candidate_df.filter(build_step_a_mask(candidate_df, step_a_threshold_p50))
    step_a_df_p75 = candidate_df.filter(build_step_a_mask(candidate_df, step_a_threshold_p75))
    step_a_diag = {
        "visit_rows_mean": float(step_a_df["current_visit_rows"].mean()) if step_a_df.height else None,
        "visit_rows_median": float(step_a_df["current_visit_rows"].median()) if step_a_df.height else None,
        "fraction_has_icd": float(step_a_df["has_icd"].mean()) if step_a_df.height else None,
        "fraction_has_atc": float(step_a_df["has_atc"].mean()) if step_a_df.height else None,
        "fraction_has_lab": float(step_a_df["has_lab"].mean()) if step_a_df.height else None,
        "fraction_has_procedure": float(step_a_df["has_procedure"].mean()) if step_a_df.height else None,
    }

    branch_summaries: list[dict[str, Any]] = []
    retained_branch_frames: list[pl.DataFrame] = []

    for fraction in top_fractions:
        branch_label = branch_label_from_fraction(fraction)
        step_b_input = step_a_df.filter(pl.col("relevance_recall").is_not_null())
        step_b_count = int(math.ceil(step_b_input.height * fraction)) if step_b_input.height else 0
        ranked = (
            step_b_input
            .sort(
                by=["relevance_recall", "relevance_precision", "subject_id", "visit_id"],
                descending=[True, True, False, False],
                nulls_last=True,
            )
            .with_row_index("rank_within_branch", offset=1)
            .head(step_b_count)
            .with_columns(
                pl.lit(branch_label).alias("branch_label"),
                pl.lit(fraction).alias("branch_fraction"),
            )
        )

        veto_mask = (
            pl.col("treatment_metric_available")
            & (pl.col("n_atc_mapped") >= 3)
            & pl.col("high_contradiction").fill_null(False)
        )
        branch_with_veto = ranked.with_columns(veto_mask.alias("step_c_veto"))
        retained = branch_with_veto.filter(~pl.col("step_c_veto"))

        branch_out_base = branch_dir / f"candidate_pool_{branch_label}_{step_a_quantile_label}"
        retained.write_parquet(branch_out_base.with_suffix(".parquet"))
        retained.write_csv(branch_out_base.with_suffix(".csv"))

        branch_ready_df = materialize_sequence_rows(retained, indexed_train_df, sequence_columns)
        branch_ready_base = branch_ready_dir / f"candidate_pool_{branch_label}_{step_a_quantile_label}_train"
        branch_ready_df.write_parquet(branch_ready_base.with_suffix(".parquet"))
        retained_branch_frames.append(retained)

        for subset_size in subset_sizes:
            if retained.height >= subset_size:
                subset_df = retained.head(subset_size)
                subset_base = subset_dir / f"{branch_label}_{step_a_quantile_label}_{subset_size}"
                subset_df.write_parquet(subset_base.with_suffix(".parquet"))
                subset_df.write_csv(subset_base.with_suffix(".csv"))

                subset_ready_df = materialize_sequence_rows(
                    subset_df,
                    indexed_train_df,
                    sequence_columns,
                )
                subset_ready_base = subset_ready_dir / f"{branch_label}_{step_a_quantile_label}_{subset_size}_train"
                subset_ready_df.write_parquet(subset_ready_base.with_suffix(".parquet"))

        branch_summary = {
            "branch_label": branch_label,
            "top_fraction": fraction,
            "step_b_input_with_relevance": step_b_input.height,
            "after_step_b": ranked.height,
            "after_step_c": retained.height,
            "removed_by_step_c": ranked.height - retained.height,
            "step_b_boundary": {
                "rank": int(ranked["rank_within_branch"].max()) if ranked.height else None,
                "recall": float(ranked["relevance_recall"].tail(1).item()) if ranked.height else None,
                "precision": (
                    float(ranked["relevance_precision"].tail(1).item())
                    if ranked.height and ranked["relevance_precision"].tail(1).item() is not None
                    else None
                ),
            },
            "step_b_diagnostics": {
                "mean_recall": float(ranked["relevance_recall"].mean()) if ranked.height else None,
                "median_recall": float(ranked["relevance_recall"].median()) if ranked.height else None,
                "mean_precision": float(ranked["relevance_precision"].mean()) if ranked.height else None,
                "median_precision": float(ranked["relevance_precision"].median()) if ranked.height else None,
            },
            "step_c_diagnostics": {
                "fraction_treatment_metric_available": (
                    float(branch_with_veto["treatment_metric_available"].cast(pl.Float64).mean())
                    if branch_with_veto.height else None
                ),
                "fraction_vetoed": (
                    float(branch_with_veto["step_c_veto"].cast(pl.Float64).mean())
                    if branch_with_veto.height else None
                ),
                "mean_n_atc_mapped": float(branch_with_veto["n_atc_mapped"].mean()) if branch_with_veto.height else None,
                "median_n_atc_mapped": float(branch_with_veto["n_atc_mapped"].median()) if branch_with_veto.height else None,
                "mean_tcs": float(branch_with_veto["tcs"].drop_nulls().mean()) if branch_with_veto.height else None,
                "median_tcs": float(branch_with_veto["tcs"].drop_nulls().median()) if branch_with_veto.height else None,
                "mean_high_contradiction_rate": (
                    float(branch_with_veto["high_contradiction"].drop_nulls().cast(pl.Float64).mean())
                    if branch_with_veto.filter(pl.col("high_contradiction").is_not_null()).height
                    else None
                ),
            },
            "subset_feasibility": subset_feasibility(retained.height, subset_sizes),
        }
        branch_summaries.append(branch_summary)

    combined_final = pl.concat(retained_branch_frames, how="vertical") if retained_branch_frames else pl.DataFrame()
    combined_parquet_path = output_dir / f"candidate_pool_all_branches_{step_a_quantile_label}.parquet"
    combined_csv_path = output_dir / f"candidate_pool_all_branches_{step_a_quantile_label}.csv"
    combined_final.write_parquet(combined_parquet_path)
    combined_final.write_csv(combined_csv_path)

    summary = {
        "config": {
            "log_dir": str(log_dir),
            "train_path": str(train_path),
            "mapping_json": args.mapping_json,
            "relation_json": args.relation_json,
            "top_fractions": top_fractions,
            "subset_sizes": subset_sizes,
            "output_dir": str(output_dir),
            "max_rows": args.max_rows,
            "step_a_quantile": args.step_a_quantile,
            "step_a_quantile_label": step_a_quantile_label,
            "procedure_like_prefixes_used": list(PROCEDURE_PREFIXES),
        },
        "step_counts": {
            "total_train_visits": candidate_df.height,
            "rows_with_no_extracted_visit": no_visit_rows,
            "p25_train_visit_rows": p25_train_visit_rows,
            "p50_train_visit_rows": p50_train_visit_rows,
            "p75_train_visit_rows": p75_train_visit_rows,
            "step_a_quantile": args.step_a_quantile,
            "selected_quantile_visit_rows": selected_quantile_visit_rows,
            "step_a_visit_row_threshold": step_a_threshold,
            "after_step_a": step_a_df.height,
            "after_step_a_with_p50_threshold": step_a_df_p50.height,
            "after_step_a_with_p75_threshold": step_a_df_p75.height,
        },
        "diagnostics": {
            "step_a": step_a_diag,
        },
        "artifacts": {
            "branch_metadata_dir": str(branch_dir),
            "subset_metadata_dir": str(subset_dir),
            "branch_ready_dir": str(branch_ready_dir),
            "subset_ready_dir": str(subset_ready_dir),
            "combined_branch_pool_parquet": str(combined_parquet_path),
            "combined_branch_pool_csv": str(combined_csv_path),
            "ready_sequence_schema": sequence_columns,
        },
        "branches": branch_summaries,
    }

    summary_path = output_dir / f"summary_{step_a_quantile_label}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    report_md = build_report_markdown(log_dir, output_dir, summary)
    report_path = output_dir / f"report_{step_a_quantile_label}.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    print("Curated SFT dataset build complete")
    print(f"  Train path: {train_path}")
    print(f"  Output dir: {output_dir}")
    print(f"  Step-A quantile label: {step_a_quantile_label}")
    print(f"  Summary: {summary_path}")
    print(f"  Report: {report_path}")
    print("  Step A. Structural / content sufficiency")
    print(f"    Total train visit examples: {candidate_df.height}")
    print(f"    Current-visit row quantiles: p25={p25_train_visit_rows}, p50={p50_train_visit_rows}, p75={p75_train_visit_rows}")
    print(
        f"    Chosen quantile: q={args.step_a_quantile:.2f} "
        f"(rows={selected_quantile_visit_rows})"
    )
    print(f"    Chosen threshold: max(15, q={args.step_a_quantile:.2f}) = {step_a_threshold}")
    print(
        f"    After Step A: {step_a_df.height} "
        f"(removed {candidate_df.height - step_a_df.height})"
    )
    print(
        f"    Alternative if max(15, p50): {step_a_df_p50.height} "
        f"(removed {candidate_df.height - step_a_df_p50.height})"
    )
    print(
        f"    Alternative if max(15, p75): {step_a_df_p75.height} "
        f"(removed {candidate_df.height - step_a_df_p75.height})"
    )
    for branch in branch_summaries:
        print(f"  Step B/C. {branch['branch_label']}")
        print(
            f"    Step B input (Step-A visits with relevance): {branch['step_b_input_with_relevance']}"
        )
        print(
            f"    After Step B ({branch['top_fraction']:.0%} by recall, precision tie-break): "
            f"{branch['after_step_b']}"
        )
        print(
            f"    Step B boundary recall / precision: "
            f"{format_float(branch['step_b_boundary']['recall'])} / "
            f"{format_float(branch['step_b_boundary']['precision'])}"
        )
        print(
            f"    After Step C weak veto: {branch['after_step_c']} "
            f"(removed {branch['removed_by_step_c']})"
        )


if __name__ == "__main__":
    main()
