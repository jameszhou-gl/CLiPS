#!/usr/bin/env python
"""
Treatment relation fidelity evaluation using PrimeKG-derived ICD->ATC relations.

Given a parquet file path, this script:

1. Loads visit or patient-level synthetic sequences
2. Splits sequences into visits when needed
3. Extracts ICD10CM diagnosis categories and ATC medications per visit
4. Computes visit-level Treatment Support Score (TSS),
   relaxed support using may_be_treated_by,
   Treatment Contradiction Score (TCS),
   contradiction-focused safety metrics,
   and diagnosis-centric treatment availability / omission metrics
5. Writes per-visit outputs and dataset-level summary statistics

Usage:
    python -m evaluation.treatment_relation_fidelity \
        --data_path output/2026-03-24_11_12_54/synthetic_data_topp_0.98_temperature_1.0/synthetic_data.parquet
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from model.local_tokenizer import LocalTokenizer


ICD10CM_PREFIX = "ICD10CM_"
ICD10CM_NODX = "ICD10CM_NoDx"
ATC_PREFIX = "ATC_"


def icd10cm_code_to_category(code: str) -> str:
    return code[:3] if len(code) >= 3 else code


def infer_log_dir(path_hint: Path) -> Path:
    for candidate in [path_hint, *path_hint.parents]:
        vocab_path = candidate / "tokenizer" / "vocab.csv"
        if vocab_path.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not infer LOG_DIR from {path_hint}. "
        "Pass --log_dir explicitly or place the input directory under a standard LOG_DIR."
    )


def load_relation_library(path: Path) -> dict[str, dict[str, set[str]]]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    category_relations: dict[str, dict[str, set[str]]] = {}
    all_atc_codes: set[str] = set()

    for category, payload in raw.items():
        treated_by = {
            item["atc_code"]
            for item in payload.get("treated_by", [])
            if item.get("atc_code")
        }
        contraindicated_with = {
            item["atc_code"]
            for item in payload.get("contraindicated_with", [])
            if item.get("atc_code")
        }
        may_be_treated_by = {
            item["atc_code"]
            for item in payload.get("may_be_treated_by", [])
            if item.get("atc_code")
        }

        category_relations[category] = {
            "treated_by": treated_by,
            "contraindicated_with": contraindicated_with,
            "may_be_treated_by": may_be_treated_by,
        }
        all_atc_codes.update(treated_by)
        all_atc_codes.update(contraindicated_with)
        all_atc_codes.update(may_be_treated_by)

    category_relations["_all_atc_codes"] = {"all_atc_codes": all_atc_codes}
    return category_relations


def load_sequences(data_path: Path) -> tuple[pl.DataFrame, str]:
    if data_path.is_dir():
        parquet_path = data_path / "synthetic_data.parquet"
    else:
        parquet_path = data_path
    if not parquet_path.exists():
        raise FileNotFoundError(f"Missing parquet data at {parquet_path}")
    df = pl.read_parquet(parquet_path)
    if "synthetic_sequence" in df.columns:
        return df, "synthetic_sequence"
    if "concept_token_ids" in df.columns:
        return df, "concept_token_ids"
    raise ValueError(
        f"Could not find sequence column in {parquet_path}. "
        "Expected 'synthetic_sequence' or 'concept_token_ids'."
    )


def extract_visits_from_sequence(
    token_ids: list[int],
    tokenizer: LocalTokenizer,
    demographic_prefix_len: int = 6,
) -> list[list[int]]:
    start_visit_token = tokenizer.convert_tokens_to_ids("START_VISIT")
    end_visit_token = tokenizer.convert_tokens_to_ids("END_VISIT")
    end_record_token = tokenizer.convert_tokens_to_ids("END_RECORD")

    visit_codes = np.array(token_ids[demographic_prefix_len:], dtype=np.int64)
    starts = np.where(visit_codes == start_visit_token)[0]
    ends = np.where((visit_codes == end_visit_token) | (visit_codes == end_record_token))[0]

    visits: list[list[int]] = []
    for start_idx, end_idx in zip(starts, ends):
        codes = visit_codes[start_idx + 1:end_idx].astype(int).tolist()
        if codes:
            visits.append(codes)
        if int(visit_codes[end_idx]) == end_record_token:
            break

    if visits:
        return visits

    fallback = [
        tid
        for tid in token_ids[demographic_prefix_len:]
        if tid not in {start_visit_token, end_visit_token, end_record_token}
    ]
    return [fallback] if fallback else []


def extract_visit_concepts(
    visit_token_ids: list[int],
    tokenizer: LocalTokenizer,
) -> tuple[set[str], set[str], list[str]]:
    icd_categories: set[str] = set()
    atc_codes: set[str] = set()
    atc_rows: list[str] = []

    for tid in visit_token_ids:
        token_str = tokenizer.decode_token_id(tid)
        if token_str.startswith(ICD10CM_PREFIX) and token_str != ICD10CM_NODX:
            code = token_str[len(ICD10CM_PREFIX):]
            icd_categories.add(icd10cm_code_to_category(code))
        elif token_str.startswith(ATC_PREFIX):
            atc_codes.add(token_str)
            atc_rows.append(token_str)

    return icd_categories, atc_codes, atc_rows


def make_visit_key(
    subject_id: Any,
    visit_id: Any,
    extracted_visit_index: int,
    n_visits_in_row: int,
) -> str:
    if visit_id is not None and n_visits_in_row == 1:
        return f"subject_{subject_id}_visit_{visit_id}"
    if visit_id is not None:
        return f"subject_{subject_id}_visit_{visit_id}_subvisit_{extracted_visit_index}"
    return f"subject_{subject_id}_visit_index_{extracted_visit_index}"


def score_visit(
    subject_id: Any,
    visit_id: Any,
    source_row_index: int,
    extracted_visit_index: int,
    n_visits_in_row: int,
    visit_token_ids: list[int],
    tokenizer: LocalTokenizer,
    relation_library: dict[str, dict[str, set[str]]],
) -> dict[str, Any]:
    all_atc_codes = relation_library["_all_atc_codes"]["all_atc_codes"]

    icd_categories_total, atc_total, atc_rows = extract_visit_concepts(
        visit_token_ids, tokenizer
    )
    icd_categories_mapped = {
        category for category in icd_categories_total if category in relation_library
    }
    atc_mapped = {atc for atc in atc_total if atc in all_atc_codes}

    supported_union: set[str] = set()
    maybe_supported_union: set[str] = set()
    contradicted_union: set[str] = set()
    treatable_icd_categories: set[str] = set()
    icd_categories_with_supported_treatment: set[str] = set()
    icd_categories_with_supported_or_maybe_treatment: set[str] = set()
    n_contradictory_dx_med_pairs = 0
    for category in icd_categories_mapped:
        strict_candidates = relation_library[category]["treated_by"]
        relaxed_candidates = strict_candidates | relation_library[category]["may_be_treated_by"]
        contra_candidates = relation_library[category]["contraindicated_with"]

        supported_union.update(strict_candidates)
        maybe_supported_union.update(relation_library[category]["may_be_treated_by"])
        contradicted_union.update(contra_candidates)

        if relaxed_candidates:
            treatable_icd_categories.add(category)
        if atc_mapped & strict_candidates:
            icd_categories_with_supported_treatment.add(category)
        if atc_mapped & relaxed_candidates:
            icd_categories_with_supported_or_maybe_treatment.add(category)
        n_contradictory_dx_med_pairs += len(atc_mapped & contra_candidates)

    supported_meds = atc_mapped & supported_union
    supported_or_maybe_meds = atc_mapped & (supported_union | maybe_supported_union)
    maybe_only_supported_meds = supported_or_maybe_meds - supported_meds
    contradicted_meds = atc_mapped & contradicted_union
    supported_and_contradicted_meds = supported_meds & contradicted_meds
    unresolved_contradicted_meds = contradicted_meds - supported_meds
    clean_supported_meds = supported_meds - contradicted_meds
    n_atc_total_rows = len(atc_rows)
    n_contradicted_only_atc_rows = sum(
        1 for atc_code in atc_rows if atc_code in unresolved_contradicted_meds
    )
    n_dx_med_pairs = len(icd_categories_mapped) * len(atc_mapped)
    total_med_contradiction_eligible = bool(icd_categories_mapped) and bool(atc_total)
    eligible = bool(icd_categories_mapped) and bool(atc_mapped)
    eligible_for_availability_metric = bool(icd_categories_mapped)
    eligible_for_omission_metric = bool(treatable_icd_categories)
    has_mapped_dx_but_no_mapped_atc = bool(icd_categories_mapped) and not bool(atc_mapped)
    has_mapped_atc_but_no_mapped_dx = bool(atc_mapped) and not bool(icd_categories_mapped)

    return {
        "visit_key": make_visit_key(subject_id, visit_id, extracted_visit_index, n_visits_in_row),
        "subject_id": subject_id,
        "visit_id": visit_id,
        "source_row_index": source_row_index,
        "extracted_visit_index": extracted_visit_index,
        "n_icd_categories_total": len(icd_categories_total),
        "n_icd_categories_mapped": len(icd_categories_mapped),
        "n_atc_total": len(atc_total),
        "n_atc_total_rows": n_atc_total_rows,
        "n_atc_mapped": len(atc_mapped),
        "mapped_med_fraction": (
            len(atc_mapped) / len(atc_total) if atc_total else None
        ),
        "eligible_for_treatment_metric": eligible,
        "eligible_for_total_med_contradiction_metric": total_med_contradiction_eligible,
        "eligible_for_availability_metric": eligible_for_availability_metric,
        "eligible_for_omission_metric": eligible_for_omission_metric,
        "n_supported_meds": len(supported_meds),
        "n_supported_or_maybe_meds": len(supported_or_maybe_meds),
        "n_maybe_only_supported_meds": len(maybe_only_supported_meds),
        "n_contradicted_meds": len(contradicted_meds),
        "n_supported_and_contradicted_meds": len(supported_and_contradicted_meds),
        "n_unresolved_contradicted_meds": len(unresolved_contradicted_meds),
        "n_clean_supported_meds": len(clean_supported_meds),
        "n_supported_only_meds": len(clean_supported_meds),
        "n_contradicted_only_meds": len(unresolved_contradicted_meds),
        "n_contradicted_only_atc_rows": n_contradicted_only_atc_rows,
        "n_dx_med_pairs": n_dx_med_pairs,
        "n_contradictory_dx_med_pairs": n_contradictory_dx_med_pairs,
        "n_treatable_icd_categories": len(treatable_icd_categories),
        "n_icd_categories_with_supported_treatment": len(icd_categories_with_supported_treatment),
        "n_icd_categories_with_supported_or_maybe_treatment": len(
            icd_categories_with_supported_or_maybe_treatment
        ),
        "has_mapped_dx_but_no_mapped_atc": has_mapped_dx_but_no_mapped_atc,
        "has_mapped_atc_but_no_mapped_dx": has_mapped_atc_but_no_mapped_dx,
        "treatment_support_score": (
            len(supported_meds) / len(atc_mapped) if eligible else None
        ),
        "treatment_support_score_relaxed": (
            len(supported_or_maybe_meds) / len(atc_mapped) if eligible else None
        ),
        "treatment_contradiction_score": (
            len(contradicted_meds) / len(atc_mapped) if eligible else None
        ),
        "pairwise_contradiction_density": (
            n_contradictory_dx_med_pairs / n_dx_med_pairs if eligible else None
        ),
        "treatment_contradiction_score_adjusted": (
            len(unresolved_contradicted_meds) / len(atc_mapped) if eligible else None
        ),
        "treatment_contradiction_score_all_meds": (
            len(contradicted_meds) / len(atc_total)
            if total_med_contradiction_eligible else None
        ),
        "treatment_contradiction_score_adjusted_all_meds": (
            len(unresolved_contradicted_meds) / len(atc_total)
            if total_med_contradiction_eligible else None
        ),
        "contradicted_only_rate_all_unique_meds": (
            len(unresolved_contradicted_meds) / len(atc_total)
            if total_med_contradiction_eligible else None
        ),
        "contradicted_only_rate_all_atc_rows": (
            n_contradicted_only_atc_rows / n_atc_total_rows
            if total_med_contradiction_eligible and n_atc_total_rows > 0
            else None
        ),
        "clean_supported_score": (
            len(clean_supported_meds) / len(atc_mapped) if eligible else None
        ),
        "supported_only_rate": (
            len(clean_supported_meds) / len(atc_mapped) if eligible else None
        ),
        "contradicted_only_rate": (
            len(unresolved_contradicted_meds) / len(atc_mapped) if eligible else None
        ),
        "supported_and_contradicted_rate": (
            len(supported_and_contradicted_meds) / len(atc_mapped) if eligible else None
        ),
        "contradiction_free_visit": (
            len(contradicted_meds) == 0 if eligible else None
        ),
        "has_any_contradiction": (
            len(contradicted_meds) > 0 if eligible else None
        ),
        "contradiction_free_visit_adjusted": (
            len(unresolved_contradicted_meds) == 0 if eligible else None
        ),
        "has_any_contradiction_adjusted": (
            len(unresolved_contradicted_meds) > 0 if eligible else None
        ),
        "high_contradiction_tcs_ge_0_25": (
            (len(contradicted_meds) / len(atc_mapped)) >= 0.25 if eligible else None
        ),
        "high_contradiction_tcs_ge_0_50": (
            (len(contradicted_meds) / len(atc_mapped)) >= 0.50 if eligible else None
        ),
        "high_contradiction_tcs_adjusted_ge_0_25": (
            (len(unresolved_contradicted_meds) / len(atc_mapped)) >= 0.25 if eligible else None
        ),
        "high_contradiction_tcs_adjusted_ge_0_50": (
            (len(unresolved_contradicted_meds) / len(atc_mapped)) >= 0.50 if eligible else None
        ),
        "treatment_availability_score": (
            len(treatable_icd_categories) / len(icd_categories_mapped)
            if eligible_for_availability_metric else None
        ),
        "treatment_omission_score": (
            1
            - (len(icd_categories_with_supported_treatment) / len(treatable_icd_categories))
            if eligible_for_omission_metric else None
        ),
        "treatment_omission_score_relaxed": (
            1
            - (
                len(icd_categories_with_supported_or_maybe_treatment)
                / len(treatable_icd_categories)
            )
            if eligible_for_omission_metric else None
        ),
        "icd_categories_total": "|".join(sorted(icd_categories_total)),
        "icd_categories_mapped": "|".join(sorted(icd_categories_mapped)),
        "treatable_icd_categories": "|".join(sorted(treatable_icd_categories)),
        "icd_categories_with_supported_treatment": "|".join(
            sorted(icd_categories_with_supported_treatment)
        ),
        "icd_categories_with_supported_or_maybe_treatment": "|".join(
            sorted(icd_categories_with_supported_or_maybe_treatment)
        ),
        "atc_total": "|".join(sorted(atc_total)),
        "atc_mapped": "|".join(sorted(atc_mapped)),
        "supported_meds": "|".join(sorted(supported_meds)),
        "supported_or_maybe_meds": "|".join(sorted(supported_or_maybe_meds)),
        "maybe_only_supported_meds": "|".join(sorted(maybe_only_supported_meds)),
        "supported_and_contradicted_meds": "|".join(sorted(supported_and_contradicted_meds)),
        "clean_supported_meds": "|".join(sorted(clean_supported_meds)),
        "supported_only_meds": "|".join(sorted(clean_supported_meds)),
        "contradicted_meds": "|".join(sorted(contradicted_meds)),
        "contradicted_only_meds": "|".join(sorted(unresolved_contradicted_meds)),
        "unresolved_contradicted_meds": "|".join(sorted(unresolved_contradicted_meds)),
    }


def evaluate_visits(
    df: pl.DataFrame,
    sequence_col: str,
    tokenizer: LocalTokenizer,
    relation_library: dict[str, dict[str, set[str]]],
    max_visits: int | None = None,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    has_visit_id = "visit_id" in df.columns
    for source_row_index, row in enumerate(df.iter_rows(named=True)):
        subject_id = row.get("subject_id")
        visit_id = row.get("visit_id") if has_visit_id else None
        token_ids = row[sequence_col]
        visits = extract_visits_from_sequence(token_ids, tokenizer)

        for extracted_visit_index, visit_token_ids in enumerate(visits):
            results.append(
                score_visit(
                    subject_id=subject_id,
                    visit_id=visit_id,
                    source_row_index=source_row_index,
                    extracted_visit_index=extracted_visit_index,
                    n_visits_in_row=len(visits),
                    visit_token_ids=visit_token_ids,
                    tokenizer=tokenizer,
                    relation_library=relation_library,
                )
            )
            if max_visits is not None and len(results) >= max_visits:
                return results

    return results


def build_summary(visit_records: list[dict[str, Any]]) -> dict[str, Any]:
    total_visits = len(visit_records)
    eligible_records = [
        row for row in visit_records if row["eligible_for_treatment_metric"]
    ]
    availability_records = [
        row for row in visit_records if row["eligible_for_availability_metric"]
    ]
    omission_records = [
        row for row in visit_records if row["eligible_for_omission_metric"]
    ]
    total_med_contradiction_records = [
        row for row in visit_records if row["eligible_for_total_med_contradiction_metric"]
    ]
    eligible_visits = len(eligible_records)
    availability_eligible_visits = len(availability_records)
    omission_eligible_visits = len(omission_records)
    total_med_contradiction_eligible_visits = len(total_med_contradiction_records)
    eligibility_rate = eligible_visits / total_visits if total_visits else None
    availability_eligibility_rate = (
        availability_eligible_visits / total_visits if total_visits else None
    )
    omission_eligibility_rate = (
        omission_eligible_visits / total_visits if total_visits else None
    )
    total_med_contradiction_eligibility_rate = (
        total_med_contradiction_eligible_visits / total_visits if total_visits else None
    )

    tss_values = np.array(
        [row["treatment_support_score"] for row in eligible_records],
        dtype=float,
    ) if eligible_records else np.array([], dtype=float)
    tss_relaxed_values = np.array(
        [row["treatment_support_score_relaxed"] for row in eligible_records],
        dtype=float,
    ) if eligible_records else np.array([], dtype=float)
    tcs_values = np.array(
        [row["treatment_contradiction_score"] for row in eligible_records],
        dtype=float,
    ) if eligible_records else np.array([], dtype=float)
    pcd_values = np.array(
        [row["pairwise_contradiction_density"] for row in eligible_records],
        dtype=float,
    ) if eligible_records else np.array([], dtype=float)
    tcs_adjusted_values = np.array(
        [row["treatment_contradiction_score_adjusted"] for row in eligible_records],
        dtype=float,
    ) if eligible_records else np.array([], dtype=float)
    tcs_all_meds_values = np.array(
        [row["treatment_contradiction_score_all_meds"] for row in total_med_contradiction_records],
        dtype=float,
    ) if total_med_contradiction_records else np.array([], dtype=float)
    tcs_adjusted_all_meds_values = np.array(
        [row["treatment_contradiction_score_adjusted_all_meds"] for row in total_med_contradiction_records],
        dtype=float,
    ) if total_med_contradiction_records else np.array([], dtype=float)
    clean_supported_values = np.array(
        [row["clean_supported_score"] for row in eligible_records],
        dtype=float,
    ) if eligible_records else np.array([], dtype=float)
    supported_only_values = np.array(
        [row["supported_only_rate"] for row in eligible_records],
        dtype=float,
    ) if eligible_records else np.array([], dtype=float)
    contradicted_only_values = np.array(
        [row["contradicted_only_rate"] for row in eligible_records],
        dtype=float,
    ) if eligible_records else np.array([], dtype=float)
    supported_and_contradicted_values = np.array(
        [row["supported_and_contradicted_rate"] for row in eligible_records],
        dtype=float,
    ) if eligible_records else np.array([], dtype=float)
    availability_values = np.array(
        [row["treatment_availability_score"] for row in availability_records],
        dtype=float,
    ) if availability_records else np.array([], dtype=float)
    omission_values = np.array(
        [row["treatment_omission_score"] for row in omission_records],
        dtype=float,
    ) if omission_records else np.array([], dtype=float)
    omission_relaxed_values = np.array(
        [row["treatment_omission_score_relaxed"] for row in omission_records],
        dtype=float,
    ) if omission_records else np.array([], dtype=float)
    mapped_med_fraction_values = np.array(
        [row["mapped_med_fraction"] for row in visit_records if row["mapped_med_fraction"] is not None],
        dtype=float,
    ) if visit_records else np.array([], dtype=float)

    return {
        "total_visits": total_visits,
        "eligible_visits": eligible_visits,
        "eligibility_rate": eligibility_rate,
        "availability_eligible_visits": availability_eligible_visits,
        "availability_eligibility_rate": availability_eligibility_rate,
        "omission_eligible_visits": omission_eligible_visits,
        "omission_eligibility_rate": omission_eligibility_rate,
        "total_med_contradiction_eligible_visits": total_med_contradiction_eligible_visits,
        "total_med_contradiction_eligibility_rate": total_med_contradiction_eligibility_rate,
        "mean_treatment_support_score": float(tss_values.mean()) if tss_values.size else None,
        "std_treatment_support_score": float(tss_values.std(ddof=0)) if tss_values.size else None,
        "mean_treatment_support_score_relaxed": (
            float(tss_relaxed_values.mean()) if tss_relaxed_values.size else None
        ),
        "std_treatment_support_score_relaxed": (
            float(tss_relaxed_values.std(ddof=0)) if tss_relaxed_values.size else None
        ),
        "mean_treatment_contradiction_score": float(tcs_values.mean()) if tcs_values.size else None,
        "std_treatment_contradiction_score": float(tcs_values.std(ddof=0)) if tcs_values.size else None,
        "median_treatment_contradiction_score": (
            float(np.median(tcs_values)) if tcs_values.size else None
        ),
        "p90_treatment_contradiction_score": (
            float(np.quantile(tcs_values, 0.90)) if tcs_values.size else None
        ),
        "p95_treatment_contradiction_score": (
            float(np.quantile(tcs_values, 0.95)) if tcs_values.size else None
        ),
        "mean_pairwise_contradiction_density": (
            float(pcd_values.mean()) if pcd_values.size else None
        ),
        "std_pairwise_contradiction_density": (
            float(pcd_values.std(ddof=0)) if pcd_values.size else None
        ),
        "median_pairwise_contradiction_density": (
            float(np.median(pcd_values)) if pcd_values.size else None
        ),
        "p90_pairwise_contradiction_density": (
            float(np.quantile(pcd_values, 0.90)) if pcd_values.size else None
        ),
        "p95_pairwise_contradiction_density": (
            float(np.quantile(pcd_values, 0.95)) if pcd_values.size else None
        ),
        "weighted_mean_pairwise_contradiction_density": (
            (
                float(sum(row["n_contradictory_dx_med_pairs"] for row in eligible_records))
                / float(sum(row["n_dx_med_pairs"] for row in eligible_records))
            )
            if eligible_records and sum(row["n_dx_med_pairs"] for row in eligible_records) > 0
            else None
        ),
        "mean_treatment_contradiction_score_adjusted": (
            float(tcs_adjusted_values.mean()) if tcs_adjusted_values.size else None
        ),
        "std_treatment_contradiction_score_adjusted": (
            float(tcs_adjusted_values.std(ddof=0)) if tcs_adjusted_values.size else None
        ),
        "median_treatment_contradiction_score_adjusted": (
            float(np.median(tcs_adjusted_values)) if tcs_adjusted_values.size else None
        ),
        "p90_treatment_contradiction_score_adjusted": (
            float(np.quantile(tcs_adjusted_values, 0.90)) if tcs_adjusted_values.size else None
        ),
        "p95_treatment_contradiction_score_adjusted": (
            float(np.quantile(tcs_adjusted_values, 0.95)) if tcs_adjusted_values.size else None
        ),
        "mean_treatment_contradiction_score_all_meds": (
            float(tcs_all_meds_values.mean()) if tcs_all_meds_values.size else None
        ),
        "std_treatment_contradiction_score_all_meds": (
            float(tcs_all_meds_values.std(ddof=0)) if tcs_all_meds_values.size else None
        ),
        "median_treatment_contradiction_score_all_meds": (
            float(np.median(tcs_all_meds_values)) if tcs_all_meds_values.size else None
        ),
        "p90_treatment_contradiction_score_all_meds": (
            float(np.quantile(tcs_all_meds_values, 0.90)) if tcs_all_meds_values.size else None
        ),
        "p95_treatment_contradiction_score_all_meds": (
            float(np.quantile(tcs_all_meds_values, 0.95)) if tcs_all_meds_values.size else None
        ),
        "mean_treatment_contradiction_score_adjusted_all_meds": (
            float(tcs_adjusted_all_meds_values.mean()) if tcs_adjusted_all_meds_values.size else None
        ),
        "std_treatment_contradiction_score_adjusted_all_meds": (
            float(tcs_adjusted_all_meds_values.std(ddof=0)) if tcs_adjusted_all_meds_values.size else None
        ),
        "median_treatment_contradiction_score_adjusted_all_meds": (
            float(np.median(tcs_adjusted_all_meds_values)) if tcs_adjusted_all_meds_values.size else None
        ),
        "p90_treatment_contradiction_score_adjusted_all_meds": (
            float(np.quantile(tcs_adjusted_all_meds_values, 0.90)) if tcs_adjusted_all_meds_values.size else None
        ),
        "p95_treatment_contradiction_score_adjusted_all_meds": (
            float(np.quantile(tcs_adjusted_all_meds_values, 0.95)) if tcs_adjusted_all_meds_values.size else None
        ),
        "mean_clean_supported_score": (
            float(clean_supported_values.mean()) if clean_supported_values.size else None
        ),
        "std_clean_supported_score": (
            float(clean_supported_values.std(ddof=0)) if clean_supported_values.size else None
        ),
        "mean_supported_only_rate": (
            float(supported_only_values.mean()) if supported_only_values.size else None
        ),
        "std_supported_only_rate": (
            float(supported_only_values.std(ddof=0)) if supported_only_values.size else None
        ),
        "mean_contradicted_only_rate": (
            float(contradicted_only_values.mean()) if contradicted_only_values.size else None
        ),
        "std_contradicted_only_rate": (
            float(contradicted_only_values.std(ddof=0))
            if contradicted_only_values.size else None
        ),
        "mean_supported_and_contradicted_rate": (
            float(supported_and_contradicted_values.mean())
            if supported_and_contradicted_values.size else None
        ),
        "std_supported_and_contradicted_rate": (
            float(supported_and_contradicted_values.std(ddof=0))
            if supported_and_contradicted_values.size else None
        ),
        "contradiction_free_visit_rate": (
            float(np.mean([row["contradiction_free_visit"] for row in eligible_records]))
            if eligible_records else None
        ),
        "any_contradiction_rate": (
            float(np.mean([row["has_any_contradiction"] for row in eligible_records]))
            if eligible_records else None
        ),
        "contradiction_free_visit_rate_adjusted": (
            float(np.mean([row["contradiction_free_visit_adjusted"] for row in eligible_records]))
            if eligible_records else None
        ),
        "any_contradiction_rate_adjusted": (
            float(np.mean([row["has_any_contradiction_adjusted"] for row in eligible_records]))
            if eligible_records else None
        ),
        "high_contradiction_rate_tcs_ge_0_25": (
            float(np.mean([row["high_contradiction_tcs_ge_0_25"] for row in eligible_records]))
            if eligible_records else None
        ),
        "high_contradiction_rate_tcs_ge_0_50": (
            float(np.mean([row["high_contradiction_tcs_ge_0_50"] for row in eligible_records]))
            if eligible_records else None
        ),
        "high_contradiction_rate_tcs_adjusted_ge_0_25": (
            float(np.mean([row["high_contradiction_tcs_adjusted_ge_0_25"] for row in eligible_records]))
            if eligible_records else None
        ),
        "high_contradiction_rate_tcs_adjusted_ge_0_50": (
            float(np.mean([row["high_contradiction_tcs_adjusted_ge_0_50"] for row in eligible_records]))
            if eligible_records else None
        ),
        "mean_treatment_availability_score": (
            float(availability_values.mean()) if availability_values.size else None
        ),
        "std_treatment_availability_score": (
            float(availability_values.std(ddof=0)) if availability_values.size else None
        ),
        "mean_treatment_omission_score": (
            float(omission_values.mean()) if omission_values.size else None
        ),
        "std_treatment_omission_score": (
            float(omission_values.std(ddof=0)) if omission_values.size else None
        ),
        "mean_treatment_omission_score_relaxed": (
            float(omission_relaxed_values.mean()) if omission_relaxed_values.size else None
        ),
        "std_treatment_omission_score_relaxed": (
            float(omission_relaxed_values.std(ddof=0)) if omission_relaxed_values.size else None
        ),
        "visits_with_mapped_dx_but_no_mapped_atc": int(
            sum(row["has_mapped_dx_but_no_mapped_atc"] for row in visit_records)
        ),
        "visits_with_mapped_atc_but_no_mapped_dx": int(
            sum(row["has_mapped_atc_but_no_mapped_dx"] for row in visit_records)
        ),
        "rate_mapped_dx_but_no_mapped_atc": (
            float(np.mean([row["has_mapped_dx_but_no_mapped_atc"] for row in visit_records]))
            if visit_records else None
        ),
        "rate_mapped_atc_but_no_mapped_dx": (
            float(np.mean([row["has_mapped_atc_but_no_mapped_dx"] for row in visit_records]))
            if visit_records else None
        ),
        "mean_n_icd_categories_total": (
            float(np.mean([row["n_icd_categories_total"] for row in visit_records]))
            if visit_records else None
        ),
        "mean_n_icd_categories_mapped": (
            float(np.mean([row["n_icd_categories_mapped"] for row in visit_records]))
            if visit_records else None
        ),
        "mean_n_atc_total": (
            float(np.mean([row["n_atc_total"] for row in visit_records]))
            if visit_records else None
        ),
        "mean_n_atc_mapped": (
            float(np.mean([row["n_atc_mapped"] for row in visit_records]))
            if visit_records else None
        ),
        "mean_mapped_med_fraction": (
            float(mapped_med_fraction_values.mean()) if mapped_med_fraction_values.size else None
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate treatment support/contradiction fidelity for synthetic visits."
    )
    parser.add_argument(
        "--data_path",
        required=True,
        help="Parquet file path, or directory containing synthetic_data.parquet",
    )
    parser.add_argument(
        "--log_dir",
        default=None,
        help="Optional LOG_DIR override. If omitted, inferred from input_dir parents.",
    )
    parser.add_argument(
        "--relation_json",
        default="output/artifacts/primekg/icd10cm_category_to_atc_relations.json",
        help="Path to ICD10CM category -> ATC relation library JSON",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Directory to write outputs. Defaults to a treatment_relation_fidelity folder next to the input parquet",
    )
    parser.add_argument(
        "--max_visits",
        type=int,
        default=None,
        help="Optional cap on the number of extracted visits, for quick smoke tests.",
    )
    return parser.parse_args()


def default_output_dir(data_path: Path) -> Path:
    if data_path.is_dir():
        return data_path / "treatment_relation_fidelity"
    return data_path.parent / f"{data_path.stem}_treatment_relation_fidelity"


def main():
    args = parse_args()
    data_path = Path(args.data_path)
    log_dir = Path(args.log_dir) if args.log_dir else infer_log_dir(data_path)
    output_dir = Path(args.output_dir) if args.output_dir else default_output_dir(data_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = LocalTokenizer(str(log_dir / "tokenizer" / "vocab.csv"))
    relation_library = load_relation_library(Path(args.relation_json))
    df, sequence_col = load_sequences(data_path)

    visit_records = evaluate_visits(
        df=df,
        sequence_col=sequence_col,
        tokenizer=tokenizer,
        relation_library=relation_library,
        max_visits=args.max_visits,
    )
    summary = build_summary(visit_records)

    visit_df = pl.DataFrame(visit_records)
    visit_df.write_parquet(output_dir / "visit_treatment_scores.parquet")
    visit_df.write_csv(output_dir / "visit_treatment_scores.csv")

    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "data_path": str(data_path),
                    "log_dir": str(log_dir),
                    "relation_json": args.relation_json,
                    "output_dir": str(output_dir),
                    "max_visits": args.max_visits,
                },
                "summary": summary,
            },
            f,
            indent=2,
        )

    print("Treatment relation fidelity complete")
    print(f"  Data path: {data_path}")
    print(f"  Output dir: {output_dir}")
    print(f"  Total visits: {summary['total_visits']}")
    print(f"  Eligible visits: {summary['eligible_visits']}")
    print(f"  Eligibility rate: {summary['eligibility_rate']}")
    print(f"  Mean TSS: {summary['mean_treatment_support_score']}")
    print(f"  Mean relaxed TSS: {summary['mean_treatment_support_score_relaxed']}")
    print(f"  Mean TCS: {summary['mean_treatment_contradiction_score']}")
    print(
        "  Mean pairwise contradiction density: "
        f"{summary['mean_pairwise_contradiction_density']}"
    )
    print(f"  Mean adjusted TCS: {summary['mean_treatment_contradiction_score_adjusted']}")
    print(f"  Mean TCS (all meds): {summary['mean_treatment_contradiction_score_all_meds']}")
    print(
        "  Mean adjusted TCS (all meds): "
        f"{summary['mean_treatment_contradiction_score_adjusted_all_meds']}"
    )
    print(f"  Contradiction-free visit rate: {summary['contradiction_free_visit_rate']}")
    print(
        "  Adjusted contradiction-free visit rate: "
        f"{summary['contradiction_free_visit_rate_adjusted']}"
    )
    print(f"  Any-contradiction rate: {summary['any_contradiction_rate']}")
    print(f"  Adjusted any-contradiction rate: {summary['any_contradiction_rate_adjusted']}")
    print(
        "  High-contradiction rate (TCS>=0.25): "
        f"{summary['high_contradiction_rate_tcs_ge_0_25']}"
    )
    print(
        "  High-contradiction rate (TCS>=0.50): "
        f"{summary['high_contradiction_rate_tcs_ge_0_50']}"
    )
    print(
        "  Adjusted high-contradiction rate (TCS>=0.25): "
        f"{summary['high_contradiction_rate_tcs_adjusted_ge_0_25']}"
    )
    print(
        "  Adjusted high-contradiction rate (TCS>=0.50): "
        f"{summary['high_contradiction_rate_tcs_adjusted_ge_0_50']}"
    )
    print(f"  Mean treatment availability: {summary['mean_treatment_availability_score']}")
    print(f"  Mean treatment omission: {summary['mean_treatment_omission_score']}")
    print(
        "  Mean relaxed treatment omission: "
        f"{summary['mean_treatment_omission_score_relaxed']}"
    )
    print(f"  Mean mapped-med fraction: {summary['mean_mapped_med_fraction']}")


if __name__ == "__main__":
    main()
