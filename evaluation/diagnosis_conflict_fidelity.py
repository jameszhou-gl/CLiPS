#!/usr/bin/env python
"""
Demographic clinical-code conflict fidelity evaluation using hard and soft rules.

Given a parquet file plus a hard ``diag_conflicts.json`` and optional
``diag_conflicts_soft.json``, this script:

1. Loads visit or patient-level token sequences
2. Splits sequences into visits when needed
3. Extracts record-level AGE_/SEX_ demographic tokens
4. Counts hard and soft diagnosis/procedure conflicts against those demographics
5. Writes visit-level outputs and dataset-level summary statistics
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from evaluation.treatment_relation_fidelity import (
    extract_visits_from_sequence,
    infer_log_dir,
    load_sequences,
)
from model.local_tokenizer import LocalTokenizer


ICD10CM_PREFIX = "ICD10CM_"
ICD10PCS_PREFIX = "ICD10PCS_"
ICD10CM_NODX = "ICD10CM_NoDx"
DEMOGRAPHIC_PREFIX_LEN = 6


def default_output_dir(data_path: Path) -> Path:
    if data_path.is_dir():
        return data_path / "diagnosis_conflict_fidelity"
    return data_path.parent / f"{data_path.stem}_diagnosis_conflict_fidelity"


def load_diag_conflicts(path: Path | None) -> dict[str, set[str]]:
    if path is None or not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    return {
        demo_code: set(diagnosis_codes)
        for demo_code, diagnosis_codes in raw.items()
    }


def ensure_demo_keys(
    demo_codes: list[str],
    diag_conflicts: dict[str, set[str]],
) -> dict[str, set[str]]:
    normalized = {demo_code: set(diag_conflicts.get(demo_code, set())) for demo_code in demo_codes}
    return normalized


def extract_record_demographics(
    token_ids: list[int],
    tokenizer: LocalTokenizer,
) -> tuple[str | None, str | None, list[str]]:
    prefix_tokens = [
        tokenizer.decode_token_id(int(token_id))
        for token_id in token_ids[:DEMOGRAPHIC_PREFIX_LEN]
    ]
    age_code = next((token for token in prefix_tokens if token.startswith("AGE_")), None)
    sex_code = next((token for token in prefix_tokens if token.startswith("SEX_")), None)
    return age_code, sex_code, prefix_tokens


def extract_visit_diagnosis_codes(
    visit_token_ids: list[int],
    tokenizer: LocalTokenizer,
) -> tuple[list[str], list[str]]:
    """Extract clinical codes covered by demographic conflict rules.

    The historical function name is kept for compatibility with existing output
    field names, but this now includes both ICD10CM diagnoses and ICD10PCS
    procedures.
    """
    diagnosis_tokens: list[str] = []
    for token_id in visit_token_ids:
        token = tokenizer.decode_token_id(int(token_id))
        if (
            (token.startswith(ICD10CM_PREFIX) and token != ICD10CM_NODX)
            or token.startswith(ICD10PCS_PREFIX)
        ):
            diagnosis_tokens.append(token)
    unique_diagnosis_tokens = sorted(set(diagnosis_tokens))
    return diagnosis_tokens, unique_diagnosis_tokens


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


def build_conflict_stats(
    visit_rows: list[dict[str, Any]],
    flag_key: str,
    dx_count_key: str,
    dx_token_count_key: str,
) -> tuple[int, int, set[str], set[str]]:
    visit_count = sum(1 for row in visit_rows if row[flag_key])
    record_keys = {row["record_key"] for row in visit_rows if row[flag_key]}
    unique_dx_codes = {
        dx_code
        for row in visit_rows
        for dx_code in row[dx_count_key]
    }
    total_dx_token_occurrences = sum(int(row[dx_token_count_key]) for row in visit_rows)
    return visit_count, len(record_keys), unique_dx_codes, set(record_keys)


def build_summary(
    visit_rows: list[dict[str, Any]],
    unique_dx_codes_observed: set[str],
    hard_dx_counts: Counter[str],
    soft_dx_counts: Counter[str],
    any_dx_counts: Counter[str],
    hard_dx_occurrences_by_demo: Counter[str],
    soft_dx_occurrences_by_demo: Counter[str],
    any_dx_occurrences_by_demo: Counter[str],
    hard_visits_with_conflict_by_demo: Counter[str],
    soft_visits_with_conflict_by_demo: Counter[str],
    any_visits_with_conflict_by_demo: Counter[str],
    hard_unique_dx_codes_by_demo: dict[str, set[str]],
    soft_unique_dx_codes_by_demo: dict[str, set[str]],
    any_unique_dx_codes_by_demo: dict[str, set[str]],
    max_records: int | None,
    max_visits: int | None,
) -> dict[str, Any]:
    if not visit_rows:
        return {
            "n_records": 0,
            "n_visits": 0,
            "max_records": max_records,
            "max_visits": max_visits,
        }

    unique_record_keys = {row["record_key"] for row in visit_rows}
    n_visits = len(visit_rows)
    n_records = len(unique_record_keys)
    n_total_dx_tokens = sum(int(row["n_dx_tokens"]) for row in visit_rows)
    n_total_unique_dx_visit_occurrences = sum(int(row["n_unique_dx_codes"]) for row in visit_rows)
    dx_per_visit = np.array([int(row["n_unique_dx_codes"]) for row in visit_rows], dtype=float)

    n_hard_visits, n_hard_records, hard_unique_dx_codes, hard_record_keys = build_conflict_stats(
        visit_rows=visit_rows,
        flag_key="has_hard_conflict",
        dx_count_key="hard_conflicting_dx_codes",
        dx_token_count_key="n_hard_conflicting_dx_token_occurrences",
    )
    n_soft_visits, n_soft_records, soft_unique_dx_codes, soft_record_keys = build_conflict_stats(
        visit_rows=visit_rows,
        flag_key="has_soft_conflict",
        dx_count_key="soft_conflicting_dx_codes",
        dx_token_count_key="n_soft_conflicting_dx_token_occurrences",
    )
    n_any_visits, n_any_records, any_unique_dx_codes, any_record_keys = build_conflict_stats(
        visit_rows=visit_rows,
        flag_key="has_any_conflict",
        dx_count_key="conflicting_dx_codes",
        dx_token_count_key="n_conflicting_dx_token_occurrences",
    )

    n_hard_age_visits = sum(1 for row in visit_rows if row["has_hard_age_conflict"])
    n_hard_sex_visits = sum(1 for row in visit_rows if row["has_hard_sex_conflict"])
    n_soft_age_visits = sum(1 for row in visit_rows if row["has_soft_age_conflict"])
    n_soft_sex_visits = sum(1 for row in visit_rows if row["has_soft_sex_conflict"])

    n_total_hard_dx_tokens = sum(
        int(row["n_hard_conflicting_dx_token_occurrences"]) for row in visit_rows
    )
    n_total_soft_dx_tokens = sum(
        int(row["n_soft_conflicting_dx_token_occurrences"]) for row in visit_rows
    )
    n_total_any_dx_tokens = sum(
        int(row["n_conflicting_dx_token_occurrences"]) for row in visit_rows
    )

    n_total_hard_unique_dx_visit_occurrences = sum(
        int(row["n_hard_conflicting_dx_codes"]) for row in visit_rows
    )
    n_total_soft_unique_dx_visit_occurrences = sum(
        int(row["n_soft_conflicting_dx_codes"]) for row in visit_rows
    )
    n_total_any_unique_dx_visit_occurrences = sum(
        int(row["n_conflicting_dx_codes"]) for row in visit_rows
    )

    return {
        "n_records": n_records,
        "n_visits": n_visits,
        "n_total_dx_tokens": n_total_dx_tokens,
        "n_total_unique_dx_visit_occurrences": n_total_unique_dx_visit_occurrences,
        "n_unique_dx_codes_observed": len(unique_dx_codes_observed),
        "mean_unique_dx_per_visit": float(np.mean(dx_per_visit)),
        "median_unique_dx_per_visit": float(np.median(dx_per_visit)),
        "p90_unique_dx_per_visit": float(np.quantile(dx_per_visit, 0.90)),
        "n_records_missing_age": sum(
            1 for row in visit_rows if row["extracted_visit_index"] == 0 and row["age_code"] is None
        ),
        "n_records_missing_sex": sum(
            1 for row in visit_rows if row["extracted_visit_index"] == 0 and row["sex_code"] is None
        ),
        "n_records_with_hard_conflict": n_hard_records,
        "n_records_with_soft_conflict": n_soft_records,
        "n_records_with_any_conflict": n_any_records,
        "n_visits_with_hard_conflict": n_hard_visits,
        "n_visits_with_soft_conflict": n_soft_visits,
        "n_visits_with_any_conflict": n_any_visits,
        "n_visits_with_hard_age_conflict": n_hard_age_visits,
        "n_visits_with_hard_sex_conflict": n_hard_sex_visits,
        "n_visits_with_soft_age_conflict": n_soft_age_visits,
        "n_visits_with_soft_sex_conflict": n_soft_sex_visits,
        "hard_record_conflict_rate": float(n_hard_records / n_records) if n_records else None,
        "soft_record_conflict_rate": float(n_soft_records / n_records) if n_records else None,
        "any_record_conflict_rate": float(n_any_records / n_records) if n_records else None,
        "hard_visit_conflict_rate": float(n_hard_visits / n_visits) if n_visits else None,
        "soft_visit_conflict_rate": float(n_soft_visits / n_visits) if n_visits else None,
        "any_visit_conflict_rate": float(n_any_visits / n_visits) if n_visits else None,
        "n_total_hard_conflicting_dx_token_occurrences": n_total_hard_dx_tokens,
        "n_total_soft_conflicting_dx_token_occurrences": n_total_soft_dx_tokens,
        "n_total_any_conflicting_dx_token_occurrences": n_total_any_dx_tokens,
        "n_total_hard_conflicting_unique_dx_visit_occurrences": n_total_hard_unique_dx_visit_occurrences,
        "n_total_soft_conflicting_unique_dx_visit_occurrences": n_total_soft_unique_dx_visit_occurrences,
        "n_total_any_conflicting_unique_dx_visit_occurrences": n_total_any_unique_dx_visit_occurrences,
        "hard_dx_token_conflict_rate": (
            float(n_total_hard_dx_tokens / n_total_dx_tokens) if n_total_dx_tokens else None
        ),
        "soft_dx_token_conflict_rate": (
            float(n_total_soft_dx_tokens / n_total_dx_tokens) if n_total_dx_tokens else None
        ),
        "any_dx_token_conflict_rate": (
            float(n_total_any_dx_tokens / n_total_dx_tokens) if n_total_dx_tokens else None
        ),
        "hard_unique_dx_visit_conflict_rate": (
            float(n_total_hard_unique_dx_visit_occurrences / n_total_unique_dx_visit_occurrences)
            if n_total_unique_dx_visit_occurrences else None
        ),
        "soft_unique_dx_visit_conflict_rate": (
            float(n_total_soft_unique_dx_visit_occurrences / n_total_unique_dx_visit_occurrences)
            if n_total_unique_dx_visit_occurrences else None
        ),
        "any_unique_dx_visit_conflict_rate": (
            float(n_total_any_unique_dx_visit_occurrences / n_total_unique_dx_visit_occurrences)
            if n_total_unique_dx_visit_occurrences else None
        ),
        "n_unique_hard_conflicting_dx_codes_observed": len(hard_unique_dx_codes),
        "n_unique_soft_conflicting_dx_codes_observed": len(soft_unique_dx_codes),
        "n_unique_any_conflicting_dx_codes_observed": len(any_unique_dx_codes),
        "hard_conflicting_unique_dx_visit_occurrences_by_demo_code": dict(
            sorted(hard_dx_occurrences_by_demo.items())
        ),
        "soft_conflicting_unique_dx_visit_occurrences_by_demo_code": dict(
            sorted(soft_dx_occurrences_by_demo.items())
        ),
        "any_conflicting_unique_dx_visit_occurrences_by_demo_code": dict(
            sorted(any_dx_occurrences_by_demo.items())
        ),
        "hard_visits_with_conflict_by_demo_code": dict(
            sorted(hard_visits_with_conflict_by_demo.items())
        ),
        "soft_visits_with_conflict_by_demo_code": dict(
            sorted(soft_visits_with_conflict_by_demo.items())
        ),
        "any_visits_with_conflict_by_demo_code": dict(
            sorted(any_visits_with_conflict_by_demo.items())
        ),
        "n_unique_hard_conflicting_dx_codes_by_demo_code": {
            demo_code: len(sorted(dx_codes))
            for demo_code, dx_codes in sorted(hard_unique_dx_codes_by_demo.items())
        },
        "n_unique_soft_conflicting_dx_codes_by_demo_code": {
            demo_code: len(sorted(dx_codes))
            for demo_code, dx_codes in sorted(soft_unique_dx_codes_by_demo.items())
        },
        "n_unique_any_conflicting_dx_codes_by_demo_code": {
            demo_code: len(sorted(dx_codes))
            for demo_code, dx_codes in sorted(any_unique_dx_codes_by_demo.items())
        },
        "top_hard_conflicting_dx_codes": [
            {"diagnosis_code": diagnosis_code, "count": count}
            for diagnosis_code, count in hard_dx_counts.most_common(25)
        ],
        "top_soft_conflicting_dx_codes": [
            {"diagnosis_code": diagnosis_code, "count": count}
            for diagnosis_code, count in soft_dx_counts.most_common(25)
        ],
        "top_any_conflicting_dx_codes": [
            {"diagnosis_code": diagnosis_code, "count": count}
            for diagnosis_code, count in any_dx_counts.most_common(25)
        ],
        "max_records": max_records,
        "max_visits": max_visits,
    }


def evaluate_conflicts(
    df: pl.DataFrame,
    sequence_col: str,
    tokenizer: LocalTokenizer,
    hard_diag_conflicts: dict[str, set[str]],
    soft_diag_conflicts: dict[str, set[str]],
    max_records: int | None = None,
    max_visits: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    visit_rows: list[dict[str, Any]] = []
    unique_dx_codes_observed: set[str] = set()

    hard_dx_counts: Counter[str] = Counter()
    soft_dx_counts: Counter[str] = Counter()
    any_dx_counts: Counter[str] = Counter()

    hard_dx_occurrences_by_demo: Counter[str] = Counter()
    soft_dx_occurrences_by_demo: Counter[str] = Counter()
    any_dx_occurrences_by_demo: Counter[str] = Counter()

    hard_visits_with_conflict_by_demo: Counter[str] = Counter()
    soft_visits_with_conflict_by_demo: Counter[str] = Counter()
    any_visits_with_conflict_by_demo: Counter[str] = Counter()

    all_demo_codes = sorted(set(hard_diag_conflicts) | set(soft_diag_conflicts))
    hard_unique_dx_codes_by_demo = {demo_code: set() for demo_code in all_demo_codes}
    soft_unique_dx_codes_by_demo = {demo_code: set() for demo_code in all_demo_codes}
    any_unique_dx_codes_by_demo = {demo_code: set() for demo_code in all_demo_codes}

    visits_seen = 0
    processed_records = 0
    for row_idx, row in enumerate(df.iter_rows(named=True)):
        if max_records is not None and processed_records >= max_records:
            break

        token_ids = row[sequence_col]
        age_code, sex_code, _prefix_tokens = extract_record_demographics(token_ids, tokenizer)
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

        subject_id = row.get("subject_id")
        visit_id = row.get("visit_id")
        record_key = f"subject_{subject_id}_row_{row_idx}"
        n_visits_in_row = len(visits)

        for extracted_visit_index, visit_token_ids in enumerate(visits):
            dx_tokens, unique_dx_tokens = extract_visit_diagnosis_codes(visit_token_ids, tokenizer)
            unique_dx_codes_observed.update(unique_dx_tokens)

            hard_age_conflicts = sorted(
                dx_code
                for dx_code in unique_dx_tokens
                if age_code is not None and dx_code in hard_diag_conflicts.get(age_code, set())
            )
            hard_sex_conflicts = sorted(
                dx_code
                for dx_code in unique_dx_tokens
                if sex_code is not None and dx_code in hard_diag_conflicts.get(sex_code, set())
            )
            hard_conflicts = sorted(set(hard_age_conflicts) | set(hard_sex_conflicts))
            hard_conflict_set = set(hard_conflicts)

            soft_age_conflicts = sorted(
                dx_code
                for dx_code in unique_dx_tokens
                if age_code is not None
                and dx_code in soft_diag_conflicts.get(age_code, set())
                and dx_code not in hard_conflict_set
            )
            soft_sex_conflicts = sorted(
                dx_code
                for dx_code in unique_dx_tokens
                if sex_code is not None
                and dx_code in soft_diag_conflicts.get(sex_code, set())
                and dx_code not in hard_conflict_set
            )
            soft_conflicts = sorted(set(soft_age_conflicts) | set(soft_sex_conflicts))
            any_conflicts = sorted(set(hard_conflicts) | set(soft_conflicts))

            hard_conflict_demo_codes: list[str] = []
            soft_conflict_demo_codes: list[str] = []

            if hard_age_conflicts and age_code is not None:
                hard_conflict_demo_codes.append(age_code)
                hard_visits_with_conflict_by_demo[age_code] += 1
                hard_dx_occurrences_by_demo[age_code] += len(hard_age_conflicts)
                hard_unique_dx_codes_by_demo[age_code].update(hard_age_conflicts)

            if hard_sex_conflicts and sex_code is not None:
                hard_conflict_demo_codes.append(sex_code)
                hard_visits_with_conflict_by_demo[sex_code] += 1
                hard_dx_occurrences_by_demo[sex_code] += len(hard_sex_conflicts)
                hard_unique_dx_codes_by_demo[sex_code].update(hard_sex_conflicts)

            if soft_age_conflicts and age_code is not None:
                soft_conflict_demo_codes.append(age_code)
                soft_visits_with_conflict_by_demo[age_code] += 1
                soft_dx_occurrences_by_demo[age_code] += len(soft_age_conflicts)
                soft_unique_dx_codes_by_demo[age_code].update(soft_age_conflicts)

            if soft_sex_conflicts and sex_code is not None:
                soft_conflict_demo_codes.append(sex_code)
                soft_visits_with_conflict_by_demo[sex_code] += 1
                soft_dx_occurrences_by_demo[sex_code] += len(soft_sex_conflicts)
                soft_unique_dx_codes_by_demo[sex_code].update(soft_sex_conflicts)

            any_conflict_demo_codes = sorted(set(hard_conflict_demo_codes) | set(soft_conflict_demo_codes))
            for demo_code in any_conflict_demo_codes:
                any_visits_with_conflict_by_demo[demo_code] += 1
            if age_code is not None:
                any_age_conflicts = sorted(set(hard_age_conflicts) | set(soft_age_conflicts))
                any_dx_occurrences_by_demo[age_code] += len(any_age_conflicts)
                any_unique_dx_codes_by_demo[age_code].update(any_age_conflicts)
            if sex_code is not None:
                any_sex_conflicts = sorted(set(hard_sex_conflicts) | set(soft_sex_conflicts))
                any_dx_occurrences_by_demo[sex_code] += len(any_sex_conflicts)
                any_unique_dx_codes_by_demo[sex_code].update(any_sex_conflicts)

            hard_dx_counts.update(hard_conflicts)
            soft_dx_counts.update(soft_conflicts)
            any_dx_counts.update(any_conflicts)

            hard_conflict_set = set(hard_conflicts)
            soft_conflict_set = set(soft_conflicts)
            any_conflict_set = set(any_conflicts)
            n_hard_conflicting_dx_token_occurrences = sum(
                1 for dx_code in dx_tokens if dx_code in hard_conflict_set
            )
            n_soft_conflicting_dx_token_occurrences = sum(
                1 for dx_code in dx_tokens if dx_code in soft_conflict_set
            )
            n_any_conflicting_dx_token_occurrences = sum(
                1 for dx_code in dx_tokens if dx_code in any_conflict_set
            )

            visit_rows.append(
                {
                    "record_key": record_key,
                    "visit_key": make_visit_key(
                        subject_id=subject_id,
                        visit_id=visit_id,
                        extracted_visit_index=extracted_visit_index,
                        n_visits_in_row=n_visits_in_row,
                    ),
                    "subject_id": subject_id,
                    "visit_id": visit_id,
                    "source_row_index": row_idx,
                    "extracted_visit_index": extracted_visit_index,
                    "age_code": age_code,
                    "sex_code": sex_code,
                    "n_dx_tokens": len(dx_tokens),
                    "n_clinical_code_tokens": len(dx_tokens),
                    "n_unique_dx_codes": len(unique_dx_tokens),
                    "n_unique_clinical_codes": len(unique_dx_tokens),
                    "n_hard_conflicting_dx_token_occurrences": n_hard_conflicting_dx_token_occurrences,
                    "n_hard_conflicting_clinical_code_token_occurrences": n_hard_conflicting_dx_token_occurrences,
                    "n_soft_conflicting_dx_token_occurrences": n_soft_conflicting_dx_token_occurrences,
                    "n_soft_conflicting_clinical_code_token_occurrences": n_soft_conflicting_dx_token_occurrences,
                    "n_conflicting_dx_token_occurrences": n_any_conflicting_dx_token_occurrences,
                    "n_conflicting_clinical_code_token_occurrences": n_any_conflicting_dx_token_occurrences,
                    "n_hard_conflicting_dx_codes": len(hard_conflicts),
                    "n_hard_conflicting_clinical_codes": len(hard_conflicts),
                    "n_soft_conflicting_dx_codes": len(soft_conflicts),
                    "n_soft_conflicting_clinical_codes": len(soft_conflicts),
                    "n_conflicting_dx_codes": len(any_conflicts),
                    "n_conflicting_clinical_codes": len(any_conflicts),
                    "has_hard_conflict": bool(hard_conflicts),
                    "has_soft_conflict": bool(soft_conflicts),
                    "has_any_conflict": bool(any_conflicts),
                    "has_hard_age_conflict": bool(hard_age_conflicts),
                    "has_hard_sex_conflict": bool(hard_sex_conflicts),
                    "has_soft_age_conflict": bool(soft_age_conflicts),
                    "has_soft_sex_conflict": bool(soft_sex_conflicts),
                    "dx_codes": unique_dx_tokens,
                    "clinical_codes": unique_dx_tokens,
                    "hard_conflicting_dx_codes": hard_conflicts,
                    "hard_conflicting_clinical_codes": hard_conflicts,
                    "soft_conflicting_dx_codes": soft_conflicts,
                    "soft_conflicting_clinical_codes": soft_conflicts,
                    "conflicting_dx_codes": any_conflicts,
                    "conflicting_clinical_codes": any_conflicts,
                    "hard_age_conflicting_dx_codes": hard_age_conflicts,
                    "hard_sex_conflicting_dx_codes": hard_sex_conflicts,
                    "soft_age_conflicting_dx_codes": soft_age_conflicts,
                    "soft_sex_conflicting_dx_codes": soft_sex_conflicts,
                    "hard_conflict_demo_codes": hard_conflict_demo_codes,
                    "soft_conflict_demo_codes": soft_conflict_demo_codes,
                    "conflict_demo_codes": any_conflict_demo_codes,
                }
            )
            visits_seen += 1
            if max_visits is not None and visits_seen >= max_visits:
                break

        processed_records += 1
        if max_visits is not None and visits_seen >= max_visits:
            break

    summary = build_summary(
        visit_rows=visit_rows,
        unique_dx_codes_observed=unique_dx_codes_observed,
        hard_dx_counts=hard_dx_counts,
        soft_dx_counts=soft_dx_counts,
        any_dx_counts=any_dx_counts,
        hard_dx_occurrences_by_demo=hard_dx_occurrences_by_demo,
        soft_dx_occurrences_by_demo=soft_dx_occurrences_by_demo,
        any_dx_occurrences_by_demo=any_dx_occurrences_by_demo,
        hard_visits_with_conflict_by_demo=hard_visits_with_conflict_by_demo,
        soft_visits_with_conflict_by_demo=soft_visits_with_conflict_by_demo,
        any_visits_with_conflict_by_demo=any_visits_with_conflict_by_demo,
        hard_unique_dx_codes_by_demo=hard_unique_dx_codes_by_demo,
        soft_unique_dx_codes_by_demo=soft_unique_dx_codes_by_demo,
        any_unique_dx_codes_by_demo=any_unique_dx_codes_by_demo,
        max_records=max_records,
        max_visits=max_visits,
    )
    return visit_rows, summary


def main():
    ap = argparse.ArgumentParser(description="Diagnosis conflict fidelity summary")
    ap.add_argument(
        "--data_path",
        required=True,
        help="Parquet file path, or a directory containing synthetic_data.parquet",
    )
    ap.add_argument(
        "--diag_conflicts_path",
        default=None,
        help="Path to hard demographic clinical-code conflicts JSON. Defaults to LOG_DIR/tokenizer/diag_conflicts_hard.json, falling back to diag_conflicts.json.",
    )
    ap.add_argument(
        "--soft_diag_conflicts_path",
        default=None,
        help="Path to soft demographic clinical-code conflicts JSON. Defaults to LOG_DIR/tokenizer/diag_conflicts_soft.json if it exists.",
    )
    ap.add_argument(
        "--log_dir",
        default=None,
        help="Optional LOG_DIR override. Defaults to inferring from the data path.",
    )
    ap.add_argument(
        "--output_dir",
        default=None,
        help="Directory to write evaluation outputs. Defaults to a diagnosis_conflict_fidelity folder next to the input parquet.",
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
    if args.diag_conflicts_path:
        diag_conflicts_path = Path(args.diag_conflicts_path)
    else:
        preferred_hard_path = log_dir / "tokenizer" / "diag_conflicts_hard.json"
        legacy_hard_path = log_dir / "tokenizer" / "diag_conflicts.json"
        diag_conflicts_path = preferred_hard_path if preferred_hard_path.exists() else legacy_hard_path
    soft_diag_conflicts_path = (
        Path(args.soft_diag_conflicts_path)
        if args.soft_diag_conflicts_path
        else log_dir / "tokenizer" / "diag_conflicts_soft.json"
    )
    output_dir = Path(args.output_dir) if args.output_dir else default_output_dir(data_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = LocalTokenizer(str(log_dir / "tokenizer" / "vocab.csv"))
    df, sequence_col = load_sequences(data_path)
    demo_codes = sorted(
        {
            token
            for row in df.iter_rows(named=True)
            for token in (
                tokenizer.decode_token_id(int(token_id))
                for token_id in row[sequence_col][:DEMOGRAPHIC_PREFIX_LEN]
            )
            if token.startswith("AGE_") or token.startswith("SEX_")
        }
    )
    hard_diag_conflicts = ensure_demo_keys(demo_codes, load_diag_conflicts(diag_conflicts_path))
    soft_diag_conflicts = ensure_demo_keys(demo_codes, load_diag_conflicts(soft_diag_conflicts_path))

    visit_rows, summary = evaluate_conflicts(
        df=df,
        sequence_col=sequence_col,
        tokenizer=tokenizer,
        hard_diag_conflicts=hard_diag_conflicts,
        soft_diag_conflicts=soft_diag_conflicts,
        max_records=args.max_records,
        max_visits=args.max_visits,
    )

    result = {
        "config": {
            "data_path": str(data_path),
            "log_dir": str(log_dir),
            "diag_conflicts_path": str(diag_conflicts_path),
            "soft_diag_conflicts_path": str(soft_diag_conflicts_path),
            "conflict_code_prefixes": [ICD10CM_PREFIX, ICD10PCS_PREFIX],
            "sequence_col": sequence_col,
            "max_records": args.max_records,
            "max_visits": args.max_visits,
            "output_dir": str(output_dir),
        },
        "summary": summary,
    }

    with open(output_dir / "evaluation.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    pl.DataFrame(visit_rows).write_parquet(output_dir / "visit_conflicts.parquet")

    print("Demographic clinical-code conflict fidelity complete")
    print(f"  Data path: {data_path}")
    print(f"  Output dir: {output_dir}")
    print(f"  Records: {summary.get('n_records')}")
    print(f"  Visits: {summary.get('n_visits')}")
    print(f"  Hard visits with conflict: {summary.get('n_visits_with_hard_conflict')}")
    print(f"  Soft visits with conflict: {summary.get('n_visits_with_soft_conflict')}")
    print(f"  Any visits with conflict: {summary.get('n_visits_with_any_conflict')}")
    print(f"  Hard visit conflict rate: {summary.get('hard_visit_conflict_rate')}")
    print(f"  Soft visit conflict rate: {summary.get('soft_visit_conflict_rate')}")


if __name__ == "__main__":
    main()
