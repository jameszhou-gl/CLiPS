from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

import polars as pl


DEFAULT_LOG_DIR = "output/2026-04-16_11_12_00"
AGE_CODE_RE = re.compile(r"^AGE_(\d+)_(\d+)_years$")

FEMALE_ONLY_PATTERNS = [
    re.compile(pattern)
    for pattern in [
        r"\bpregnan\w*\b",
        r"\bgestat\w*\b",
        r"\bobstetr\w*\b",
        r"\bantepartum\b",
        r"\bintrapartum\b",
        r"\bpostpartum\b",
        r"\bpuerper\w*\b",
        r"\bcervix(?: uteri)?\b",
        r"\bendocervix\b",
        r"\bexocervix\b",
        r"\buter(?:us|i|ine|o)\b",
        r"\buterovaginal\b",
        r"\bintrauterine\b",
        r"\bendometri(?:um|al|osis)\b",
        r"\bovar(?:y|ian|ies)\b",
        r"\bfallopian\b",
        r"\bsalping\w*\b",
        r"\boophor\w*\b",
        r"\bvagin\w*\b",
        r"\bvulv\w*\b",
        r"\blabi(?:a|al)\b",
        r"\bclitor\w*\b",
        r"\bbartholin\w*\b",
        r"\bgyn(?:ecolog\w*)?\b",
        r"\btubo-ovarian\b",
        r"\bfemale breast\b",
    ]
]

MALE_ONLY_PATTERNS = [
    re.compile(pattern)
    for pattern in [
        r"\bprostat\w*\b",
        r"\bpenis\b",
        r"\bpenile\b",
        r"\bglans penis\b",
        r"\bscrot\w*\b",
        r"\btest(?:is|es|icle|icular)\b",
        r"\bepididym\w*\b",
        r"\bspermatic cord\b",
        r"\bseminal vesicle\b",
        r"\bvas deferens\b",
        r"\bhypospadias\b",
        r"\bphimosis\b",
        r"\bparaphimosis\b",
        r"\berectile dysfunction\b",
        r"\bmale breast\b",
    ]
]

HARD_INFANT_PATTERNS = [
    re.compile(pattern)
    for pattern in [
        r"\bneonat\w*\b",
        r"\bperinatal\b",
        r"\bof infancy\b",
        r"\bimmaturity of newborn\b",
    ]
]

SOFT_PEDIATRIC_PATTERNS = [re.compile(r"\bpediatric\b")]
SOFT_JUVENILE_PATTERNS = [re.compile(r"\bjuvenile\b")]
SOFT_ADOLESCENT_PATTERNS = [re.compile(r"\badolescent\b")]
SOFT_CHILDHOOD_PATTERNS = [
    re.compile(pattern)
    for pattern in [
        r"\bchildhood-onset\b",
        r"\bchildhood onset\b",
        r"\bof childhood\b",
    ]
]
SOFT_POSTMENOPAUSAL_PATTERNS = [re.compile(r"\bpostmenopausal\b")]
SOFT_SENILE_PATTERNS = [re.compile(r"\bsenile\b")]
SOFT_AGE_RELATED_PATTERNS = [re.compile(r"\bage-related\b")]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate hard and soft demographic clinical-code conflict mappings directly from vocab labels."
    )
    parser.add_argument("--log_dir", type=str, default=DEFAULT_LOG_DIR)
    parser.add_argument("--vocab_csv", type=str, default=None)
    parser.add_argument("--output_json", type=str, default=None,
                        help="Output hard conflict JSON path. Defaults to LOG_DIR/tokenizer/diag_conflicts_hard.json.")
    parser.add_argument("--soft_output_json", type=str, default=None,
                        help="Output soft conflict JSON path. Defaults to LOG_DIR/tokenizer/diag_conflicts_soft.json.")
    parser.add_argument("--audit_csv", type=str, default=None,
                        help="Output audit CSV path. Defaults to LOG_DIR/tokenizer/demo_conflicts_audit.csv.")
    parser.add_argument("--model_name", type=str, default=None,
                        help="Unused. Kept for CLI compatibility with older LLM-based versions.")
    parser.add_argument("--max_model_len", type=int, default=None,
                        help="Unused. Kept for CLI compatibility with older LLM-based versions.")
    parser.add_argument("--diag_chunk_size", type=int, default=None,
                        help="Unused. Kept for CLI compatibility with older LLM-based versions.")
    parser.add_argument("--generate_batch_size", type=int, default=None,
                        help="Unused. Kept for CLI compatibility with older LLM-based versions.")
    parser.add_argument("--max_new_tokens", type=int, default=None,
                        help="Unused. Kept for CLI compatibility with older LLM-based versions.")
    return parser.parse_args()


def resolve_vocab_csv(log_dir: str, vocab_csv: str | None) -> str:
    if vocab_csv:
        return vocab_csv
    return os.path.join(log_dir, "tokenizer", "vocab_w_concept_label.csv")


def resolve_output_json(log_dir: str, output_json: str | None) -> str:
    if output_json:
        return output_json
    return os.path.join(log_dir, "tokenizer", "diag_conflicts_hard.json")


def resolve_soft_output_json(log_dir: str, output_json: str | None) -> str:
    if output_json:
        return output_json
    return os.path.join(log_dir, "tokenizer", "diag_conflicts_soft.json")


def resolve_audit_csv(log_dir: str, audit_csv: str | None) -> str:
    if audit_csv:
        return audit_csv
    return os.path.join(log_dir, "tokenizer", "demo_conflicts_audit.csv")


def load_vocab_concepts(vocab_csv: str) -> tuple[list[str], list[dict[str, str]]]:
    vocab = pl.read_csv(vocab_csv).select(["concept_code", "concept_label"])
    concept_codes = vocab["concept_code"].to_list()
    concept_labels = vocab["concept_label"].to_list()

    demo_codes: list[str] = []
    clinical_rows: list[dict[str, str]] = []
    for concept_code, concept_label in zip(concept_codes, concept_labels):
        if concept_code.startswith("AGE_") or concept_code.startswith("SEX_"):
            demo_codes.append(concept_code)
            continue
        if concept_code.startswith("ICD10CM_") or concept_code.startswith("ICD10PCS_"):
            clinical_rows.append(
                {
                    "concept_code": concept_code,
                    "concept_label": concept_label or concept_code,
                    "code_type": "diagnosis" if concept_code.startswith("ICD10CM_") else "procedure",
                }
            )
    return demo_codes, clinical_rows


def parse_age_bucket(concept_code: str) -> tuple[int, int]:
    match = AGE_CODE_RE.match(concept_code)
    if match is None:
        raise ValueError(f"Invalid age concept code: {concept_code}")
    return int(match.group(1)), int(match.group(2))


def ranges_overlap(first: tuple[int, int], second: tuple[int, int]) -> bool:
    return max(first[0], second[0]) < min(first[1], second[1])


def matches_any(patterns: list[re.Pattern[str]], text: str) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def infer_hard_sex_conflicts(concept_code: str, label_lower: str) -> list[str]:
    conflicts: list[str] = []
    if concept_code.startswith("ICD10CM_O") or matches_any(FEMALE_ONLY_PATTERNS, label_lower):
        conflicts.append("SEX_M")
    if matches_any(MALE_ONLY_PATTERNS, label_lower):
        conflicts.append("SEX_F")
    return conflicts


def infer_hard_allowed_age_ranges(concept_code: str, label_lower: str) -> list[tuple[int, int]]:
    allowed_ranges: list[tuple[int, int]] = []
    if concept_code.startswith("ICD10CM_P"):
        allowed_ranges.append((0, 1))
    elif "newborn" in label_lower and "not of newborn" not in label_lower:
        allowed_ranges.append((0, 1))
    elif matches_any(HARD_INFANT_PATTERNS, label_lower):
        allowed_ranges.append((0, 2))
    return allowed_ranges


def infer_soft_allowed_age_ranges(label_lower: str) -> list[tuple[int, int]]:
    allowed_ranges: list[tuple[int, int]] = []

    if matches_any(SOFT_PEDIATRIC_PATTERNS, label_lower) and "adult" not in label_lower:
        allowed_ranges.append((0, 20))

    if matches_any(SOFT_JUVENILE_PATTERNS, label_lower):
        allowed_ranges.append((0, 20))

    if matches_any(SOFT_ADOLESCENT_PATTERNS, label_lower) and "adult" not in label_lower:
        allowed_ranges.append((10, 20))

    if matches_any(SOFT_CHILDHOOD_PATTERNS, label_lower):
        allowed_ranges.append((0, 18))

    if matches_any(SOFT_POSTMENOPAUSAL_PATTERNS, label_lower):
        allowed_ranges.append((45, 200))

    if matches_any(SOFT_SENILE_PATTERNS, label_lower):
        allowed_ranges.append((65, 200))

    if matches_any(SOFT_AGE_RELATED_PATTERNS, label_lower):
        allowed_ranges.append((50, 200))

    return allowed_ranges


def infer_age_conflicts(
    age_demo_codes: list[str],
    allowed_ranges: list[tuple[int, int]],
) -> list[str]:
    if not allowed_ranges:
        return []

    conflicts: list[str] = []
    for age_demo_code in age_demo_codes:
        bucket = parse_age_bucket(age_demo_code)
        if any(ranges_overlap(bucket, allowed_range) for allowed_range in allowed_ranges):
            continue
        conflicts.append(age_demo_code)
    return conflicts


def dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        deduped.append(item)
    return deduped


def infer_conflicts_for_clinical_code(
    clinical_row: dict[str, str],
    age_demo_codes: list[str],
) -> tuple[list[str], list[str], list[dict[str, str]]]:
    concept_code = clinical_row["concept_code"]
    concept_label = clinical_row["concept_label"]
    label_lower = concept_label.lower()

    hard_conflicts = infer_hard_sex_conflicts(concept_code, label_lower)
    hard_conflicts.extend(
        infer_age_conflicts(
            age_demo_codes=age_demo_codes,
            allowed_ranges=infer_hard_allowed_age_ranges(concept_code, label_lower),
        )
    )
    hard_conflicts = dedupe_preserve_order(hard_conflicts)

    soft_conflicts = infer_age_conflicts(
        age_demo_codes=age_demo_codes,
        allowed_ranges=infer_soft_allowed_age_ranges(label_lower),
    )
    soft_conflicts = [
        demo_code for demo_code in dedupe_preserve_order(soft_conflicts)
        if demo_code not in set(hard_conflicts)
    ]
    return hard_conflicts, soft_conflicts, build_audit_rows(
        clinical_row=clinical_row,
        hard_conflicts=hard_conflicts,
        soft_conflicts=soft_conflicts,
    )


def build_audit_rows(
    clinical_row: dict[str, str],
    hard_conflicts: list[str],
    soft_conflicts: list[str],
) -> list[dict[str, str]]:
    concept_code = clinical_row["concept_code"]
    concept_label = clinical_row["concept_label"]
    code_type = clinical_row["code_type"]

    rows: list[dict[str, str]] = []
    for demo_code in hard_conflicts:
        if demo_code == "SEX_M":
            matched_rule = "female_only_or_pregnancy_label"
            reason = "Label/code indicates female-only anatomy, pregnancy, obstetric, or puerperal context."
        elif demo_code == "SEX_F":
            matched_rule = "male_only_label"
            reason = "Label indicates male-only anatomy or male erectile dysfunction."
        else:
            matched_rule = "hard_age_label"
            reason = "Label/code indicates newborn, neonatal, perinatal, or infancy-only context."
        rows.append(
            {
                "concept_code": concept_code,
                "concept_label": concept_label,
                "code_type": code_type,
                "severity": "hard",
                "conflict_demo_code": demo_code,
                "matched_rule": matched_rule,
                "reason": reason,
            }
        )

    for demo_code in soft_conflicts:
        rows.append(
            {
                "concept_code": concept_code,
                "concept_label": concept_label,
                "code_type": code_type,
                "severity": "soft",
                "conflict_demo_code": demo_code,
                "matched_rule": "soft_age_label",
                "reason": "Label indicates pediatric, juvenile, adolescent, childhood, postmenopausal, senile, or age-related context.",
            }
        )
    return rows


def write_json(path: str, payload: dict[str, list[str]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_audit_csv(path: str, rows: list[dict[str, str]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "concept_code",
        "concept_label",
        "code_type",
        "severity",
        "conflict_demo_code",
        "matched_rule",
        "reason",
    ]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    vocab_csv = resolve_vocab_csv(args.log_dir, args.vocab_csv)
    output_json = resolve_output_json(args.log_dir, args.output_json)
    soft_output_json = resolve_soft_output_json(args.log_dir, args.soft_output_json)
    audit_csv = resolve_audit_csv(args.log_dir, args.audit_csv)

    demo_codes, clinical_rows = load_vocab_concepts(vocab_csv)
    if not demo_codes:
        raise RuntimeError(f"No AGE_/SEX_ concepts found in {vocab_csv}")
    if not clinical_rows:
        raise RuntimeError(f"No ICD10CM_/ICD10PCS_ concepts found in {vocab_csv}")

    age_demo_codes = [demo_code for demo_code in demo_codes if demo_code.startswith("AGE_")]
    hard_conflicts = {demo_code: [] for demo_code in demo_codes}
    soft_conflicts = {demo_code: [] for demo_code in demo_codes}
    audit_rows: list[dict[str, str]] = []

    for clinical_row in clinical_rows:
        hard_demo_codes, soft_demo_codes, row_audit = infer_conflicts_for_clinical_code(
            clinical_row=clinical_row,
            age_demo_codes=age_demo_codes,
        )
        audit_rows.extend(row_audit)
        for demo_code in hard_demo_codes:
            hard_conflicts[demo_code].append(clinical_row["concept_code"])
        for demo_code in soft_demo_codes:
            soft_conflicts[demo_code].append(clinical_row["concept_code"])

    write_json(output_json, hard_conflicts)
    write_json(soft_output_json, soft_conflicts)
    write_audit_csv(audit_csv, audit_rows)
    print(f"Wrote hard demographic clinical-code conflicts to {output_json}")
    print(f"Wrote soft demographic clinical-code conflicts to {soft_output_json}")
    print(f"Wrote conflict audit CSV to {audit_csv}")


if __name__ == "__main__":
    main()
