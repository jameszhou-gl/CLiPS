#!/usr/bin/env python
"""
Build lightweight clinical_context parquet rows from extracted note terms.

This version replaces the old raw-note summarizer with a structured-term
builder. It reads the extraction JSONL and mapped JSON produced by the
note_to_icd10cm pipeline, uses vLLM to phrase those terms into a short
clinical context paragraph, and writes a parquet with the same schema:

  subject_id | visit_id | clinical_context

Usage:
  python clips_add_scripts/note_to_icd10cm/prepare_clinical_context.py \
      --model_name Qwen/Qwen3-4B-Instruct-2507
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Iterable

import polars as pl
from tqdm import tqdm


DEFAULT_MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_OUTPUT_ARTIFACTS_DIR = "output/artifacts/note_to_icd10cm"
VISIT_KEY_RE = re.compile(r"^subject_(?P<subject_id>\d+)_visit_(?P<visit_id>\d+)$")


CONTEXT_PROMPT = """You are writing a lightweight clinical context paragraph for one hospital visit from structured note terms.

Write one concise paragraph that can serve as prefix clinical context for patient trajectory simulation.

Rules:
- Use only the provided sex, chief complaint terms, and past medical history terms.
- Treat chief complaint terms as the presenting problem.
- Treat past medical history terms as background conditions.
- Prefer the normalized clinical terms when available.
- Do not invent labs, imaging, procedures, medications, timing, severity, or hospital course details.
- Do not add diagnoses or symptoms that are not explicitly provided.
- Use full clinical wording and avoid abbreviations.
- Start with "Male", "Female", or "Patient" when natural.
- Keep it concise, usually one sentence and under about 40 words.
- Output only the final paragraph.

Structured visit information:
Sex: {sex}
Chief complaint terms: {chief_terms}
Past medical history terms: {pmh_terms}
"""


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def dedupe_preserve_order(items: Iterable[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        key = item.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(item.strip())
    return out


def sanitize_term_list(items: Iterable[str] | None) -> list[str]:
    if items is None:
        return []
    clean = [
        normalize_whitespace(str(item))
        for item in items
        if isinstance(item, str) and normalize_whitespace(item)
    ]
    return dedupe_preserve_order(clean)


def normalize_sex_value(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip().upper()
    if value in {"F", "FEMALE"}:
        return "F"
    if value in {"M", "MALE"}:
        return "M"
    return None


def model_to_output_stub(model_name: str) -> str:
    stub = model_name.rsplit("/", 1)[-1].strip().lower()
    stub = stub.replace(".", "-")
    stub = re.sub(r"-instruct(?:-\d+)?$", "", stub)
    stub = re.sub(r"-chat(?:-\d+)?$", "", stub)
    stub = re.sub(r"[^a-z0-9]+", "-", stub).strip("-")
    return stub


def default_extraction_jsonl_for_model(model_name: str) -> str:
    return os.path.join(
        DEFAULT_OUTPUT_ARTIFACTS_DIR,
        f"extract_note_terms-two-step-llm-{model_to_output_stub(model_name)}.jsonl",
    )


def default_mapped_json_for_model(model_name: str) -> str:
    return os.path.join(
        DEFAULT_OUTPUT_ARTIFACTS_DIR,
        f"map_terms_to_icd10cm-two-step-llm-{model_to_output_stub(model_name)}.json",
    )


def default_output_parquet_for_model(model_name: str) -> str:
    return os.path.join(
        DEFAULT_OUTPUT_ARTIFACTS_DIR,
        f"clinical_context-two-step-llm-{model_to_output_stub(model_name)}.parquet",
    )


def derive_review_json_from_output_parquet(output_parquet: str) -> str:
    stem, _ = os.path.splitext(output_parquet)
    return f"{stem}_review.json"


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def load_extraction_jsonl(path: str) -> dict[tuple[str, str], dict[str, object]]:
    records: dict[tuple[str, str], dict[str, object]] = {}
    with open(path, encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(f"Warning: skipping malformed extraction JSONL record at {path}:{line_num}")
                continue

            subject_id = str(record["subject_id"])
            visit_id = str(record["visit_id"])
            records[(subject_id, visit_id)] = {
                "subject_id": subject_id,
                "visit_id": visit_id,
                "sex": normalize_sex_value(record.get("sex")),
                "chief_complaint_terms_raw": sanitize_term_list(record.get("chief_complaint_terms_raw")),
                "pmh_terms_raw": sanitize_term_list(record.get("pmh_terms_raw")),
            }
    return records


def load_mapped_json(path: str) -> dict[tuple[str, str], dict[str, object]]:
    if not os.path.exists(path):
        print(f"Warning: mapped JSON not found at {path}; falling back to raw extracted terms only")
        return {}

    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    records: dict[tuple[str, str], dict[str, object]] = {}
    for key, payload in raw.items():
        match = VISIT_KEY_RE.match(key)
        if match is None:
            continue
        subject_id = match.group("subject_id")
        visit_id = match.group("visit_id")
        records[(subject_id, visit_id)] = {
            "chief_complaint_terms": sanitize_term_list(payload.get("chief_complaint_terms")),
            "pmh_terms": sanitize_term_list(payload.get("pmh_terms")),
        }
    return records


def merge_visit_records(
    extraction_records: dict[tuple[str, str], dict[str, object]],
    mapped_records: dict[tuple[str, str], dict[str, object]],
    subject_id_filter: str | None,
    hadm_id_filter: str | None,
    limit: int | None,
) -> list[dict[str, object]]:
    merged_rows: list[dict[str, object]] = []

    for subject_id, visit_id in sorted(extraction_records.keys()):
        if subject_id_filter is not None and subject_id != subject_id_filter:
            continue
        if hadm_id_filter is not None and visit_id != hadm_id_filter:
            continue

        extraction = extraction_records[(subject_id, visit_id)]
        mapped = mapped_records.get((subject_id, visit_id), {})

        chief_terms = sanitize_term_list(mapped.get("chief_complaint_terms"))
        pmh_terms = sanitize_term_list(mapped.get("pmh_terms"))
        if not chief_terms:
            chief_terms = sanitize_term_list(extraction.get("chief_complaint_terms_raw"))
        if not pmh_terms:
            pmh_terms = sanitize_term_list(extraction.get("pmh_terms_raw"))

        merged_rows.append({
            "subject_id": subject_id,
            "visit_id": visit_id,
            "sex": normalize_sex_value(extraction.get("sex")),
            "chief_terms": chief_terms,
            "pmh_terms": pmh_terms,
        })

        if limit is not None and len(merged_rows) >= limit:
            break

    return merged_rows


def format_term_list(items: list[str]) -> str:
    return "; ".join(items) if items else "(none)"


def fallback_clinical_context(row: dict[str, object]) -> str:
    sex = row.get("sex")
    subject = "Female" if sex == "F" else "Male" if sex == "M" else "Patient"
    chief_terms = sanitize_term_list(row.get("chief_terms"))
    pmh_terms = sanitize_term_list(row.get("pmh_terms"))

    if pmh_terms and chief_terms:
        return f"{subject} with {join_natural_language_list(pmh_terms)} presented with {join_natural_language_list(chief_terms)}."
    if chief_terms:
        return f"{subject} presented with {join_natural_language_list(chief_terms)}."
    if pmh_terms:
        return f"{subject} with {join_natural_language_list(pmh_terms)}."
    return f"{subject}."


def join_natural_language_list(items: list[str]) -> str:
    items = sanitize_term_list(items)
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def sanitize_generated_context(text: str, row: dict[str, object]) -> str:
    text = normalize_whitespace(text.strip().strip('"'))
    if not text:
        return fallback_clinical_context(row)
    if not text.endswith("."):
        text += "."
    return text


def load_vllm(model_name: str, max_model_len: int):
    from vllm import LLM

    llm = LLM(
        model=model_name,
        max_model_len=max_model_len,
        gpu_memory_utilization=0.90,
        trust_remote_code=True,
    )
    tokenizer = llm.get_tokenizer()
    return llm, tokenizer


def build_prompt_text(row: dict[str, object], tokenizer) -> str:
    prompt = CONTEXT_PROMPT.format(
        sex=row.get("sex") or "(unknown)",
        chief_terms=format_term_list(sanitize_term_list(row.get("chief_terms"))),
        pmh_terms=format_term_list(sanitize_term_list(row.get("pmh_terms"))),
    )
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def generate_batch(
    rows: list[dict[str, object]],
    llm,
    tokenizer,
    max_new_tokens: int,
) -> list[str]:
    from vllm import SamplingParams

    prompts = [build_prompt_text(row, tokenizer) for row in rows]
    sampling_params = SamplingParams(max_tokens=max_new_tokens, temperature=0)
    outputs = llm.generate(prompts, sampling_params)
    return [
        sanitize_generated_context(output.outputs[0].text, row)
        for row, output in zip(rows, outputs)
    ]


def write_results(path: str, results: list[dict[str, object]]) -> None:
    ensure_parent_dir(path)
    df = pl.DataFrame(
        {
            "subject_id": [int(r["subject_id"]) for r in results],
            "visit_id": [int(r["visit_id"]) for r in results],
            "clinical_context": [r["clinical_context"] for r in results],
        },
        schema={
            "subject_id": pl.Int64,
            "visit_id": pl.Int64,
            "clinical_context": pl.String,
        },
    )
    df.write_parquet(path)


def write_review_json(
    path: str,
    results: list[dict[str, object]],
    row_lookup: dict[tuple[str, str], dict[str, object]],
    review_limit: int,
) -> None:
    ensure_parent_dir(path)
    review_rows: list[dict[str, object]] = []
    for result in sorted(results, key=lambda r: (int(r["subject_id"]), int(r["visit_id"]))):
        key = (str(result["subject_id"]), str(result["visit_id"]))
        source = row_lookup.get(key, {})
        review_rows.append({
            "subject_id": int(result["subject_id"]),
            "visit_id": int(result["visit_id"]),
            "sex": source.get("sex"),
            "chief_terms": sanitize_term_list(source.get("chief_terms")),
            "pmh_terms": sanitize_term_list(source.get("pmh_terms")),
            "clinical_context": result["clinical_context"],
        })
        if len(review_rows) >= review_limit:
            break

    with open(path, "w", encoding="utf-8") as f:
        json.dump(review_rows, f, indent=2, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build lightweight clinical context parquet rows from structured note terms using vLLM."
    )
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL_NAME,
                        help="Model name used both for vLLM generation and for auto-deriving note_to_icd10cm artifact paths.")
    parser.add_argument("--extraction_jsonl", type=str, default=None,
                        help="Extraction JSONL path. If omitted, auto-derived from model_name.")
    parser.add_argument("--mapped_json", type=str, default=None,
                        help="Mapped JSON path. If omitted, auto-derived from model_name.")
    parser.add_argument("--output_parquet", type=str, default=None,
                        help="Output parquet path. If omitted, auto-derived from model_name.")
    parser.add_argument("--review_json", type=str, default=None,
                        help="Optional JSON path for a small human-review sample. If omitted, auto-derived from output_parquet.")
    parser.add_argument("--review_limit", type=int, default=20,
                        help="Number of generated cases to include in the review JSON.")
    parser.add_argument("--max_model_len", type=int, default=2048,
                        help="Maximum model context length for vLLM.")
    parser.add_argument("--max_new_tokens", type=int, default=96,
                        help="Maximum tokens to generate for each lightweight context paragraph.")
    parser.add_argument("--batch_size", type=int, default=2048,
                        help="Number of visits per vLLM call.")
    parser.add_argument("--checkpoint_every", type=int, default=5,
                        help="Write parquet checkpoint every N batches.")
    parser.add_argument("--subject_id", type=str, default=None,
                        help="Optional single subject_id filter.")
    parser.add_argument("--hadm_id", type=str, default=None,
                        help="Optional single hadm_id/visit_id filter.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Maximum number of visits to process.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.extraction_jsonl = args.extraction_jsonl or default_extraction_jsonl_for_model(args.model_name)
    args.mapped_json = args.mapped_json or default_mapped_json_for_model(args.model_name)
    args.output_parquet = args.output_parquet or default_output_parquet_for_model(args.model_name)
    args.review_json = args.review_json or derive_review_json_from_output_parquet(args.output_parquet)

    extraction_records = load_extraction_jsonl(args.extraction_jsonl)
    mapped_records = load_mapped_json(args.mapped_json)
    print(f"Loaded {len(extraction_records)} extraction records from {args.extraction_jsonl}")
    print(f"Loaded {len(mapped_records)} mapped records from {args.mapped_json}")

    rows = merge_visit_records(
        extraction_records,
        mapped_records,
        str(args.subject_id) if args.subject_id is not None else None,
        str(args.hadm_id) if args.hadm_id is not None else None,
        args.limit,
    )
    row_lookup = {
        (str(row["subject_id"]), str(row["visit_id"])): row
        for row in rows
    }
    print(f"Prepared {len(rows)} visits for clinical-context generation")

    if not rows:
        write_results(args.output_parquet, [])
        write_review_json(args.review_json, [], row_lookup, args.review_limit)
        print(f"No visits selected. Wrote empty parquet to {args.output_parquet}")
        return

    if os.path.exists(args.output_parquet):
        done_df = pl.read_parquet(args.output_parquet)
        done_keys = {
            (str(subject_id), str(visit_id))
            for subject_id, visit_id in done_df.select(["subject_id", "visit_id"]).iter_rows()
        }
        results = done_df.to_dicts()
        print(f"Resuming: {len(done_keys)} visits already in {args.output_parquet}")
    else:
        done_keys = set()
        results = []

    pending = [
        row for row in rows
        if (row["subject_id"], row["visit_id"]) not in done_keys
    ]
    print(f"Need generation for {len(pending)} visits")

    if not pending:
        print("All requested visits already have clinical_context rows")
        return

    llm, tokenizer = load_vllm(args.model_name, args.max_model_len)
    num_batches = (len(pending) + args.batch_size - 1) // args.batch_size

    for batch_idx in tqdm(range(num_batches), desc="Building clinical_context"):
        start = batch_idx * args.batch_size
        end = min(start + args.batch_size, len(pending))
        batch = pending[start:end]
        try:
            summaries = generate_batch(batch, llm, tokenizer, args.max_new_tokens)
        except Exception as exc:
            print(f"\nWarning: batch {batch_idx + 1}/{num_batches} failed: {exc}")
            summaries = [fallback_clinical_context(row) for row in batch]

        for row, summary in zip(batch, summaries):
            results.append({
                "subject_id": row["subject_id"],
                "visit_id": row["visit_id"],
                "clinical_context": summary,
            })

        if (batch_idx + 1) % args.checkpoint_every == 0:
            write_results(args.output_parquet, results)
            print(f"\nCheckpointed {len(results)} visits to {args.output_parquet}")

    write_results(args.output_parquet, results)
    write_review_json(args.review_json, results, row_lookup, args.review_limit)
    print(f"Wrote {len(results)} visits to {args.output_parquet}")
    print(f"Wrote {min(len(results), args.review_limit)} review cases to {args.review_json}")


if __name__ == "__main__":
    main()
