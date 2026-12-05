#!/usr/bin/env python
"""
Step 1: Two-step LLM extraction directly from raw discharge notes.

This script avoids regex-based section parsing:
1. Qwen reads the raw note and locates chief-complaint and PMH text spans.
2. Qwen extracts normalized diagnosis-relevant terms from those located spans.

Each line in the output JSONL contains:
  {
    "subject_id": "...",
    "visit_id": "...",
    "sex": "F",
    "chief_complaint_text": "...",
    "pmh_text": "...",
    "chief_complaint_terms_raw": [...],
    "pmh_terms_raw": [...]
  }

Examples:
  python clips_add_scripts/note_to_icd10cm/extract_note_terms_two_step_llm.py \
      --model_name Qwen/Qwen3-4B-Instruct-2507 \
      --output_jsonl output/artifacts/note_to_icd10cm/extract_note_terms-two-step-llm-qwen3-4b.jsonl

  python clips_add_scripts/note_to_icd10cm/extract_note_terms_two_step_llm.py \
      --subject_id 10000032 --hadm_id 22595853 \
      --output_jsonl test_two_step_extraction.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterable

from tqdm import tqdm

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from clips_add_scripts.note_to_icd10cm.note_llm_utils import (
    DEFAULT_MODEL_NAME,
    DEFAULT_NOTE_PATH,
    DEFAULT_OUTPUT_ARTIFACTS_DIR,
    ensure_parent_dir,
    extract_json_substring,
    extract_sex_from_note_text,
    load_latest_notes,
    load_vllm,
    load_visit_filter,
    model_to_output_stub,
    normalize_sex_value,
    parse_llm_output,
    preview_text,
    truncate_text,
)


RAW_LOCATE_PROMPT = """You are reading a raw hospital discharge note and preparing two concise diagnosis-focused text fields for a later extraction step.

Return a JSON object with exactly these keys:
{{
  "chief_complaint_text": "",
  "pmh_text": ""
}}

Task:
- "chief_complaint_text": extract a short text snippet that captures the patient's presenting complaint, reason for admission, or chief complaint.
- "pmh_text": extract a short diagnosis-focused summary of the patient's past medical history / medical history / problem list.

Important:
- Do not copy long note sections verbatim.
- Summarize into short diagnosis-focused text.
- Keep only the information needed for later diagnosis-term extraction.

Rules for "chief_complaint_text":
- Prefer the explicit chief complaint or presenting problem when available.
- Keep symptom/site wording when present.
- Expand common abbreviations when clear.
  Examples: "SOB" -> "shortness of breath", "CP" -> "chest pain", "abd pain" -> "abdominal pain".
- Keep it short: ideally a short phrase or a single short sentence.

Rules for "pmh_text":
- Prefer diagnoses, chronic conditions, cancer diagnoses, syndrome names, and other clinically meaningful problem terms.
- Prefer general or non-oncologic PMH when both oncologic and non-oncologic/general PMH are present.
- If the only PMH-like content is oncologic history, compress it to diagnosis/problem-level content instead of copying the full chronology.
- If there is no explicit PMH section, infer a concise PMH summary from diagnoses and chronic conditions documented elsewhere in the note, as a clinician would summarize the chart.
- Never return placeholders such as "none", "n/a", "unknown", or "not provided" if the note contains usable past medical conditions elsewhere.
- Omit treatment timelines, exact dates, imaging details, pathology details, chemotherapy cycles, clinician names, lab details, and long procedural narratives.
- Omit social history, family history, allergies, and medication lists.
- Do not copy long bullet lists verbatim if they mostly contain chronology or management detail.
- Keep it compact: ideally a short list-like summary or a few short clauses.

Output style:
- Use concise clinical wording.
- It is fine to paraphrase.
- Do not include markdown.
- Output valid JSON only.

Example:
If the note contains a long oncologic history describing diagnosis, surgeries, scans, and treatment course, return:
{{
  "chief_complaint_text": "distended abdomen, ascites, abdominal pain",
  "pmh_text": "metastatic breast cancer with liver metastases, recurrent ascites"
}}

Raw clinical note:
{clinical_note}
"""


STEP2_TERM_EXTRACTION_PROMPT = """You are extracting diagnosis-relevant clinical terms from two note spans.

Return a JSON object with exactly these keys:
{{
  "chief_complaint_terms_raw": [],
  "pmh_terms_raw": []
}}

Rules:
- Extract only diagnoses, diseases, syndromes, abnormal lesions/masses, and clinically meaningful symptom/problem terms.
- Use short clinical phrases, not full sentences.
- Prefer the most specific standalone clinical term available.
- Rewrite common medical abbreviations into full clinical terms when the meaning is clear.
- Do not output abbreviations when a full expansion is clear.
  Examples: "CP" -> "chest pain"; "SOB" -> "shortness of breath"; "BRBPR" -> "bright red blood per rectum"; "COPD" -> "chronic obstructive pulmonary disease".
- Prefer canonical wording that would match diagnosis vocabularies.
- For symptoms, keep anatomical/site information when present.
- Remove non-diagnostic context and management wording.
- Do not include tests, measurements, imaging follow-up, clinician names, procedures, or generic narrative text.
- Do not include negated findings.
- If the PMH span contains only surgery history, allergy history, or other non-diagnostic material, it is acceptable for "pmh_terms_raw" to be an empty list.
- Output JSON only.

Chief Complaint:
{chief_complaint}

Past Medical History:
{past_medical_history}
"""


def default_output_jsonl_for_model(model_name: str) -> str:
    return os.path.join(
        DEFAULT_OUTPUT_ARTIFACTS_DIR,
        f"extract_note_terms-two-step-llm-{model_to_output_stub(model_name)}.jsonl",
    )


def derive_debug_json_path(output_jsonl: str, suffix: str) -> str:
    stem, _ = os.path.splitext(output_jsonl)
    return f"{stem}_{suffix}.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Two-step LLM extraction from raw discharge notes using vLLM/Qwen: "
            "first locate chief complaint + PMH spans, then extract normalized terms."
        )
    )
    parser.add_argument("--note_path", type=str, default=DEFAULT_NOTE_PATH)
    parser.add_argument("--output_jsonl", type=str, default=None,
                        help="Output JSONL cache path. If omitted, auto-derived from model_name.")
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--max_locate_input_tokens", type=int, default=7168,
                        help="Max raw-note tokens for step 1 (span localization).")
    parser.add_argument("--max_extract_input_tokens", type=int, default=768,
                        help="Max tokens per located span for step 2 (term extraction).")
    parser.add_argument("--max_locate_new_tokens", type=int, default=384,
                        help="Max tokens to generate for step 1.")
    parser.add_argument("--max_extract_new_tokens", type=int, default=384,
                        help="Max tokens to generate for step 2.")
    parser.add_argument("--locate_batch_size", type=int, default=1024,
                        help="Number of visits to send per step-1 vLLM generate call.")
    parser.add_argument("--extract_batch_size", type=int, default=2048,
                        help="Number of visits to send per step-2 vLLM generate call.")
    parser.add_argument("--max_model_len", type=int, default=8192,
                        help="Maximum model context length for vLLM.")
    parser.add_argument("--visit_filter", type=str, default=None,
                        help="CSV/parquet file with subject_id and visit_id/hadm_id columns to restrict processing.")
    parser.add_argument("--subject_id", type=str, default=None,
                        help="Optional single subject_id filter.")
    parser.add_argument("--hadm_id", type=str, default=None,
                        help="Optional single hadm_id filter.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max number of notes to process.")
    return parser.parse_args()


def chunk_list(items: list[Any], chunk_size: int) -> Iterable[list[Any]]:
    for start in range(0, len(items), chunk_size):
        yield items[start : start + chunk_size]


def clean_located_span(text: str) -> str:
    text = text.replace("\x00", " ")
    text = text.replace("___", " ")
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines).strip()


def normalize_located_placeholder(text: str) -> str:
    normalized = clean_located_span(text)
    lowered = normalized.lower().strip(" .;:,")
    placeholder_values = {
        "",
        "none",
        "n/a",
        "na",
        "unknown",
        "not available",
        "not provided",
        "not documented",
        "no pmh",
        "no past medical history",
        "past medical history: none",
        "pmh: none",
    }
    if lowered in placeholder_values:
        return ""
    return normalized


def parse_locate_output(text: str) -> dict[str, str]:
    candidate = extract_json_substring(text)
    if candidate is None:
        return {"chief_complaint_text": "", "pmh_text": ""}
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return {"chief_complaint_text": "", "pmh_text": ""}

    chief = parsed.get("chief_complaint_text", parsed.get("chief_complaint_section", ""))
    pmh = parsed.get("pmh_text", parsed.get("pmh_section", ""))
    if not isinstance(chief, str):
        chief = ""
    if not isinstance(pmh, str):
        pmh = ""
    return {
        "chief_complaint_text": normalize_located_placeholder(chief),
        "pmh_text": normalize_located_placeholder(pmh),
    }


def truncate_raw_note_head_tail(text: str, tokenizer, max_input_tokens: int) -> str:
    token_ids = tokenizer.encode(text or "", add_special_tokens=False)
    if len(token_ids) <= max_input_tokens:
        return text or ""

    marker = "\n\n[... note truncated ...]\n\n"
    marker_token_ids = tokenizer.encode(marker, add_special_tokens=False)
    available = max(max_input_tokens - len(marker_token_ids), 0)
    if available <= 0:
        return tokenizer.decode(token_ids[:max_input_tokens], skip_special_tokens=True)

    head_tokens = available // 2
    tail_tokens = available - head_tokens
    head_text = tokenizer.decode(token_ids[:head_tokens], skip_special_tokens=True)
    tail_text = tokenizer.decode(token_ids[-tail_tokens:], skip_special_tokens=True)
    return f"{head_text}{marker}{tail_text}"


def build_locate_prompt(note_text: str, tokenizer, max_input_tokens: int) -> str:
    truncated_note = truncate_raw_note_head_tail(note_text or "", tokenizer, max_input_tokens)
    prompt = RAW_LOCATE_PROMPT.format(clinical_note=truncated_note)
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def build_term_prompt(
    chief_section: str,
    pmh_section: str,
    tokenizer,
    max_input_tokens: int,
) -> str:
    chief = truncate_text(chief_section or "", tokenizer, max_input_tokens)
    pmh = truncate_text(pmh_section or "", tokenizer, max_input_tokens)
    prompt = STEP2_TERM_EXTRACTION_PROMPT.format(
        chief_complaint=chief or "(missing)",
        past_medical_history=pmh or "(missing)",
    )
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def load_two_step_cache(
    path: str,
    valid_keys: set[tuple[str, str]] | None = None,
) -> dict[tuple[str, str], dict[str, object]]:
    extracted_map: dict[tuple[str, str], dict[str, object]] = {}
    if not os.path.exists(path):
        return extracted_map

    skipped_records = 0
    with open(path, encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                skipped_records += 1
                print(f"Warning: skipping malformed JSONL record at {path}:{line_num}")
                continue
            if "subject_id" not in record or "visit_id" not in record:
                skipped_records += 1
                print(f"Warning: skipping JSONL record missing subject_id/visit_id at {path}:{line_num}")
                continue

            subject_id = str(record["subject_id"])
            visit_id = str(record["visit_id"])
            key = (subject_id, visit_id)
            if valid_keys is not None and key not in valid_keys:
                continue

            extracted_map[key] = {
                "sex": normalize_sex_value(record.get("sex")),
                "chief_complaint_text": record.get("chief_complaint_text", ""),
                "pmh_text": record.get("pmh_text", ""),
                "chief_complaint_terms_raw": record.get("chief_complaint_terms_raw", []),
                "pmh_terms_raw": record.get("pmh_terms_raw", []),
            }

    if skipped_records:
        print(f"Skipped {skipped_records} malformed/incomplete cached records from {path}")
    return extracted_map


def append_two_step_cache(
    path: str,
    extracted_map: dict[tuple[str, str], dict[str, object]],
) -> None:
    if not extracted_map:
        return
    ensure_parent_dir(path)
    with open(path, "a", encoding="utf-8") as f:
        for subject_id, visit_id in sorted(extracted_map.keys()):
            payload = extracted_map[(subject_id, visit_id)]
            record = {
                "subject_id": subject_id,
                "visit_id": visit_id,
                "sex": normalize_sex_value(payload.get("sex")) if isinstance(payload, dict) else None,
                "chief_complaint_text": payload.get("chief_complaint_text", ""),
                "pmh_text": payload.get("pmh_text", ""),
                "chief_complaint_terms_raw": payload.get("chief_complaint_terms_raw", []),
                "pmh_terms_raw": payload.get("pmh_terms_raw", []),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_two_step_cache(
    path: str,
    extracted_map: dict[tuple[str, str], dict[str, object]],
) -> None:
    ensure_parent_dir(path)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        for subject_id, visit_id in sorted(extracted_map.keys()):
            payload = extracted_map[(subject_id, visit_id)]
            record = {
                "subject_id": subject_id,
                "visit_id": visit_id,
                "sex": normalize_sex_value(payload.get("sex")) if isinstance(payload, dict) else None,
                "chief_complaint_text": payload.get("chief_complaint_text", ""),
                "pmh_text": payload.get("pmh_text", ""),
                "chief_complaint_terms_raw": payload.get("chief_complaint_terms_raw", []),
                "pmh_terms_raw": payload.get("pmh_terms_raw", []),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def write_debug_records(path: str, records: list[dict[str, object]]) -> None:
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


def locate_sections_from_raw_notes(
    rows: list[dict],
    llm,
    tokenizer,
    max_input_tokens: int,
    max_new_tokens: int,
) -> tuple[dict[tuple[str, str], dict[str, object]], list[dict[str, object]]]:
    from vllm import SamplingParams

    prompts = [
        build_locate_prompt(row.get("text") or "", tokenizer, max_input_tokens)
        for row in rows
    ]
    print(f"Running vLLM span localization on {len(prompts)} raw notes...")
    outputs = llm.generate(prompts, SamplingParams(max_tokens=max_new_tokens, temperature=0))

    located_map: dict[tuple[str, str], dict[str, object]] = {}
    failures: list[dict[str, object]] = []
    for row, output in zip(rows, outputs):
        raw_response_text = output.outputs[0].text.strip()
        located = parse_locate_output(raw_response_text)
        located_map[(row["subject_id"], row["visit_id"])] = {
            "sex": row.get("sex"),
            **located,
        }
        if located["chief_complaint_text"] and located["pmh_text"]:
            continue
        failures.append({
            "subject_id": row["subject_id"],
            "visit_id": row["visit_id"],
            "sex": row.get("sex"),
            "note_preview": preview_text(row.get("text") or "", max_chars=600),
            "clinical_note": row.get("text") or "",
            "raw_response_text": raw_response_text,
            **located,
        })
    return located_map, failures


def extract_terms_from_located_sections(
    located_map: dict[tuple[str, str], dict[str, object]],
    llm,
    tokenizer,
    max_input_tokens: int,
    max_new_tokens: int,
) -> tuple[dict[tuple[str, str], dict[str, object]], list[dict[str, object]]]:
    from vllm import SamplingParams

    keys = list(located_map.keys())
    prompts = [
        build_term_prompt(
            str(located_map[key].get("chief_complaint_text") or ""),
            str(located_map[key].get("pmh_text") or ""),
            tokenizer,
            max_input_tokens,
        )
        for key in keys
    ]
    print(f"Running vLLM term extraction on {len(prompts)} located notes...")
    outputs = llm.generate(prompts, SamplingParams(max_tokens=max_new_tokens, temperature=0))

    extracted_map: dict[tuple[str, str], dict[str, object]] = {}
    failures: list[dict[str, object]] = []
    for key, output in zip(keys, outputs):
        base_payload = located_map[key]
        raw_response_text = output.outputs[0].text.strip()
        parsed = parse_llm_output(raw_response_text)
        extracted_map[key] = {
            "sex": base_payload.get("sex"),
            "chief_complaint_text": base_payload.get("chief_complaint_text", ""),
            "pmh_text": base_payload.get("pmh_text", ""),
            **parsed,
        }
        if parsed["chief_complaint_terms_raw"] and parsed["pmh_terms_raw"]:
            continue
        failures.append({
            "subject_id": key[0],
            "visit_id": key[1],
            "sex": base_payload.get("sex"),
            "chief_complaint_text": base_payload.get("chief_complaint_text", ""),
            "pmh_text": base_payload.get("pmh_text", ""),
            "chief_complaint_terms_raw": parsed.get("chief_complaint_terms_raw", []),
            "pmh_terms_raw": parsed.get("pmh_terms_raw", []),
            "raw_response_text": raw_response_text,
        })
    return extracted_map, failures


def main() -> None:
    args = parse_args()
    if args.locate_batch_size <= 0:
        raise SystemExit("--locate_batch_size must be > 0")
    if args.extract_batch_size <= 0:
        raise SystemExit("--extract_batch_size must be > 0")
    args.output_jsonl = args.output_jsonl or default_output_jsonl_for_model(args.model_name)
    locate_failure_json = derive_debug_json_path(args.output_jsonl, "locate_failures")
    term_failure_json = derive_debug_json_path(args.output_jsonl, "term_failures")

    visit_filter = load_visit_filter(args.visit_filter) if args.visit_filter else None
    rows = load_latest_notes(
        args.note_path,
        visit_filter,
        args.limit,
        str(args.subject_id) if args.subject_id is not None else None,
        str(args.hadm_id) if args.hadm_id is not None else None,
    )
    print(f"Loaded {len(rows)} latest discharge notes")

    if not rows:
        ensure_parent_dir(args.output_jsonl)
        with open(args.output_jsonl, "w", encoding="utf-8") as f:
            pass
        write_debug_records(locate_failure_json, [])
        write_debug_records(term_failure_json, [])
        print(f"No notes found. Wrote empty file to {args.output_jsonl}")
        return

    for row in tqdm(rows, desc="Preparing raw notes", unit="visit"):
        row["sex"] = extract_sex_from_note_text(row.get("text") or "")

    row_keys = {(row["subject_id"], row["visit_id"]) for row in rows}
    extracted_map = load_two_step_cache(args.output_jsonl, row_keys)
    if extracted_map:
        print(f"Loaded {len(extracted_map)} cached two-step extractions from {args.output_jsonl}")

    rows_to_process = [
        row for row in rows
        if (row["subject_id"], row["visit_id"]) not in extracted_map
    ]

    locate_failures: list[dict[str, object]] = []
    term_failures: list[dict[str, object]] = []
    if rows_to_process:
        llm, tokenizer = load_vllm(args.model_name, args.max_model_len)
        total_locate_batches = math.ceil(len(rows_to_process) / args.locate_batch_size)

        with tqdm(
            total=len(rows),
            initial=len(extracted_map),
            desc="Visits finalized",
            unit="visit",
        ) as progress_bar:
            progress_bar.set_postfix(remaining=max(len(rows) - len(extracted_map), 0))
            for locate_batch_index, row_batch in enumerate(
                chunk_list(rows_to_process, args.locate_batch_size),
                start=1,
            ):
                print(
                    f"Step 1 batch {locate_batch_index}/{total_locate_batches}: "
                    f"processing {len(row_batch)} visits"
                )
                located_map, locate_failures_batch = locate_sections_from_raw_notes(
                    row_batch,
                    llm,
                    tokenizer,
                    args.max_locate_input_tokens,
                    args.max_locate_new_tokens,
                )
                if locate_failures_batch:
                    locate_failures.extend(locate_failures_batch)
                    write_debug_records(locate_failure_json, locate_failures)
                    print(
                        f"Recorded {len(locate_failures)} cumulative step-1 review cases to "
                        f"{locate_failure_json}"
                    )

                if not located_map:
                    progress_bar.set_postfix(
                        remaining=max(len(rows) - len(extracted_map), 0),
                        unresolved=len(locate_failures) + len(term_failures),
                    )
                    continue

                located_items = list(located_map.items())
                total_extract_batches = math.ceil(len(located_items) / args.extract_batch_size)
                for extract_batch_index, located_batch_items in enumerate(
                    chunk_list(located_items, args.extract_batch_size),
                    start=1,
                ):
                    located_batch_map = dict(located_batch_items)
                    print(
                        f"Step 2 batch {locate_batch_index}.{extract_batch_index}/"
                        f"{total_locate_batches}.{total_extract_batches}: "
                        f"processing {len(located_batch_map)} visits"
                    )
                    batch_map, term_failures_batch = extract_terms_from_located_sections(
                        located_batch_map,
                        llm,
                        tokenizer,
                        args.max_extract_input_tokens,
                        args.max_extract_new_tokens,
                    )
                    if term_failures_batch:
                        term_failures.extend(term_failures_batch)
                        write_debug_records(term_failure_json, term_failures)
                        print(
                            f"Recorded {len(term_failures)} cumulative step-2 review cases to "
                            f"{term_failure_json}"
                        )

                    if batch_map:
                        extracted_map.update(batch_map)
                        append_two_step_cache(args.output_jsonl, batch_map)
                        progress_bar.update(len(batch_map))
                        print(f"Checkpointed {len(batch_map)} visits to {args.output_jsonl}")

                    progress_bar.set_postfix(
                        remaining=max(len(rows) - len(extracted_map), 0),
                        unresolved=len(locate_failures) + len(term_failures),
                    )
    else:
        write_debug_records(locate_failure_json, [])
        write_debug_records(term_failure_json, [])
        print("All requested visits are already cached; nothing to extract")

    write_two_step_cache(args.output_jsonl, extracted_map)
    print(f"Wrote {len(extracted_map)} extractions to {args.output_jsonl}")
    review_total = len(locate_failures) + len(term_failures)
    if review_total:
        print(
            f"{review_total} visits were also written to review files "
            f"({len(locate_failures)} step-1 review cases, {len(term_failures)} step-2 review cases)"
        )


if __name__ == "__main__":
    main()
