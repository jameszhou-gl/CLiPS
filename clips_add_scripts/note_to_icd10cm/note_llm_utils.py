#!/usr/bin/env python
"""
Shared note/LLM helpers for the note_to_icd10cm pipeline.

This module contains reusable utilities for:
- loading latest discharge notes
- extracting sex and note sections
- building Qwen/vLLM prompts
- parsing JSON outputs from LLM responses
"""

from __future__ import annotations

import json
import os
import re
from typing import Iterable

import pandas as pd
import polars as pl
from tqdm import tqdm


DEFAULT_NOTE_PATH = "dataset/mimiciv/2.2/note/discharge.csv.gz"
DEFAULT_MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_OUTPUT_ARTIFACTS_DIR = "output/artifacts/note_to_icd10cm"

EXTRACTION_PROMPT = """You are extracting diagnosis-relevant clinical terms from two sections of a hospital discharge note.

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
- Do not output abbreviations when a full expansion is clear from the note.
  Examples: use "chronic obstructive pulmonary disease" not "COPD"; use "hepatitis C cirrhosis" not "HCV cirrhosis"; use "post-traumatic stress disorder" not "PTSD"; use "human immunodeficiency virus disease" not "HIV disease".
- Prefer canonical wording that would match diagnosis vocabularies.
- For symptoms, keep the anatomical/site information when present.
  Example: use "abdominal pain" not "pain"; use "abdominal distension" not "ABD distension".
- Remove non-diagnostic context and management wording.
  Examples to exclude from the extracted phrase: "history of", "past history of", "per patient report", "results pending", "being monitored by MRI", "followed by", "removed previously", "currently", "mild".
- Do not include tests, measurements, imaging follow-up, clinician names, procedures, or generic narrative text.
- Do not include negated findings or screening history without disease.
  Example: "No history of abnormal Pap smears" should not be extracted.
- Usually exclude lifestyle/risk-factor history alone.
  Example: simple smoking history such as "history of smoking" should usually not be extracted.
- If tobacco, alcohol, or other substance use is documented as abuse, dependence, disorder, or another clear clinical condition, extract the disorder term.
  Otherwise do not turn simple use/exposure into a diagnosis.
- If a section is missing or contains no diagnosis-relevant phrase, return an empty list for that section.
- Output JSON only.

Chief Complaint:
{chief_complaint}

Past Medical History:
{past_medical_history}
"""


SECTION_PATTERNS = {
    "chief_complaint": [
        re.compile(r"^\s*chief complaint\s*:\s*(.*)$", re.IGNORECASE),
        re.compile(r"^\s*(?:(?:___|chief)\s+)?complaint\s*:\s*(.*)$", re.IGNORECASE),
        re.compile(r"^\s*cc\s*:\s*(.*)$", re.IGNORECASE),
    ],
    "pmh": [
        re.compile(r"^\s*past medical history\s*:\s*(.*)$", re.IGNORECASE),
        re.compile(r"^\s*past medical history\s*\([^)]*\)\s*:\s*(.*)$", re.IGNORECASE),
        re.compile(r"^\s*past medical history\s*$", re.IGNORECASE),
        re.compile(r"^\s*past medical history\s*\([^)]*\)\s*$", re.IGNORECASE),
        re.compile(r"^\s*medical history\s*:\s*(.*)$", re.IGNORECASE),
        re.compile(r"^\s*medical history\s*\([^)]*\)\s*:\s*(.*)$", re.IGNORECASE),
        re.compile(r"^\s*medical history\s*$", re.IGNORECASE),
        re.compile(r"^\s*medical history\s*\([^)]*\)\s*$", re.IGNORECASE),
        re.compile(r"^\s*past medical/surgical history\s*:\s*(.*)$", re.IGNORECASE),
        re.compile(r"^\s*past medical/surgical history\s*\([^)]*\)\s*:\s*(.*)$", re.IGNORECASE),
        re.compile(r"^\s*past medical/surgical history\s*$", re.IGNORECASE),
        re.compile(r"^\s*past medical/surgical history\s*\([^)]*\)\s*$", re.IGNORECASE),
        re.compile(r"^\s*past medical\s*&\s*surgical history\s*:\s*(.*)$", re.IGNORECASE),
        re.compile(r"^\s*past medical\s*&\s*surgical history\s*\([^)]*\)\s*:\s*(.*)$", re.IGNORECASE),
        re.compile(r"^\s*past medical\s*&\s*surgical history\s*$", re.IGNORECASE),
        re.compile(r"^\s*past medical\s*&\s*surgical history\s*\([^)]*\)\s*$", re.IGNORECASE),
        re.compile(r"^\s*past medical\s+and\s+surgical history\s*:\s*(.*)$", re.IGNORECASE),
        re.compile(r"^\s*past medical\s+and\s+surgical history\s*\([^)]*\)\s*:\s*(.*)$", re.IGNORECASE),
        re.compile(r"^\s*past medical\s+and\s+surgical history\s*$", re.IGNORECASE),
        re.compile(r"^\s*past medical\s+and\s+surgical history\s*\([^)]*\)\s*$", re.IGNORECASE),
        re.compile(r"^\s*pmh\s*/\s*psh\s*:\s*(.*)$", re.IGNORECASE),
        re.compile(r"^\s*pmh\s*/\s*psh\s*$", re.IGNORECASE),
        re.compile(r"^\s*pmh\s*:\s*(.*)$", re.IGNORECASE),
        re.compile(r"^\s*pmh\s*$", re.IGNORECASE),
    ],
}

SEX_RE = re.compile(r"\bsex\s*:\s*(female|male|f|m)\b", re.IGNORECASE)
TOP_LEVEL_SECTION_STOP_PATTERNS = [
    re.compile(r"^\s*major surgical or invasive procedure\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*history of present illness\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*hpi\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*social history\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*family history\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*allergies\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*medications(?: on admission)?\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*admission medications\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*discharge medications\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*review of systems\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*ros\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*physical exam(?: on admission)?\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*exam\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*vital signs\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*laboratory data\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*labs?(?: on admission)?\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*pertinent results\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*brief hospital course\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*hospital course\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*assessment(?: and plan)?\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*plan\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*discharge diagnosis(?:es)?\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*disposition\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*condition on discharge\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*follow[- ]up\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*attending\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*service\s*:\s*$", re.IGNORECASE),
]
SECTION_CONTINUATION_HEADER_PATTERNS = {
    "pmh": [
        re.compile(r"^\s*per\s+[A-Za-z][A-Za-z0-9 /&(),'\-]{0,80}\s*:\s*$", re.IGNORECASE),
        re.compile(r"^\s*(?:by problem|problem list)\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*pnc\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*issues\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*non[- ]oncologic history\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*non[- ]oncologic history\s*\([^)]*\)\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*other past medical history\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*other past medical history\s*\([^)]*\)\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*other medical history\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*other medical history\s*\([^)]*\)\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*medical history\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*medical history\s*\([^)]*\)\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*surgical history\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*surgical history\s*\([^)]*\)\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*cardiac history\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*other pmh\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*gyn\s*hx\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*ob\s*hx\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*pmh\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*psh\s*:?\s*$", re.IGNORECASE),
    ],
}
SECTION_SKIP_SUBHEADER_PATTERNS = {
    "pmh": [
        re.compile(r"^\s*oncologic history\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*oncologic history\s*\([^)]*\)\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*past oncologic history\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*past oncologic history\s*\([^)]*\)\s*:?\s*$", re.IGNORECASE),
        re.compile(r"^\s*ros\s*:\s*.*$", re.IGNORECASE),
    ],
}


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def sanitize_text(text: str) -> str:
    text = text.replace("___", " ")
    text = text.replace("\x00", " ")
    return normalize_whitespace(text)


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


def normalize_sex_value(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip().upper()
    if normalized in {"F", "FEMALE"}:
        return "F"
    if normalized in {"M", "MALE"}:
        return "M"
    return None


def model_to_output_stub(model_name: str) -> str:
    stub = model_name.rsplit("/", 1)[-1].strip().lower()
    stub = stub.replace(".", "-")
    stub = re.sub(r"-instruct(?:-\d+)?$", "", stub)
    stub = re.sub(r"-chat(?:-\d+)?$", "", stub)
    stub = re.sub(r"[^a-z0-9]+", "-", stub).strip("-")
    return stub


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def match_named_section_header(line: str) -> tuple[str | None, str]:
    for section_name, patterns in SECTION_PATTERNS.items():
        for pattern in patterns:
            match = pattern.match(line)
            if match:
                inline = match.group(1).strip() if match.lastindex else ""
                return section_name, inline
    return None, ""


def is_section_continuation_header(line: str, section_name: str) -> bool:
    for pattern in SECTION_CONTINUATION_HEADER_PATTERNS.get(section_name, []):
        if pattern.match(line):
            return True
    return False


def is_section_skip_subheader(line: str, section_name: str) -> bool:
    for pattern in SECTION_SKIP_SUBHEADER_PATTERNS.get(section_name, []):
        if pattern.match(line):
            return True
    return False


def is_top_level_stop_header(line: str) -> bool:
    for pattern in TOP_LEVEL_SECTION_STOP_PATTERNS:
        if pattern.match(line):
            return True
    return False


def extract_section(note_text: str, section_name: str) -> str:
    lines = note_text.splitlines()
    collecting = False
    skip_subsection = False
    captured: list[str] = []

    for line in lines:
        if not collecting:
            matched_name, inline = match_named_section_header(line)
            if matched_name == section_name:
                collecting = True
                if inline:
                    captured.append(inline)
            continue

        matched_name, inline = match_named_section_header(line)
        if matched_name is not None:
            if matched_name == section_name:
                skip_subsection = False
                if inline:
                    captured.append(inline)
                continue
            break
        if is_section_skip_subheader(line, section_name):
            skip_subsection = True
            continue
        if is_section_continuation_header(line, section_name):
            skip_subsection = False
            continue
        if skip_subsection:
            continue
        if is_top_level_stop_header(line):
            break
        captured.append(line.rstrip())

    return sanitize_text("\n".join(captured))


def extract_sex_from_note_text(note_text: str) -> str | None:
    match = SEX_RE.search(note_text or "")
    if match is None:
        return None
    return normalize_sex_value(match.group(1))


def annotate_note_sections(rows: list[dict]) -> None:
    for row in tqdm(rows, desc="Annotating note sections", unit="visit"):
        note_text = row["text"] or ""
        row["chief_complaint_section"] = extract_section(note_text, "chief_complaint")
        row["pmh_section"] = extract_section(note_text, "pmh")
        row["sex"] = extract_sex_from_note_text(note_text)


def preview_text(text: str, max_chars: int = 300) -> str:
    text = normalize_whitespace(text)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def load_visit_filter(path: str) -> set[tuple[str, str]]:
    if path.endswith(".parquet"):
        df = pl.read_parquet(path)
    elif path.endswith(".csv"):
        df = pl.read_csv(path)
    else:
        raise ValueError(
            "visit_filter must be a .csv or .parquet file with subject_id and visit_id/hadm_id columns"
        )

    cols = set(df.columns)
    if "subject_id" not in cols:
        raise ValueError("visit_filter must contain subject_id")
    visit_col = (
        "visit_id" if "visit_id" in cols
        else "hadm_id" if "hadm_id" in cols
        else None
    )
    if visit_col is None:
        raise ValueError("visit_filter must contain visit_id or hadm_id")

    return {
        (str(subject_id), str(visit_id))
        for subject_id, visit_id in df.select(["subject_id", visit_col]).iter_rows()
    }


def load_latest_notes(
    note_path: str,
    visit_filter: set[tuple[str, str]] | None,
    limit: int | None,
    subject_id_filter: str | None,
    hadm_id_filter: str | None,
) -> list[dict]:
    notes_df = pd.read_csv(
        note_path,
        usecols=["subject_id", "hadm_id", "note_seq", "text"],
    )
    notes_df["note_seq"] = pd.to_numeric(notes_df["note_seq"], errors="coerce").fillna(-1)
    notes_df = notes_df.sort_values(
        ["subject_id", "hadm_id", "note_seq"], ascending=[True, True, False]
    )
    notes_df = notes_df.drop_duplicates(subset=["subject_id", "hadm_id"], keep="first")

    rows: list[dict] = []
    for row in notes_df.itertuples(index=False):
        subject_id = str(row.subject_id)
        visit_id = str(row.hadm_id)
        if subject_id_filter is not None and subject_id != subject_id_filter:
            continue
        if hadm_id_filter is not None and visit_id != hadm_id_filter:
            continue
        if visit_filter is not None and (subject_id, visit_id) not in visit_filter:
            continue
        rows.append({
            "subject_id": subject_id,
            "visit_id": visit_id,
            "text": row.text if isinstance(row.text, str) else "",
        })
        if limit is not None and len(rows) >= limit:
            break
    return rows


def truncate_text(text: str, tokenizer, max_input_tokens: int) -> str:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) <= max_input_tokens:
        return text
    return tokenizer.decode(token_ids[:max_input_tokens], skip_special_tokens=True)


def extract_json_substring(text: str) -> str | None:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    return text[start : end + 1]


def parse_llm_output(text: str) -> dict:
    candidate = extract_json_substring(text)
    if candidate is None:
        return {"chief_complaint_terms_raw": [], "pmh_terms_raw": []}
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return {"chief_complaint_terms_raw": [], "pmh_terms_raw": []}

    chief = parsed.get("chief_complaint_terms_raw", [])
    pmh = parsed.get("pmh_terms_raw", [])
    chief = [sanitize_text(x) for x in chief if isinstance(x, str) and sanitize_text(x)]
    pmh = [sanitize_text(x) for x in pmh if isinstance(x, str) and sanitize_text(x)]
    return {
        "chief_complaint_terms_raw": dedupe_preserve_order(chief),
        "pmh_terms_raw": dedupe_preserve_order(pmh),
    }


def load_vllm(model_name: str, max_model_len: int = 2048):
    from vllm import LLM

    llm = LLM(
        model=model_name,
        max_model_len=max_model_len,
        gpu_memory_utilization=0.90,
        trust_remote_code=True,
    )
    tokenizer = llm.get_tokenizer()
    return llm, tokenizer


def build_prompt_text(
    chief_section: str,
    pmh_section: str,
    tokenizer,
    max_input_tokens: int,
    subject_id: str | None = None,
    visit_id: str | None = None,
) -> str:
    chief = truncate_text(chief_section or "", tokenizer, max_input_tokens)
    pmh = truncate_text(pmh_section or "", tokenizer, max_input_tokens)
    if not normalize_whitespace(chief) or not normalize_whitespace(pmh):
        visit_msg = ""
        if subject_id is not None or visit_id is not None:
            visit_msg = (
                f" for subject_id={subject_id or '(missing)'}"
                f", visit_id={visit_id or '(missing)'}"
            )
        raise RuntimeError(
            "Cannot build extraction prompt because chief_complaint_section "
            f"or pmh_section is empty{visit_msg}."
        )
    prompt = EXTRACTION_PROMPT.format(
        chief_complaint=chief,
        past_medical_history=pmh,
    )
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
