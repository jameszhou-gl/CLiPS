#!/usr/bin/env python
"""
Step 2: Map extracted clinical terms to ICD-10-CM category codes.

Reads the JSONL extraction cache produced by extract_note_terms_two_step_llm.py,
normalizes the clinical phrases, scores them against ICD-10-CM category
descriptions, and writes the final JSON output.

Usage:
  python clips_add_scripts/note_to_icd10cm/map_terms_to_icd10cm.py \
      --model_name Qwen/Qwen3-4B-Instruct-2507
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from typing import Iterable

try:
    from rapidfuzz.fuzz import ratio as _rapidfuzz_ratio

    def _seq_ratio(a: str, b: str) -> float:
        return _rapidfuzz_ratio(a, b) / 100.0

except ImportError:
    from difflib import SequenceMatcher

    def _seq_ratio(a: str, b: str) -> float:  # type: ignore[misc]
        return SequenceMatcher(None, a, b).ratio()

from tqdm import tqdm


DEFAULT_ICD_GRAPH_PATH = "scripts/maps/icd10_hierarchical_graph.json"
DEFAULT_MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_OUTPUT_ARTIFACTS_DIR = "output/artifacts/note_to_icd10cm"


ABBREVIATION_PATTERNS = [
    (re.compile(r"\bhtn\b", re.IGNORECASE), "hypertension"),
    (re.compile(r"\bcad\b", re.IGNORECASE), "coronary artery disease"),
    (re.compile(r"\bcabg\b", re.IGNORECASE), "coronary artery bypass graft"),
    (re.compile(r"\bsob\b", re.IGNORECASE), "shortness of breath"),
    (re.compile(r"\bcopd\b", re.IGNORECASE), "chronic obstructive pulmonary disease"),
    (re.compile(r"\bt2dm\b", re.IGNORECASE), "type 2 diabetes"),
    (re.compile(r"\btype ii dm\b", re.IGNORECASE), "type 2 diabetes"),
    (re.compile(r"\bdm\b", re.IGNORECASE), "diabetes"),
    (re.compile(r"\bhypothyroid\b", re.IGNORECASE), "hypothyroidism"),
    (re.compile(r"\bh/o\b", re.IGNORECASE), "history of"),
    (re.compile(r"\bs/p\b", re.IGNORECASE), "history of"),
]

STOPWORDS = {
    "of", "and", "with", "without", "in", "on", "for", "to",
    "history", "possible", "unspecified", "other", "disease", "disorder",
}

DIRECT_CATEGORY_HINTS = [
    (re.compile(r"\bchest pain\b"), ["R07"]),
    (re.compile(r"\bhypertension\b"), ["I10"]),
    (re.compile(r"\bcoronary artery disease\b"), ["I25"]),
    (re.compile(r"\bcoronary artery bypass graft\b"), ["Z95"]),
    (re.compile(r"\bhypothyroidism\b"), ["E03"]),
    (re.compile(r"\bmycobacterium avium complex\b"), ["A31"]),
    (re.compile(r"\bshortness of breath\b"), ["R06"]),
    (re.compile(r"\btype 2 diabetes\b"), ["E11"]),
]


# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------

def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def sanitize_text(text: str) -> str:
    text = text.replace("___", " ")
    text = text.replace("\x00", " ")
    return normalize_whitespace(text)


def clean_for_match(text: str) -> str:
    text = sanitize_text(text).lower()
    text = re.sub(r"^\?\s*", "possible ", text)
    text = re.sub(r"[^\w\s/+-]", " ", text)
    text = normalize_whitespace(text)
    return text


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


def default_output_json_for_model(model_name: str) -> str:
    return os.path.join(
        DEFAULT_OUTPUT_ARTIFACTS_DIR,
        f"map_terms_to_icd10cm-two-step-llm-{model_to_output_stub(model_name)}.json",
    )


def derive_output_json_from_extraction_jsonl(extraction_jsonl: str) -> str:
    directory = os.path.dirname(extraction_jsonl)
    basename = os.path.basename(extraction_jsonl)
    if basename.startswith("extract_note_terms-two-step-llm-") and basename.endswith(".jsonl"):
        suffix = basename[len("extract_note_terms-two-step-llm-"):-len(".jsonl")]
        return os.path.join(directory, f"map_terms_to_icd10cm-two-step-llm-{suffix}.json")
    if basename.startswith("extract_note_terms-") and basename.endswith(".jsonl"):
        suffix = basename[len("extract_note_terms-"):-len(".jsonl")]
        return os.path.join(directory, f"map_terms_to_icd10cm-{suffix}.json")
    if basename == "extract_note_terms.jsonl":
        return os.path.join(directory, "map_terms_to_icd10cm.json")
    stem, _ = os.path.splitext(basename)
    return os.path.join(directory, f"{stem}.json")


# ---------------------------------------------------------------------------
# Term normalization
# ---------------------------------------------------------------------------

def apply_abbreviation_expansions(text: str) -> str:
    out = text
    for pattern, replacement in ABBREVIATION_PATTERNS:
        out = pattern.sub(replacement, out)
    return out


def strip_prefix_modifier(text: str, prefix: str) -> str:
    if text.startswith(prefix):
        return text[len(prefix) :].strip()
    return text


def normalize_phrase_text(text: str) -> str:
    text = clean_for_match(text)
    text = apply_abbreviation_expansions(text)
    text = re.sub(r"\bstatus post\b", "history of", text)
    text = re.sub(r"\bhistory of history of\b", "history of", text)
    text = re.sub(r"\bpossible possible\b", "possible", text)
    text = re.sub(r"\btype ii diabetes\b", "type 2 diabetes", text)
    text = re.sub(r"\btype 2 dm\b", "type 2 diabetes", text)
    return normalize_whitespace(text)


def split_composite_phrase(raw_term: str) -> list[str]:
    term = normalize_phrase_text(raw_term)
    if not term:
        return []

    if " history of " in term and "coronary artery bypass graft" in term:
        pieces: list[str] = []
        left = term.split(" history of ", 1)[0].strip()
        if left:
            pieces.append(left)
        pieces.append("history of coronary artery bypass graft")
        return dedupe_preserve_order(pieces)

    if "/" in term:
        parts = [normalize_whitespace(p) for p in term.split("/") if normalize_whitespace(p)]
        if len(parts) > 1:
            return parts

    return [term]


def normalize_term(raw_term: str) -> list[str]:
    term = sanitize_text(raw_term)
    if not term:
        return []
    uncertain = term.lstrip().startswith("?")
    pieces = split_composite_phrase(term)
    normalized: list[str] = []
    for piece in pieces:
        piece = normalize_phrase_text(piece)
        if not piece:
            continue
        if uncertain and not piece.startswith("possible "):
            piece = f"possible {piece}"
        normalized.append(piece)
    return dedupe_preserve_order(normalized)


def normalize_term_list(terms: Iterable[str]) -> list[str]:
    normalized: list[str] = []
    for term in terms:
        normalized.extend(normalize_term(term))
    return dedupe_preserve_order(normalized)


# ---------------------------------------------------------------------------
# ICD-10-CM category index
# ---------------------------------------------------------------------------

def descendant_descriptions(graph: dict, code: str) -> list[str]:
    descriptions: list[str] = []
    stack = list(graph[code].get("children", []))
    seen: set[str] = set()
    while stack:
        child = stack.pop()
        if child in seen or child not in graph:
            continue
        seen.add(child)
        descriptions.append(graph[child].get("description", ""))
        stack.extend(graph[child].get("children", []))
    return descriptions


def build_icd_category_index(graph_path: str) -> dict[str, dict]:
    with open(graph_path, encoding="utf-8") as f:
        graph = json.load(f)

    index: dict[str, dict] = {}
    for code, node in graph.items():
        if node.get("level") != "category":
            continue
        descriptions = [node.get("description", "")]
        descriptions.extend(descendant_descriptions(graph, code))
        normalized_desc: list[str] = []
        token_union: set[str] = set()
        for desc in descriptions:
            desc_norm = normalize_phrase_text(desc)
            if not desc_norm:
                continue
            normalized_desc.append(desc_norm)
        deduped_desc = dedupe_preserve_order(normalized_desc)
        description_entries: list[dict] = []
        for desc_norm in deduped_desc:
            desc_token_set = {tok for tok in desc_norm.split() if tok not in STOPWORDS}
            token_union.update(desc_token_set)
            description_entries.append({
                "desc_norm": desc_norm,
                "desc_token_set": desc_token_set,
            })
        index[code] = {
            "description": node.get("description", ""),
            "descriptions_norm": deduped_desc,
            "description_entries": description_entries,
            "token_union": token_union,
        }
    return index


def build_token_inverted_index(category_index: dict[str, dict]) -> dict[str, set[str]]:
    """Map each content token to the set of category codes whose descriptions contain it."""
    token_to_codes: dict[str, set[str]] = {}
    for code, entry in category_index.items():
        for token in entry["token_union"]:
            if token not in token_to_codes:
                token_to_codes[token] = set()
            token_to_codes[token].add(code)
    return token_to_codes


# ---------------------------------------------------------------------------
# Phrase-to-category scoring
# ---------------------------------------------------------------------------

def strip_match_modifiers(term: str) -> str:
    term = normalize_phrase_text(term)
    term = strip_prefix_modifier(term, "possible ")
    term = strip_prefix_modifier(term, "history of ")
    return normalize_whitespace(term)


def direct_category_candidates(phrase: str, top_k: int) -> list[str]:
    phrase_norm = strip_match_modifiers(phrase)
    for pattern, codes in DIRECT_CATEGORY_HINTS:
        if pattern.search(phrase_norm):
            return codes[:top_k]
    return []


def prepare_phrase_features(phrase: str) -> dict[str, object]:
    phrase_norm = strip_match_modifiers(phrase)
    phrase_tokens = [tok for tok in phrase_norm.split() if tok not in STOPWORDS]
    phrase_token_set = set(phrase_tokens)
    return {
        "phrase_norm": phrase_norm,
        "phrase_token_set": phrase_token_set,
    }


def score_prepared_phrase_against_category(
    phrase_info: dict[str, object], category_entry: dict
) -> float:
    phrase_norm: str = phrase_info["phrase_norm"]  # type: ignore[assignment]
    phrase_token_set: set[str] = phrase_info["phrase_token_set"]  # type: ignore[assignment]
    if not phrase_norm:
        return 0.0

    best = 0.0
    for desc_entry in category_entry["description_entries"]:
        desc_norm = desc_entry["desc_norm"]
        desc_token_set = desc_entry["desc_token_set"]

        score = 0.0
        if phrase_norm == desc_norm:
            score = 1.0
        else:
            if phrase_norm in desc_norm or desc_norm in phrase_norm:
                score = max(score, 0.9)
            if phrase_token_set and desc_token_set:
                overlap = len(phrase_token_set & desc_token_set) / max(
                    1, min(len(phrase_token_set), len(desc_token_set))
                )
                score = max(score, 0.75 * overlap)
            score = max(score, 0.6 * _seq_ratio(phrase_norm, desc_norm))

        best = max(best, score)

    if phrase_token_set and category_entry["token_union"]:
        union_overlap = len(phrase_token_set & category_entry["token_union"]) / max(
            1, len(phrase_token_set)
        )
        best = max(best, 0.7 * union_overlap)

    return round(best, 4)


def map_phrase_to_categories(
    phrase: str,
    category_index: dict[str, dict],
    top_k: int,
    min_score: float,
    phrase_to_candidates_cache: dict[str, list[str]] | None = None,
    token_inverted_index: dict[str, set[str]] | None = None,
) -> list[str]:
    if phrase_to_candidates_cache is not None and phrase in phrase_to_candidates_cache:
        return phrase_to_candidates_cache[phrase]

    direct = direct_category_candidates(phrase, top_k)
    if direct:
        if phrase_to_candidates_cache is not None:
            phrase_to_candidates_cache[phrase] = direct
        return direct

    phrase_info = prepare_phrase_features(phrase)

    if token_inverted_index is not None and phrase_info["phrase_token_set"]:
        candidate_codes: set[str] = set()
        for token in phrase_info["phrase_token_set"]:
            if token in token_inverted_index:
                candidate_codes.update(token_inverted_index[token])
        codes_to_check = candidate_codes
    else:
        codes_to_check = category_index.keys()

    scored: list[tuple[float, str]] = []
    for code in codes_to_check:
        entry = category_index.get(code)
        if entry is None:
            continue
        score = score_prepared_phrase_against_category(phrase_info, entry)
        if score > 0:
            scored.append((score, code))
    scored.sort(key=lambda x: (-x[0], x[1]))
    if not scored or scored[0][0] < min_score:
        if phrase_to_candidates_cache is not None:
            phrase_to_candidates_cache[phrase] = []
        return []
    candidates = [code for s, code in scored[:top_k] if s >= min_score]
    if phrase_to_candidates_cache is not None:
        phrase_to_candidates_cache[phrase] = candidates
    return candidates


# ---------------------------------------------------------------------------
# Extraction cache I/O
# ---------------------------------------------------------------------------

def load_extraction_cache(
    path: str,
    valid_keys: set[tuple[str, str]] | None = None,
) -> dict[tuple[str, str], dict[str, list[str]]]:
    extracted_map: dict[tuple[str, str], dict[str, list[str]]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            subject_id = str(record["subject_id"])
            visit_id = str(record["visit_id"])
            key = (subject_id, visit_id)
            if valid_keys is not None and key not in valid_keys:
                continue
            extracted_map[key] = {
                "chief_complaint_terms_raw": record.get("chief_complaint_terms_raw", []),
                "pmh_terms_raw": record.get("pmh_terms_raw", []),
            }
    return extracted_map


# ---------------------------------------------------------------------------
# Multiprocessing workers
# ---------------------------------------------------------------------------

_WORKER_CATEGORY_INDEX: dict[str, dict] | None = None
_WORKER_TOKEN_INDEX: dict[str, set[str]] | None = None


def _init_worker(cat_idx: dict[str, dict], tok_idx: dict[str, set[str]]) -> None:
    global _WORKER_CATEGORY_INDEX, _WORKER_TOKEN_INDEX
    _WORKER_CATEGORY_INDEX = cat_idx
    _WORKER_TOKEN_INDEX = tok_idx


def _map_phrase_worker(args_tuple: tuple[str, int, float]) -> tuple[str, list[str]]:
    phrase, top_k, min_score = args_tuple
    result = map_phrase_to_categories(
        phrase,
        _WORKER_CATEGORY_INDEX,  # type: ignore[arg-type]
        top_k,
        min_score,
        phrase_to_candidates_cache=None,
        token_inverted_index=_WORKER_TOKEN_INDEX,
    )
    return (phrase, result)


# ---------------------------------------------------------------------------
# Result building
# ---------------------------------------------------------------------------

def build_results(
    extracted_map: dict[tuple[str, str], dict[str, list[str]]],
    category_index: dict[str, dict],
    token_inverted_index: dict[str, set[str]],
    top_k: int,
    min_score: float,
) -> OrderedDict[str, dict]:
    all_unique_phrases: set[str] = set()
    entry_data: list[tuple[str, str, dict, list[str], list[str], list[str]]] = []

    for (subject_id, visit_id), raw in extracted_map.items():
        chief_terms = normalize_term_list(raw["chief_complaint_terms_raw"])
        pmh_terms = normalize_term_list(raw["pmh_terms_raw"])
        candidate_terms = dedupe_preserve_order(chief_terms + pmh_terms)
        all_unique_phrases.update(candidate_terms)
        entry_data.append((subject_id, visit_id, raw, chief_terms, pmh_terms, candidate_terms))

    print(f"Collected {len(all_unique_phrases)} unique phrases from {len(extracted_map)} visits")

    num_workers = max(1, min(os.cpu_count() or 1, 8))
    phrase_to_candidates: dict[str, list[str]] = {}

    if num_workers > 1 and len(all_unique_phrases) > 100:
        work_items = [
            (phrase, top_k, min_score) for phrase in all_unique_phrases
        ]
        with ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_worker,
            initargs=(category_index, token_inverted_index),
        ) as executor:
            for phrase, result in tqdm(
                executor.map(_map_phrase_worker, work_items, chunksize=64),
                total=len(work_items),
                desc=f"Mapping unique phrases ({num_workers} workers)",
            ):
                phrase_to_candidates[phrase] = result
    else:
        for phrase in tqdm(sorted(all_unique_phrases), desc="Mapping unique phrases"):
            phrase_to_candidates[phrase] = map_phrase_to_categories(
                phrase, category_index, top_k, min_score,
                phrase_to_candidates_cache=None,
                token_inverted_index=token_inverted_index,
            )

    results: OrderedDict[str, dict] = OrderedDict()
    for subject_id, visit_id, raw, chief_terms, pmh_terms, candidate_terms in sorted(entry_data):
        candidates = {
            term: phrase_to_candidates.get(term, []) for term in candidate_terms
        }
        out_key = f"subject_{subject_id}_visit_{visit_id}"
        results[out_key] = {
            "chief_complaint_terms_raw": raw["chief_complaint_terms_raw"],
            "pmh_terms_raw": raw["pmh_terms_raw"],
            "chief_complaint_terms": chief_terms,
            "pmh_terms": pmh_terms,
            "icd10cm_category_candidates": candidates,
        }
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 2: Map extracted clinical terms to ICD-10-CM category codes."
    )
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL_NAME,
                        help="Model name used to auto-derive extraction/output paths when explicit paths are omitted.")
    parser.add_argument("--extraction_jsonl", type=str, default=None,
                        help="Input JSONL cache produced by extract_note_terms_two_step_llm.py. If omitted, auto-derived from model_name.")
    parser.add_argument("--icd_graph_path", type=str, default=DEFAULT_ICD_GRAPH_PATH)
    parser.add_argument("--output_json", type=str, default=None,
                        help="Output JSON path. If omitted, auto-derived from extraction_jsonl/model_name.")
    parser.add_argument("--top_k", type=int, default=1)
    parser.add_argument("--min_score", type=float, default=0.45,
                        help="Minimum score required to keep ICD category candidates.")
    parser.add_argument("--subject_id", type=str, default=None,
                        help="Optional single subject_id filter.")
    parser.add_argument("--hadm_id", type=str, default=None,
                        help="Optional single hadm_id/visit_id filter.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.extraction_jsonl = args.extraction_jsonl or default_extraction_jsonl_for_model(args.model_name)
    args.output_json = args.output_json or derive_output_json_from_extraction_jsonl(args.extraction_jsonl)

    valid_keys: set[tuple[str, str]] | None = None
    if args.subject_id is not None or args.hadm_id is not None:
        valid_keys = None  # we'll filter after loading

    extracted_map = load_extraction_cache(args.extraction_jsonl, valid_keys)
    print(f"Loaded {len(extracted_map)} extractions from {args.extraction_jsonl}")

    if args.subject_id is not None or args.hadm_id is not None:
        filtered: dict[tuple[str, str], dict[str, list[str]]] = {}
        for (sid, vid), val in extracted_map.items():
            if args.subject_id is not None and sid != args.subject_id:
                continue
            if args.hadm_id is not None and vid != args.hadm_id:
                continue
            filtered[(sid, vid)] = val
        extracted_map = filtered
        print(f"Filtered to {len(extracted_map)} visits")

    if not extracted_map:
        ensure_parent_dir(args.output_json)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump({}, f, indent=2)
        print(f"No extractions found. Wrote empty JSON to {args.output_json}")
        return

    category_index = build_icd_category_index(args.icd_graph_path)
    print(f"Indexed {len(category_index)} ICD-10-CM categories")

    token_inverted_index = build_token_inverted_index(category_index)
    print(f"Built inverted index with {len(token_inverted_index)} tokens")

    results = build_results(
        extracted_map, category_index, token_inverted_index,
        args.top_k, args.min_score,
    )

    ensure_parent_dir(args.output_json)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(results)} visits to {args.output_json}")


if __name__ == "__main__":
    main()
