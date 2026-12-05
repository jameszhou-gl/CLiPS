import argparse
import re
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm


DEFAULT_VOCAB_CSV = "output/2026-03-24_11_12_54/tokenizer/vocab_w_concept_label.csv"
DEFAULT_PRIMEKG_CSV = "output/artifacts/primekg/primekg_disease_drug_relations.csv"
DEFAULT_CANDIDATES_CSV = "output/artifacts/primekg/atc_to_primekg_drug_candidates.csv"
DEFAULT_HIGH_CONFIDENCE_CSV = "output/artifacts/primekg/atc_to_primekg_drug_high_confidence.csv"
DEFAULT_UNMAPPED_CSV = "output/artifacts/primekg/atc_to_primekg_drug_unmapped.csv"
DEFAULT_MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"

SAFE_PHRASE_REPLACEMENTS = [
    (r"\bnot elsewhere classified\b", " "),
    (r"\s+", " "),
]

TOKEN_STOPWORDS = {
    "a",
    "an",
    "and",
    "antiinfectives",
    "antiseptics",
    "for",
    "local",
    "of",
    "or",
    "other",
    "preparations",
    "systemic",
    "the",
    "treatment",
}

MATCH_PRIORITY = {
    "exact_raw": 4,
    "exact_normalized": 3,
    "normalized_containment": 2,
    "strong_lexical_overlap": 1,
    "embedding_only": 0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Map ATC vocab labels to PrimeKG DrugBank drug names using conservative lexical rules plus ClinicalBERT support."
    )
    parser.add_argument("--vocab_csv", default=DEFAULT_VOCAB_CSV)
    parser.add_argument("--primekg_csv", default=DEFAULT_PRIMEKG_CSV)
    parser.add_argument("--candidates_csv", default=DEFAULT_CANDIDATES_CSV)
    parser.add_argument("--high_confidence_csv", default=DEFAULT_HIGH_CONFIDENCE_CSV)
    parser.add_argument("--unmapped_csv", default=DEFAULT_UNMAPPED_CSV)
    parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_length", type=int, default=32)
    return parser.parse_args()


def normalize_text(text: str) -> str:
    text = str(text).lower().strip()
    for pattern, replacement in SAFE_PHRASE_REPLACEMENTS:
        text = re.sub(pattern, replacement, text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def informative_tokens(text: str) -> frozenset[str]:
    return frozenset(
        token for token in normalize_text(text).split()
        if token and token not in TOKEN_STOPWORDS
    )


def contains_phrase(shorter: str, longer: str) -> bool:
    return f" {shorter} " in f" {longer} "


def clip_similarity(score: float) -> float:
    return max(-1.0, min(1.0, float(score)))


def ensure_parent_dir(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def load_atc_vocab(vocab_csv: str) -> pd.DataFrame:
    df = pd.read_csv(vocab_csv, usecols=["token_id", "concept_code", "concept_label"])
    df = df[df["concept_code"].astype(str).str.startswith("ATC_")].dropna(subset=["concept_label"]).copy()
    df["concept_label_raw_lower"] = df["concept_label"].astype(str).str.lower().str.strip()
    df["normalized_concept_label"] = df["concept_label"].astype(str).map(normalize_text)
    df["informative_tokens"] = df["concept_label"].astype(str).map(informative_tokens)
    return df.reset_index(drop=True)


def load_primekg_drugs(primekg_csv: str) -> pd.DataFrame:
    df = pd.read_csv(primekg_csv, usecols=["y_id", "y_name", "y_source"]).drop_duplicates().copy()
    df = df[df["y_source"].astype(str) == "DrugBank"].dropna(subset=["y_name"]).copy()
    df["primekg_drug_id"] = df["y_id"].astype(str)
    df["primekg_drug_name"] = df["y_name"].astype(str)
    df["primekg_source"] = df["y_source"].astype(str)
    df["drug_name_raw_lower"] = df["primekg_drug_name"].str.lower().str.strip()
    df["normalized_primekg_drug_name"] = df["primekg_drug_name"].map(normalize_text)
    df["informative_tokens"] = df["primekg_drug_name"].map(informative_tokens)
    keep_cols = [
        "primekg_drug_id",
        "primekg_drug_name",
        "primekg_source",
        "drug_name_raw_lower",
        "normalized_primekg_drug_name",
        "informative_tokens",
    ]
    return df[keep_cols].sort_values(
        ["primekg_drug_name", "primekg_drug_id"]
    ).reset_index(drop=True)


def build_lookup_indices(drug_df: pd.DataFrame) -> tuple[dict[str, list[int]], dict[str, list[int]], dict[str, set[int]]]:
    raw_lookup: dict[str, list[int]] = {}
    normalized_lookup: dict[str, list[int]] = {}
    token_lookup: dict[str, set[int]] = {}

    for idx, row in drug_df.iterrows():
        raw_lookup.setdefault(row["drug_name_raw_lower"], []).append(idx)
        normalized_lookup.setdefault(row["normalized_primekg_drug_name"], []).append(idx)
        for token in row["informative_tokens"]:
            token_lookup.setdefault(token, set()).add(idx)

    return raw_lookup, normalized_lookup, token_lookup


def classify_lexical_match(
    normalized_label: str,
    label_tokens: frozenset[str],
    normalized_drug: str,
    drug_tokens: frozenset[str],
) -> str | None:
    if normalized_label == normalized_drug:
        return "exact_normalized"

    if normalized_label and normalized_drug:
        if contains_phrase(normalized_label, normalized_drug) or contains_phrase(normalized_drug, normalized_label):
            if min(len(label_tokens), len(drug_tokens)) >= 2:
                return "normalized_containment"

    overlap = label_tokens & drug_tokens
    if min(len(label_tokens), len(drug_tokens)) >= 2:
        if label_tokens.issubset(drug_tokens) or drug_tokens.issubset(label_tokens):
            return "strong_lexical_overlap"
        if len(overlap) >= 2 and len(overlap) / min(len(label_tokens), len(drug_tokens)) >= 0.8:
            return "strong_lexical_overlap"

    return None


def encode_texts(
    texts: list[str],
    tokenizer,
    model,
    batch_size: int,
    max_length: int,
    device: torch.device,
) -> torch.Tensor:
    all_embeddings = []
    for start in tqdm(range(0, len(texts), batch_size), desc="Encoding", leave=False):
        batch_texts = texts[start:start + batch_size]
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            batch_embeddings = outputs.last_hidden_state[:, 0, :]
            batch_embeddings = F.normalize(batch_embeddings, p=2, dim=1)
        all_embeddings.append(batch_embeddings.cpu())
    return torch.cat(all_embeddings, dim=0)


def choose_lexical_candidate(
    lexical_candidates: list[dict],
    drug_df: pd.DataFrame,
) -> dict:
    lexical_candidates.sort(
        key=lambda item: (
            -MATCH_PRIORITY[item["match_type"]],
            -item["selected_similarity"],
            drug_df.iloc[item["candidate_index"]]["primekg_drug_name"],
        )
    )
    return lexical_candidates[0]


def assign_confidence(
    match_type: str,
    lexical_candidate_count: int,
    selected_similarity: float,
    similarity_margin: float,
) -> str:
    # High confidence requires exact lexical evidence, or a unique strong lexical
    # candidate with additional embedding support. Embedding-only matches are never
    # promoted to high confidence in this conservative pipeline.
    if match_type in {"exact_raw", "exact_normalized"}:
        return "high"

    if match_type in {"normalized_containment", "strong_lexical_overlap"}:
        if lexical_candidate_count == 1 and selected_similarity >= 0.95 and similarity_margin >= 0.01:
            return "high"
        if selected_similarity >= 0.93 and similarity_margin >= 0.005:
            return "medium"
        return "low"

    if match_type == "embedding_only":
        if selected_similarity >= 0.98 and similarity_margin >= 0.02:
            return "medium"
        if selected_similarity >= 0.94 and similarity_margin >= 0.01:
            return "low"
        return "unmapped"

    return "unmapped"


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    atc_df = load_atc_vocab(args.vocab_csv)
    drug_df = load_primekg_drugs(args.primekg_csv)
    raw_lookup, normalized_lookup, token_lookup = build_lookup_indices(drug_df)

    print(f"ATC labels: {len(atc_df):,}")
    print(f"PrimeKG drug targets: {len(drug_df):,}")
    print("PrimeKG source distribution:")
    print(drug_df["primekg_source"].value_counts().to_string())
    print(f"Loading model: {args.model_name}")

    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).to(device)
    model.eval()

    print("Encoding PrimeKG drug names...")
    drug_embeddings = encode_texts(
        texts=drug_df["primekg_drug_name"].tolist(),
        tokenizer=tokenizer,
        model=model,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=device,
    )

    print("Encoding ATC labels...")
    atc_embeddings = encode_texts(
        texts=atc_df["concept_label"].tolist(),
        tokenizer=tokenizer,
        model=model,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=device,
    )

    print("Computing ClinicalBERT similarity diagnostics...")
    similarity = atc_embeddings @ drug_embeddings.T
    top_scores, top_indices = torch.topk(similarity, k=2, dim=1)

    rows = []
    for row_idx, atc_row in tqdm(atc_df.iterrows(), total=len(atc_df), desc="Scoring ATC labels"):
        raw_matches = raw_lookup.get(atc_row["concept_label_raw_lower"], [])
        normalized_matches = normalized_lookup.get(atc_row["normalized_concept_label"], [])

        lexical_candidates = []
        if raw_matches:
            lexical_candidates = [
                {
                    "candidate_index": idx,
                    "match_type": "exact_raw",
                    "selected_similarity": clip_similarity(similarity[row_idx, idx].item()),
                }
                for idx in raw_matches
            ]
        elif normalized_matches:
            lexical_candidates = [
                {
                    "candidate_index": idx,
                    "match_type": "exact_normalized",
                    "selected_similarity": clip_similarity(similarity[row_idx, idx].item()),
                }
                for idx in normalized_matches
            ]
        else:
            candidate_indices = set()
            for token in atc_row["informative_tokens"]:
                candidate_indices.update(token_lookup.get(token, set()))

            for candidate_index in candidate_indices:
                drug_row = drug_df.iloc[candidate_index]
                match_type = classify_lexical_match(
                    normalized_label=atc_row["normalized_concept_label"],
                    label_tokens=atc_row["informative_tokens"],
                    normalized_drug=drug_row["normalized_primekg_drug_name"],
                    drug_tokens=drug_row["informative_tokens"],
                )
                if match_type is None:
                    continue
                lexical_candidates.append(
                    {
                        "candidate_index": candidate_index,
                        "match_type": match_type,
                        "selected_similarity": clip_similarity(similarity[row_idx, candidate_index].item()),
                    }
                )

        top1_index = int(top_indices[row_idx, 0].item())
        top2_index = int(top_indices[row_idx, 1].item())
        top1_similarity = clip_similarity(top_scores[row_idx, 0].item())
        top2_similarity = clip_similarity(top_scores[row_idx, 1].item())
        similarity_margin = clip_similarity(top1_similarity - top2_similarity)

        if lexical_candidates:
            selected = choose_lexical_candidate(lexical_candidates, drug_df)
            selected_index = selected["candidate_index"]
            match_type = selected["match_type"]
            selected_similarity = selected["selected_similarity"]
            lexical_candidate_count = len(lexical_candidates)
        else:
            selected_index = top1_index
            match_type = "embedding_only"
            selected_similarity = top1_similarity
            lexical_candidate_count = 0

        selected_row = drug_df.iloc[selected_index]
        confidence = assign_confidence(
            match_type=match_type,
            lexical_candidate_count=lexical_candidate_count,
            selected_similarity=selected_similarity,
            similarity_margin=similarity_margin,
        )

        rows.append(
            {
                "token_id": atc_row["token_id"],
                "concept_code": atc_row["concept_code"],
                "concept_label": atc_row["concept_label"],
                "normalized_concept_label": atc_row["normalized_concept_label"],
                "primekg_drug_id": selected_row["primekg_drug_id"],
                "primekg_drug_name": selected_row["primekg_drug_name"],
                "primekg_source": selected_row["primekg_source"],
                "match_type": match_type,
                "lexical_candidate_count": lexical_candidate_count,
                "selected_similarity": selected_similarity,
                "top1_similarity": top1_similarity,
                "top2_similarity": top2_similarity,
                "similarity_margin": similarity_margin,
                "embedding_top1_primekg_drug_id": drug_df.iloc[top1_index]["primekg_drug_id"],
                "embedding_top1_primekg_drug_name": drug_df.iloc[top1_index]["primekg_drug_name"],
                "embedding_top1_primekg_source": drug_df.iloc[top1_index]["primekg_source"],
                "confidence": confidence,
            }
        )

    result_df = pd.DataFrame(rows)
    confidence_rank = {"high": 0, "medium": 1, "low": 2, "unmapped": 3}
    result_df["confidence_rank"] = result_df["confidence"].map(confidence_rank)
    result_df = result_df.sort_values(
        ["confidence_rank", "match_type", "concept_code"],
        ascending=[True, True, True],
    ).drop(columns=["confidence_rank"])

    high_confidence_df = result_df[result_df["confidence"] == "high"].copy()
    unmapped_df = result_df[result_df["confidence"] != "high"].copy()

    for path in [args.candidates_csv, args.high_confidence_csv, args.unmapped_csv]:
        ensure_parent_dir(path)

    result_df.to_csv(args.candidates_csv, index=False)
    high_confidence_df.to_csv(args.high_confidence_csv, index=False)
    unmapped_df.to_csv(args.unmapped_csv, index=False)

    print(f"Saved full candidate table -> {args.candidates_csv}")
    print(f"Saved high-confidence mappings -> {args.high_confidence_csv}")
    print(f"Saved non-high-confidence / unmapped rows -> {args.unmapped_csv}")
    print("Confidence summary:")
    print(result_df["confidence"].value_counts(dropna=False).to_string())
    print("Match type summary:")
    print(result_df["match_type"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
