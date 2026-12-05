import argparse
import json
import os

import numpy as np
import polars as pl

from evaluation.privacy import privacy_evaluation
from model.local_tokenizer import LocalTokenizer


def get_sequence_column(df):
    if "synthetic_sequence" in df.columns:
        return "synthetic_sequence"
    if "concept_token_ids" in df.columns:
        return "concept_token_ids"
    raise ValueError(f"Expected 'synthetic_sequence' or 'concept_token_ids', got columns: {df.columns}")


def convert_to_structured_format(ehrs, tokenizer, num_first_tokens=6, source="syn"):
    start_visit_token = tokenizer.convert_tokens_to_ids("START_VISIT")
    end_visit_token = tokenizer.convert_tokens_to_ids("END_VISIT")
    end_record_token = tokenizer.convert_tokens_to_ids("END_RECORD")
    death_token = tokenizer.convert_tokens_to_ids("DEATH")

    outputs = []
    for seq in ehrs:
        if source == "syn" and end_record_token not in seq:
            continue

        visit_codes = np.array(seq[num_first_tokens:], dtype=np.int64)
        starts = np.where(visit_codes == start_visit_token)[0]
        ends = np.where((visit_codes == end_visit_token) | (visit_codes == end_record_token))[0]
        has_death = death_token in seq

        visits = []
        for start_idx, end_idx in zip(starts, ends):
            codes = visit_codes[start_idx + 1:end_idx].astype(int).tolist()
            if end_idx == ends[-1] and has_death:
                codes.append(death_token)
            if codes:
                visits.append(codes)
            if visit_codes[end_idx] == end_record_token:
                break

        if visits:
            outputs.append({"visits": visits})

    return outputs


def load_structured_from_parquet(path, tokenizer, source, max_rows=None):
    df = pl.read_parquet(path)
    if max_rows is not None:
        df = df.head(max_rows)
    seq_col = get_sequence_column(df)
    return convert_to_structured_format(
        ehrs=df[seq_col].to_list(),
        tokenizer=tokenizer,
        num_first_tokens=6,
        source=source,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True, type=str)
    parser.add_argument("--log_dir", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--train_path", type=str, default=None)
    parser.add_argument("--test_path", type=str, default=None)
    parser.add_argument("--max_visits", type=int, default=None)
    parser.add_argument("--n_eval_mia", type=int, default=500)
    parser.add_argument("--top_common", type=int, default=100)
    parser.add_argument("--k", type=int, default=1)
    args = parser.parse_args()

    train_path = args.train_path or os.path.join(args.log_dir, "tokenized_sequences", "train.parquet")
    test_path = args.test_path or os.path.join(args.log_dir, "tokenized_sequences", "test.parquet")

    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = LocalTokenizer(os.path.join(args.log_dir, "tokenizer", "vocab.csv"))
    train_data = load_structured_from_parquet(train_path, tokenizer, source="train")
    test_data = load_structured_from_parquet(test_path, tokenizer, source="test")
    candidate_data = load_structured_from_parquet(
        args.data_path,
        tokenizer,
        source="syn",
        max_rows=args.max_visits,
    )

    results = privacy_evaluation(
        train_data=train_data,
        test_data=test_data,
        synthetic_data=candidate_data,
        n_eval_mia=args.n_eval_mia,
        top_common=args.top_common,
        k=args.k,
    )

    summary = {
        "train_records": len(train_data),
        "test_records": len(test_data),
        "candidate_records": len(candidate_data),
        "mia_accuracy": results["MIA"]["Accuracy"],
        "mia_precision": results["MIA"]["Precision"],
        "mia_recall": results["MIA"]["Recall"],
        "mia_f1": results["MIA"]["F1"],
        "mia_median_threshold": results["MIA"]["MedianThreshold"],
        "aia_attack_f1_synthetic_ref": results["AIA"]["Attribute Attack F1 (synthetic ref)"],
        "aia_baseline_f1_test_ref": results["AIA"]["Baseline F1 (test ref)"],
        "top_common": results["AIA"]["TopCommon"],
        "knn": results["AIA"]["kNN"],
    }

    payload = {
        "config": {
            "data_path": args.data_path,
            "log_dir": args.log_dir,
            "train_path": train_path,
            "test_path": test_path,
            "max_visits": args.max_visits,
            "n_eval_mia": args.n_eval_mia,
            "top_common": args.top_common,
            "k": args.k,
        },
        "summary": summary,
        "raw": results,
    }

    out_path = os.path.join(args.output_dir, "evaluation.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    print("Privacy evaluation complete")
    print(f"  Data path: {args.data_path}")
    print(f"  Output dir: {args.output_dir}")
    print(f"  Candidate records: {summary['candidate_records']}")
    print(f"  MIA F1: {summary['mia_f1']:.4f}")
    print(f"  AIA attack F1 (synthetic ref): {summary['aia_attack_f1_synthetic_ref']:.4f}")
    print(f"  AIA baseline F1 (test ref): {summary['aia_baseline_f1_test_ref']:.4f}")


if __name__ == "__main__":
    main()
