"""
Generation for multimodal checkpoints.

This supports both:
- multimodal pretraining checkpoints
- multimodal SFT checkpoints

The generation process is the same:
- clinical_context text is used as the multimodal prefix
- the first demographic prefix tokens from the real test row seed decoding
- the model autoregressively generates a synthetic future trajectory
"""

from __future__ import annotations

import argparse
import json
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import polars as pl
import torch
from tqdm import tqdm

from model.local_tokenizer import LocalTokenizer
from model.model import ModelArgs, MultimodalTransformer

SEED = 1337
SUPPORTED_MODEL_TYPES = {"multimodal_pretraining", "multimodal_sft"}

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def build_autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def infer_training_stage(ckpt: dict) -> str:
    if ckpt.get("training_stage"):
        return str(ckpt["training_stage"])
    if ckpt.get("model_type") == "multimodal_pretraining":
        return "pretrain"
    if ckpt.get("model_type") == "multimodal_sft":
        return "sft"
    return "unknown"


def load_hard_demo_conflict_token_ids(
    path: Path,
    tokenizer: LocalTokenizer,
) -> dict[str, list[int]]:
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)

    conflict_token_ids: dict[str, list[int]] = {}
    for demo_code, clinical_codes in raw.items():
        token_ids = sorted(
            {
                token_id
                for clinical_code in clinical_codes
                if (token_id := tokenizer.convert_tokens_to_ids(clinical_code)) is not None
                and (
                    tokenizer.is_diagnosis_token(token_id)
                    or tokenizer.is_procedure_token(token_id)
                )
            }
        )
        conflict_token_ids[demo_code] = token_ids
    return conflict_token_ids


def build_blocked_clinical_token_tensor(
    seed_ids: torch.Tensor,
    tokenizer: LocalTokenizer,
    hard_demo_conflict_token_ids: dict[str, list[int]],
    device: torch.device,
) -> torch.Tensor | None:
    age_code, sex_code = tokenizer.extract_age_sex_from_prefix_token_ids(
        seed_ids.squeeze(0),
        prefix_len=seed_ids.size(1),
    )

    blocked_token_ids: set[int] = set()
    if age_code is not None:
        blocked_token_ids.update(hard_demo_conflict_token_ids.get(age_code, []))
    if sex_code is not None:
        blocked_token_ids.update(hard_demo_conflict_token_ids.get(sex_code, []))

    if not blocked_token_ids:
        return None
    return torch.tensor(sorted(blocked_token_ids), dtype=torch.long, device=device)


def main():
    ap = argparse.ArgumentParser(description="Generate from a multimodal checkpoint")
    ap.add_argument(
        "--experiment_dir",
        required=True,
        help="Experiment directory containing checkpoints/checkpoint_best.pt and checkpoints/margs.json",
    )
    ap.add_argument(
        "--checkpoint_name",
        default="checkpoint_best.pt",
        help="Checkpoint filename inside <experiment_dir>/checkpoints/",
    )
    ap.add_argument(
        "--data_log_dir",
        default=None,
        help="Optional override for shared data root. Defaults to margs.LOG_DIR.",
    )
    ap.add_argument(
        "--clinical_context_parquet",
        default=None,
        help="Optional override for clinical context parquet. Defaults to checkpoint metadata, then the standard artifact path.",
    )
    ap.add_argument("--top_p", type=float, default=0.98)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max_visits", type=int, default=None)
    ap.add_argument(
        "--admission_ids_parquet",
        default=None,
        help=(
            "Optional parquet of subject_id/visit_id to generate for, in its own "
            "row order. The default path joins the test split to the clinical "
            "contexts and takes the first --max_visits rows, and a polars inner "
            "join does not guarantee row order, so two runs can pick different "
            "admissions. Pass a list to reproduce an existing cohort exactly."
        ),
    )
    ap.add_argument("--quick_test", action="store_true", default=False)
    ap.add_argument(
        "--demographic_prefix_len",
        type=int,
        default=6,
        help="Number of leading code tokens used to seed generation",
    )
    ap.add_argument(
        "--use_hard_demo_dx_constraints",
        action="store_true",
        help="Mask hard age/sex-incompatible diagnosis/procedure tokens during decoding.",
    )
    ap.add_argument(
        "--diag_conflicts_hard_path",
        default=None,
        help="Optional override for diag_conflicts_hard.json. Defaults to DATA_LOG_DIR/tokenizer/diag_conflicts_hard.json.",
    )
    args = ap.parse_args()

    experiment_dir = Path(args.experiment_dir)
    ckpt_path = experiment_dir / "checkpoints" / args.checkpoint_name
    margs_path = experiment_dir / "checkpoints" / "margs.json"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not margs_path.exists():
        raise FileNotFoundError(f"Model args not found: {margs_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
        print("CUDA:", torch.cuda.get_device_name())
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    margs = ModelArgs.from_json(str(margs_path))
    data_log_dir = Path(args.data_log_dir or margs.LOG_DIR)
    tokenizer = LocalTokenizer(str(data_log_dir / "tokenizer" / "vocab.csv"))
    hard_demo_conflict_token_ids = None
    hard_demo_conflicts_path = None
    if args.use_hard_demo_dx_constraints:
        hard_demo_conflicts_path = Path(
            args.diag_conflicts_hard_path
            or data_log_dir / "tokenizer" / "diag_conflicts_hard.json"
        )
        if not hard_demo_conflicts_path.exists():
            raise FileNotFoundError(
                f"Hard demographic clinical-code conflicts not found: {hard_demo_conflicts_path}"
            )
        hard_demo_conflict_token_ids = load_hard_demo_conflict_token_ids(
            hard_demo_conflicts_path,
            tokenizer,
        )

    ckpt = torch.load(ckpt_path, map_location="cpu")
    model_type = ckpt.get("model_type")
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"Checkpoint at {ckpt_path} is not a supported multimodal checkpoint "
            f"(model_type={model_type})"
        )
    training_stage = infer_training_stage(ckpt)

    model = MultimodalTransformer(margs)
    model.load_state_dict(ckpt["model_state_dict"])
    if device.type == "cuda":
        model = model.to(device=device, dtype=torch.bfloat16)
    else:
        model = model.to(device=device)
    model.eval()

    test_path = data_log_dir / "tokenized_sequences" / "test.parquet"
    cc_path = Path(
        args.clinical_context_parquet
        or ckpt.get("clinical_context_parquet")
        or "output/artifacts/note_to_icd10cm/clinical_context-two-step-llm-qwen3-4b.parquet"
    )
    print(f"[Multimodal generate] stage={training_stage}, model_type={model_type}")
    print(f"[Multimodal generate] experiment_dir={experiment_dir}")
    print(f"[Multimodal generate] checkpoint={ckpt_path}")
    print(f"[Multimodal generate] data_log_dir={data_log_dir}")
    print(f"[Multimodal generate] test_path={test_path}")
    print(f"[Multimodal generate] clinical_context_parquet={cc_path}")
    print(
        f"[Multimodal generate] hard demo clinical-code constraints="
        f"{'on' if args.use_hard_demo_dx_constraints else 'off'}"
    )
    if args.use_hard_demo_dx_constraints:
        print(
            f"[Multimodal generate] diag_conflicts_hard_path="
            f"{hard_demo_conflicts_path}"
        )

    df_test = pl.read_parquet(test_path)
    df_cc = (
        pl.read_parquet(cc_path)
        .select(["subject_id", "visit_id", "clinical_context"])
        .unique(subset=["subject_id", "visit_id"], keep="first")
    )
    df = df_test.join(df_cc, on=["subject_id", "visit_id"], how="inner")

    if args.admission_ids_parquet:
        wanted = (
            pl.read_parquet(args.admission_ids_parquet)
            .select(["subject_id", "visit_id"])
            .unique(subset=["subject_id", "visit_id"], keep="first")
            .with_row_index("_requested_order")
        )
        df = (
            wanted.join(df, on=["subject_id", "visit_id"], how="inner")
            .sort("_requested_order")
            .drop("_requested_order")
        )
        missing = wanted.height - df.height
        print(
            f"[Test Dataset] admission list: {wanted.height} requested, "
            f"{df.height} matched, {missing} absent from the test split or contexts"
        )
    if args.quick_test:
        df = df[: max(1, len(df) // 1000)]
    if args.max_visits is not None:
        df = df[: args.max_visits]
    print(f"[Test Dataset] {len(df)} visit-level sequences with clinical context")

    synthetic_dir = experiment_dir / f"synthetic_data_multimodal_topp_{args.top_p}_temperature_{args.temperature}"
    synthetic_dir.mkdir(parents=True, exist_ok=True)
    synthetic_path = synthetic_dir / "synthetic_data.parquet"

    if synthetic_path.exists():
        existing_df = pl.read_parquet(synthetic_path)
        done_keys = set(zip(existing_df["subject_id"].to_list(), existing_df["visit_id"].to_list()))
        print(f"[Resume] Found existing synthetic data with {len(done_keys)} completed visits")
    else:
        existing_df = None
        done_keys = set()

    col_subject = df.get_column_index("subject_id")
    col_visit = df.get_column_index("visit_id")
    col_tokens = df.get_column_index("concept_token_ids")
    col_text = df.get_column_index("clinical_context")

    gen_rows: list[dict[str, object]] = []
    decoded_rows: list[str] = []

    with torch.no_grad(), build_autocast_context(device):
        for idx, row in enumerate(tqdm(df.iter_rows(), total=len(df), desc="Generating (multimodal)")):
            subject_id = row[col_subject]
            visit_id = row[col_visit]
            if (subject_id, visit_id) in done_keys:
                continue

            concept_ids = torch.tensor(row[col_tokens], dtype=torch.long, device=device).unsqueeze(0)
            clinical_text = row[col_text]
            seed_ids = concept_ids[:, : args.demographic_prefix_len]
            blocked_clinical_ids = None
            if hard_demo_conflict_token_ids is not None:
                blocked_clinical_ids = build_blocked_clinical_token_tensor(
                    seed_ids=seed_ids,
                    tokenizer=tokenizer,
                    hard_demo_conflict_token_ids=hard_demo_conflict_token_ids,
                    device=device,
                )
            generation_constraints = (
                [blocked_clinical_ids]
                if hard_demo_conflict_token_ids is not None
                else None
            )

            gen_seq = model.generate(
                seed_ids,
                clinical_texts=[clinical_text],
                max_length=margs.n_ctx - margs.effective_text_prefix_len(),
                temperature=args.temperature,
                top_p=args.top_p,
                end_token_id=tokenizer.eos_token_id,
                tokenizer=tokenizer,
                blocked_diagnosis_token_ids=generation_constraints,
            ).squeeze(0).tolist()

            gen_rows.append(
                {
                    "subject_id": subject_id,
                    "visit_id": visit_id,
                    "synthetic_sequence": gen_seq,
                }
            )
            done_keys.add((subject_id, visit_id))

            if idx < 10:
                decoded_rows.append(f"{subject_id} (visit {visit_id}):\n")
                decoded_rows.append(f"clinical note:\n{clinical_text[:300]}...\n")
                decoded_rows.append(f"ground truth:\n{tokenizer.decode(concept_ids.squeeze(0).tolist())}\n")
                decoded_rows.append(f"generated:\n{tokenizer.decode(gen_seq)}\n")

            if len(gen_rows) >= 100:
                new_df = pl.DataFrame(gen_rows)
                existing_df = pl.concat([existing_df, new_df]) if existing_df is not None else new_df
                existing_df.write_parquet(synthetic_path)
                print(f"[Saved] {len(existing_df)} sequences so far.")
                gen_rows = []

    if gen_rows:
        new_df = pl.DataFrame(gen_rows)
        existing_df = pl.concat([existing_df, new_df]) if existing_df is not None else new_df
        existing_df.write_parquet(synthetic_path)
        print(f"[Final Save] Written {len(existing_df)} sequences total.")

    if decoded_rows:
        with open(synthetic_dir / "generated_sequences.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(decoded_rows) + "\n")

    print("[Done]")
    print(f"  Output dir: {synthetic_dir}")
    print(f"  Synthetic parquet: {synthetic_path}")


if __name__ == "__main__":
    main()
