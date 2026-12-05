import argparse
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import wandb
from tqdm import tqdm

from model.local_tokenizer import LocalTokenizer
from model.model import ModelArgs, MultimodalTransformer
from model.pretraining import (
    build_autocast_context,
    get_batch_with_context,
    load_tokens_with_context,
    summarize_text_token_lengths,
)
from scripts.utils import load_config

SEED = 1337
SUPPORTED_BASE_MODEL_TYPES = {"multimodal_pretraining", "multimodal_sft"}

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def default_output_dir(pretrain_dir: Path, sft_train_parquet: Path) -> Path:
    return pretrain_dir.parent / f"{pretrain_dir.name}__sft__{sft_train_parquet.stem}"


def save_sft_checkpoint(
    model,
    optim,
    sched,
    epoch,
    tokens_seen,
    output_dir: Path,
    sft_train_parquet: str,
    clinical_context_parquet: str,
    margs: ModelArgs,
    base_ckpt_path: str,
    source_model_type: str,
):
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for f in ckpt_dir.glob("checkpoint_*.pt"):
        f.unlink()

    torch.save(
        {
            "model_type": "multimodal_sft",
            "training_stage": "sft",
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optim.state_dict(),
            "scheduler_state_dict": sched.state_dict(),
            "tokens_seen": tokens_seen,
            "sft_train_parquet": sft_train_parquet,
            "clinical_context_parquet": clinical_context_parquet,
            "max_text_tokens": margs.max_text_tokens,
            "text_prefix_mode": margs.text_prefix_mode,
            "text_encoder_name": margs.text_encoder_name,
            "base_checkpoint_path": base_ckpt_path,
            "source_model_type": source_model_type,
        },
        ckpt_dir / "checkpoint_best.pt",
    )
    print(f"[ckpt] saved SFT epoch {epoch}, tokens_seen {tokens_seen:,}")


def main():
    ap = argparse.ArgumentParser(description="Stage-2 multimodal SFT from a pretrained multimodal checkpoint")
    ap.add_argument(
        "--pretrain_dir",
        required=True,
        help="Experiment directory containing the base multimodal checkpoint and margs.json",
    )
    ap.add_argument(
        "--sft_train_parquet",
        required=True,
        help="SFT-ready train parquet with the original train schema (subject_id, visit_id, concept_token_ids, seq_length)",
    )
    ap.add_argument(
        "--output_dir",
        default=None,
        help="New experiment directory for SFT outputs. Defaults to a sibling directory derived from pretrain_dir and the subset filename.",
    )
    ap.add_argument(
        "--data_log_dir",
        default=None,
        help="Optional override for shared tokenizer/config/embedding root. Defaults to the base checkpoint margs.LOG_DIR.",
    )
    ap.add_argument(
        "--clinical_context_parquet",
        default=None,
        help="Optional override for clinical_context parquet. Defaults to checkpoint metadata, then the standard artifact path.",
    )
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--wandb_log", action="store_true")
    ap.add_argument("--wandb_name", type=str, default=None)
    args = ap.parse_args()

    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1")
    if args.batch_size < 1:
        raise ValueError("--batch_size must be >= 1")

    pretrain_dir = Path(args.pretrain_dir)
    base_ckpt_path = pretrain_dir / "checkpoints" / "checkpoint_best.pt"
    base_margs_path = pretrain_dir / "checkpoints" / "margs.json"
    if not base_ckpt_path.exists():
        raise FileNotFoundError(f"Base checkpoint not found: {base_ckpt_path}")
    if not base_margs_path.exists():
        raise FileNotFoundError(f"Base model args not found: {base_margs_path}")

    base_ckpt = torch.load(base_ckpt_path, map_location="cpu")
    source_model_type = base_ckpt.get("model_type")
    if source_model_type not in SUPPORTED_BASE_MODEL_TYPES:
        raise ValueError(
            f"Unsupported base checkpoint type: {source_model_type}. "
            f"Expected one of {sorted(SUPPORTED_BASE_MODEL_TYPES)}"
        )

    margs = ModelArgs.from_json(str(base_margs_path))
    data_log_dir = Path(args.data_log_dir or margs.LOG_DIR)
    margs.LOG_DIR = str(data_log_dir)
    output_dir = Path(args.output_dir) if args.output_dir else default_output_dir(
        pretrain_dir,
        Path(args.sft_train_parquet),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    margs.to_json(str(ckpt_dir / "margs.json"))

    cfg = load_config(os.path.join(data_log_dir, "config.yaml"))
    tokenizer = LocalTokenizer(str(data_log_dir / "tokenizer" / "vocab.csv"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
        print("CUDA:", torch.cuda.get_device_name())
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model = MultimodalTransformer(margs)
    model.load_state_dict(base_ckpt["model_state_dict"])
    if device.type == "cuda":
        model = model.to(device=device, dtype=torch.bfloat16)
    else:
        model = model.to(device=device)
    model.print_model_params()

    sft_train_path = Path(args.sft_train_parquet)
    val_path = data_log_dir / "tokenized_sequences" / "val.parquet"
    clinical_context_path = str(
        args.clinical_context_parquet
        or base_ckpt.get("clinical_context_parquet")
        or "output/artifacts/note_to_icd10cm/clinical_context-two-step-llm-qwen3-4b.parquet"
    )

    print(f"[SFT] pretrain_dir={pretrain_dir}")
    print(f"[SFT] output_dir={output_dir}")
    print(f"[SFT] data_log_dir={data_log_dir}")
    print(f"[SFT] sft_train_parquet={sft_train_path}")
    print(f"[SFT] val_parquet={val_path}")
    print(f"[SFT] clinical_context_parquet={clinical_context_path}")

    n_ctx = margs.n_ctx
    text_prefix_len = margs.effective_text_prefix_len()
    max_code_len = n_ctx - text_prefix_len
    if max_code_len < 2:
        raise ValueError("n_ctx must be larger than the effective text prefix length + 1")
    print(
        f"[SFT] n_ctx={n_ctx}, max_text_tokens={margs.max_text_tokens}, "
        f"text_prefix_mode={margs.text_prefix_mode}, "
        f"effective_text_prefix_len={text_prefix_len}, "
        f"max_code_len={max_code_len}"
    )
    print(
        "[SFT] sequence composition: "
        + (
            "[ClinicalBERT CLS embedding ; code token embeddings[:-1]] -> predict next code token"
            if margs.text_prefix_mode == "cls"
            else "[ClinicalBERT text token embeddings ; code token embeddings[:-1]] -> predict next code token"
        )
    )

    pad_token_id = tokenizer.pad_token_id
    train_data, train_lengths, train_texts = load_tokens_with_context(
        str(sft_train_path),
        clinical_context_path,
        "SFT Train",
        n_ctx,
        pad_token_id,
    )
    val_data, val_lengths, val_texts = load_tokens_with_context(
        str(val_path),
        clinical_context_path,
        "Val",
        n_ctx,
        pad_token_id,
    )
    summarize_text_token_lengths(
        train_texts,
        model.clinical_tokenizer,
        "SFT Train",
        margs.max_text_tokens,
    )
    summarize_text_token_lengths(
        val_texts,
        model.clinical_tokenizer,
        "Val",
        margs.max_text_tokens,
    )

    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.1,
    )

    num_train_seqs = train_data.size(0)
    avg_seq_len = train_lengths.float().mean().item()
    tokens_per_step = int(args.batch_size * max(1, avg_seq_len - 1))
    steps_per_epoch = max(1, num_train_seqs // args.batch_size)
    target_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, int(0.01 * target_steps))
    print(
        f"[SFT] epochs={args.epochs}, steps_per_epoch={steps_per_epoch:,}, "
        f"target_steps={target_steps:,}"
    )

    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step) / float(warmup_steps)
        progress = (current_step - warmup_steps) / max(1, (target_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda=lr_lambda)

    if args.wandb_log:
        wandb_config = {
            **vars(args),
            **cfg,
            **vars(margs),
            "training_stage": "sft",
            "source_model_type": source_model_type,
            "base_checkpoint_path": str(base_ckpt_path),
        }
        wandb.init(
            project=cfg.get("wandb", {}).get("project", "CLiPS-v3.0"),
            config=wandb_config,
            name=args.wandb_name,
        )

    best_loss = float("inf")
    best_epoch = None
    tokens_seen = 0
    global_step = 0

    print("[SFT] Start")
    pbar = tqdm(total=target_steps, desc="Multimodal SFT", initial=global_step)
    for epoch in range(1, args.epochs + 1):
        model.train()
        if margs.freeze_text_encoder:
            model.clinical_bert.eval()

        train_loss = 0.0
        for _ in range(steps_per_epoch):
            train_x, train_y, code_valid_mask, batch_texts = get_batch_with_context(
                train_data,
                train_lengths,
                train_texts,
                args.batch_size,
                device,
                max_code_len=max_code_len,
            )
            optim.zero_grad(set_to_none=True)
            with build_autocast_context(device):
                outputs = model(
                    code_input_ids=train_x,
                    clinical_texts=batch_texts,
                    code_valid_mask=code_valid_mask,
                )
                loss = torch.nn.functional.cross_entropy(
                    outputs["logits"].reshape(-1, outputs["logits"].size(-1)),
                    train_y.reshape(-1),
                    ignore_index=-100,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                1.0,
            )
            optim.step()
            sched.step()

            global_step += 1
            tokens_seen += tokens_per_step
            train_loss += loss.item()
            pbar.update(1)

        train_loss /= max(1, steps_per_epoch)

        model.eval()
        if margs.freeze_text_encoder:
            model.clinical_bert.eval()
        val_loss = 0.0
        val_steps = max(1, val_data.size(0) // args.batch_size)
        with torch.no_grad():
            for _ in range(val_steps):
                val_x, val_y, val_code_valid_mask, val_text_batch = get_batch_with_context(
                    val_data,
                    val_lengths,
                    val_texts,
                    args.batch_size,
                    device,
                    max_code_len=max_code_len,
                )
                with build_autocast_context(device):
                    outputs = model(
                        code_input_ids=val_x,
                        clinical_texts=val_text_batch,
                        code_valid_mask=val_code_valid_mask,
                    )
                    loss = torch.nn.functional.cross_entropy(
                        outputs["logits"].reshape(-1, outputs["logits"].size(-1)),
                        val_y.reshape(-1),
                        ignore_index=-100,
                    )
                val_loss += loss.item()
        val_loss /= val_steps

        if args.wandb_log:
            wandb.log(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "tokens_seen": tokens_seen,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "lr": optim.param_groups[0]["lr"],
                }
            )

        print(
            f"[SFT] Epoch {epoch}/{args.epochs}: "
            f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
            f"lr={optim.param_groups[0]['lr']:.6g}"
        )

        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_epoch = epoch
            save_sft_checkpoint(
                model=model,
                optim=optim,
                sched=sched,
                epoch=epoch,
                tokens_seen=tokens_seen,
                output_dir=output_dir,
                sft_train_parquet=str(sft_train_path),
                clinical_context_parquet=clinical_context_path,
                margs=margs,
                base_ckpt_path=str(base_ckpt_path),
                source_model_type=source_model_type,
            )

    pbar.close()
    print(
        f"[SFT Done] best_epoch={best_epoch}, best_val_loss={best_loss:.4f}, "
        f"steps={global_step:,}, tokens_seen≈{tokens_seen:,}"
    )


if __name__ == "__main__":
    main()
