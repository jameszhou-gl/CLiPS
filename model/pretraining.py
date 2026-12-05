import argparse
import math
import os
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import polars as pl
import torch
import wandb
from tqdm import tqdm

from model.local_tokenizer import LocalTokenizer
from model.model import ModelArgs, MultimodalTransformer
from scripts.utils import load_config

SEED = 1337
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def load_tokens_with_context(
    parquet_path: str,
    clinical_context_path: str,
    split_name: str,
    max_seq_len: int,
    pad_token_id: int,
):
    """Join visit trajectories with clinical_context on subject_id + visit_id."""
    seq_df = pl.read_parquet(parquet_path)
    context_df_raw = pl.read_parquet(clinical_context_path).select(
        ["subject_id", "visit_id", "clinical_context"]
    )
    context_df = context_df_raw.unique(subset=["subject_id", "visit_id"], keep="first")

    n_context_dupes = context_df_raw.height - context_df.height
    if n_context_dupes > 0:
        print(f"[{split_name}] dropped {n_context_dupes:,} duplicate clinical_context rows")

    n_structured = seq_df.height
    joined = seq_df.join(context_df, on=["subject_id", "visit_id"], how="left")
    n_missing_context = joined.filter(pl.col("clinical_context").is_null()).height
    if n_missing_context > 0:
        print(
            f"[{split_name}] dropping {n_missing_context:,}/{n_structured:,} rows "
            "with no matching clinical_context"
        )
    joined = joined.filter(pl.col("clinical_context").is_not_null())

    sequences = joined["concept_token_ids"].to_list()
    lengths = torch.tensor(
        joined["seq_length"].to_list(), dtype=torch.long
    ).clamp(max=max_seq_len)
    texts = joined["clinical_context"].to_list()

    padded = torch.full((len(sequences), max_seq_len), pad_token_id, dtype=torch.long)
    for idx, seq in enumerate(sequences):
        seq_len = lengths[idx].item()
        padded[idx, :seq_len] = torch.tensor(seq[:seq_len], dtype=torch.long)

    total_tokens = lengths.sum().item()
    print(
        f"[{split_name}] {len(sequences):,}/{n_structured:,} multimodal sequences, "
        f"{total_tokens:,} code tokens (avg {total_tokens / max(1, len(sequences)):.0f})"
    )
    return padded, lengths, texts


def summarize_text_token_lengths(
    texts: list[str],
    tokenizer,
    split_name: str,
    max_text_tokens: int,
    batch_size: int = 1024,
):
    """Print raw ClinicalBERT token-length stats before truncation.

    Lengths are counted after tokenization but excluding special tokens, since
    those are dropped before the text prefix is concatenated with code tokens.
    """
    lengths: list[int] = []
    n_exceed = 0

    for start_idx in range(0, len(texts), batch_size):
        batch_texts = texts[start_idx:start_idx + batch_size]
        encoded = tokenizer(
            batch_texts,
            padding=False,
            truncation=False,
            return_attention_mask=False,
            return_special_tokens_mask=True,
        )
        for special_mask in encoded["special_tokens_mask"]:
            token_len = sum(1 for is_special in special_mask if not is_special)
            lengths.append(token_len)
            if token_len > max_text_tokens:
                n_exceed += 1

    if not lengths:
        print(f"[{split_name}] no clinical texts available for token-length summary")
        return

    arr = np.array(lengths, dtype=np.int32)
    exceed_rate = n_exceed / len(lengths)
    print(
        f"[{split_name}] ClinicalBERT text-token lengths (excluding special tokens): "
        f"min={arr.min()}, p10={np.quantile(arr, 0.10):.0f}, "
        f"median={np.median(arr):.0f}, mean={arr.mean():.2f}, "
        f"p90={np.quantile(arr, 0.90):.0f}, p95={np.quantile(arr, 0.95):.0f}, "
        f"max={arr.max()}"
    )
    print(
        f"[{split_name}] text token length > {max_text_tokens}: "
        f"{n_exceed:,}/{len(lengths):,} visits ({exceed_rate:.2%})"
    )


def get_batch_with_context(
    data: torch.Tensor,
    lengths: torch.Tensor,
    texts: list[str],
    batch_size: int,
    device: torch.device,
    max_code_len: int | None = None,
):
    """Sample a batch of code sequences paired with text context."""
    n_rows = data.size(0)
    idx = torch.randint(0, n_rows, (batch_size,))
    lens = lengths[idx]
    max_len = lens.max().item()

    if max_code_len is not None:
        max_len = min(max_len, max_code_len)
        lens = lens.clamp(max=max_code_len)

    seqs = data[idx, :max_len]
    x = seqs[:, :-1]
    y = seqs[:, 1:].clone()

    valid = torch.arange(y.size(1)).unsqueeze(0) < (lens.unsqueeze(1) - 1)
    y[~valid] = -100

    batch_texts = [texts[i.item()] for i in idx]
    return x.to(device), y.to(device), valid.to(device), batch_texts


def save_checkpoint(model, optim, sched, epoch, tokens_seen, log_dir, args):
    ckpt_dir = Path(log_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for f in ckpt_dir.glob("checkpoint_*.pt"):
        f.unlink()
    torch.save(
        {
            "model_type": "multimodal_pretraining",
            "training_stage": "pretrain",
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optim.state_dict(),
            "scheduler_state_dict": sched.state_dict(),
            "tokens_seen": tokens_seen,
            "clinical_context_parquet": args.clinical_context_parquet,
            "max_text_tokens": args.max_text_tokens,
            "text_prefix_mode": args.text_prefix_mode,
            "text_encoder_name": args.text_encoder_name,
        },
        ckpt_dir / "checkpoint_best.pt",
    )
    print(f"[ckpt] saved epoch {epoch}, tokens_seen {tokens_seen:,}")


def build_autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def main():
    ap = argparse.ArgumentParser(description="CLiPS multimodal pretraining")
    ap.add_argument("--LOG_DIR", type=str, required=True)
    ap.add_argument(
        "--DATA_LOG_DIR",
        type=str,
        default=None,
        help="Optional shared data/model root for config, tokenizer, tokenized_sequences, and knowledge embeddings. Defaults to LOG_DIR.",
    )
    ap.add_argument(
        "--clinical_context_parquet",
        type=str,
        default="output/artifacts/note_to_icd10cm/clinical_context-two-step-llm-qwen3-4b.parquet",
        help="Processed clinical_context parquet joined on subject_id + visit_id",
    )
    ap.add_argument("--n_embd", type=int, default=384)
    ap.add_argument("--n_layers", type=int, default=6)
    ap.add_argument("--hidden_dim", type=int, default=1024)
    ap.add_argument("--num_attention_heads", type=int, default=6)
    ap.add_argument("--num_key_value_heads", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument(
        "--target_tokens",
        type=float,
        default=None,
        help="Total training tokens budget. Defaults to the old 200-epoch schedule.",
    )
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--wandb_log", action="store_true")
    ap.add_argument("--wandb_name", type=str, default=None)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--use_hierarchy_embd", action="store_true")
    ap.add_argument("--use_semantic_embd", action="store_true")
    ap.add_argument(
        "--disable_semantic_embd",
        action="store_true",
        help="Force semantic code embeddings off even when config.yaml enables them.",
    )
    ap.add_argument("--n_embd_factor", type=int, default=None)
    ap.add_argument(
        "--text_encoder_name",
        type=str,
        default=None,
        help="Text encoder used to build the multimodal prefix",
    )
    ap.add_argument(
        "--max_text_tokens",
        type=int,
        default=128,
        help=(
            "Maximum ClinicalBERT tokenizer length. In tokens prefix mode this "
            "also controls the maximum text prefix length."
        ),
    )
    ap.add_argument(
        "--text_prefix_mode",
        choices=["tokens", "cls"],
        default="tokens",
        help="Use valid ClinicalBERT token states as the prefix, or only the mapped CLS state.",
    )
    ap.add_argument(
        "--unfreeze_text_encoder",
        action="store_true",
        help="Train ClinicalBERT instead of freezing it",
    )
    ap.add_argument("--text_adapter_hidden_factor", type=int, default=2)
    ap.add_argument("--text_adapter_dropout", type=float, default=0.1)
    args = ap.parse_args()

    if args.max_text_tokens < 1:
        raise ValueError("--max_text_tokens must be positive")
    if args.use_semantic_embd and args.disable_semantic_embd:
        raise ValueError("--use_semantic_embd and --disable_semantic_embd are mutually exclusive")

    data_log_dir = args.DATA_LOG_DIR or args.LOG_DIR
    output_log_dir = args.LOG_DIR

    cfg = load_config(os.path.join(data_log_dir, "config.yaml"))
    seq_cfg = cfg.get("sequence", {})
    tokenizer = LocalTokenizer(os.path.join(data_log_dir, "tokenizer", "vocab.csv"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
        print("CUDA:", torch.cuda.get_device_name())
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    margs = ModelArgs(LOG_DIR=data_log_dir)
    margs.n_embd = args.n_embd
    margs.n_embd_factor = args.n_embd_factor
    margs.n_layers = args.n_layers
    margs.hidden_dim = args.hidden_dim
    margs.num_attention_heads = args.num_attention_heads
    margs.num_key_value_heads = args.num_key_value_heads
    margs.drop_out = args.dropout
    margs.n_ctx = int(seq_cfg.get("max_seq_length", 2048))
    margs.vocab_size = tokenizer.vocab_size
    margs.use_hierarchy_embd = (
        cfg["aux_embeddings"]["hierarchy"]["enabled"] or args.use_hierarchy_embd
    )
    margs.hierarchy_dim = cfg["aux_embeddings"]["hierarchy"]["dim"]
    use_semantic_embd = cfg["aux_embeddings"]["semantic"]["enabled"] or args.use_semantic_embd
    if args.disable_semantic_embd:
        use_semantic_embd = False
    margs.use_semantic_embd = use_semantic_embd
    margs.semantic_dim = cfg["aux_embeddings"]["semantic"]["dim"]
    margs.use_clinical_text = True
    margs.text_encoder_name = (
        args.text_encoder_name
        or cfg.get("aux_embeddings", {}).get("semantic", {}).get("model")
        or "emilyalsentzer/Bio_ClinicalBERT"
    )
    margs.max_text_tokens = args.max_text_tokens
    margs.text_prefix_mode = args.text_prefix_mode
    margs.freeze_text_encoder = not args.unfreeze_text_encoder
    margs.text_adapter_hidden_factor = args.text_adapter_hidden_factor
    margs.text_adapter_dropout = args.text_adapter_dropout
    if tokenizer.pad_token_id is not None:
        margs.pad_token_id = tokenizer.pad_token_id
    if tokenizer.bos_token_id is not None:
        margs.bos_token_id = tokenizer.bos_token_id
    if tokenizer.eos_token_id is not None:
        margs.eos_token_id = tokenizer.eos_token_id

    margs_path = os.path.join(output_log_dir, "checkpoints", "margs.json")
    os.makedirs(os.path.dirname(margs_path), exist_ok=True)
    margs.to_json(margs_path)

    if args.wandb_log:
        wandb_config = {**vars(args), **cfg, **vars(margs)}
        wandb.init(
            project=cfg.get("wandb", {}).get("project", "CLiPS-v3.0"),
            config=wandb_config,
            name=args.wandb_name,
        )

    model = MultimodalTransformer(margs)
    if device.type == "cuda":
        model = model.to(device=device, dtype=torch.bfloat16)
    else:
        model = model.to(device=device)
    model.print_model_params()

    n_ctx = margs.n_ctx
    text_prefix_len = margs.effective_text_prefix_len()
    max_code_len = n_ctx - text_prefix_len
    if max_code_len < 2:
        raise ValueError("n_ctx must be larger than the effective text prefix length + 1")
    print(
        f"[Pretrain] n_ctx={n_ctx}, max_text_tokens={args.max_text_tokens}, "
        f"text_prefix_mode={args.text_prefix_mode}, "
        f"use_semantic_embd={margs.use_semantic_embd}, "
        f"effective_text_prefix_len={text_prefix_len}, "
        f"max_code_len={max_code_len}"
    )
    print(f"[Pretrain] data_log_dir={data_log_dir}")
    print(f"[Pretrain] output_log_dir={output_log_dir}")
    print(
        "[Pretrain] sequence composition: "
        + (
            "[ClinicalBERT CLS embedding ; code token embeddings[:-1]] -> predict next code token"
            if args.text_prefix_mode == "cls"
            else "[ClinicalBERT text token embeddings ; code token embeddings[:-1]] -> predict next code token"
        )
    )

    train_path = os.path.join(data_log_dir, "tokenized_sequences", "train.parquet")
    val_path = os.path.join(data_log_dir, "tokenized_sequences", "val.parquet")
    pad_token_id = tokenizer.pad_token_id
    train_data, train_lengths, train_texts = load_tokens_with_context(
        train_path, args.clinical_context_parquet, "Train", n_ctx, pad_token_id
    )
    val_data, val_lengths, val_texts = load_tokens_with_context(
        val_path, args.clinical_context_parquet, "Val", n_ctx, pad_token_id
    )
    summarize_text_token_lengths(
        train_texts,
        model.clinical_tokenizer,
        "Train",
        args.max_text_tokens,
    )
    summarize_text_token_lengths(
        val_texts,
        model.clinical_tokenizer,
        "Val",
        args.max_text_tokens,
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
    if args.target_tokens:
        target_steps = int(math.ceil(float(args.target_tokens) / tokens_per_step))
        print(f"[Pretrain] Using target tokens: {args.target_tokens:,}")
    else:
        target_steps = int(math.ceil(200 * steps_per_epoch))
        print("[Pretrain] Using 200 epochs to set target steps")
    print(f"[Pretrain] target_steps: {target_steps:,}")
    warmup_steps = max(1, int(0.01 * target_steps))

    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step) / float(warmup_steps)
        progress = (current_step - warmup_steps) / max(1, (target_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    epochs_done = 0
    best_loss = float("inf")
    global_step = 0
    tokens_seen = 0
    epochs_no_improve = 0
    ckpt_path = os.path.join(output_log_dir, "checkpoints", "checkpoint_best.pt")
    resumed_ckpt = None
    if os.path.exists(ckpt_path):
        resumed_ckpt = torch.load(ckpt_path, map_location=device)
        if resumed_ckpt.get("model_type") == "multimodal_pretraining":
            model.load_state_dict(resumed_ckpt["model_state_dict"])
            optim.load_state_dict(resumed_ckpt["optimizer_state_dict"])
            epochs_done = resumed_ckpt["epoch"]
            tokens_seen = resumed_ckpt["tokens_seen"]
            global_step = epochs_done * steps_per_epoch
            print(
                f"[ckpt] resumed from {ckpt_path}, epoch {epochs_done}, "
                f"step {global_step:,}, tokens_seen {tokens_seen:,}"
            )
        else:
            print(f"[ckpt] existing checkpoint at {ckpt_path} is not multimodal; starting fresh")
            resumed_ckpt = None

    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lr_lambda=lr_lambda, last_epoch=global_step - 1
    )
    sched._step_count = global_step
    sched._last_lr = [lr_lambda(max(global_step - 1, 0)) * pg["lr"] for pg in optim.param_groups]
    if resumed_ckpt is not None and "scheduler_state_dict" in resumed_ckpt:
        sched.load_state_dict(resumed_ckpt["scheduler_state_dict"])
    del resumed_ckpt

    print("[Pretrain] Start")
    pbar = tqdm(total=target_steps, desc="Multimodal pretraining", initial=global_step)
    while global_step < target_steps:
        model.train()
        if margs.freeze_text_encoder:
            model.clinical_bert.eval()

        train_loss = 0.0
        steps_this_epoch = min(steps_per_epoch, target_steps - global_step)
        for _ in range(steps_this_epoch):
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

            if global_step >= target_steps:
                break

        epochs_done += 1
        train_loss /= max(1, steps_this_epoch)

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
                    "epoch_float": epochs_done - 1 + steps_this_epoch / steps_per_epoch,
                    "global_step": global_step,
                    "tokens_seen": tokens_seen,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "lr": optim.param_groups[0]["lr"],
                }
            )

        improved = val_loss < best_loss - 1e-6
        if improved:
            best_loss = val_loss
            epochs_no_improve = 0
            print(f"[Pretrain] Val loss improved to {val_loss:.4f}")
            save_checkpoint(model, optim, sched, epochs_done, tokens_seen, output_log_dir, args)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(
                    f"Early stopping: no val improvement for {args.patience} epochs "
                    f"(best val loss={best_loss:.4f} at step {global_step}/{target_steps})"
                )
                break

    pbar.close()
    print(f"[Done] steps={global_step}/{target_steps} tokens_seen≈{tokens_seen:,}")


if __name__ == "__main__":
    main()
