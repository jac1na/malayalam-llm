"""
Training script for the Malayalam Decoder Chatbot.
Uses SentenceTransformer to encode question context,
then conditions the decoder on that semantic vector.

Usage:
  python train.py --data data.json --epochs 100 --patience 10 --batch_size 16
"""

import argparse
import math
import warnings
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sentence_transformers import SentenceTransformer

from tokenizer import MalayalamTokenizer
from dataset import build_dataloaders, load_json_dataset
from model import MalayalamDecoder

# Suppress the harmless Python 3.12 / Windows multiprocess cleanup warning
warnings.filterwarnings("ignore", message=".*_recursion_count.*")
warnings.filterwarnings("ignore", category=UserWarning, module="multiprocess")


# ─────────────────────────────────────────────
#  Training step
# ─────────────────────────────────────────────
def train_one_epoch(
    model: MalayalamDecoder,
    loader,
    optimizer,
    scheduler,
    sent_model: SentenceTransformer,
    device: torch.device,
    grad_clip: float = 1.0,
) -> float:
    model.train()
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss(reduction="none")

    for batch in loader:
        input_ids  = batch["input_ids"].to(device)
        target_ids = batch["target_ids"].to(device)
        loss_mask  = batch["loss_mask"].to(device)
        questions  = batch["questions"]

        # .clone() exits SentenceTransformer's inference_mode so autograd can track
        with torch.no_grad():
            ctx_embeds = sent_model.encode(
                questions,
                convert_to_tensor=True,
                device=device,
                show_progress_bar=False,
            ).clone()

        logits = model(input_ids, ctx_embeds)   # (B, S, vocab)

        B, S, V = logits.shape
        loss = criterion(
            logits.reshape(B * S, V),
            target_ids.reshape(B * S),
        ).reshape(B, S)

        masked_loss = (loss * loss_mask).sum() / (loss_mask.sum() + 1e-9)

        optimizer.zero_grad()
        masked_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += masked_loss.item()

    scheduler.step()
    return total_loss / len(loader)


# ─────────────────────────────────────────────
#  Validation step
# ─────────────────────────────────────────────
@torch.no_grad()
def evaluate(
    model: MalayalamDecoder,
    loader,
    sent_model: SentenceTransformer,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss(reduction="none")

    for batch in loader:
        input_ids  = batch["input_ids"].to(device)
        target_ids = batch["target_ids"].to(device)
        loss_mask  = batch["loss_mask"].to(device)
        questions  = batch["questions"]

        ctx_embeds = sent_model.encode(
            questions,
            convert_to_tensor=True,
            device=device,
            show_progress_bar=False,
        ).clone()

        logits = model(input_ids, ctx_embeds)
        B, S, V = logits.shape
        loss = criterion(
            logits.reshape(B * S, V),
            target_ids.reshape(B * S),
        ).reshape(B, S)

        masked_loss = (loss * loss_mask).sum() / (loss_mask.sum() + 1e-9)
        total_loss += masked_loss.item()

    return total_loss / len(loader)


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Train Malayalam Chatbot")
    parser.add_argument("--data",        type=str,   required=True)
    parser.add_argument("--output_dir",  type=str,   default="checkpoints")
    parser.add_argument("--epochs",      type=int,   default=100,
                        help="Max training epochs (early stopping may end sooner)")
    parser.add_argument("--patience",    type=int,   default=10,
                        help="Stop if val loss doesn't improve for this many epochs")
    parser.add_argument("--batch_size",  type=int,   default=16)
    parser.add_argument("--lr",          type=float, default=3e-4)
    parser.add_argument("--max_len",     type=int,   default=256)
    parser.add_argument("--d_model",     type=int,   default=256)
    parser.add_argument("--num_heads",   type=int,   default=8)
    parser.add_argument("--num_layers",  type=int,   default=4)
    parser.add_argument("--d_ff",        type=int,   default=512)
    parser.add_argument("--dropout",     type=float, default=0.1)
    parser.add_argument("--sent_model",  type=str,
                        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Device: {device}")

    # ── SentenceTransformer ───────────────────
    print(f"[Train] Loading SentenceTransformer: {args.sent_model}")
    sent_model = SentenceTransformer(args.sent_model, device=str(device))
    embed_dim  = sent_model.get_sentence_embedding_dimension()
    print(f"[Train] Embedding dim: {embed_dim}")

    # ── Tokenizer ─────────────────────────────
    raw_data  = load_json_dataset(args.data)
    tokenizer = MalayalamTokenizer()
    all_texts = [item["question"] + " " + item["answer"] for item in raw_data]
    tokenizer.build_vocab(all_texts, min_freq=1)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    tokenizer.save(f"{args.output_dir}/tokenizer.json")

    # ── DataLoaders ───────────────────────────
    train_loader, val_loader = build_dataloaders(
        args.data, tokenizer,
        batch_size=args.batch_size,
        max_len=args.max_len,
    )

    # ── Model ─────────────────────────────────
    model = MalayalamDecoder(
        vocab_size  = tokenizer.vocab_size,
        d_model     = args.d_model,
        num_heads   = args.num_heads,
        num_layers  = args.num_layers,
        d_ff        = args.d_ff,
        max_len     = args.max_len,
        dropout     = args.dropout,
        embed_dim   = embed_dim,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Train] Model parameters: {total_params:,}")

    # ── Optimiser & Scheduler ─────────────────
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    # ── Training loop with early stopping ─────
    best_val_loss    = float("inf")
    patience_counter = 0
    best_epoch       = 0

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, sent_model, device
        )
        val_loss = evaluate(model, val_loader, sent_model, device)

        improved = val_loss < best_val_loss
        marker   = " ✓" if improved else f" (no improvement {patience_counter + 1}/{args.patience})"

        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"Train: {train_loss:.4f} | "
            f"Val: {val_loss:.4f} | "
            f"PPL: {math.exp(val_loss):.1f}"
            f"{marker}"
        )

        if improved:
            best_val_loss    = val_loss
            best_epoch       = epoch
            patience_counter = 0
            torch.save(
                {
                    "epoch":           epoch,
                    "model_state":     model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "val_loss":        val_loss,
                    "args":            vars(args),
                },
                f"{args.output_dir}/best_model.pt",
            )
            print(f"         → Saved best_model.pt")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\n  ⚑  Early stopping at epoch {epoch}.")
                print(f"     Best: epoch {best_epoch}, val_loss {best_val_loss:.4f}, "
                      f"PPL {math.exp(best_val_loss):.1f}")
                break

    # ── Save final ────────────────────────────
    torch.save(
        {
            "epoch":       epoch,
            "model_state": model.state_dict(),
            "val_loss":    val_loss,
            "args":        vars(args),
        },
        f"{args.output_dir}/final_model.pt",
    )
    print(f"\n[Train] Complete. Best checkpoint: epoch {best_epoch}, "
          f"val_loss {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
