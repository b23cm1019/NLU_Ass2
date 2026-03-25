from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from data_utils import PAD, build_vocab, create_loaders, read_names
from models import ModelConfig, build_model


def set_seed(seed: int) -> None:
    # Reproducibility matters because we compare architectures and tuned
    # hyperparameters; fixing all RNG sources keeps those comparisons fair.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_epoch(model, loader, criterion, optimizer, device):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_examples = 0

    for x, y, lengths in tqdm(loader, leave=False):
        x = x.to(device)
        y = y.to(device)
        lengths = lengths.to(device)
        logits = model(x)
        # Every training example is a prefix, so we only score the final valid
        # position. This matches the way generation queries the model.
        last_indices = lengths - 1
        last_logits = logits[torch.arange(x.size(0), device=device), last_indices]
        loss = criterion(last_logits, y)

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # Simple gradient clipping keeps occasional unstable updates from
            # dominating training, especially for the deeper tuned BiLSTM runs.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size

    avg_loss = total_loss / max(1, total_examples)
    ppl = math.exp(min(20, avg_loss))
    return avg_loss, ppl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="TrainingNames.txt")
    parser.add_argument("--model_type", type=str, choices=["rnn", "bilstm", "attn"], default="rnn")
    parser.add_argument("--emb_dim", type=int, default=64)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default=".")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    names = read_names(args.data_path)
    if len(names) < 20:
        raise ValueError("Dataset is too small. Add more names to TrainingNames.txt")

    stoi, itos = build_vocab(names)
    # Train/validation loaders are built from prefix examples so evaluation
    # reflects next-character prediction rather than full-sequence reconstruction.
    train_dl, val_dl = create_loaders(
        names=names,
        stoi=stoi,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    cfg = ModelConfig(
        vocab_size=len(stoi),
        emb_dim=args.emb_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )
    model = build_model(args.model_type, cfg).to(device)
    pad_idx = stoi[PAD]
    # The target is one next-character id per prefix example, so standard
    # cross-entropy is enough after selecting the last valid timestep.
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val = float("inf")
    ckpt_path = out_dir / f"{args.model_type}_best.pt"
    history = []

    print(f"Model: {args.model_type}")
    print(f"Trainable params: {count_params(model):,}")
    print("Training objective: prefix -> next character")
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_ppl = run_epoch(model, train_dl, criterion, optimizer, device)
        va_loss, va_ppl = run_epoch(model, val_dl, criterion, None, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                "train_ppl": tr_ppl,
                "val_loss": va_loss,
                "val_ppl": va_ppl,
            }
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={tr_loss:.4f} train_ppl={tr_ppl:.2f} | "
            f"val_loss={va_loss:.4f} val_ppl={va_ppl:.2f}"
        )
        if va_loss < best_val:
            best_val = va_loss
            # Save only the best validation checkpoint so downstream generation
            # and evaluation use the strongest version of each architecture.
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_type": args.model_type,
                    "config": vars(args),
                    "vocab_stoi": stoi,
                    "vocab_itos": itos,
                    "best_val_loss": best_val,
                    "param_count": count_params(model),
                },
                ckpt_path,
            )

    hist_path = out_dir / f"{args.model_type}_history.json"
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved best checkpoint: {ckpt_path}")
    print(f"Saved history: {hist_path}")


if __name__ == "__main__":
    main()
