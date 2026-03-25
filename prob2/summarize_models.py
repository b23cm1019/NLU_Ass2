from __future__ import annotations

import json
from pathlib import Path

import torch


def architecture_text(model_type: str, cfg: dict) -> str:
    # Keep the architecture string human-readable so it can be copied directly
    # into the report without manually decoding a checkpoint dictionary.
    emb_dim = cfg["emb_dim"]
    hidden_dim = cfg["hidden_dim"]
    num_layers = cfg["num_layers"]
    dropout = cfg["dropout"]
    if model_type == "rnn":
        return (
            f"Embedding({emb_dim}) -> vanilla RNN(hidden={hidden_dim}, layers={num_layers}) "
            f"-> dropout({dropout}) -> linear vocabulary projection"
        )
    if model_type == "bilstm":
        return (
            f"Embedding({emb_dim}) -> bidirectional LSTM(hidden={hidden_dim}, layers={num_layers}) "
            f"trained on prefix-only contexts -> dropout({dropout}) -> linear vocabulary projection"
        )
    return (
        f"Embedding({emb_dim}) -> vanilla RNN(hidden={hidden_dim}, layers={num_layers}) "
        f"+ causal self-attention -> dropout({dropout}) -> linear vocabulary projection"
    )


def load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_model(base: Path, model_name: str) -> dict:
    # Pull together information spread across the checkpoint, training history,
    # and generation metrics so the final report has one source of truth.
    ckpt = torch.load(base / f"{model_name}_best.pt", map_location="cpu")
    history = load_json(base / f"{model_name}_history.json")
    metrics = load_json(base / f"metrics_{model_name}.json")
    best_epoch = min(history, key=lambda row: row["val_loss"])
    cfg = ckpt["config"]
    return {
        "model_type": model_name,
        "architecture": architecture_text(model_name, cfg),
        "trainable_parameters": ckpt["param_count"],
        "hyperparameters": {
            "embedding_dim": cfg["emb_dim"],
            "hidden_dim": cfg["hidden_dim"],
            "num_layers": cfg["num_layers"],
            "dropout": cfg["dropout"],
            "epochs": cfg["epochs"],
            "batch_size": cfg["batch_size"],
            "learning_rate": cfg["lr"],
            "validation_ratio": cfg["val_ratio"],
            "seed": cfg["seed"],
        },
        "best_validation": {
            "epoch": best_epoch["epoch"],
            "val_loss": best_epoch["val_loss"],
            "val_perplexity": best_epoch["val_ppl"],
        },
        "generation_metrics": metrics,
    }


def main() -> None:
    base = Path(".")
    summary = {
        name: summarize_model(base, name)
        for name in ("rnn", "bilstm", "attn")
    }
    out_path = base / "model_summary.json"
    # This file acts as a compact report companion: architecture, hyperparameters,
    # validation performance, parameter count, and generation metrics in one place.
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary: {out_path}")


if __name__ == "__main__":
    main()
