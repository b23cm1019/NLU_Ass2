from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from itertools import product
from pathlib import Path


def load_history(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_training(
    python_exe: str,
    base_dir: Path,
    model_type: str,
    hidden_dim: int,
    num_layers: int,
    lr: float,
    epochs: int,
    batch_size: int,
    emb_dim: int,
    dropout: float,
    seed: int,
) -> dict:
    run_name = f"{model_type}_h{hidden_dim}_l{num_layers}_lr{str(lr).replace('.', 'p')}"
    out_dir = base_dir / "_tuning_tmp" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_path = out_dir / f"{model_type}_history.json"
    # Resume support matters here because the grid is large enough that we do
    # not want to lose finished runs to an interrupted session.
    if hist_path.exists():
        history = load_history(hist_path)
        best_epoch = min(history, key=lambda row: row["val_loss"])
        return {
            "run_name": run_name,
            "model_type": model_type,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "learning_rate": lr,
            "embedding_dim": emb_dim,
            "dropout": dropout,
            "batch_size": batch_size,
            "epochs": epochs,
            "best_epoch": best_epoch["epoch"],
            "best_val_loss": best_epoch["val_loss"],
            "best_val_ppl": best_epoch["val_ppl"],
            "final_train_loss": history[-1]["train_loss"],
            "final_train_ppl": history[-1]["train_ppl"],
        }
    cmd = [
        python_exe,
        "train.py",
        "--model_type",
        model_type,
        "--hidden_dim",
        str(hidden_dim),
        "--num_layers",
        str(num_layers),
        "--lr",
        str(lr),
        "--epochs",
        str(epochs),
        "--batch_size",
        str(batch_size),
        "--emb_dim",
        str(emb_dim),
        "--dropout",
        str(dropout),
        "--seed",
        str(seed),
        "--out_dir",
        str(out_dir),
    ]
    # We call the normal training script rather than duplicating training logic
    # here so the tuned runs and the final standalone runs stay perfectly aligned.
    try:
        subprocess.run(cmd, cwd=base_dir, check=True)
    except subprocess.CalledProcessError:
        # On Windows/CUDA, the child process can occasionally exit noisily after
        # finishing the write. If the expected history exists, we treat the run
        # as complete instead of discarding valid results.
        if not hist_path.exists():
            raise
    history = load_history(hist_path)
    best_epoch = min(history, key=lambda row: row["val_loss"])
    return {
        "run_name": run_name,
        "model_type": model_type,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "learning_rate": lr,
        "embedding_dim": emb_dim,
        "dropout": dropout,
        "batch_size": batch_size,
        "epochs": epochs,
        "best_epoch": best_epoch["epoch"],
        "best_val_loss": best_epoch["val_loss"],
        "best_val_ppl": best_epoch["val_ppl"],
        "final_train_loss": history[-1]["train_loss"],
        "final_train_ppl": history[-1]["train_ppl"],
    }


def retrain_best(
    python_exe: str,
    base_dir: Path,
    model_type: str,
    best_cfg: dict,
    final_epochs: int,
    batch_size: int,
    emb_dim: int,
    dropout: float,
    seed: int,
) -> None:
    hist_path = base_dir / f"{model_type}_history.json"
    ckpt_path = base_dir / f"{model_type}_best.pt"
    if hist_path.exists() and ckpt_path.exists():
        try:
            history = load_history(hist_path)
            # Only skip when the existing root artifact already reflects the
            # chosen best configuration and expected epoch count.
            import torch

            ckpt = torch.load(ckpt_path, map_location="cpu")
            cfg = ckpt.get("config", {})
            if (
                cfg.get("hidden_dim") == best_cfg["hidden_dim"]
                and cfg.get("num_layers") == best_cfg["num_layers"]
                and float(cfg.get("lr")) == float(best_cfg["learning_rate"])
                and cfg.get("epochs") == final_epochs
                and history[-1]["epoch"] == final_epochs
            ):
                return
        except Exception:
            pass
    cmd = [
        python_exe,
        "train.py",
        "--model_type",
        model_type,
        "--hidden_dim",
        str(best_cfg["hidden_dim"]),
        "--num_layers",
        str(best_cfg["num_layers"]),
        "--lr",
        str(best_cfg["learning_rate"]),
        "--epochs",
        str(final_epochs),
        "--batch_size",
        str(batch_size),
        "--emb_dim",
        str(emb_dim),
        "--dropout",
        str(dropout),
        "--seed",
        str(seed),
        "--out_dir",
        ".",
    ]
    # After selecting the best hyperparameters from shorter tuning runs, we
    # retrain that configuration with the full epoch budget used for reporting.
    try:
        subprocess.run(cmd, cwd=base_dir, check=True)
    except subprocess.CalledProcessError:
        if not hist_path.exists() or not ckpt_path.exists():
            raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden_dims", nargs="+", type=int, default=[64, 128, 256])
    parser.add_argument("--num_layers_list", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--learning_rates", nargs="+", type=float, default=[5e-4, 1e-3, 2e-3])
    parser.add_argument("--tuning_epochs", type=int, default=20)
    parser.add_argument("--final_epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--emb_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cleanup_tmp", action="store_true")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    python_exe = sys.executable
    all_results: dict[str, list[dict]] = {}
    best_configs: dict[str, dict] = {}

    for model_type in ("rnn", "bilstm", "attn"):
        model_results: list[dict] = []
        # We vary only the assignment-relevant hyperparameters here so the
        # comparison remains interpretable across architectures.
        for hidden_dim, num_layers, lr in product(
            args.hidden_dims, args.num_layers_list, args.learning_rates
        ):
            result = run_training(
                python_exe=python_exe,
                base_dir=base_dir,
                model_type=model_type,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                lr=lr,
                epochs=args.tuning_epochs,
                batch_size=args.batch_size,
                emb_dim=args.emb_dim,
                dropout=args.dropout,
                seed=args.seed,
            )
            model_results.append(result)
            print(
                f"{model_type} | h={hidden_dim} layers={num_layers} lr={lr} "
                f"-> best_val_loss={result['best_val_loss']:.4f}"
            )

        model_results.sort(key=lambda row: row["best_val_loss"])
        # Lowest validation loss is our selection rule because it tracks the
        # next-character objective used by all three architectures.
        best_configs[model_type] = model_results[0]
        all_results[model_type] = model_results

    # Save the full grid plus the selected best run per model before retraining
    # so the tuning evidence itself remains part of the submission artifacts.
    (base_dir / "tuning_results.json").write_text(
        json.dumps(all_results, indent=2), encoding="utf-8"
    )
    (base_dir / "best_hyperparameters.json").write_text(
        json.dumps(best_configs, indent=2), encoding="utf-8"
    )
    print("Saved tuning_results.json and best_hyperparameters.json")

    for model_type, best_cfg in best_configs.items():
        retrain_best(
            python_exe=python_exe,
            base_dir=base_dir,
            model_type=model_type,
            best_cfg=best_cfg,
            final_epochs=args.final_epochs,
            batch_size=args.batch_size,
            emb_dim=args.emb_dim,
            dropout=args.dropout,
            seed=args.seed,
        )

    if args.cleanup_tmp:
        shutil.rmtree(base_dir / "_tuning_tmp", ignore_errors=True)
        print("Removed temporary tuning runs")


if __name__ == "__main__":
    main()
