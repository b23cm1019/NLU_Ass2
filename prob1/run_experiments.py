from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from train_word2vec import TrainingConfig, train


def parse_int_list(values: Iterable[str]) -> list[int]:
    # argparse gives repeated numeric CLI values as strings, so we convert them once
    # here and keep the rest of the experiment code type-clean.
    return [int(value) for value in values]


def parse_float_list(values: Iterable[str]) -> list[float]:
    return [float(value) for value in values]


def remove_run_artifacts(out_prefix: str) -> None:
    for suffix in ["_embeddings.pt", "_history.json", "_summary.json"]:
        path = Path(f"{out_prefix}{suffix}")
        if path.exists():
            path.unlink()


def load_run_summary(out_prefix: str) -> dict:
    return json.loads(Path(f"{out_prefix}_summary.json").read_text(encoding="utf-8"))


def persist_json(path: str | Path, payload: object) -> None:
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_out_prefix(output_dir: Path, run_name: str) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    return str(output_dir / run_name)


def run_primary_grid(args: argparse.Namespace) -> tuple[list[dict], dict[str, dict]]:
    # This main grid directly targets the three assignment factors. Everything else stays
    # fixed so we can attribute performance differences to embedding size, window size,
    # and the number of negative samples rather than to unrelated training choices.
    model_types = list(args.model_types)
    embedding_dims = parse_int_list(args.embedding_dims)
    window_sizes = parse_int_list(args.window_sizes)
    negative_samples_list = parse_int_list(args.negative_samples_list)

    experiment_results = []
    output_dir = Path(args.output_dir)
    for model_type in model_types:
        for embedding_dim in embedding_dims:
            for window_size in window_sizes:
                for negative_samples in negative_samples_list:
                    run_name = f"{model_type}_d{embedding_dim}_w{window_size}_neg{negative_samples}"
                    out_prefix = build_out_prefix(output_dir, run_name)
                    config = TrainingConfig(
                        corpus_path=args.corpus_path,
                        model_type=model_type,
                        embedding_dim=embedding_dim,
                        window_size=window_size,
                        negative_samples=negative_samples,
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        seed=args.seed,
                        out_prefix=out_prefix,
                    )
                    print(f"Running primary experiment: {run_name}")
                    train(config)
                    summary = load_run_summary(out_prefix)
                    summary["experiment_phase"] = "primary_grid"
                    experiment_results.append(summary)

    best_by_model = {}
    for model_type in model_types:
        candidates = [row for row in experiment_results if row["model_type"] == model_type]
        best_by_model[model_type] = min(candidates, key=lambda row: row["final_avg_loss"])

    if args.artifact_policy == "best_only":
        keep_prefixes = {row["config"]["out_prefix"] for row in best_by_model.values()}
        for row in experiment_results:
            if row["config"]["out_prefix"] not in keep_prefixes:
                remove_run_artifacts(row["config"]["out_prefix"])
    elif args.artifact_policy == "summaries_only":
        for row in experiment_results:
            out_prefix = row["config"]["out_prefix"]
            for suffix in ["_embeddings.pt", "_history.json"]:
                path = Path(f"{out_prefix}{suffix}")
                if path.exists():
                    path.unlink()

    return experiment_results, best_by_model


def run_tuning_grid(args: argparse.Namespace, best_by_model: dict[str, dict]) -> list[dict]:
    # Secondary tuning is intentionally narrower. Once the best architectural settings
    # are known, we vary optimization/training-budget choices to study convergence
    # behavior without exploding the number of runs.
    lr_values = parse_float_list(args.tuning_lrs)
    epoch_values = parse_int_list(args.tuning_epochs)
    output_dir = Path(args.output_dir)

    tuning_results = []
    for model_type, best_summary in best_by_model.items():
        base_cfg = dict(best_summary["config"])
        for lr in lr_values:
            for epochs in epoch_values:
                run_name = f"{model_type}_best_lr{str(lr).replace('.', 'p')}_e{epochs}"
                out_prefix = build_out_prefix(output_dir, run_name)
                config = TrainingConfig(
                    corpus_path=base_cfg["corpus_path"],
                    model_type=model_type,
                    embedding_dim=base_cfg["embedding_dim"],
                    window_size=base_cfg["window_size"],
                    negative_samples=base_cfg["negative_samples"],
                    epochs=epochs,
                    batch_size=base_cfg["batch_size"],
                    lr=lr,
                    seed=base_cfg["seed"],
                    out_prefix=out_prefix,
                )
                print(f"Running tuning experiment: {run_name}")
                train(config)
                summary = load_run_summary(out_prefix)
                summary["experiment_phase"] = "secondary_tuning"
                summary["base_best_run"] = best_summary["config"]["out_prefix"]
                tuning_results.append(summary)

    if args.artifact_policy == "best_only":
        best_tuning_prefixes = set()
        for model_type in best_by_model:
            candidates = [row for row in tuning_results if row["model_type"] == model_type]
            if candidates:
                best_tuning_prefixes.add(min(candidates, key=lambda row: row["final_avg_loss"])["config"]["out_prefix"])
        keep_prefixes = {row["config"]["out_prefix"] for row in best_by_model.values()} | best_tuning_prefixes
        for row in tuning_results:
            if row["config"]["out_prefix"] not in keep_prefixes:
                remove_run_artifacts(row["config"]["out_prefix"])
    elif args.artifact_policy == "summaries_only":
        for row in tuning_results:
            out_prefix = row["config"]["out_prefix"]
            for suffix in ["_embeddings.pt", "_history.json"]:
                path = Path(f"{out_prefix}{suffix}")
                if path.exists():
                    path.unlink()

    return tuning_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Task-2 Word2Vec experiment grids for Problem 1.")
    parser.add_argument("--corpus_path", default="cleaned_corpus.txt")
    parser.add_argument("--output_dir", default="prob1")
    parser.add_argument("--model_types", nargs="+", default=["cbow", "skipgram"])
    parser.add_argument("--embedding_dims", nargs="+", default=["100", "200", "300"])
    parser.add_argument("--window_sizes", nargs="+", default=["2", "4", "6"])
    parser.add_argument("--negative_samples_list", nargs="+", default=["3", "5", "10"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_tuning", action="store_true", help="After the main grid, tune lr and epochs on the best run of each model.")
    parser.add_argument("--tuning_lrs", nargs="+", default=["0.001", "0.003", "0.005"])
    parser.add_argument("--tuning_epochs", nargs="+", default=["6", "10", "14"])
    parser.add_argument(
        "--artifact_policy",
        choices=["all", "best_only", "summaries_only"],
        default="best_only",
        help="How many per-run files to keep after the experiment finishes.",
    )
    parser.add_argument("--primary_results_out", default="prob1/primary_experiment_results.json")
    parser.add_argument("--primary_best_out", default="prob1/primary_best_models.json")
    parser.add_argument("--tuning_results_out", default="prob1/tuning_experiment_results.json")
    parser.add_argument("--tuning_best_out", default="prob1/tuning_best_models.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    primary_results, best_by_model = run_primary_grid(args)
    persist_json(args.primary_results_out, primary_results)
    persist_json(args.primary_best_out, best_by_model)
    print(f"Saved {args.primary_results_out}")
    print(f"Saved {args.primary_best_out}")

    if not args.run_tuning:
        return

    tuning_results = run_tuning_grid(args, best_by_model)
    tuning_best = {}
    for model_type in args.model_types:
        candidates = [row for row in tuning_results if row["model_type"] == model_type]
        if candidates:
            tuning_best[model_type] = min(candidates, key=lambda row: row["final_avg_loss"])

    persist_json(args.tuning_results_out, tuning_results)
    persist_json(args.tuning_best_out, tuning_best)
    print(f"Saved {args.tuning_results_out}")
    print(f"Saved {args.tuning_best_out}")


if __name__ == "__main__":
    main()
