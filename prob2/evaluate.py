from __future__ import annotations

import argparse
import json
from pathlib import Path

from data_utils import normalize_name, read_names


def load_generated(path: str | Path):
    raw = Path(path).read_text(encoding="utf-8").splitlines()
    return [normalize_name(x) for x in raw if x.strip()]


def evaluate(training_names, generated_names):
    # Novelty and diversity are defined exactly as in the assignment, so this
    # function is intentionally simple and transparent rather than heavily
    # engineered.
    train_set = set(training_names)
    total = len(generated_names)
    unique = len(set(generated_names))
    novel = sum(1 for n in generated_names if n not in train_set)
    novelty = novel / total if total else 0.0
    diversity = unique / total if total else 0.0
    avg_len = sum(len(n) for n in generated_names) / total if total else 0.0
    return {
        "total_generated": total,
        "unique_generated": unique,
        "novel_count": novel,
        "novelty": novelty,
        "diversity": diversity,
        "avg_length": avg_len,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training_path", type=str, default="TrainingNames.txt")
    parser.add_argument("--generated_path", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    training = read_names(args.training_path)
    generated = load_generated(args.generated_path)
    # The evaluation is deterministic once the generated text file is fixed, so
    # saving the JSON keeps the report numbers easy to cite and reproduce.
    metrics = evaluate(training, generated)

    print(json.dumps(metrics, indent=2))
    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"Saved metrics: {out}")


if __name__ == "__main__":
    main()
