from __future__ import annotations

import argparse
import json
from pathlib import Path

from data_utils import read_names
from evaluate import evaluate, load_generated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training_path", type=str, default="TrainingNames.txt")
    parser.add_argument(
        "--generated_files",
        nargs="+",
        default=[
            "outputs/rnn.txt",
            "outputs/bilstm.txt",
            "outputs/attn.txt",
        ],
    )
    parser.add_argument("--out_json", type=str, default="model_comparison.json")
    args = parser.parse_args()

    training = read_names(args.training_path)
    result = {}
    for gf in args.generated_files:
        path = Path(gf)
        if not path.exists():
            continue
        # Use the filename stem as the report key so the combined JSON lines up
        # naturally with `rnn`, `bilstm`, and `attn`.
        generated = load_generated(path)
        result[path.stem] = evaluate(training, generated)

    # A single combined comparison file is easier to reference in the report
    # than three separate metric files when discussing cross-model tradeoffs.
    print(json.dumps(result, indent=2))
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved comparison: {out}")


if __name__ == "__main__":
    main()
