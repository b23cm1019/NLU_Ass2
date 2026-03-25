from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F


def load_embeddings(path: str | Path) -> tuple[torch.Tensor, list[str], dict[str, int], dict]:
    ckpt = torch.load(path, map_location="cpu")
    vectors = ckpt["vectors"].float()
    vocab = list(ckpt["vocab"])
    stoi = dict(ckpt["stoi"])
    config = dict(ckpt["config"])
    # Cosine similarity is easier to interpret than raw dot products, so we normalize
    # once here and reuse the normalized vectors for all semantic queries.
    vectors = F.normalize(vectors, p=2, dim=1)
    return vectors, vocab, stoi, config


def load_items_file(path: str | None) -> list[str]:
    if not path:
        return []
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        items.append(value)
    return items


def nearest_neighbors(
    word: str,
    vectors: torch.Tensor,
    vocab: Sequence[str],
    stoi: dict[str, int],
    top_k: int,
) -> list[dict[str, float]]:
    if word not in stoi:
        # Returning an empty list keeps evaluation robust if a query word was removed by
        # preprocessing or rare-word filtering.
        return []
    idx = stoi[word]
    # A matrix-vector product gives similarity against the whole vocabulary in one step.
    sims = torch.mv(vectors, vectors[idx])
    top_indices = torch.topk(sims, k=min(top_k + 1, len(vocab))).indices.tolist()
    result = []
    for j in top_indices:
        # We skip the query word itself because its cosine similarity is trivially 1.0
        # and would otherwise waste one of the top-k slots.
        if vocab[j] == word:
            continue
        result.append({"word": vocab[j], "score": round(float(sims[j]), 4)})
        if len(result) == top_k:
            break
    return result


def analogy(
    a: str,
    b: str,
    c: str,
    vectors: torch.Tensor,
    vocab: Sequence[str],
    stoi: dict[str, int],
    top_k: int,
) -> list[dict[str, float]]:
    if any(word not in stoi for word in [a, b, c]):
        return []
    # Standard vector-offset analogy: b - a + c should land near the missing word.
    query = vectors[stoi[b]] - vectors[stoi[a]] + vectors[stoi[c]]
    query = F.normalize(query.unsqueeze(0), p=2, dim=1).squeeze(0)
    sims = torch.mv(vectors, query)
    banned = {a, b, c}
    top_indices = torch.topk(sims, k=min(top_k + len(banned), len(vocab))).indices.tolist()
    answers = []
    for j in top_indices:
        # The source words are excluded so we inspect genuine candidates for the answer
        # rather than seeing the prompt words echoed back.
        if vocab[j] in banned:
            continue
        answers.append({"word": vocab[j], "score": round(float(sims[j]), 4)})
        if len(answers) == top_k:
            break
    return answers


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate nearest neighbors and analogies.")
    parser.add_argument("--embeddings", required=True, help="Path to *_embeddings.pt")
    parser.add_argument(
        "--query_words",
        nargs="+",
        default=["research", "student", "phd", "exam"],
        help="Assignment query words for nearest-neighbor inspection.",
    )
    parser.add_argument("--query_words_file", default=None, help="Optional file with one query word per line.")
    parser.add_argument(
        "--analogies",
        nargs="+",
        default=[
            "student:students:course",
            "research:faculty:student",
            "undergraduate:tech:doctoral",
        ],
        help="Analogy format a:b:c which means a:b :: c:?",
    )
    parser.add_argument("--analogies_file", default=None, help="Optional file with one analogy a:b:c per line.")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--out_json", default=None)
    args = parser.parse_args()

    vectors, vocab, stoi, config = load_embeddings(args.embeddings)
    query_words = load_items_file(args.query_words_file) or list(args.query_words)
    analogies = load_items_file(args.analogies_file) or list(args.analogies)

    # The report needs both nearest-neighbor evidence and analogy evidence, so we package
    # them together in one JSON artifact for easy quoting later.
    results = {
        "embeddings_file": args.embeddings,
        "config": config,
        "similarity_measure": "cosine_similarity",
        "nearest_neighbors": {},
        "analogies": [],
    }

    for word in query_words:
        results["nearest_neighbors"][word] = nearest_neighbors(word, vectors, vocab, stoi, args.top_k)

    for spec in analogies:
        parts = spec.split(":")
        if len(parts) != 3:
            results["analogies"].append({"query": spec, "error": "expected format a:b:c"})
            continue
        a, b, c = parts
        results["analogies"].append(
            {
                "query": f"{a}:{b}::{c}:?",
                "results": analogy(a, b, c, vectors, vocab, stoi, args.top_k),
            }
        )

    print(json.dumps(results, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved evaluation: {args.out_json}")


if __name__ == "__main__":
    main()
