from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


def set_seed(seed: int) -> None:
    # Fix all random generators we directly use so repeated runs are comparable.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_tokens(path: str | Path) -> List[str]:
    # The cleaned corpus is stored as whitespace-separated tokens in one flat file.
    return Path(path).read_text(encoding="utf-8").split()


def build_vocab(tokens: Sequence[str]) -> tuple[list[str], dict[str, int], list[int]]:
    # Word2Vec works with integer ids internally, so we build a stable word<->id mapping
    # once and reuse it for dataset creation, training, and downstream evaluation.
    freq = Counter(tokens)
    vocab = sorted(freq.keys())
    stoi = {word: idx for idx, word in enumerate(vocab)}
    corpus_ids = [stoi[token] for token in tokens]
    return vocab, stoi, corpus_ids


def make_unigram_distribution(tokens: Sequence[str], stoi: dict[str, int]) -> torch.Tensor:
    # Negative sampling does not draw negatives uniformly. Following the original Word2Vec
    # idea, we smooth counts with the 0.75 power so very common words are still sampled
    # often, but not so often that they dominate every update.
    freq = Counter(tokens)
    weights = np.zeros(len(stoi), dtype=np.float64)
    for word, idx in stoi.items():
        weights[idx] = freq[word] ** 0.75
    weights /= weights.sum()
    return torch.tensor(weights, dtype=torch.float32)


class CBOWDataset(Dataset):
    def __init__(self, corpus_ids: Sequence[int], window_size: int) -> None:
        self.examples: list[tuple[list[int], int]] = []
        n = len(corpus_ids)
        for i in range(window_size, n - window_size):
            # For CBOW, one training example is:
            #   surrounding words -> center word
            # We use a symmetric window so the model sees context from both sides.
            left = corpus_ids[i - window_size : i]
            right = corpus_ids[i + 1 : i + window_size + 1]
            context = left + right
            target = corpus_ids[i]
            self.examples.append((context, target))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        return self.examples[idx]


class SkipGramDataset(Dataset):
    def __init__(self, corpus_ids: Sequence[int], window_size: int) -> None:
        self.examples: list[tuple[int, int]] = []
        n = len(corpus_ids)
        for i in range(n):
            center = corpus_ids[i]
            left = max(0, i - window_size)
            right = min(n, i + window_size + 1)
            for j in range(left, right):
                if j == i:
                    continue
                # Skip-gram expands one center token into multiple supervision pairs:
                #   center word -> each neighboring word
                # This usually creates more training pairs than CBOW on the same corpus.
                self.examples.append((center, corpus_ids[j]))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[int, int]:
        return self.examples[idx]


def collate_cbow(batch: Sequence[tuple[list[int], int]]) -> tuple[torch.Tensor, torch.Tensor]:
    # Every CBOW example already has the same context length (2 * window_size), so the
    # collate step is just a stacked tensor conversion with no padding logic required.
    contexts, targets = zip(*batch)
    x = torch.tensor(contexts, dtype=torch.long)
    y = torch.tensor(targets, dtype=torch.long)
    return x, y


def collate_skipgram(batch: Sequence[tuple[int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    # Skip-gram supervision pairs are simple scalar ids, so batching is straightforward.
    centers, contexts = zip(*batch)
    return torch.tensor(centers, dtype=torch.long), torch.tensor(contexts, dtype=torch.long)


@dataclass
class TrainingConfig:
    # Keeping all hyperparameters in one dataclass makes experiment logging easy and
    # ensures the saved checkpoint contains enough detail to reproduce a run later.
    corpus_path: str = "cleaned_corpus.txt"
    model_type: str = "cbow"
    embedding_dim: int = 100
    window_size: int = 2
    negative_samples: int = 5
    epochs: int = 5
    batch_size: int = 256
    lr: float = 0.003
    seed: int = 42
    out_prefix: str = "cbow"


class CBOWModel(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        super().__init__()
        # The "input" embedding is what we finally export for analysis.
        self.in_embed = nn.Embedding(vocab_size, embedding_dim)
        # The "output" embedding is only used inside the negative-sampling objective.
        self.out_embed = nn.Embedding(vocab_size, embedding_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Using small random values for input vectors and zero output vectors mirrors the
        # simple initialization strategy commonly used in educational Word2Vec re-implementations.
        nn.init.uniform_(self.in_embed.weight, -0.5, 0.5)
        nn.init.zeros_(self.out_embed.weight)

    def forward(self, contexts: torch.Tensor) -> torch.Tensor:
        # CBOW compresses the whole window into one representation by averaging context
        # embeddings. This is why CBOW is usually faster and more stable on smaller corpora.
        context_vectors = self.in_embed(contexts).mean(dim=1)
        return context_vectors


class SkipGramModel(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        super().__init__()
        self.in_embed = nn.Embedding(vocab_size, embedding_dim)
        self.out_embed = nn.Embedding(vocab_size, embedding_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.uniform_(self.in_embed.weight, -0.5, 0.5)
        nn.init.zeros_(self.out_embed.weight)

    def forward(self, centers: torch.Tensor) -> torch.Tensor:
        # Skip-gram keeps the center word representation intact and scores it directly
        # against positive and negative context words.
        return self.in_embed(centers)


def negative_sampling_loss(
    input_vectors: torch.Tensor,
    pos_targets: torch.Tensor,
    out_embed: nn.Embedding,
    noise_dist: torch.Tensor,
    negative_samples: int,
    device: str,
) -> torch.Tensor:
    # The loss has two parts:
    # 1. increase similarity for the true (input, context/target) pair
    # 2. decrease similarity for randomly sampled noise words
    # This is much cheaper than a full softmax over the whole vocabulary.
    pos_vectors = out_embed(pos_targets)
    pos_score = torch.sum(input_vectors * pos_vectors, dim=1)
    pos_loss = F.logsigmoid(pos_score)

    neg_targets = torch.multinomial(
        noise_dist,
        num_samples=pos_targets.size(0) * negative_samples,
        replacement=True,
    ).view(pos_targets.size(0), negative_samples).to(device)
    neg_vectors = out_embed(neg_targets)
    neg_score = torch.bmm(neg_vectors, input_vectors.unsqueeze(2)).squeeze(2)
    neg_loss = F.logsigmoid(-neg_score).sum(dim=1)

    return -(pos_loss + neg_loss).mean()


def count_parameters(model: nn.Module) -> int:
    # Reporting parameter count is part of the assignment, so we keep this helper explicit.
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_artifacts(
    model: nn.Module,
    vocab: Sequence[str],
    config: TrainingConfig,
    history: list[dict[str, float]],
    out_prefix: str,
) -> None:
    # We save vectors, vocabulary, config, and history together so semantic evaluation
    # and plotting do not depend on retraining or ad-hoc manual bookkeeping.
    vectors = model.in_embed.weight.detach().cpu()
    ckpt = {
        "vectors": vectors,
        "vocab": list(vocab),
        "stoi": {word: idx for idx, word in enumerate(vocab)},
        "config": asdict(config),
        "history": history,
        "parameter_count": count_parameters(model),
    }
    torch.save(ckpt, f"{out_prefix}_embeddings.pt")
    Path(f"{out_prefix}_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    summary = {
        "model_type": config.model_type,
        "parameter_count": count_parameters(model),
        "config": asdict(config),
        "epochs_completed": len(history),
        "final_avg_loss": history[-1]["avg_loss"] if history else None,
    }
    Path(f"{out_prefix}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def make_loader(
    model_type: str,
    corpus_ids: Sequence[int],
    window_size: int,
    batch_size: int,
) -> DataLoader:
    # The only thing that changes between CBOW and Skip-gram at the data level is how
    # we convert the token stream into supervised pairs.
    if model_type == "cbow":
        dataset = CBOWDataset(corpus_ids, window_size)
        return DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_cbow)
    if model_type == "skipgram":
        dataset = SkipGramDataset(corpus_ids, window_size)
        return DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_skipgram)
    raise ValueError("model_type must be one of: cbow, skipgram")


def train(config: TrainingConfig) -> None:
    set_seed(config.seed)
    tokens = load_tokens(config.corpus_path)
    vocab, stoi, corpus_ids = build_vocab(tokens)
    noise_dist = make_unigram_distribution(tokens, stoi)
    loader = make_loader(config.model_type, corpus_ids, config.window_size, config.batch_size)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if config.model_type == "cbow":
        model: nn.Module = CBOWModel(len(vocab), config.embedding_dim)
    else:
        model = SkipGramModel(len(vocab), config.embedding_dim)
    model = model.to(device)

    # Adam is sufficient here because the assignment focuses on understanding model
    # behavior across controlled hyperparameter changes, not optimizer benchmarking.
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    history: list[dict[str, float]] = []

    print(f"Using device: {device}")
    print(f"Model: {config.model_type}")
    print(f"Training pairs/examples: {len(loader.dataset):,}")
    print(f"Vocab size: {len(vocab):,}")
    print(f"Trainable params: {count_parameters(model):,}")

    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        progress = tqdm(loader, desc=f"Epoch {epoch}/{config.epochs}", leave=False)
        for inputs, pos_targets in progress:
            inputs = inputs.to(device)
            pos_targets = pos_targets.to(device)

            input_vectors = model(inputs)
            # Once we have the input-side representation, both models optimize the same
            # negative-sampling objective. The key architectural difference lies in how
            # that representation was constructed: averaged context for CBOW vs center
            # word embedding for Skip-gram.
            loss = negative_sampling_loss(
                input_vectors=input_vectors,
                pos_targets=pos_targets,
                out_embed=model.out_embed,
                noise_dist=noise_dist,
                negative_samples=config.negative_samples,
                device=device,
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1
            progress.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = total_loss / max(n_batches, 1)
        # This is not true language-model perplexity. It is only a monotonic proxy that
        # helps us inspect whether loss is trending down across epochs.
        history.append({"epoch": epoch, "avg_loss": avg_loss, "perplexity_proxy": math.exp(min(10, avg_loss))})
        print(f"Epoch {epoch:02d} | avg_loss={avg_loss:.4f}")

    save_artifacts(model, vocab, config, history, config.out_prefix)
    print(f"Saved embeddings: {config.out_prefix}_embeddings.pt")
    print(f"Saved history: {config.out_prefix}_history.json")
    print(f"Saved summary: {config.out_prefix}_summary.json")


def parse_args() -> TrainingConfig:
    parser = argparse.ArgumentParser(description="Train CBOW or Skip-gram on cleaned_corpus.txt")
    parser.add_argument("--corpus_path", default="cleaned_corpus.txt")
    parser.add_argument("--model_type", choices=["cbow", "skipgram"], default="cbow")
    parser.add_argument("--embedding_dim", type=int, default=100)
    parser.add_argument("--window_size", type=int, default=2)
    parser.add_argument("--negative_samples", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_prefix", type=str, default=None)
    args = parser.parse_args()

    # Encoding the key hyperparameters in the output prefix keeps experiment artifacts
    # self-describing when many runs exist in the same submission folder.
    out_prefix = args.out_prefix or f"{args.model_type}_d{args.embedding_dim}_w{args.window_size}_neg{args.negative_samples}"
    return TrainingConfig(
        corpus_path=args.corpus_path,
        model_type=args.model_type,
        embedding_dim=args.embedding_dim,
        window_size=args.window_size,
        negative_samples=args.negative_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        out_prefix=out_prefix,
    )


if __name__ == "__main__":
    train(parse_args())
