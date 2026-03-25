from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"


def normalize_name(name: str) -> str:
    return " ".join(name.strip().lower().split())


def read_names(path: str | Path) -> List[str]:
    raw = Path(path).read_text(encoding="utf-8").splitlines()
    names = [normalize_name(x) for x in raw if x.strip()]
    # Keep order while removing exact duplicates.
    seen = set()
    deduped = []
    for n in names:
        if n not in seen:
            deduped.append(n)
            seen.add(n)
    return deduped


def build_vocab(names: Sequence[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    # Character-level generation needs a compact alphabet rather than a word
    # vocabulary. We add explicit boundary tokens so training and generation can
    # model where a name starts and stops.
    chars = sorted({ch for name in names for ch in name})
    tokens = [PAD, BOS, EOS] + chars
    stoi = {ch: i for i, ch in enumerate(tokens)}
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos


@dataclass
class EncodedExample:
    x: List[int]
    y: int


def encode_prefix_examples(name: str, stoi: Dict[str, int]) -> List[EncodedExample]:
    # We train on every observed prefix so each prediction only depends on
    # context available at generation time. This keeps BiLSTM fair for
    # next-character generation instead of letting it peek at future tokens.
    bos = stoi[BOS]
    eos = stoi[EOS]
    ids = [stoi[ch] for ch in name]
    prefixes: List[EncodedExample] = []
    for next_pos in range(len(ids) + 1):
        prefix = [bos] + ids[:next_pos]
        target = eos if next_pos == len(ids) else ids[next_pos]
        prefixes.append(EncodedExample(x=prefix, y=target))
    return prefixes


class NamesDataset(Dataset):
    def __init__(self, names: Sequence[str], stoi: Dict[str, int]) -> None:
        self.examples: List[EncodedExample] = []
        for name in names:
            # Expanding one name into multiple prefix examples gives us many
            # supervised next-character targets from a relatively small list of
            # names, which is important for this coursework-sized dataset.
            self.examples.extend(encode_prefix_examples(name, stoi))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> EncodedExample:
        return self.examples[idx]


def collate_batch(
    batch: Sequence[EncodedExample], pad_idx: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Prefixes have variable lengths, so we pad only the input side and keep the
    # true sequence lengths for selecting the last valid timestep during training.
    max_len = max(len(ex.x) for ex in batch)
    x = torch.full((len(batch), max_len), pad_idx, dtype=torch.long)
    y = torch.empty(len(batch), dtype=torch.long)
    lengths = torch.empty(len(batch), dtype=torch.long)
    for i, ex in enumerate(batch):
        x[i, : len(ex.x)] = torch.tensor(ex.x, dtype=torch.long)
        y[i] = ex.y
        lengths[i] = len(ex.x)
    return x, y, lengths


def split_names(names: Sequence[str], val_ratio: float = 0.1, seed: int = 42) -> Tuple[List[str], List[str]]:
    # We split at the name level before prefix expansion so prefixes from the
    # same original name cannot leak between train and validation.
    names = list(names)
    rng = random.Random(seed)
    rng.shuffle(names)
    n_val = max(1, int(len(names) * val_ratio))
    val = names[:n_val]
    train = names[n_val:]
    return train, val


def create_loaders(
    names: Sequence[str],
    stoi: Dict[str, int],
    batch_size: int,
    val_ratio: float,
    seed: int,
) -> Tuple[DataLoader, DataLoader]:
    train_names, val_names = split_names(names, val_ratio=val_ratio, seed=seed)
    train_ds = NamesDataset(train_names, stoi)
    val_ds = NamesDataset(val_names, stoi)
    pad_idx = stoi[PAD]
    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_batch(b, pad_idx),
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_batch(b, pad_idx),
    )
    return train_dl, val_dl
