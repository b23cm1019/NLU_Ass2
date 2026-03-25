from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class ModelConfig:
    # Centralizing architectural hyperparameters keeps all three model variants
    # comparable and makes it easy to serialize the exact setup into checkpoints.
    vocab_size: int
    emb_dim: int = 64
    hidden_dim: int = 128
    num_layers: int = 1
    dropout: float = 0.1


class CharRNN(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.emb_dim)
        # This is the simplest recurrent baseline: character embeddings are fed
        # through a vanilla RNN and each timestep predicts the next character.
        self.rnn = nn.RNN(
            input_size=cfg.emb_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(cfg.dropout)
        self.fc = nn.Linear(cfg.hidden_dim, cfg.vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        out, _ = self.rnn(emb)
        out = self.dropout(out)
        return self.fc(out)


class CharBiLSTM(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.emb_dim)
        # The bidirectional encoder is only trained on observed prefixes. That
        # lets us compare a BiLSTM fairly without leaking future characters.
        self.lstm = nn.LSTM(
            input_size=cfg.emb_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(cfg.dropout)
        # Bidirectionality doubles the hidden representation size, so the output
        # projection needs a 2H input width.
        self.fc = nn.Linear(cfg.hidden_dim * 2, cfg.vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        out, _ = self.lstm(emb)
        out = self.dropout(out)
        return self.fc(out)


class CausalSelfAttention(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        # A single-head attention block is enough here because the assignment
        # asks for a basic attention mechanism rather than a transformer-style stack.
        self.q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.scale = hidden_dim**-0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, H]
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, T, T]
        t = x.size(1)
        # Causal masking keeps the attention block autoregressive.
        mask = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        return torch.matmul(weights, v)


class CharRNNAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.emb_dim)
        self.rnn = nn.RNN(
            input_size=cfg.emb_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        self.attn = CausalSelfAttention(cfg.hidden_dim)
        self.dropout = nn.Dropout(cfg.dropout)
        self.fc = nn.Linear(cfg.hidden_dim * 2, cfg.vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        out, _ = self.rnn(emb)
        # Concatenate recurrent state and attention summary before decoding the
        # next character so the model can use both local and broader prefix cues.
        ctx = self.attn(out)
        joined = torch.cat([out, ctx], dim=-1)
        joined = self.dropout(joined)
        return self.fc(joined)


def build_model(model_type: str, cfg: ModelConfig) -> nn.Module:
    model_type = model_type.lower().strip()
    # Keeping model construction in one place ensures the training, generation,
    # and checkpoint-loading paths all instantiate architectures consistently.
    if model_type == "rnn":
        return CharRNN(cfg)
    if model_type == "bilstm":
        return CharBiLSTM(cfg)
    if model_type in {"attn", "rnn_attn", "rnn_attention"}:
        return CharRNNAttention(cfg)
    raise ValueError(f"Unknown model_type='{model_type}'. Use one of: rnn, bilstm, attn")
