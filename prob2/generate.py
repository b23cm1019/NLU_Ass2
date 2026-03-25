from __future__ import annotations

import argparse
from pathlib import Path

import torch

from data_utils import BOS, EOS, normalize_name
from models import ModelConfig, build_model


def sample_next(logits: torch.Tensor, temperature: float, greedy: bool = False) -> int:
    logits = logits / max(temperature, 1e-6)
    if greedy:
        # Greedy decoding is useful for debugging, while sampling gives more
        # diverse outputs for the novelty/diversity analysis in the report.
        return torch.argmax(logits).item()
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).item()


def generate_one(
    model,
    stoi,
    itos,
    device,
    max_len: int = 20,
    temperature: float = 0.9,
    greedy: bool = False,
) -> str:
    bos_idx = stoi[BOS]
    eos_idx = stoi[EOS]
    seq = [bos_idx]
    for _ in range(max_len):
        # Generation repeatedly feeds the currently built prefix back into the
        # model and decodes the distribution at the last timestep.
        x = torch.tensor([seq], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(x)[0, -1]
        nxt = sample_next(logits, temperature=temperature, greedy=greedy)
        if nxt == eos_idx:
            break
        seq.append(nxt)
    chars = [itos[i] for i in seq[1:] if i in itos]
    return normalize_name("".join(chars))


def load_model(ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location=device)
    stoi = ckpt["vocab_stoi"]
    itos_raw = ckpt["vocab_itos"]
    # Older/newer Torch saves can differ in whether JSON-like dict keys stay as
    # ints or become strings, so we normalize here to keep loading robust.
    itos = {int(k): v for k, v in itos_raw.items()} if not isinstance(next(iter(itos_raw.keys())), int) else itos_raw
    cfg_raw = ckpt["config"]
    cfg = ModelConfig(
        vocab_size=len(stoi),
        emb_dim=cfg_raw["emb_dim"],
        hidden_dim=cfg_raw["hidden_dim"],
        num_layers=cfg_raw["num_layers"],
        dropout=cfg_raw["dropout"],
    )
    model = build_model(ckpt["model_type"], cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, stoi, itos, ckpt["model_type"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--num_names", type=int, default=200)
    parser.add_argument("--max_len", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--out_path", type=str, default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, stoi, itos, model_type = load_model(args.ckpt, device)

    names = []
    attempts = 0
    # We allow multiple attempts because some samples may terminate too early or
    # collapse into an empty string after normalization.
    while len(names) < args.num_names and attempts < args.num_names * 20:
        attempts += 1
        s = generate_one(
            model,
            stoi,
            itos,
            device,
            max_len=args.max_len,
            temperature=args.temperature,
            greedy=args.greedy,
        )
        if s:
            names.append(s)

    out_path = args.out_path
    if out_path is None:
        out_path = f"generated_{model_type}.txt"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(names), encoding="utf-8")
    print(f"Generated {len(names)} names -> {out_path}")


if __name__ == "__main__":
    main()
