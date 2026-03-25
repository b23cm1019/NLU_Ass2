from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Set, Tuple

BOILERPLATE_TOKENS = {
    "home",
    "about",
    "contact",
    "links",
    "sitemap",
    "previous",
    "next",
    "play",
    "arrow",
    "redirecttologinpage",
    "ph",
    "www",
    "iitj",
    "iit",
    "jodhpur",
    "page",
    "portal",
    "please",
    "click",
    "view",
    "updated",
    "latest",
    "download",
    "uploads",
    "gallery",
    "login",
    "register",
    "feedback",
    "copyright",
}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "did", "do", "does", "for", "from", "had", "has", "have", "if", "in",
    "into", "is", "it", "its", "may", "more", "most", "no", "not", "of", "on",
    "or", "our", "such", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "those", "to", "under", "was", "were", "what",
    "when", "where", "which", "while", "who", "will", "with", "you", "your",
    "we", "us", "also", "any", "all", "each", "other", "per", "through",
    "within", "without", "over", "after", "before", "during", "between",
}
# This stopword list is intentionally small and transparent. The goal is not to be a
# perfect NLP stopword resource, but to remove the most dominant function words so the
# learned embeddings focus more on academic/domain semantics.


def read_sources(paths: Iterable[Path]) -> List[str]:
    chunks: List[str] = []
    for p in paths:
        if not p.exists():
            continue
        # We keep raw source files unchanged and only merge them at preprocessing time,
        # which makes the data-cleaning pipeline reproducible and easy to rerun.
        text = p.read_text(encoding="utf-8", errors="ignore")
        chunks.append(text)
    return chunks


def load_extra_banned_tokens(path: str | None) -> Set[str]:
    if not path:
        return set()
    file_path = Path(path)
    if not file_path.exists():
        return set()
    # This hook lets us adapt the cleaner to a new source collection without hard-coding
    # every corpus-specific noise token into the script itself.
    return {line.strip().lower() for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()}


def strip_source_markers(text: str) -> str:
    # PDF extraction writes source markers into the raw corpus on purpose. We remove them
    # here so URLs do not leak into the token stream.
    text = re.sub(r"###\s*SOURCE:.*?(?:\n|$)", " ", text, flags=re.IGNORECASE)
    return text


def normalize_whitespace(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def looks_english_line(line: str, min_alpha_ratio: float = 0.65) -> bool:
    if not line.strip():
        return False
    total = len(line)
    alpha_ascii = sum(1 for c in line if ("a" <= c.lower() <= "z"))
    # This simple heuristic is enough for our mixed IITJ HTML/PDF sources where the main
    # problem is removing Hindi text and broken font extraction artifacts.
    return (alpha_ascii / max(total, 1)) >= min_alpha_ratio


def remove_boilerplate(text: str) -> str:
    # These patterns target repeated website/navigation artifacts that survive plain text
    # extraction but do not contribute useful semantics for Word2Vec training.
    noise_patterns = [
        r"\bskip to (main )?content\b",
        r"\bprivacy policy\b",
        r"\bterms (and|&) conditions\b",
        r"\bcopyright\b",
        r"\ball rights reserved\b",
        r"\bquick links\b",
        r"\bcontact us\b",
        r"\bfollow us\b",
        r"\bpage \d+\b",
        r"\bph\.\s*\+?\d[\d\-\s]{6,}\b",
        r"\b[\w\.-]+@[\w\.-]+\.\w+\b",
        r"https?://\S+",
        r"\bwww\.\S+",
    ]
    out = text
    for pat in noise_patterns:
        out = re.sub(pat, " ", out, flags=re.IGNORECASE)
    return out


def clean_and_tokenize(raw_text: str, min_token_len: int = 2) -> Tuple[List[str], int, int]:
    # Filter obviously non-English fragments first so PDF/font noise does not dominate.
    lines = re.split(r"[\n\r]+", raw_text)
    kept_lines = [ln for ln in lines if looks_english_line(ln)]

    text = " ".join(kept_lines)
    text = strip_source_markers(text)
    text = remove_boilerplate(text)
    text = text.lower()

    # Reduce everything to plain alphabetic tokens before word-level filtering.
    text = re.sub(r"[^a-z\s]", " ", text)
    text = normalize_whitespace(text)

    # At this stage every token is a lowercase alphabetic unit. Later filters decide
    # whether it should survive based on stopword status, corpus noise, and frequency.
    tokens = [t for t in text.split(" ") if len(t) >= min_token_len]
    return tokens, len(lines), len(kept_lines)


def apply_token_filters(tokens: List[str], min_freq: int, remove_stopwords: bool, extra_banned_tokens: Set[str]) -> List[str]:
    banned_tokens = BOILERPLATE_TOKENS | extra_banned_tokens
    filtered = [t for t in tokens if t not in banned_tokens]
    if remove_stopwords:
        filtered = [t for t in filtered if t not in STOPWORDS]
    freq = Counter(filtered)
    # Rare tokens are frequently OCR fragments, page ids, or one-off artifacts in this
    # corpus, so dropping them improves Word2Vec quality and reduces vocabulary noise.
    return [t for t in filtered if freq[t] >= min_freq]


def make_wordcloud(freq: Counter, out_path: Path, max_words: int = 200) -> bool:
    try:
        import matplotlib.pyplot as plt
        from wordcloud import WordCloud
    except Exception:
        # Word cloud creation is helpful for the report, but corpus construction should
        # still succeed even if plotting dependencies are missing.
        return False

    wc = WordCloud(
        width=1400,
        height=800,
        background_color="white",
        max_words=max_words,
        collocations=False,
    ).generate_from_frequencies(dict(freq.most_common(max_words)))
    plt.figure(figsize=(14, 8))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Build cleaned corpus for Word2Vec training.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=["raw_corpus.txt", "pdf_corpus.txt"],
        help="Raw source text files to merge and clean.",
    )
    parser.add_argument("--out_corpus", default="cleaned_corpus.txt")
    parser.add_argument("--out_stats", default="dataset_stats.json")
    parser.add_argument("--out_wordcloud", default="wordcloud.png")
    parser.add_argument("--min_token_len", type=int, default=3)
    parser.add_argument("--min_freq", type=int, default=5)
    parser.add_argument("--keep_stopwords", action="store_true", help="Keep stopwords in cleaned corpus.")
    parser.add_argument("--extra_banned_tokens_file", default=None, help="Optional file with one token per line to drop.")
    parser.add_argument("--top_k", type=int, default=50)
    args = parser.parse_args()

    input_paths = [Path(p) for p in args.inputs]
    raw_chunks = read_sources(input_paths)
    if not raw_chunks:
        raise FileNotFoundError("No input files found. Provide valid --inputs files.")

    # We intentionally save the final corpus as a flat whitespace-separated token stream
    # because the training code consumes it directly without any hidden preprocessing.
    merged_raw = "\n".join(raw_chunks)
    extra_banned_tokens = load_extra_banned_tokens(args.extra_banned_tokens_file)
    tokens, n_lines, kept_lines = clean_and_tokenize(merged_raw, min_token_len=args.min_token_len)
    tokens = apply_token_filters(
        tokens,
        min_freq=args.min_freq,
        remove_stopwords=not args.keep_stopwords,
        extra_banned_tokens=extra_banned_tokens,
    )

    if not tokens:
        raise ValueError("Cleaning removed all tokens. Relax filters or inspect raw inputs.")

    freq = Counter(tokens)
    vocab_size = len(freq)
    total_tokens = len(tokens)
    cleaned_text = " ".join(tokens)
    Path(args.out_corpus).write_text(cleaned_text + "\n", encoding="utf-8")

    wc_ok = make_wordcloud(freq, Path(args.out_wordcloud))

    stats = {
        "input_files": [str(p) for p in input_paths],
        "raw_line_count": n_lines,
        "kept_line_count_after_english_filter": kept_lines,
        "total_tokens": total_tokens,
        "vocabulary_size": vocab_size,
        "min_token_len": args.min_token_len,
        "min_freq": args.min_freq,
        "stopwords_removed": not args.keep_stopwords,
        "extra_banned_tokens_count": len(extra_banned_tokens),
        "top_words": freq.most_common(args.top_k),
        "wordcloud_created": wc_ok,
        "wordcloud_file": args.out_wordcloud if wc_ok else None,
    }
    Path(args.out_stats).write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"Saved cleaned corpus: {args.out_corpus}")
    print(f"Saved stats: {args.out_stats}")
    if wc_ok:
        print(f"Saved wordcloud: {args.out_wordcloud}")
    else:
        print("Wordcloud not created: install matplotlib and wordcloud in your active environment.")
    print(f"Tokens={total_tokens}, Vocab={vocab_size}")


if __name__ == "__main__":
    main()
