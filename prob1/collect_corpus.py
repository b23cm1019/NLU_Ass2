from __future__ import annotations

import argparse
import csv
import json
import ssl
import time
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen

from bs4 import BeautifulSoup
from pypdf import PdfReader


def normalize_urls(url_file: Path) -> list[str]:
    # We keep URL collection separate from scraping so the source list can be reviewed,
    # extended, or cited in the report without touching the extraction code. Deduping
    # here prevents repeated crawling of the same page and keeps corpus statistics honest.
    urls = [line.strip() for line in url_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen = set()
    deduped = []
    for url in urls:
        if url not in seen:
            deduped.append(url)
            seen.add(url)
    return deduped


def extract_html(raw: bytes) -> tuple[str, str]:
    # HTML pages contain a lot of non-content tags such as scripts and stylesheets.
    # Removing them before get_text keeps the raw corpus closer to readable page text.
    html = raw.decode("utf-8", errors="ignore")
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    # We intentionally keep this stage broad and permissive. Fine-grained cleanup belongs
    # in preprocess_corpus.py so the raw extraction remains traceable and reproducible.
    text = soup.get_text(separator=" ", strip=True)
    text = " ".join(text.split())
    return title, text


def extract_pdf(raw: bytes) -> tuple[str, str]:
    # PDF extraction is handled separately because PDFs are usually regulations,
    # circulars, or newsletters in this assignment and are a mandatory source type.
    reader = PdfReader(BytesIO(raw))
    chunks = [(page.extract_text() or "") for page in reader.pages]
    text = " ".join(" ".join(chunks).split())
    title = f"PDF pages={len(reader.pages)}"
    return title, text


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect HTML and PDF text from a URL list.")
    parser.add_argument("--url_file", required=True)
    parser.add_argument("--prefix", required=True, help="Output prefix such as corpus2")
    parser.add_argument("--sleep_seconds", type=float, default=0.4)
    args = parser.parse_args()

    url_file = Path(args.url_file)
    urls = normalize_urls(url_file)

    prefix = args.prefix
    # Prefix-based naming lets us keep multiple corpus-building attempts side by side
    # without overwriting earlier raw extracts.
    raw_pages_path = Path(f"raw_pages_{prefix}.jsonl")
    raw_corpus_path = Path(f"raw_corpus_{prefix}.txt")
    pdf_corpus_path = Path(f"pdf_corpus_{prefix}.txt")
    collection_log_path = Path(f"collection_log_{prefix}.csv")
    pdf_log_path = Path(f"pdf_extraction_log_{prefix}.csv")

    # Some institute pages expose certificate problems in scripted fetches. The goal of
    # this coursework pipeline is reliable text collection from public IITJ pages rather
    # than secure browser-grade networking, so we use a permissive SSL context here.
    ctx = ssl._create_unverified_context()
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    # We keep HTML pages and PDFs in separate outputs so preprocessing can treat them
    # differently later, especially because PDF text often contains more extraction noise.
    page_entries = []
    html_texts = []
    pdf_entries = []
    pdf_texts = []
    collection_rows = []
    pdf_rows = []

    for idx, url in enumerate(urls, start=1):
        status = ""
        content_type = ""
        chars = 0
        note = ""
        title = ""
        text = ""
        try:
            req = Request(url, headers=headers)
            with urlopen(req, timeout=60, context=ctx) as resp:
                status = str(getattr(resp, "status", "200"))
                content_type = (resp.headers.get("Content-Type") or "").lower()
                raw = resp.read()

            # Some servers label PDFs correctly in the content type, while others are
            # only recognizable from the URL itself, so we check both signals.
            is_pdf = ("pdf" in content_type) or url.lower().endswith(".pdf")
            if is_pdf:
                title, text = extract_pdf(raw)
                chars = len(text)
                note = "ok_pdf" if chars > 0 else "empty_pdf"
                pdf_rows.append(
                    {
                        "idx": idx,
                        "url": url,
                        "pages": int(title.split("=")[-1]) if title.startswith("PDF pages=") else "",
                        "chars_extracted": chars,
                        "note": note,
                    }
                )
                if chars > 0:
                    pdf_entries.append({"url": url, "title": title, "text": text, "chars": chars})
                    # The source marker helps us trace noisy excerpts back to the exact
                    # PDF during preprocessing and manual inspection.
                    pdf_texts.append(f"### SOURCE: {url}\n{text}\n")
            else:
                title, text = extract_html(raw)
                chars = len(text)
                note = "ok_html" if chars > 0 else "empty_html"
                if chars > 0:
                    # JSONL keeps one record per page, which is convenient for debugging,
                    # filtering, and inspecting extraction quality without loading the
                    # whole corpus into memory at once.
                    page_entries.append(
                        {
                            "url": url,
                            "title": title,
                            "text": text,
                            "chars": chars,
                            "content_type": content_type,
                        }
                    )
                    html_texts.append(text)
        except Exception as exc:
            # We log failures instead of stopping the whole crawl because one broken page
            # should not prevent us from collecting the rest of the corpus.
            note = f"error:{type(exc).__name__}"

        collection_rows.append(
            {
                "idx": idx,
                "url": url,
                "status": status,
                "content_type": content_type,
                "chars_extracted": chars,
                "note": note,
            }
        )
        # A short delay is polite scraping behavior and reduces the chance of rate limits.
        time.sleep(args.sleep_seconds)

    with raw_pages_path.open("w", encoding="utf-8") as handle:
        for entry in page_entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # The flat corpus files are later consumed by the preprocessing script, while the
    # structured JSONL/CSV files preserve enough metadata for verification and reporting.
    raw_corpus_path.write_text("\n\n".join(html_texts), encoding="utf-8")
    pdf_corpus_path.write_text("\n\n".join(pdf_texts), encoding="utf-8")

    with collection_log_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["idx", "url", "status", "content_type", "chars_extracted", "note"])
        writer.writeheader()
        writer.writerows(collection_rows)

    with pdf_log_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["idx", "url", "pages", "chars_extracted", "note"])
        writer.writeheader()
        writer.writerows(pdf_rows)

    print(f"total_urls={len(urls)}")
    print(f"html_pages_with_text={len(page_entries)}")
    print(f"pdf_docs_with_text={len(pdf_entries)}")
    print(f"raw_pages_file={raw_pages_path}")
    print(f"raw_corpus_file={raw_corpus_path}")
    print(f"pdf_corpus_file={pdf_corpus_path}")
    print(f"collection_log_file={collection_log_path}")
    print(f"pdf_log_file={pdf_log_path}")


if __name__ == "__main__":
    main()
