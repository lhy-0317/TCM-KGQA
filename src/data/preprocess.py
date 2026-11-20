"""Data cleaning, deduplication, and Chinese semantic-boundary chunking."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import load_settings
from src.data.tcm_seed_data import build_seed_documents

_WHITESPACE_RE = re.compile(r"[ \t\u3000\xa0]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；\n])")


def clean_tcm_text(text: str) -> str:
    """Normalize whitespace, strip HTML tags, and standardize punctuation spacing."""
    text = _HTML_TAG_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WHITESPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def split_text_semantic(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[str]:
    """Split Chinese TCM passages along sentence boundaries without mid-clause breaks."""
    cleaned = clean_tcm_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    chunks: list[str] = []
    current = ""

    for sent in sentences:
        if len(sent) > chunk_size:
            # Flush existing buffer first
            if current:
                chunks.append(current)
                current = ""
            # Hard-split overly long single sentence with overlap
            step = max(1, chunk_size - overlap)
            for start in range(0, len(sent), step):
                part = sent[start : start + chunk_size].strip()
                if part:
                    chunks.append(part)
            continue

        candidate = f"{current}\n{sent}".strip() if current else sent
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            tail = current[-overlap:] if overlap > 0 and len(current) > overlap else ""
            current = f"{tail}{sent}".strip() if len(f"{tail}{sent}") <= chunk_size else sent

    if current:
        chunks.append(current)
    return chunks


def _fingerprint(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def load_shennong_records(raw_file: Path) -> list[dict[str, Any]]:
    """Load downloaded ShenNong_TCM_Dataset records and format into structured passages."""
    if not raw_file.exists():
        return []
    docs: list[dict[str, Any]] = []
    with open(raw_file, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            q = clean_tcm_text(str(obj.get("query", "")))
            r = clean_tcm_text(str(obj.get("response", "")))
            # Strip standard prompt boilerplate from ShenNong queries if present
            q_clean = re.sub(r"要求：1\.\s*请考虑所有症状。.*?信息。", "", q).strip()
            if len(q_clean) < 4 or len(r) < 15:
                continue
            docs.append(
                {
                    "doc_id": f"TCM-SN-{idx:05d}",
                    "title": f"中医临床问答：{q_clean[:40]}",
                    "source": "ShenNong_TCM_Dataset",
                    "category": "clinical_qa",
                    "text": f"【临床问题】{q_clean}\n【辨证与方药解析】{r}",
                    "metadata": {"query": q_clean},
                }
            )
    return docs


def build_corpus_chunks(
    raw_dir: Path,
    output_file: Path,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    min_chunk_length: int = 20,
    max_external_docs: int | None = None,
) -> dict[str, int]:
    """Combine seed documents + external raw records, deduplicate, chunk, and save JSONL."""
    seed_docs = build_seed_documents()
    shennong_path = raw_dir / "shennong_tcm.jsonl"
    ext_docs = load_shennong_records(shennong_path)
    if max_external_docs is not None:
        ext_docs = ext_docs[:max_external_docs]

    all_docs = seed_docs + ext_docs
    seen_hashes: set[str] = set()
    output_chunks: list[dict[str, Any]] = []
    dedup_skipped = 0

    for doc in all_docs:
        raw_text = clean_tcm_text(doc["text"])
        if len(raw_text) < min_chunk_length:
            continue
        fp = _fingerprint(raw_text)
        if fp in seen_hashes:
            dedup_skipped += 1
            continue
        seen_hashes.add(fp)

        pieces = split_text_semantic(raw_text, chunk_size=chunk_size, overlap=chunk_overlap)
        for c_idx, piece in enumerate(pieces):
            if len(piece) < min_chunk_length:
                continue
            chunk_id = doc["doc_id"] if len(pieces) == 1 else f"{doc['doc_id']}-C{c_idx + 1}"
            output_chunks.append(
                {
                    "doc_id": chunk_id,
                    "parent_id": doc["doc_id"],
                    "title": doc["title"],
                    "source": doc["source"],
                    "category": doc["category"],
                    "text": piece,
                    "metadata": doc.get("metadata", {}),
                }
            )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        for ch in output_chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    return {
        "seed_docs": len(seed_docs),
        "external_docs": len(ext_docs),
        "dedup_skipped": dedup_skipped,
        "total_chunks": len(output_chunks),
    }


def load_chunks(chunks_file: Path) -> list[dict[str, Any]]:
    """Read preprocessed JSONL chunks into memory."""
    chunks: list[dict[str, Any]] = []
    with open(chunks_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and chunk TCM knowledge corpus.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--max-external", type=int, default=None)
    args = parser.parse_args()

    settings = load_settings(args.config)
    stats = build_corpus_chunks(
        raw_dir=settings.paths.raw_dir,
        output_file=settings.paths.chunks_file,
        chunk_size=settings.data.chunk_size,
        chunk_overlap=settings.data.chunk_overlap,
        min_chunk_length=settings.data.min_chunk_length,
        max_external_docs=args.max_external,
    )
    print(f"[Preprocess] Done -> {settings.paths.chunks_file}: {stats}")


if __name__ == "__main__":
    main()
