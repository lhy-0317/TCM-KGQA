"""TCM domain-aware Okapi BM25 sparse retriever (zero mandatory C dependencies)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.data.tcm_seed_data import TCM_FORMULAS, TCM_HERBS

try:
    import jieba  # type: ignore

    HAS_JIEBA = True
except ImportError:
    jieba = None
    HAS_JIEBA = False

_WORD_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]+")


def _build_tcm_vocab() -> list[str]:
    terms: set[str] = {"十八反", "十九畏", "妊娠禁忌", "配伍禁忌", "伤寒论", "金匮要略", "温病条辨"}
    for h in TCM_HERBS:
        terms.add(h["name"])
        for a in h.get("aliases", []):
            if len(a) >= 2:
                terms.add(a)
    for f in TCM_FORMULAS:
        terms.add(f["name"])
        for a in f.get("aliases", []):
            if len(a) >= 2:
                terms.add(a)
    return sorted(terms, key=len, reverse=True)


TCM_DOMAIN_TERMS = _build_tcm_vocab()


def tokenize_tcm(text: str) -> list[str]:
    """Tokenize Chinese TCM text preserving formula/herb compound names and char bigrams."""
    tokens: list[str] = []
    # Extract known multi-char TCM terms first so they remain intact
    remaining = text
    for term in TCM_DOMAIN_TERMS:
        if term in remaining:
            count = remaining.count(term)
            tokens.extend([term] * count)

    if HAS_JIEBA:
        for tok in jieba.lcut(text):
            t = tok.strip().lower()
            if t and not re.fullmatch(r"[\W_]+", t):
                tokens.append(t)
    else:
        for seg in _WORD_RE.findall(text):
            if seg.isascii():
                tokens.append(seg.lower())
            else:
                # Chinese char unigrams + bigrams for robust recall
                for ch in seg:
                    tokens.append(ch)
                for i in range(len(seg) - 1):
                    tokens.append(seg[i : i + 2])
    return tokens


class TCMBM25Retriever:
    """Okapi BM25 retriever with TCM-aware compound tokenization."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.documents: list[dict[str, Any]] = []
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.avg_dl: float = 0.0
        self.idf: dict[str, float] = {}

    def __len__(self) -> int:
        return len(self.documents)

    def fit(self, documents: list[dict[str, Any]]) -> "TCMBM25Retriever":
        self.documents = documents
        self.doc_freqs = []
        self.doc_lens = []
        df: Counter[str] = Counter()

        for doc in documents:
            toks = tokenize_tcm(f"{doc.get('title', '')} {doc['text']}")
            tf = Counter(toks)
            self.doc_freqs.append(tf)
            self.doc_lens.append(len(toks))
            for term in tf:
                df[term] += 1

        n_docs = len(documents)
        self.avg_dl = (sum(self.doc_lens) / n_docs) if n_docs > 0 else 1.0
        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        return self

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        if not self.documents:
            return []
        q_tokens = tokenize_tcm(query)
        scores: list[tuple[int, float]] = []

        for idx, tf in enumerate(self.doc_freqs):
            dl = self.doc_lens[idx]
            denom_base = self.k1 * (1.0 - self.b + self.b * dl / self.avg_dl)
            score = 0.0
            for tok in q_tokens:
                if tok not in tf:
                    continue
                freq = tf[tok]
                idf = self.idf.get(tok, 0.0)
                score += idf * (freq * (self.k1 + 1.0)) / (freq + denom_base)
            if score > 0:
                scores.append((idx, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        results: list[dict[str, Any]] = []
        for rank, (idx, sc) in enumerate(scores[:top_k], start=1):
            doc = dict(self.documents[idx])
            doc["bm25_score"] = float(sc)
            doc["score"] = float(sc)
            doc["rank"] = rank
            results.append(doc)
        return results

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "documents": self.documents,
        }
        with open(out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "TCMBM25Retriever":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        inst = cls(k1=float(payload.get("k1", 1.5)), b=float(payload.get("b", 0.75)))
        return inst.fit(payload.get("documents", []))
