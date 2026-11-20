"""Persistent vector store with automatic FAISS / NumPy cosine search."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.models.embedding import BaseEmbedder

try:
    import faiss  # type: ignore

    HAS_FAISS = True
except ImportError:
    faiss = None
    HAS_FAISS = False


class VectorStore:
    """Dense vector index backed by FAISS IndexFlatIP or NumPy inner-product search."""

    def __init__(self, dim: int | None = None) -> None:
        self.dim = dim
        self.documents: list[dict[str, Any]] = []
        self._vectors: np.ndarray | None = None
        self._faiss_index: Any = None

    def __len__(self) -> int:
        return len(self.documents)

    def add_documents(self, docs: list[dict[str, Any]], embeddings: np.ndarray) -> None:
        if len(docs) != len(embeddings):
            raise ValueError("Number of documents must match number of embedding vectors.")
        if len(docs) == 0:
            return

        vecs = np.asarray(embeddings, dtype=np.float32)
        if self.dim is None:
            self.dim = int(vecs.shape[1])
        elif int(vecs.shape[1]) != self.dim:
            raise ValueError(f"Embedding dim mismatch: expected {self.dim}, got {vecs.shape[1]}")

        self.documents.extend(docs)
        self._vectors = vecs if self._vectors is None else np.vstack([self._vectors, vecs])
        self._rebuild_faiss()

    def _rebuild_faiss(self) -> None:
        if HAS_FAISS and self._vectors is not None and self.dim is not None:
            idx = faiss.IndexFlatIP(self.dim)
            idx.add(np.ascontiguousarray(self._vectors, dtype=np.float32))
            self._faiss_index = idx
        else:
            self._faiss_index = None

    @classmethod
    def from_documents(
        cls,
        docs: list[dict[str, Any]],
        embedder: BaseEmbedder,
    ) -> "VectorStore":
        store = cls(dim=embedder.dim)
        texts = [d["text"] for d in docs]
        vecs = embedder.encode_documents(texts)
        store.add_documents(docs, vecs)
        return store

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> list[dict[str, Any]]:
        if not self.documents or self._vectors is None:
            return []

        q = np.asarray(query_vec, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)

        k = min(max(1, top_k), len(self.documents))
        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(np.ascontiguousarray(q), k)
            top_scores = scores[0]
            top_indices = indices[0]
        else:
            sims = (self._vectors @ q.T).reshape(-1)
            if k == len(sims):
                top_indices = np.argsort(-sims)
            else:
                part = np.argpartition(-sims, k - 1)[:k]
                top_indices = part[np.argsort(-sims[part])]
            top_scores = sims[top_indices]

        results: list[dict[str, Any]] = []
        for rank, (doc_idx, score) in enumerate(zip(top_indices, top_scores), start=1):
            if int(doc_idx) < 0:
                continue
            doc = dict(self.documents[int(doc_idx)])
            doc["score"] = float(score)
            doc["rank"] = rank
            results.append(doc)
        return results

    def save(self, directory: str | Path) -> None:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)

        with open(out_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
            for doc in self.documents:
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")

        if self._vectors is not None:
            np.save(out_dir / "embeddings.npy", self._vectors)

        if self._faiss_index is not None and HAS_FAISS:
            faiss.write_index(self._faiss_index, str(out_dir / "index.faiss"))

        meta = {
            "dim": self.dim or 0,
            "count": len(self.documents),
            "backend": "faiss" if self._faiss_index is not None else "numpy",
        }
        with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, directory: str | Path) -> "VectorStore":
        in_dir = Path(directory)
        meta_file = in_dir / "meta.json"
        if not meta_file.exists():
            raise FileNotFoundError(f"VectorStore metadata not found in {in_dir}")

        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)

        docs: list[dict[str, Any]] = []
        with open(in_dir / "chunks.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    docs.append(json.loads(line))

        store = cls(dim=int(meta.get("dim", 0)) or None)
        store.documents = docs
        emb_file = in_dir / "embeddings.npy"
        if emb_file.exists():
            store._vectors = np.load(emb_file).astype(np.float32)

        faiss_file = in_dir / "index.faiss"
        if HAS_FAISS and faiss_file.exists():
            store._faiss_index = faiss.read_index(str(faiss_file))
        else:
            store._rebuild_faiss()

        return store
