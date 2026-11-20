"""Cross-encoder and lightweight rerankers (`Qwen/Qwen3-Reranker-0.6B`, Embedding, NoOp)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.config import RerankerConfig
from src.models.embedding import BaseEmbedder


class BaseReranker(ABC):
    """Abstract interface for passage rerankers."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_n: int = 5,
    ) -> list[dict[str, Any]]:
        """Score and sort candidate documents for `query`."""


class NoOpReranker(BaseReranker):
    def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_n: int = 5,
    ) -> list[dict[str, Any]]:
        return [dict(d) for d in documents[:top_n]]


class EmbeddingReranker(BaseReranker):
    """Lightweight semantic + lexical-overlap reranker for CPU/6GB VRAM fallback."""

    def __init__(self, embedder: BaseEmbedder) -> None:
        self.embedder = embedder

    def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_n: int = 5,
    ) -> list[dict[str, Any]]:
        if not documents:
            return []
        q_vec = self.embedder.encode_queries([query])[0]
        d_vecs = self.embedder.encode_documents([d["text"] for d in documents])
        sims = d_vecs @ q_vec

        q_bigrams = {query[i : i + 2] for i in range(max(0, len(query) - 1))}
        reranked: list[dict[str, Any]] = []
        for doc, sem_score in zip(documents, sims):
            item = dict(doc)
            lex_hits = sum(1 for bg in q_bigrams if bg in doc["text"])
            lex_bonus = min(0.25, lex_hits * 0.025)
            kg_bonus = float(doc.get("kg_boost", 0.0))
            prior_rrf = float(doc.get("rrf_score", 0.0))
            combined = float(sem_score) * 0.7 + lex_bonus + kg_bonus + prior_rrf
            item["rerank_score"] = combined
            item["score"] = combined
            reranked.append(item)

        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        for rank, d in enumerate(reranked[:top_n], start=1):
            d["rank"] = rank
        return reranked[:top_n]


class QwenReranker(BaseReranker):
    """Qwen3-Reranker-0.6B pointwise cross-encoder scorer using yes/no logits."""

    _PREFIX = (
        '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
        'and the Instruct provided. Note that the answer can only be "yes" or "no".'
        "<|im_end|>\n<|im_start|>user\n"
    )
    _SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Reranker-0.6B",
        device: str = "auto",
        max_length: int = 512,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.max_length = max_length
        if device == "auto":
            if torch.cuda.is_available():
                free_bytes, _ = torch.cuda.mem_get_info()
                self.device = "cuda" if free_bytes > 4.5 * (1024**3) else "cpu"
            else:
                self.device = "cpu"
        else:
            self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, padding_side="left", trust_remote_code=True
        )
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, trust_remote_code=True
        ).to(self.device)
        self.model.eval()
        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")

    def _format_pair(self, query: str, doc_text: str) -> str:
        instruct = "Given a Traditional Chinese Medicine query, retrieve relevant herbs, formulas, syndromes, and contraindications."
        return f"{self._PREFIX}<Instruct>: {instruct}\n<Query>: {query}\n<Document>: {doc_text}{self._SUFFIX}"

    def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_n: int = 5,
    ) -> list[dict[str, Any]]:
        import torch

        if not documents:
            return []
        prompts = [self._format_pair(query, d["text"]) for d in documents]
        inputs = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits[:, -1, :]
            true_logits = logits[:, self.token_true_id]
            false_logits = logits[:, self.token_false_id]
            probs = torch.softmax(torch.stack([false_logits, true_logits], dim=-1), dim=-1)[:, 1]
            scores = probs.detach().cpu().tolist()

        reranked: list[dict[str, Any]] = []
        for doc, sc in zip(documents, scores):
            item = dict(doc)
            item["rerank_score"] = float(sc) + float(doc.get("kg_boost", 0.0))
            item["score"] = item["rerank_score"]
            reranked.append(item)

        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        for rank, d in enumerate(reranked[:top_n], start=1):
            d["rank"] = rank
        return reranked[:top_n]


def create_reranker(config: RerankerConfig, embedder: BaseEmbedder | None = None) -> BaseReranker:
    """Factory creating the configured reranker."""
    backend = config.backend.lower().strip()
    if backend == "none":
        return NoOpReranker()
    if backend == "embedding":
        if embedder is None:
            return NoOpReranker()
        return EmbeddingReranker(embedder)
    if backend == "qwen":
        return QwenReranker(
            model_name=config.model_name,
            device=config.device,
            max_length=config.max_length,
        )
    raise ValueError(f"Unsupported reranker backend: {config.backend}")
