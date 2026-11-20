"""Text embedding models: Qwen3-Embedding-0.6B, OpenAI API, SentenceTransformer, and Hashing TF-IDF."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import httpx
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from src.config import EmbeddingConfig


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (vecs / norms).astype(np.float32)


class BaseEmbedder(ABC):
    """Abstract interface for dense query/document embeddings."""

    @property
    @abstractmethod
    def dim(self) -> int:
        """Dimensionality of output vectors."""

    @abstractmethod
    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Encode passages/documents into L2-normalized float32 embeddings."""

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        """Encode search queries into L2-normalized float32 embeddings."""
        return self.encode_documents(texts)


class HashingTfidfEmbedder(BaseEmbedder):
    """Zero-download deterministic Chinese character n-gram embedder for offline testing and CPU indexing."""

    def __init__(self, n_features: int = 1024) -> None:
        self._dim = n_features
        self._vectorizer = HashingVectorizer(
            analyzer="char",
            ngram_range=(1, 3),
            n_features=n_features,
            alternate_sign=False,
            norm="l2",
            dtype=np.float32,
        )

    @property
    def dim(self) -> int:
        return self._dim

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        mat = self._vectorizer.transform(list(texts)).toarray().astype(np.float32)
        return _l2_normalize(mat)


class QwenEmbeddingModel(BaseEmbedder):
    """Qwen3-Embedding wrapper with official instruction prefix, last-token pooling, and MRL support."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        device: str = "auto",
        batch_size: int = 16,
        max_length: int = 512,
        mrl_dim: int | None = 512,
        instruction: str = (
            "Instruct: Given a Traditional Chinese Medicine query, retrieve relevant herbs, "
            "formulas, syndromes, and clinical passages.\nQuery:"
        ),
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.instruction = instruction

        if device == "auto":
            if torch.cuda.is_available():
                free_bytes, _ = torch.cuda.mem_get_info()
                # Reserve VRAM for local 4-bit Qwen3.5 LLM on 6GB GPUs
                self.device = "cuda" if free_bytes > 4.5 * (1024**3) else "cpu"
            else:
                self.device = "cpu"
        else:
            self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            padding_side="left",
            trust_remote_code=True,
        )
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=dtype,
            trust_remote_code=True,
        ).to(self.device)
        self.model.eval()
        hidden_size = int(getattr(self.model.config, "hidden_size", 1024))
        self._dim = min(mrl_dim, hidden_size) if mrl_dim else hidden_size

    @property
    def dim(self) -> int:
        return self._dim

    @staticmethod
    def _last_token_pool(last_hidden_states: "torch.Tensor", attention_mask: "torch.Tensor"):
        import torch

        left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
        if left_padding:
            return last_hidden_states[:, -1]
        seq_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), seq_lengths]

    def _encode_batch_list(self, texts: Sequence[str]) -> np.ndarray:
        import torch

        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)

        all_embs: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch_texts = list(texts[start : start + self.batch_size])
            batch_dict = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                outputs = self.model(**batch_dict)
                pooled = self._last_token_pool(outputs.last_hidden_state, batch_dict["attention_mask"])
                pooled = pooled[:, : self._dim]
                all_embs.append(pooled.detach().cpu().numpy().astype(np.float32))

        return _l2_normalize(np.vstack(all_embs))

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode_batch_list(texts)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        instructed = [f"{self.instruction} {q}" for q in texts]
        return self._encode_batch_list(instructed)


class SentenceTransformerEmbedder(BaseEmbedder):
    """Legacy-compatible wrapper for local SentenceTransformer models (e.g., MiniLM-L12-v2)."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        self.model = SentenceTransformer(model_name, device=device)
        self._dim = int(self.model.get_sentence_embedding_dimension())

    @property
    def dim(self) -> int:
        return self._dim

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        embs = self.model.encode(list(texts), normalize_embeddings=True)
        return np.asarray(embs, dtype=np.float32)


class OpenAICompatibleEmbedder(BaseEmbedder):
    """OpenAI / DashScope `/embeddings` HTTP client."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model_name: str = "text-embedding-v3",
        dim: int = 1024,
        batch_size: int = 16,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for `openai` embedding backend.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self._dim = dim
        self.batch_size = batch_size

    @property
    def dim(self) -> int:
        return self._dim

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        all_vecs: list[list[float]] = []
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        with httpx.Client(timeout=60.0) as client:
            for start in range(0, len(texts), self.batch_size):
                batch = list(texts[start : start + self.batch_size])
                resp = client.post(
                    f"{self.base_url}/embeddings",
                    headers=headers,
                    json={"model": self.model_name, "input": batch},
                )
                resp.raise_for_status()
                items = sorted(resp.json()["data"], key=lambda x: x["index"])
                all_vecs.extend(item["embedding"] for item in items)
        arr = np.asarray(all_vecs, dtype=np.float32)
        self._dim = arr.shape[1]
        return _l2_normalize(arr)


def create_embedder(
    config: EmbeddingConfig,
    api_key: str = "",
    api_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
) -> BaseEmbedder:
    """Factory creating the configured embedding backend."""
    backend = config.backend.lower().strip()
    if backend == "tfidf":
        return HashingTfidfEmbedder(n_features=config.mrl_dim or 1024)
    if backend == "qwen":
        return QwenEmbeddingModel(
            model_name=config.model_name,
            device=config.device,
            batch_size=config.batch_size,
            max_length=config.max_length,
            mrl_dim=config.mrl_dim,
            instruction=config.instruction,
        )
    if backend == "sentence_transformer":
        dev = "cpu" if config.device == "auto" else config.device
        return SentenceTransformerEmbedder(model_name=config.model_name, device=dev)
    if backend == "openai":
        return OpenAICompatibleEmbedder(
            api_key=api_key,
            base_url=api_base_url,
            model_name=config.model_name,
            dim=config.mrl_dim or 1024,
            batch_size=config.batch_size,
        )
    raise ValueError(f"Unsupported embedding backend: {config.backend}")
