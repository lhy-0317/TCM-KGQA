"""Centralized configuration loader using Pydantic and YAML/.env overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ProjectConfig(BaseModel):
    name: str = "TCM-GraphRAG"
    version: str = "1.0.0"
    domain: str = "Traditional Chinese Medicine (中医中药)"


class PathsConfig(BaseModel):
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    index_dir: Path = Path("data/index")
    finetune_dir: Path = Path("data/finetune")
    eval_benchmark: Path = Path("data/eval/tcm_eval_benchmark.jsonl")
    results_dir: Path = Path("results")
    chunks_file: Path = Path("data/processed/tcm_chunks.jsonl")
    vector_index_dir: Path = Path("data/index/vector_store")
    kg_file: Path = Path("data/index/tcm_kg.json")
    bm25_file: Path = Path("data/index/bm25_index.json")
    legacy_ner_dir: str = ""
    lora_path: str = ""

    def resolve_all(self, root: Path = PROJECT_ROOT) -> "PathsConfig":
        resolved: dict[str, Any] = {}
        for field_name in self.model_fields:
            val = getattr(self, field_name)
            if isinstance(val, Path):
                resolved[field_name] = val if val.is_absolute() else (root / val)
            else:
                resolved[field_name] = val
        return PathsConfig(**resolved)


class DataConfig(BaseModel):
    max_shennong_samples: int = 10000
    chunk_size: int = 512
    chunk_overlap: int = 64
    min_chunk_length: int = 20


class LLMConfig(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    backend: str = "local"  # local | openai | mock
    model_name: str = "Qwen/Qwen3.5-4B"
    fallback_model_name: str = "Qwen/Qwen3.5-2B"
    load_in_4bit: bool = True
    max_new_tokens: int = 1024
    temperature: float = 0.3
    top_p: float = 0.9
    enable_thinking: bool = False
    api_key: str = ""
    api_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    api_model_name: str = "qwen3.5-plus"
    timeout_seconds: float = 120.0


class EmbeddingConfig(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    backend: str = "qwen"  # qwen | openai | sentence_transformer | tfidf
    model_name: str = "Qwen/Qwen3-Embedding-0.6B"
    device: str = "auto"
    batch_size: int = 16
    max_length: int = 512
    mrl_dim: int | None = 512
    instruction: str = (
        "Instruct: Given a Traditional Chinese Medicine query, retrieve relevant herbs, "
        "formulas, syndromes, and clinical passages.\nQuery:"
    )


class RerankerConfig(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    backend: str = "qwen"  # qwen | embedding | none
    model_name: str = "Qwen/Qwen3-Reranker-0.6B"
    device: str = "auto"
    max_length: int = 512
    top_n: int = 5


class KGConfig(BaseModel):
    backend: str = "networkx"  # networkx | neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    max_hops: int = 2
    max_triplets: int = 12
    entity_link_threshold: float = 0.45


class RetrievalConfig(BaseModel):
    top_k: int = 5
    dense_top_k: int = 12
    bm25_top_k: int = 12
    rerank_candidates: int = 15
    rrf_k: int = 60


class MemoryConfig(BaseModel):
    max_context_tokens: int = 32768
    history_window_turns: int = 6
    history_token_budget: int = 4096
    long_doc_token_budget: int = 24576
    use_llm_rewrite: bool = False


class GuardConfig(BaseModel):
    enable_refusal_guard: bool = True
    refusal_score_threshold: float = 0.18
    verify_citations: bool = True
    append_disclaimer: bool = True


class FinetuneConfig(BaseModel):
    output_dir: str = "outputs/qwen35_tcm_lora"
    max_sft_samples: int = 2000
    noise_ratio: float = 0.2
    refusal_ratio: float = 0.1
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    learning_rate: float = 2e-4
    num_epochs: int = 2
    max_seq_len: int = 1024


class Settings(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    kg: KGConfig = Field(default_factory=KGConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    guard: GuardConfig = Field(default_factory=GuardConfig)
    finetune: FinetuneConfig = Field(default_factory=FinetuneConfig)


def _apply_env_overrides(raw: dict[str, Any]) -> dict[str, Any]:
    llm = raw.setdefault("llm", {})
    emb = raw.setdefault("embedding", {})
    rerank = raw.setdefault("reranker", {})
    kg = raw.setdefault("kg", {})

    env_map = {
        "LLM_BACKEND": (llm, "backend"),
        "LLM_MODEL_NAME": (llm, "model_name"),
        "OPENAI_API_KEY": (llm, "api_key"),
        "OPENAI_BASE_URL": (llm, "api_base_url"),
        "OPENAI_MODEL": (llm, "api_model_name"),
        "EMBEDDING_BACKEND": (emb, "backend"),
        "EMBEDDING_MODEL_NAME": (emb, "model_name"),
        "RERANKER_BACKEND": (rerank, "backend"),
        "KG_BACKEND": (kg, "backend"),
        "NEO4J_URI": (kg, "neo4j_uri"),
        "NEO4J_USER": (kg, "neo4j_user"),
        "NEO4J_PASSWORD": (kg, "neo4j_password"),
    }
    for env_key, (section, key) in env_map.items():
        val = os.getenv(env_key)
        if val is not None and val != "":
            section[key] = val
    return raw


def load_settings(config_path: str | Path | None = None, root: Path = PROJECT_ROOT) -> Settings:
    """Load configuration from YAML and .env overrides, resolving relative paths."""
    env_file = root / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)

    target_yaml = Path(config_path) if config_path else (root / "configs" / "config.yaml")
    raw_dict: dict[str, Any] = {}
    if target_yaml.exists():
        with open(target_yaml, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
            if isinstance(loaded, dict):
                raw_dict = loaded

    raw_dict = _apply_env_overrides(raw_dict)
    settings = Settings(**raw_dict)
    settings.paths = settings.paths.resolve_all(root=root)
    return settings
