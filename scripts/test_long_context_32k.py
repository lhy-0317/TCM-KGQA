"""Verify >32,768-token long-context needle-in-a-haystack handling in TCM-GraphRAG."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_settings
from src.data.tcm_seed_data import build_seed_documents
from src.kg.build_kg import build_tcm_kg
from src.kg.entity_linker import TCMEntityLinker
from src.kg.graph_store import NetworkXGraphStore
from src.kg.multihop_reasoner import MultiHopReasoner
from src.models.embedding import HashingTfidfEmbedder
from src.models.llm import create_llm
from src.pipeline.graphrag_pipeline import HybridGraphRAGPipeline
from src.pipeline.memory import estimate_tokens
from src.retrieval.bm25_retriever import TCMBM25Retriever
from src.retrieval.hybrid_retriever import HybridGraphRetriever
from src.retrieval.reranker import EmbeddingReranker
from src.retrieval.vector_store import VectorStore


def build_haystack_text(min_tokens: int = 34000) -> str:
    """Construct a >32K token TCM medical-case corpus with an embedded clinical needle."""
    filler_clause = (
        "【医案摘录】某患者平日脾胃素弱，饮食少思，偶感风寒外邪，舌淡苔白，脉象濡缓。"
        "医者斟酌寒温，嘱其避风寒、慎起居、节饮食，以顾护中焦脾胃阳气为本，不可妄投苦寒峻下之品。\n"
    )
    needle = (
        "\n【关键病例记录·第188号】患者李某，42岁，近日寒热往来、胸胁苦满、心烦喜呕，"
        "同时因少阴肾阳不足出现四肢厥冷、脉微细。原拟同时开具小柴胡汤与四逆汤合并煎服，"
        "经药房审方核查：小柴胡汤含半夏，四逆汤含黑顺片（附子），二者触发十八反配伍禁忌，故严禁合煎同服。\n"
    )
    unit_tokens = estimate_tokens(filler_clause)
    repeats = max(20, (min_tokens // max(1, unit_tokens)) + 10)
    half = repeats // 2
    full_text = (filler_clause * half) + needle + (filler_clause * (repeats - half))
    return full_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Test >32K token long-context TCM GraphRAG.")
    parser.add_argument("--backend", choices=["mock", "local", "openai"], default="mock")
    parser.add_argument("--target-tokens", type=int, default=35000)
    args = parser.parse_args()

    settings = load_settings()
    settings.llm.backend = args.backend

    docs = build_seed_documents()
    embedder = HashingTfidfEmbedder(n_features=512)
    vs = VectorStore.from_documents(docs, embedder)
    bm25 = TCMBM25Retriever().fit(docs)
    kg = NetworkXGraphStore()
    build_tcm_kg(kg)
    retriever = HybridGraphRetriever(
        vector_store=vs,
        embedder=embedder,
        bm25_retriever=bm25,
        entity_linker=TCMEntityLinker(kg, embedder=embedder),
        reasoner=MultiHopReasoner(kg),
        reranker=EmbeddingReranker(embedder),
    )
    pipeline = HybridGraphRAGPipeline(
        retriever=retriever,
        llm=create_llm(settings.llm),
        memory_config=settings.memory,
        guard_config=settings.guard,
    )

    haystack = build_haystack_text(args.target_tokens)
    raw_tokens = estimate_tokens(haystack)
    query = "关键病例第188号中，为什么小柴胡汤与四逆汤严禁合煎同服？"
    res = pipeline.chat(query, session_id="longctx-test", extra_long_context=haystack)

    print(f"[LongContext >32K] Raw extra context tokens: {raw_tokens}")
    print(f"[LongContext >32K] Packing stats: {json.dumps(res['long_context_stats'], ensure_ascii=False)}")
    print(f"[LongContext >32K] Final prompt tokens: {res['context_tokens']}")
    print(f"[LongContext >32K] Answer:\n{res['answer']}")


if __name__ == "__main__":
    main()
