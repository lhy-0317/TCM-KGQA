"""Hybrid GraphRAG retriever fusing Dense Vector, TCM-BM25, and Multi-hop KG reasoning."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.kg.entity_linker import TCMEntityLinker
from src.kg.multihop_reasoner import MultiHopReasoner, MultiHopResult
from src.kg.schema import LinkedEntity
from src.models.embedding import BaseEmbedder
from src.retrieval.bm25_retriever import TCMBM25Retriever
from src.retrieval.reranker import BaseReranker
from src.retrieval.vector_store import VectorStore


@dataclass
class HybridRetrievalResult:
    """Unified evidence bundle produced by HybridGraphRetriever."""

    docs: list[dict[str, Any]] = field(default_factory=list)
    linked_entities: list[LinkedEntity] = field(default_factory=list)
    kg_result: MultiHopResult = field(default_factory=MultiHopResult)
    dense_hits: int = 0
    bm25_hits: int = 0
    max_relevance_score: float = 0.0


class HybridGraphRetriever:
    """Parallel Dense + BM25 + Multi-hop KG retriever with RRF fusion and Reranking."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: BaseEmbedder,
        bm25_retriever: TCMBM25Retriever,
        entity_linker: TCMEntityLinker,
        reasoner: MultiHopReasoner,
        reranker: BaseReranker | None = None,
        dense_top_k: int = 12,
        bm25_top_k: int = 12,
        rerank_candidates: int = 15,
        rrf_k: int = 60,
        max_hops: int = 2,
        max_kg_triplets: int = 12,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.bm25_retriever = bm25_retriever
        self.entity_linker = entity_linker
        self.reasoner = reasoner
        self.reranker = reranker
        self.dense_top_k = dense_top_k
        self.bm25_top_k = bm25_top_k
        self.rerank_candidates = rerank_candidates
        self.rrf_k = rrf_k
        self.max_hops = max_hops
        self.max_kg_triplets = max_kg_triplets

        # Lookup map doc_id -> document for direct KG-bridged evidence injection
        self._doc_by_id: dict[str, dict[str, Any]] = {
            d["doc_id"]: d for d in vector_store.documents if "doc_id" in d
        }

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        use_vector: bool = True,
        use_bm25: bool = True,
        use_kg: bool = True,
        use_reranker: bool = True,
    ) -> HybridRetrievalResult:
        # 1. Entity Linking & Multi-hop KG Reasoning
        linked_entities: list[LinkedEntity] = []
        kg_result = MultiHopResult()
        kg_linked_doc_ids: set[str] = set()

        if use_kg:
            linked_entities = self.entity_linker.link(query)
            kg_result = self.reasoner.reason(
                query,
                linked_entities,
                max_hops=self.max_hops,
                max_triplets=self.max_kg_triplets,
            )
            # Collect authoritative doc_ids associated with linked entities and triggered alerts
            for le in linked_entities:
                ent = self.entity_linker.graph_store.get_entity(le.canonical)
                if ent and ent.properties.get("doc_id"):
                    kg_linked_doc_ids.add(str(ent.properties["doc_id"]))
            for alert in kg_result.alerts:
                if alert.rule_type == "十八反":
                    for doc_id in ("TCM-18FAN-01", "TCM-18FAN-02", "TCM-18FAN-03"):
                        if doc_id in self._doc_by_id and alert.herb_a in self._doc_by_id[doc_id]["text"]:
                            kg_linked_doc_ids.add(doc_id)
                elif alert.rule_type == "十九畏":
                    kg_linked_doc_ids.add("TCM-19WEI-01")
                for h_name in (alert.herb_a, alert.herb_b):
                    if h_name:
                        ent = self.entity_linker.graph_store.get_entity(h_name)
                        if ent and ent.properties.get("doc_id"):
                            kg_linked_doc_ids.add(str(ent.properties["doc_id"]))

        # 2. Dense & BM25 Retrieval
        dense_results: list[dict[str, Any]] = []
        if use_vector and len(self.vector_store) > 0:
            q_vec = self.embedder.encode_queries([query])
            dense_results = self.vector_store.search(q_vec, top_k=self.dense_top_k)

        bm25_results: list[dict[str, Any]] = []
        if use_bm25 and len(self.bm25_retriever) > 0:
            bm25_results = self.bm25_retriever.search(query, top_k=self.bm25_top_k)

        # 3. RRF Fusion + KG-bridged Document Recall
        fused: dict[str, dict[str, Any]] = {}

        def _ensure_entry(doc: dict[str, Any]) -> dict[str, Any]:
            did = doc["doc_id"]
            if did not in fused:
                entry = dict(doc)
                entry["rrf_score"] = 0.0
                entry["kg_boost"] = 0.0
                entry["dense_score"] = 0.0
                fused[did] = entry
            return fused[did]

        for rank, doc in enumerate(dense_results, start=1):
            entry = _ensure_entry(doc)
            entry["rrf_score"] += 1.0 / (self.rrf_k + rank)
            entry["dense_score"] = max(entry["dense_score"], float(doc.get("score", 0.0)))

        for rank, doc in enumerate(bm25_results, start=1):
            entry = _ensure_entry(doc)
            entry["rrf_score"] += 1.0 / (self.rrf_k + rank)

        for doc_id in kg_linked_doc_ids:
            if doc_id in self._doc_by_id:
                entry = _ensure_entry(self._doc_by_id[doc_id])
                entry["kg_boost"] += 0.08
                entry["rrf_score"] += 0.04

        candidates = sorted(
            fused.values(),
            key=lambda x: x["rrf_score"] + x["kg_boost"],
            reverse=True,
        )[: self.rerank_candidates]

        for c in candidates:
            c["score"] = c["rrf_score"] + c["kg_boost"]

        # 4. Cross-encoder / Embedding Reranking
        if use_reranker and self.reranker is not None and candidates:
            final_docs = self.reranker.rerank(query, candidates, top_n=top_k)
        else:
            final_docs = candidates[:top_k]

        max_rel = 0.0
        if dense_results:
            max_rel = max(float(d.get("score", 0.0)) for d in dense_results[:3])
        if final_docs:
            max_rel = max(max_rel, max(float(d.get("dense_score", 0.0)) for d in final_docs))

        return HybridRetrievalResult(
            docs=final_docs,
            linked_entities=linked_entities,
            kg_result=kg_result,
            dense_hits=len(dense_results),
            bm25_hits=len(bm25_results),
            max_relevance_score=max_rel,
        )
