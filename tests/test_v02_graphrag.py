"""Unit and integration tests for Milestone v0.2 (Hybrid GraphRAG)."""

from __future__ import annotations

from pathlib import Path

from src.data.tcm_seed_data import build_seed_documents
from src.kg.build_kg import build_tcm_kg
from src.kg.entity_linker import TCMEntityLinker
from src.kg.graph_store import NetworkXGraphStore
from src.kg.multihop_reasoner import MultiHopReasoner
from src.models.embedding import HashingTfidfEmbedder
from src.models.llm import MockGroundedLLM
from src.pipeline.graphrag_pipeline import HybridGraphRAGPipeline
from src.retrieval.bm25_retriever import TCMBM25Retriever
from src.retrieval.hybrid_retriever import HybridGraphRetriever
from src.retrieval.reranker import EmbeddingReranker
from src.retrieval.vector_store import VectorStore


def _build_test_components():
    docs = build_seed_documents()
    embedder = HashingTfidfEmbedder(n_features=512)
    vs = VectorStore.from_documents(docs, embedder)
    bm25 = TCMBM25Retriever().fit(docs)
    kg = NetworkXGraphStore()
    build_tcm_kg(kg)
    linker = TCMEntityLinker(kg, embedder=embedder, semantic_threshold=0.35)
    reasoner = MultiHopReasoner(kg)
    reranker = EmbeddingReranker(embedder)
    retriever = HybridGraphRetriever(
        vector_store=vs,
        embedder=embedder,
        bm25_retriever=bm25,
        entity_linker=linker,
        reasoner=reasoner,
        reranker=reranker,
    )
    return kg, linker, reasoner, bm25, retriever


def test_kg_build_save_and_reload(tmp_path: Path):
    kg = NetworkXGraphStore()
    stats = build_tcm_kg(kg)
    assert stats["num_nodes"] > 200
    assert stats["num_edges"] > 400

    kg_file = tmp_path / "tcm_kg.json"
    kg.save(kg_file)
    loaded = NetworkXGraphStore.load(kg_file)
    assert loaded.stats()["num_nodes"] == stats["num_nodes"]
    assert loaded.stats()["num_edges"] == stats["num_edges"]

    chain_herb = loaded.shortest_path_relations("半夏泻心汤", "附子", max_hops=3)
    assert len(chain_herb) == 2  # 半夏泻心汤 -> 半夏 -> 附子
    chain_formula = loaded.shortest_path_relations(
        "半夏泻心汤", "真武汤", max_hops=4, exclude_node_types={"Classic", "Meridian"}
    )
    assert len(chain_formula) == 3  # 半夏泻心汤 -> 半夏 -> 附子 <- 真武汤


def test_entity_linker_aliases_and_disambiguation():
    kg, linker, _, _, _ = _build_test_components()
    linked = linker.link("黑顺片和法半夏配伍时，炙甘草起到什么作用？")
    canonicals = {le.canonical: le for le in linked}
    assert "附子" in canonicals and canonicals["附子"].method == "alias"
    assert "半夏" in canonicals and canonicals["半夏"].method == "alias"
    assert "甘草" in canonicals and canonicals["甘草"].method == "alias"

    # Symptom-only semantic fallback
    sym_linked = linker.link("患者恶寒发热、无汗而喘、脉浮紧")
    assert len(sym_linked) > 0


def test_multihop_contraindications():
    _, linker, reasoner, _, _ = _build_test_components()

    # 18 Incompatibilities: 半夏泻心汤 (半夏) + 四逆汤 (附子)
    q1 = "半夏泻心汤和四逆汤同时服用是否存在配伍禁忌？"
    res1 = reasoner.reason(q1, linker.link(q1))
    assert len(res1.alerts) >= 1
    assert any(
        a.rule_type == "十八反" and {a.herb_a, a.herb_b} == {"半夏", "附子"}
        for a in res1.alerts
    )

    # 18 Incompatibilities: 十枣汤 (甘遂/京大戟/芫花) + 桂枝汤 (甘草)
    q2 = "十枣汤如果与含甘草的桂枝汤联合使用有什么禁忌？"
    res2 = reasoner.reason(q2, linker.link(q2))
    assert any(a.rule_type == "十八反" and "甘草" in {a.herb_a, a.herb_b} for a in res2.alerts)

    # 19 Antagonisms: 参苓白术散 (人参) + 失笑散 (五灵脂)
    q3 = "参苓白术散和失笑散可以同服吗？"
    res3 = reasoner.reason(q3, linker.link(q3))
    assert any(
        a.rule_type == "十九畏" and {a.herb_a, a.herb_b} == {"人参", "五灵脂"}
        for a in res3.alerts
    )

    # Pregnancy check: 血府逐瘀汤 + 孕妇
    q4 = "孕妇能直接服用血府逐瘀汤吗？"
    res4 = reasoner.reason(q4, linker.link(q4))
    assert any(a.rule_type == "妊娠禁忌" and a.severity == "禁用" for a in res4.alerts)


def test_bm25_and_hybrid_graphrag_pipeline(tmp_path: Path):
    _, _, _, bm25, retriever = _build_test_components()
    bm25_file = tmp_path / "bm25.json"
    bm25.save(bm25_file)
    bm25_reloaded = TCMBM25Retriever.load(bm25_file)
    hits = bm25_reloaded.search("半夏泻心汤 寒热错杂", top_k=3)
    assert hits and hits[0]["doc_id"] == "TCM-FORMULA-008"

    pipeline = HybridGraphRAGPipeline(retriever=retriever, llm=MockGroundedLLM(), top_k=5)
    for mode in ("kg_only", "hybrid", "hybrid_rerank"):
        out = pipeline.answer("半夏泻心汤和四逆汤同时服用是否存在配伍禁忌？", mode=mode)
        assert "半夏" in out["answer"] and "附子" in out["answer"]
        assert "十八反" in out["answer"]
        assert len(out["alerts"]) >= 1
