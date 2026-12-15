"""Unit and integration tests for Milestone v0.3 (Multi-turn, >32K Context, Guards, AutoKG)."""

from __future__ import annotations

from src.config import GuardConfig, MemoryConfig
from src.data.tcm_seed_data import build_seed_documents
from src.kg.auto_extractor import AutoKGExtractor
from src.kg.build_kg import build_tcm_kg
from src.kg.entity_linker import TCMEntityLinker
from src.kg.graph_store import NetworkXGraphStore
from src.kg.multihop_reasoner import MultiHopReasoner
from src.models.embedding import HashingTfidfEmbedder
from src.models.llm import MockGroundedLLM
from src.pipeline.citation_guard import CitationVerifier, RefusalGuard
from src.pipeline.graphrag_pipeline import HybridGraphRAGPipeline
from src.pipeline.memory import LongContextMemoryManager, estimate_tokens
from src.retrieval.bm25_retriever import TCMBM25Retriever
from src.retrieval.hybrid_retriever import HybridGraphRetriever
from src.retrieval.reranker import EmbeddingReranker
from src.retrieval.vector_store import VectorStore


def _make_v03_pipeline():
    docs = build_seed_documents()
    embedder = HashingTfidfEmbedder(n_features=512)
    vs = VectorStore.from_documents(docs, embedder)
    bm25 = TCMBM25Retriever().fit(docs)
    kg = NetworkXGraphStore()
    build_tcm_kg(kg)
    linker = TCMEntityLinker(kg, embedder=embedder, semantic_threshold=0.35)
    reasoner = MultiHopReasoner(kg)
    retriever = HybridGraphRetriever(
        vector_store=vs,
        embedder=embedder,
        bm25_retriever=bm25,
        entity_linker=linker,
        reasoner=reasoner,
        reranker=EmbeddingReranker(embedder),
    )
    pipeline = HybridGraphRAGPipeline(
        retriever=retriever,
        llm=MockGroundedLLM(),
        top_k=5,
        memory_config=MemoryConfig(max_context_tokens=32768, history_window_turns=3),
        guard_config=GuardConfig(),
    )
    return kg, linker, pipeline


def test_multiturn_coreference_and_sliding_compression():
    _, _, pipeline = _make_v03_pipeline()

    r1 = pipeline.chat("半夏泻心汤的药物组成和主治证候是什么？", session_id="s1")
    assert "半夏" in r1["answer"] and not r1["refused"]

    # Follow-up pronoun "它" must rewrite to 半夏泻心汤 and trigger 18-incompatibilities check with 四逆汤
    r2 = pipeline.chat("它和四逆汤同时服用存在配伍禁忌吗？", session_id="s1")
    assert "半夏泻心汤" in r2["rewritten_query"]
    assert len(r2["alerts"]) >= 1
    assert "十八反" in r2["answer"]

    # Push extra turns to trigger sliding window compression (window=3)
    pipeline.chat("麻黄汤的主治是什么？", session_id="s1")
    pipeline.chat("桂枝汤呢？", session_id="s1")
    pipeline.chat("六味地黄丸由哪些药组成？", session_id="s1")
    sess = pipeline.memory.get_session("s1")
    assert len(sess.turns) <= 3
    assert "曾问" in sess.compressed_summary


def test_long_context_over_32k_tokens():
    _, _, pipeline = _make_v03_pipeline()
    filler = (
        "【临床医案】患者脾胃虚弱，纳差便溏，苔薄白脉细缓，当健脾益气和胃。\n"
    )
    needle = "【第188号病例核心记录】温胆汤合四逆汤加减时，因半夏与附子属十八反禁用配伍，必须调整处方。\n"
    # Build >34k tokens text
    repeats = 1100
    haystack = (filler * (repeats // 2)) + needle + (filler * (repeats // 2))
    assert estimate_tokens(haystack) > 32768

    res = pipeline.chat(
        "第188号病例核心记录中提到什么配伍风险？",
        session_id="longctx",
        extra_long_context=haystack,
    )
    assert not res["refused"]
    assert res["long_context_stats"]["raw_tokens"] > 32768
    assert res["long_context_stats"]["kept_tokens"] <= pipeline.memory.long_doc_token_budget
    assert res["context_tokens"] <= pipeline.memory.max_context_tokens
    assert "十八反" in res["answer"] or "半夏" in res["answer"]


def test_citation_verifier_and_refusal_guard():
    verifier = CitationVerifier()
    rep = verifier.verify("麻黄汤出自伤寒论 [Doc-1] [KG-1] [Doc-99]。", num_docs=3, num_kg=2)
    assert rep.valid_refs == ["Doc-1", "KG-1"]
    assert rep.invalid_refs == ["Doc-99"]
    assert abs(rep.support_ratio - (2 / 3)) < 1e-6
    assert "[Doc-99]" not in rep.cleaned_answer

    _, _, pipeline = _make_v03_pipeline()
    ood1 = pipeline.chat("请帮我用 Python 写一段快速排序代码", session_id="ood")
    assert ood1["refused"]

    ood2 = pipeline.chat("《本草纲目》记载的“玄虚草”是什么性味归经？", session_id="ood2")
    assert ood2["refused"]

    # Stream chat smoke check
    events = list(pipeline.stream_chat("生脉散由哪三味药组成？", session_id="stream"))
    assert any(e["type"] == "token" for e in events)
    final_ev = [e for e in events if e["type"] == "final"][0]
    assert "人参" in final_ev["result"]["answer"]


def test_auto_kg_extractor_and_dedup():
    kg, linker, _ = _make_v03_pipeline()
    extractor = AutoKGExtractor(graph_store=kg, llm=MockGroundedLLM(), entity_linker=linker)

    text = (
        "温胆汤出自《三因极一病证方论》，由半夏、竹茹、枳实、陈皮、甘草、茯苓组成。"
        "温胆汤功用为理气化痰，主治胆郁痰扰证。"
        "竹茹归肺、胃经。"
    )
    rep1 = extractor.extract_and_ingest(text, source_name="test_classic", commit=True)
    assert rep1.extracted_count >= 8
    assert rep1.added_relations >= 8
    assert kg.get_entity("温胆汤") is not None
    assert kg.get_entity("竹茹") is not None
    assert any("半夏" in w for w in rep1.warnings)

    # Second run on same text should skip duplicates
    rep2 = extractor.extract_and_ingest(text, source_name="test_classic", commit=True)
    assert rep2.added_relations == 0
    assert rep2.skipped_duplicates == rep1.added_relations
