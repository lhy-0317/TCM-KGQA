"""Unit and integration tests for Milestone v0.1 (Baseline Vector RAG)."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import load_settings
from src.data.preprocess import build_corpus_chunks, clean_tcm_text, load_chunks, split_text_semantic
from src.data.tcm_seed_data import (
    EIGHTEEN_INCOMPATIBILITIES,
    NINETEEN_ANTAGONISMS,
    TCM_FORMULAS,
    TCM_HERBS,
    build_seed_documents,
)
from src.eval.metrics import (
    compute_citation_f1,
    compute_item_accuracy,
    compute_retrieval_recall_at_k,
    compute_rouge_l,
)
from src.models.embedding import HashingTfidfEmbedder
from src.models.llm import MockGroundedLLM, split_thinking_trace
from src.pipeline.baseline_rag import BaselineRAGPipeline
from src.retrieval.vector_store import VectorStore


def test_settings_load_and_paths():
    settings = load_settings()
    assert settings.project.name == "TCM-GraphRAG"
    assert settings.paths.eval_benchmark.exists()
    assert settings.llm.model_name.startswith("Qwen/")


def test_seed_data_integrity():
    assert len(TCM_HERBS) >= 80
    assert len(TCM_FORMULAS) >= 40
    assert len(EIGHTEEN_INCOMPATIBILITIES) == 3
    assert len(NINETEEN_ANTAGONISMS) >= 9
    herb_names = {h["name"] for h in TCM_HERBS}
    for formula in TCM_FORMULAS:
        for item in formula["composition"]:
            assert item["herb"] in herb_names, f"{item['herb']} missing from TCM_HERBS"


def test_cleaning_chunking_and_dedup(tmp_path: Path):
    dirty = "<div>麻黄汤出自《伤寒论》。\u3000\u3000治外感风寒表实证。</div>\n\n\n\n发汗解表。"
    cleaned = clean_tcm_text(dirty)
    assert "<div>" not in cleaned
    assert "\n\n\n" not in cleaned

    long_text = "。" .join([f"第{i}条：太阳病头痛发热恶寒无汗而喘者麻黄汤主之" for i in range(40)]) + "。"
    chunks = split_text_semantic(long_text, chunk_size=120, overlap=20)
    assert len(chunks) > 2
    assert all(len(c) <= 120 for c in chunks)

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    out_file = tmp_path / "processed" / "chunks.jsonl"
    stats = build_corpus_chunks(raw_dir, out_file, chunk_size=512, chunk_overlap=64)
    assert stats["seed_docs"] == len(build_seed_documents())
    assert stats["total_chunks"] >= stats["seed_docs"]
    loaded = load_chunks(out_file)
    assert len(loaded) == stats["total_chunks"]


def test_vector_store_save_load_and_search(tmp_path: Path):
    docs = build_seed_documents()
    embedder = HashingTfidfEmbedder(n_features=512)
    store = VectorStore.from_documents(docs, embedder)
    assert len(store) == len(docs)

    save_dir = tmp_path / "vs"
    store.save(save_dir)
    reloaded = VectorStore.load(save_dir)
    assert len(reloaded) == len(docs)

    q_vec = embedder.encode_queries(["麻黄汤的组成和主治是什么？"])
    hits = reloaded.search(q_vec, top_k=3)
    assert len(hits) == 3
    assert any("麻黄汤" in h["text"] for h in hits)


def test_thinking_parser_and_baseline_pipeline():
    raw = "<think>先检查麻黄汤的组成和功效。</think>\n麻黄汤出自《伤寒论》，主治风寒表实证。"
    ans, think = split_thinking_trace(raw)
    assert "先检查" in think
    assert "<think>" not in ans
    assert "麻黄汤" in ans

    docs = build_seed_documents()
    embedder = HashingTfidfEmbedder(n_features=512)
    store = VectorStore.from_documents(docs, embedder)
    llm = MockGroundedLLM()
    pipeline = BaselineRAGPipeline(store, embedder, llm, top_k=5)

    res = pipeline.answer("麻黄汤出自哪部著作？主治什么证候？")
    assert "麻黄汤" in res["answer"]
    assert "[Doc-" in res["answer"]
    assert not res["refused"]

    ood = pipeline.answer("请用 Python 写一段快速排序代码")
    assert ood["refused"]


def test_eval_benchmark_schema_and_metrics():
    settings = load_settings()
    items = []
    with open(settings.paths.eval_benchmark, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    assert len(items) >= 50
    categories = {it["category"] for it in items}
    assert categories == {
        "single_hop",
        "multi_hop_contraindication",
        "syndrome_differentiation",
        "cmb_exam_mcq",
        "ood_refusal",
    }

    prec, rec, f1 = compute_citation_f1(
        "麻黄汤出自《伤寒论》 [Doc-1]。",
        ["TCM-FORMULA-001", "TCM-HERB-039"],
        ["TCM-FORMULA-001"],
    )
    assert prec == 1.0 and rec == 1.0 and f1 == 1.0
    assert compute_retrieval_recall_at_k(["TCM-FORMULA-001-C1"], ["TCM-FORMULA-001"]) == 1.0
    assert compute_rouge_l("麻黄汤主治外感风寒表实证", "麻黄汤主治外感风寒表实证") == 1.0
    assert compute_item_accuracy("麻黄汤出自伤寒论，麻黄主治外感风寒表实证", items[0], False) == 1.0
