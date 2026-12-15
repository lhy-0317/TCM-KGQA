"""Benchmark evaluation script supporting v0.1 Baseline and v0.2 Hybrid GraphRAG modes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import load_settings
from src.data.preprocess import build_corpus_chunks, load_chunks
from src.eval.metrics import (
    aggregate_metrics,
    compute_citation_f1,
    compute_hallucination_rate,
    compute_item_accuracy,
    compute_retrieval_recall_at_k,
    compute_rouge_l,
    detect_refusal,
)
from src.kg.build_kg import build_tcm_kg
from src.kg.entity_linker import TCMEntityLinker
from src.kg.graph_store import NetworkXGraphStore, create_graph_store
from src.kg.multihop_reasoner import MultiHopReasoner
from src.models.embedding import create_embedder
from src.models.llm import create_llm
from src.pipeline.baseline_rag import BaselineRAGPipeline
from src.pipeline.graphrag_pipeline import HybridGraphRAGPipeline
from src.retrieval.bm25_retriever import TCMBM25Retriever
from src.retrieval.hybrid_retriever import HybridGraphRetriever
from src.retrieval.reranker import EmbeddingReranker, create_reranker
from src.retrieval.vector_store import VectorStore


def load_benchmark(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def _ensure_indices(settings, embedder) -> tuple[VectorStore, TCMBM25Retriever, Any]:
    if settings.paths.vector_index_dir.joinpath("meta.json").exists():
        store = VectorStore.load(settings.paths.vector_index_dir)
        chunks = store.documents
    else:
        if not settings.paths.chunks_file.exists():
            build_corpus_chunks(
                raw_dir=settings.paths.raw_dir,
                output_file=settings.paths.chunks_file,
                chunk_size=settings.data.chunk_size,
                chunk_overlap=settings.data.chunk_overlap,
                min_chunk_length=settings.data.min_chunk_length,
            )
        chunks = load_chunks(settings.paths.chunks_file)
        store = VectorStore.from_documents(chunks, embedder)
        store.save(settings.paths.vector_index_dir)

    if settings.paths.bm25_file.exists():
        bm25 = TCMBM25Retriever.load(settings.paths.bm25_file)
    else:
        bm25 = TCMBM25Retriever().fit(chunks)
        bm25.save(settings.paths.bm25_file)

    kg_store = create_graph_store(settings.kg, settings.paths.kg_file)
    if kg_store.stats().get("num_nodes", 0) == 0:
        build_tcm_kg(kg_store)
        if isinstance(kg_store, NetworkXGraphStore):
            kg_store.save(settings.paths.kg_file)

    return store, bm25, kg_store


def run_evaluation(
    mode: str = "hybrid_rerank",
    backend: str | None = None,
    embedder_backend: str | None = None,
    reranker_backend: str | None = None,
    config_path: str | None = None,
    limit: int | None = None,
    output_file: Path | None = None,
) -> dict[str, Any]:
    """Run quantitative evaluation on `tcm_eval_benchmark.jsonl` across modes."""
    settings = load_settings(config_path)
    if backend:
        settings.llm.backend = backend
    if embedder_backend:
        settings.embedding.backend = embedder_backend
    if reranker_backend:
        settings.reranker.backend = reranker_backend

    embedder = create_embedder(
        settings.embedding,
        api_key=settings.llm.api_key,
        api_base_url=settings.llm.api_base_url,
    )
    llm = create_llm(settings.llm)
    store, bm25, kg_store = _ensure_indices(settings, embedder)

    if mode in ("no_rag", "baseline"):
        pipeline: Any = BaselineRAGPipeline(
            vector_store=store,
            embedder=embedder,
            llm=llm,
            top_k=settings.retrieval.top_k,
        )
    else:
        linker = TCMEntityLinker(
            graph_store=kg_store,
            embedder=embedder,
            semantic_threshold=settings.kg.entity_link_threshold,
            legacy_ner_dir=settings.paths.legacy_ner_dir or None,
        )
        reasoner = MultiHopReasoner(kg_store)
        if settings.reranker.backend == "qwen" and settings.llm.backend == "mock":
            reranker = EmbeddingReranker(embedder)
        else:
            reranker = create_reranker(settings.reranker, embedder=embedder)

        retriever = HybridGraphRetriever(
            vector_store=store,
            embedder=embedder,
            bm25_retriever=bm25,
            entity_linker=linker,
            reasoner=reasoner,
            reranker=reranker,
            dense_top_k=settings.retrieval.dense_top_k,
            bm25_top_k=settings.retrieval.bm25_top_k,
            rerank_candidates=settings.retrieval.rerank_candidates,
            rrf_k=settings.retrieval.rrf_k,
            max_hops=settings.kg.max_hops,
            max_kg_triplets=settings.kg.max_triplets,
        )
        pipeline = HybridGraphRAGPipeline(
            retriever=retriever,
            llm=llm,
            top_k=settings.retrieval.top_k,
            memory_config=settings.memory,
            guard_config=settings.guard,
        )

    benchmark = load_benchmark(settings.paths.eval_benchmark)
    if limit:
        benchmark = benchmark[:limit]

    records: list[dict[str, Any]] = []
    for item in benchmark:
        if mode in ("no_rag", "baseline"):
            res = pipeline.answer(item["question"], use_rag=(mode != "no_rag"))
            kg_texts: list[str] = []
        else:
            res = pipeline.answer(item["question"], mode=mode)
            kg_texts = res.get("kg_texts", [])

        pred = res["answer"]
        refused = res["refused"] or detect_refusal(pred)
        retrieved_ids = res["retrieved_doc_ids"]
        expected_ids = item.get("expected_doc_ids") or []
        expected_kg = item.get("expected_kg_entities") or []

        c_prec, c_rec, c_f1 = compute_citation_f1(
            pred,
            retrieved_ids,
            expected_ids,
            num_kg_refs=len(kg_texts),
            expected_kg_entities=expected_kg,
            kg_texts=kg_texts,
        )
        records.append(
            {
                "id": item["id"],
                "category": item["category"],
                "should_refuse": bool(item.get("should_refuse")),
                "is_contraindication": bool(item.get("is_contraindication")),
                "refused": refused,
                "accuracy": compute_item_accuracy(pred, item, refused),
                "rouge_l": compute_rouge_l(pred, item.get("reference_answer", "")),
                "citation_precision": c_prec,
                "citation_recall": c_rec,
                "citation_f1": c_f1,
                "hallucination_rate": compute_hallucination_rate(
                    pred, item, retrieved_ids, len(kg_texts), refused
                ),
                "retrieval_recall": compute_retrieval_recall_at_k(retrieved_ids, expected_ids),
                "latency_ms": float(res["latency_ms"]),
                "prediction": pred,
            }
        )

    summary = aggregate_metrics(records)
    payload = {
        "mode": mode,
        "llm_backend": settings.llm.backend,
        "llm_model": llm.model_name,
        "embedding_backend": settings.embedding.backend,
        "summary": summary,
        "records": records,
    }

    out_path = output_file or (settings.paths.results_dir / f"eval_{mode}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TCM-GraphRAG across retrieval modes.")
    parser.add_argument(
        "--mode",
        choices=["no_rag", "baseline", "kg_only", "hybrid", "hybrid_rerank", "hybrid_guarded"],
        default="hybrid_guarded",
    )
    parser.add_argument("--backend", choices=["mock", "local", "openai"], default=None)
    parser.add_argument("--embedder", choices=["tfidf", "qwen", "openai", "sentence_transformer"], default=None)
    parser.add_argument("--reranker", choices=["qwen", "embedding", "none"], default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    out = Path(args.output) if args.output else None
    result = run_evaluation(
        mode=args.mode,
        backend=args.backend,
        embedder_backend=args.embedder,
        reranker_backend=args.reranker,
        config_path=args.config,
        limit=args.limit,
        output_file=out,
    )
    print(f"\n=== Evaluation Summary ({result['mode']} | {result['llm_model']}) ===")
    for k, v in result["summary"].items():
        print(f"  {k:<26}: {v:.2f}")


if __name__ == "__main__":
    main()
