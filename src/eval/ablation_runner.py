"""Automated 6-configuration ablation study and retrieval Recall@K curve runner."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import load_settings
from src.eval.eval_benchmark import _ensure_indices, load_benchmark
from src.eval.metrics import (
    aggregate_metrics,
    compute_citation_f1,
    compute_hallucination_rate,
    compute_item_accuracy,
    compute_retrieval_recall_at_k,
    compute_rouge_l,
    detect_refusal,
)
from src.kg.entity_linker import TCMEntityLinker
from src.kg.multihop_reasoner import MultiHopReasoner
from src.models.embedding import create_embedder
from src.models.llm import create_llm
from src.pipeline.baseline_rag import BaselineRAGPipeline
from src.pipeline.graphrag_pipeline import HybridGraphRAGPipeline
from src.retrieval.hybrid_retriever import HybridGraphRetriever
from src.retrieval.reranker import EmbeddingReranker, create_reranker

ABLATION_CONFIGS: list[tuple[str, str]] = [
    ("no_rag", "No-RAG (Base LLM)"),
    ("baseline", "Vector-RAG (v0.1)"),
    ("kg_only", "KG-Only (v0.2)"),
    ("hybrid", "Hybrid GraphRAG"),
    ("hybrid_guarded", "Hybrid + Reranker + Guard (v0.3)"),
]


def compute_recall_curve(
    benchmark: list[dict[str, Any]],
    retriever: HybridGraphRetriever,
    embedder: Any,
    ks: tuple[int, ...] = (1, 3, 5, 8, 10),
) -> dict[str, dict[str, float]]:
    """Compute true Recall@K across Vector, BM25, and Hybrid retrieval on items with expected docs."""
    eval_items = [it for it in benchmark if it.get("expected_doc_ids")]
    methods = ("Vector", "BM25", "Hybrid")
    curve: dict[str, dict[str, float]] = {m: {} for m in methods}

    for k in ks:
        rec_vec: list[float] = []
        rec_bm25: list[float] = []
        rec_hyb: list[float] = []
        for item in eval_items:
            q = item["question"]
            exp_ids = item["expected_doc_ids"]

            q_vec = embedder.encode_queries([q])
            v_hits = [d["doc_id"] for d in retriever.vector_store.search(q_vec, top_k=k)]
            b_hits = [d["doc_id"] for d in retriever.bm25_retriever.search(q, top_k=k)]
            h_res = retriever.retrieve(
                q, top_k=k, use_vector=True, use_bm25=True, use_kg=True, use_reranker=True
            )
            h_hits = [d["doc_id"] for d in h_res.docs]

            for arr, hits in ((rec_vec, v_hits), (rec_bm25, b_hits), (rec_hyb, h_hits)):
                val = compute_retrieval_recall_at_k(hits, exp_ids)
                if val is not None:
                    arr.append(val)

        curve["Vector"][str(k)] = (sum(rec_vec) / len(rec_vec)) * 100.0 if rec_vec else 0.0
        curve["BM25"][str(k)] = (sum(rec_bm25) / len(rec_bm25)) * 100.0 if rec_bm25 else 0.0
        curve["Hybrid"][str(k)] = (sum(rec_hyb) / len(rec_hyb)) * 100.0 if rec_hyb else 0.0

    return curve


def _evaluate_pipeline(
    mode: str,
    label: str,
    pipeline: Any,
    benchmark: list[dict[str, Any]],
) -> tuple[dict[str, float], list[dict[str, Any]]]:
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
                "mode": mode,
                "label": label,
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
    return aggregate_metrics(records), records


def run_ablation(
    backend: str | None = None,
    embedder_backend: str | None = None,
    reranker_backend: str | None = None,
    lora_path: str | None = None,
    config_path: str | None = None,
    limit: int | None = None,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full ablation suite and save summary JSON, markdown table, details JSONL, and recall curve."""
    settings = load_settings(config_path)
    if backend:
        settings.llm.backend = backend
    if embedder_backend:
        settings.embedding.backend = embedder_backend
    if reranker_backend:
        settings.reranker.backend = reranker_backend

    out_dir = results_dir or settings.paths.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    embedder = create_embedder(
        settings.embedding,
        api_key=settings.llm.api_key,
        api_base_url=settings.llm.api_base_url,
    )
    llm = create_llm(settings.llm)
    store, bm25, kg_store = _ensure_indices(settings, embedder)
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

    baseline_pipe = BaselineRAGPipeline(store, embedder, llm, top_k=settings.retrieval.top_k)
    graph_pipe = HybridGraphRAGPipeline(
        retriever=retriever,
        llm=llm,
        top_k=settings.retrieval.top_k,
        memory_config=settings.memory,
        guard_config=settings.guard,
    )

    benchmark = load_benchmark(settings.paths.eval_benchmark)
    if limit:
        benchmark = benchmark[:limit]

    summaries: list[dict[str, Any]] = []
    all_details: list[dict[str, Any]] = []

    for mode, label in ABLATION_CONFIGS:
        pipe = baseline_pipe if mode in ("no_rag", "baseline") else graph_pipe
        metrics, recs = _evaluate_pipeline(mode, label, pipe, benchmark)
        summaries.append({"mode": mode, "label": label, "metrics": metrics})
        all_details.extend(recs)

    # Optional 6th config: Domain LoRA adapter if available
    active_lora = lora_path or settings.paths.lora_path
    if active_lora and Path(active_lora).exists() and settings.llm.backend == "local":
        lora_llm = create_llm(settings.llm, lora_path=active_lora)
        lora_pipe = HybridGraphRAGPipeline(
            retriever=retriever,
            llm=lora_llm,
            top_k=settings.retrieval.top_k,
            memory_config=settings.memory,
            guard_config=settings.guard,
        )
        metrics, recs = _evaluate_pipeline(
            "hybrid_guarded", "Hybrid + Domain LoRA (v0.4)", lora_pipe, benchmark
        )
        summaries.append({"mode": "hybrid_lora", "label": "Hybrid + Domain LoRA (v0.4)", "metrics": metrics})
        all_details.extend(recs)

    recall_curve = compute_recall_curve(benchmark, retriever, embedder)

    summary_payload = {
        "llm_backend": settings.llm.backend,
        "llm_model": llm.model_name,
        "embedding_backend": settings.embedding.backend,
        "num_samples": len(benchmark),
        "configs": summaries,
    }

    with open(out_dir / "ablation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    with open(out_dir / "retrieval_recall_curve.json", "w", encoding="utf-8") as f:
        json.dump(recall_curve, f, ensure_ascii=False, indent=2)

    with open(out_dir / "ablation_details.jsonl", "w", encoding="utf-8") as f:
        for rec in all_details:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    md_lines = [
        "| 配置名称 | Overall Acc (%) | 禁忌多跳 Acc (%) | 拒识 Acc (%) | Citation F1 (%) | 幻觉率 (%) | Recall@5 (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cfg in summaries:
        m = cfg["metrics"]
        rec_str = "—" if cfg["mode"] in ("no_rag", "kg_only") else f"{m['retrieval_recall_at_k']:.1f}"
        md_lines.append(
            f"| {cfg['label']} | {m['accuracy']:.1f} | {m['contraindication_accuracy']:.1f} | "
            f"{m['refusal_accuracy']:.1f} | {m['citation_f1']:.1f} | {m['hallucination_rate']:.1f} | {rec_str} |"
        )
    with open(out_dir / "ablation_table.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full ablation study on TCM-GraphRAG.")
    parser.add_argument("--backend", choices=["mock", "local", "openai"], default=None)
    parser.add_argument("--embedder", choices=["tfidf", "qwen", "openai", "sentence_transformer"], default=None)
    parser.add_argument("--reranker", choices=["qwen", "embedding", "none"], default=None)
    parser.add_argument("--lora-path", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    res = run_ablation(
        backend=args.backend,
        embedder_backend=args.embedder,
        reranker_backend=args.reranker,
        lora_path=args.lora_path,
        config_path=args.config,
        limit=args.limit,
    )
    print(f"\n=== Ablation Study Complete ({res['llm_model']}, n={res['num_samples']}) ===")
    for cfg in res["configs"]:
        m = cfg["metrics"]
        print(
            f"  {cfg['label']:<36} | Acc={m['accuracy']:.1f}% | Contra={m['contraindication_accuracy']:.1f}% | "
            f"Refusal={m['refusal_accuracy']:.1f}% | CitF1={m['citation_f1']:.1f}% | Halluc={m['hallucination_rate']:.1f}%"
        )


if __name__ == "__main__":
    main()
