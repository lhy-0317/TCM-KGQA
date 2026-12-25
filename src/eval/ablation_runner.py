"""Automated 6-configuration ablation study and retrieval Recall@K curve runner."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

from tqdm import tqdm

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


def _clear_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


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
    if not eval_items:
        for k in ks:
            for m in methods:
                curve[m][str(k)] = 0.0
        return curve

    max_k = max(ks)
    rec_by_k: dict[str, dict[int, list[float]]] = {
        m: {k: [] for k in ks} for m in methods
    }

    for item in tqdm(eval_items, desc="[Recall@K 曲线评测]", unit="题"):
        q = item["question"]
        exp_ids = item["expected_doc_ids"]

        q_vec = embedder.encode_queries([q])
        v_hits_all = [d["doc_id"] for d in retriever.vector_store.search(q_vec, top_k=max_k)]
        b_hits_all = [d["doc_id"] for d in retriever.bm25_retriever.search(q, top_k=max_k)]
        h_res = retriever.retrieve(
            q, top_k=max_k, use_vector=True, use_bm25=True, use_kg=True, use_reranker=True
        )
        h_hits_all = [d["doc_id"] for d in h_res.docs]

        for k in ks:
            for m, all_hits in (("Vector", v_hits_all), ("BM25", b_hits_all), ("Hybrid", h_hits_all)):
                val = compute_retrieval_recall_at_k(all_hits[:k], exp_ids)
                if val is not None:
                    rec_by_k[m][k].append(val)

    for k in ks:
        for m in methods:
            vals = rec_by_k[m][k]
            curve[m][str(k)] = (sum(vals) / len(vals)) * 100.0 if vals else 0.0

    return curve


def _evaluate_pipeline(
    mode: str,
    label: str,
    pipeline: Any,
    benchmark: list[dict[str, Any]],
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    pbar = tqdm(benchmark, desc=f"[{label}]", unit="题")
    for item in pbar:
        t0 = time.perf_counter()
        if mode in ("no_rag", "baseline"):
            res = pipeline.answer(item["question"], use_rag=(mode != "no_rag"))
            kg_texts: list[str] = []
        else:
            res = pipeline.answer(item["question"], mode=mode)
            kg_texts = res.get("kg_texts", [])
        elapsed_s = time.perf_counter() - t0

        usage = res.get("usage") or {}
        comp_tokens = int(usage.get("completion_tokens", 0) or 0)
        if comp_tokens > 0 and elapsed_s > 0:
            pbar.set_postfix_str(f"{elapsed_s:.1f}s | {comp_tokens / elapsed_s:.1f} tok/s")
        else:
            pbar.set_postfix_str(f"{elapsed_s:.1f}s")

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
                "elapsed_s": round(elapsed_s, 3),
                "completion_tokens": comp_tokens,
                "prediction": pred,
            }
        )
    metrics = aggregate_metrics(records)
    print(
        f"  -> {label}: Acc={metrics['accuracy']:.1f}% | Contra={metrics['contraindication_accuracy']:.1f}% | "
        f"Refusal={metrics['refusal_accuracy']:.1f}% | CitF1={metrics['citation_f1']:.1f}% | "
        f"Halluc={metrics['hallucination_rate']:.1f}% | Avg={metrics['avg_latency_ms']:.0f}ms"
    )
    return metrics, records


def _save_outputs(
    out_dir: Path,
    summaries: list[dict[str, Any]],
    all_details: list[dict[str, Any]],
    meta_base: dict[str, Any],
    recall_curve: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    summary_payload = {
        **meta_base,
        "configs": summaries,
    }
    with open(out_dir / "ablation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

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

    if recall_curve is not None:
        with open(out_dir / "retrieval_recall_curve.json", "w", encoding="utf-8") as f:
            json.dump(recall_curve, f, ensure_ascii=False, indent=2)

    return summary_payload


def _try_load_checkpoint(
    ckpt_path: Path,
    expected_meta: dict[str, Any],
) -> tuple[dict[str, float], list[dict[str, Any]]] | None:
    if not ckpt_path.exists():
        return None
    try:
        with open(ckpt_path, "r", encoding="utf-8") as f:
            ckpt = json.load(f)
        meta = ckpt.get("meta") or {}
        for key in ("llm_model", "embedding_backend", "num_samples"):
            if meta.get(key) != expected_meta.get(key):
                print(
                    f"[Resume] 忽略旧断点 {ckpt_path.name}（{key} 不匹配: "
                    f"{meta.get(key)} != {expected_meta.get(key)}）"
                )
                return None
        return ckpt["metrics"], ckpt["records"]
    except Exception as exc:
        print(f"[Resume] 读取断点 {ckpt_path.name} 失败 ({exc})，将重新运行。")
        return None


def _save_checkpoint(
    ckpt_path: Path,
    meta: dict[str, Any],
    metrics: dict[str, float],
    records: list[dict[str, Any]],
) -> None:
    with open(ckpt_path, "w", encoding="utf-8") as f:
        json.dump(
            {"meta": meta, "metrics": metrics, "records": records},
            f,
            ensure_ascii=False,
            indent=2,
        )


def run_ablation(
    backend: str | None = None,
    embedder_backend: str | None = None,
    reranker_backend: str | None = None,
    lora_path: str | None = None,
    config_path: str | None = None,
    limit: int | None = None,
    results_dir: Path | None = None,
    max_new_tokens: int | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run full ablation suite with per-group checkpointing, optional resume, and recall curve."""
    settings = load_settings(config_path)
    if backend:
        settings.llm.backend = backend
    if embedder_backend:
        settings.embedding.backend = embedder_backend
    if reranker_backend:
        settings.reranker.backend = reranker_backend
    if max_new_tokens is not None:
        settings.llm.max_new_tokens = max_new_tokens

    out_dir = results_dir or settings.paths.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    embedder = create_embedder(
        settings.embedding,
        api_key=settings.llm.api_key,
        api_base_url=settings.llm.api_base_url,
    )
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

    benchmark = load_benchmark(settings.paths.eval_benchmark)
    if limit:
        benchmark = benchmark[:limit]

    backend_lower = settings.llm.backend.lower().strip()
    if backend_lower == "mock":
        expected_model_name = "mock-grounded-qwen3.5"
    elif backend_lower == "openai":
        expected_model_name = settings.llm.api_model_name
    else:
        expected_model_name = settings.llm.model_name

    meta_base = {
        "llm_backend": settings.llm.backend,
        "llm_model": expected_model_name,
        "embedding_backend": settings.embedding.backend,
        "reranker_backend": settings.reranker.backend,
        "max_new_tokens": settings.llm.max_new_tokens,
        "num_samples": len(benchmark),
    }

    llm: Any = None
    baseline_pipe: BaselineRAGPipeline | None = None
    graph_pipe: HybridGraphRAGPipeline | None = None

    summaries: list[dict[str, Any]] = []
    all_details: list[dict[str, Any]] = []

    for mode, label in ABLATION_CONFIGS:
        ckpt_path = out_dir / f"ablation_ckpt_{mode}.json"
        loaded = _try_load_checkpoint(ckpt_path, meta_base) if resume else None
        if loaded is not None:
            metrics, recs = loaded
            print(f"[Resume] 跳过已完成配置 {label}（已从断点加载 {len(recs)} 条记录）")
        else:
            if llm is None:
                llm = create_llm(settings.llm)
                meta_base["llm_model"] = llm.model_name
            if mode in ("no_rag", "baseline"):
                if baseline_pipe is None:
                    baseline_pipe = BaselineRAGPipeline(store, embedder, llm, top_k=settings.retrieval.top_k)
                pipe: Any = baseline_pipe
            else:
                if graph_pipe is None:
                    graph_pipe = HybridGraphRAGPipeline(
                        retriever=retriever,
                        llm=llm,
                        top_k=settings.retrieval.top_k,
                        memory_config=settings.memory,
                        guard_config=settings.guard,
                    )
                pipe = graph_pipe
            metrics, recs = _evaluate_pipeline(mode, label, pipe, benchmark)
            _save_checkpoint(ckpt_path, {**meta_base, "mode": mode, "label": label}, metrics, recs)
            _clear_cuda_cache()

        summaries.append({"mode": mode, "label": label, "metrics": metrics})
        all_details.extend(recs)
        _save_outputs(out_dir, summaries, all_details, meta_base)

    # Optional 6th config: Domain LoRA adapter if available
    active_lora = lora_path or settings.paths.lora_path
    if active_lora and Path(active_lora).exists() and settings.llm.backend == "local":
        lora_mode = "hybrid_lora"
        lora_label = "Hybrid + Domain LoRA (v0.4)"
        ckpt_path = out_dir / f"ablation_ckpt_{lora_mode}.json"
        loaded = _try_load_checkpoint(ckpt_path, meta_base) if resume else None
        if loaded is not None:
            metrics, recs = loaded
            print(f"[Resume] 跳过已完成配置 {lora_label}（已从断点加载 {len(recs)} 条记录）")
        else:
            if baseline_pipe is not None or graph_pipe is not None or llm is not None:
                baseline_pipe = None
                graph_pipe = None
                llm = None
                gc.collect()
                _clear_cuda_cache()
            lora_llm = create_llm(settings.llm, lora_path=active_lora)
            lora_pipe = HybridGraphRAGPipeline(
                retriever=retriever,
                llm=lora_llm,
                top_k=settings.retrieval.top_k,
                memory_config=settings.memory,
                guard_config=settings.guard,
            )
            metrics, recs = _evaluate_pipeline("hybrid_guarded", lora_label, lora_pipe, benchmark)
            _save_checkpoint(
                ckpt_path, {**meta_base, "mode": lora_mode, "label": lora_label}, metrics, recs
            )
            lora_pipe = None
            lora_llm = None
            gc.collect()
            _clear_cuda_cache()

        summaries.append({"mode": lora_mode, "label": lora_label, "metrics": metrics})
        all_details.extend(recs)
        _save_outputs(out_dir, summaries, all_details, meta_base)

    recall_curve = compute_recall_curve(benchmark, retriever, embedder)
    return _save_outputs(out_dir, summaries, all_details, meta_base, recall_curve=recall_curve)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full ablation study on TCM-GraphRAG.")
    parser.add_argument("--backend", choices=["mock", "local", "openai"], default=None)
    parser.add_argument("--embedder", choices=["tfidf", "qwen", "openai", "sentence_transformer"], default=None)
    parser.add_argument("--reranker", choices=["qwen", "embedding", "none"], default=None)
    parser.add_argument("--lora-path", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Override max_new_tokens for faster eval")
    parser.add_argument("--resume", action="store_true", help="Resume from saved per-mode checkpoints")
    args = parser.parse_args()

    res = run_ablation(
        backend=args.backend,
        embedder_backend=args.embedder,
        reranker_backend=args.reranker,
        lora_path=args.lora_path,
        config_path=args.config,
        limit=args.limit,
        results_dir=Path(args.results_dir) if args.results_dir else None,
        max_new_tokens=args.max_new_tokens,
        resume=args.resume,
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
