"""Shared stateful controller backing both Gradio (`app.py`) and Streamlit (`app_streamlit.py`) UIs."""

from __future__ import annotations

import html
from typing import Any, Iterator

from src.config import Settings, load_settings
from src.eval.eval_benchmark import _ensure_indices
from src.kg.auto_extractor import AutoKGExtractor
from src.kg.entity_linker import TCMEntityLinker
from src.kg.graph_store import NetworkXGraphStore
from src.kg.multihop_reasoner import MultiHopReasoner
from src.models.embedding import create_embedder
from src.models.llm import create_llm
from src.pipeline.graphrag_pipeline import HybridGraphRAGPipeline
from src.retrieval.hybrid_retriever import HybridGraphRetriever
from src.retrieval.reranker import EmbeddingReranker, create_reranker
from src.ui.graph_viz import build_subgraph_figure, render_subgraph_html

EXAMPLE_QUESTIONS: list[str] = [
    "半夏泻心汤和四逆汤同时服用是否存在配伍禁忌？请说明具体药物路径。",
    "患者恶寒发热、头身疼痛、无汗而喘、脉浮紧，应辨证为何证？推荐何方？",
    "黑顺片和炙甘草分别对应哪味标准中药？各有何功效？",
    "参苓白术散和失笑散联合使用有没有十九畏禁忌？",
    "孕妇患胸痹血瘀时，能否直接服用血府逐瘀汤？",
    "请用 Python 写一段快速排序代码（测试域外拒识）",
]


class TCMAppController:
    """Encapsulates index loading, multi-turn QA, subgraph visualization, and live AutoKG."""

    def __init__(
        self,
        settings: Settings | None = None,
        backend_override: str | None = None,
        embedder_override: str | None = None,
        reranker_override: str | None = None,
        lora_path: str | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        if backend_override:
            self.settings.llm.backend = backend_override
        if embedder_override:
            self.settings.embedding.backend = embedder_override
        if reranker_override:
            self.settings.reranker.backend = reranker_override

        self.embedder = create_embedder(
            self.settings.embedding,
            api_key=self.settings.llm.api_key,
            api_base_url=self.settings.llm.api_base_url,
        )
        self.llm = create_llm(self.settings.llm, lora_path=lora_path or self.settings.paths.lora_path or None)
        self.vector_store, self.bm25, self.kg_store = _ensure_indices(self.settings, self.embedder)

        self.linker = TCMEntityLinker(
            graph_store=self.kg_store,
            embedder=self.embedder,
            semantic_threshold=self.settings.kg.entity_link_threshold,
            legacy_ner_dir=self.settings.paths.legacy_ner_dir or None,
        )
        self.reasoner = MultiHopReasoner(self.kg_store)
        if self.settings.reranker.backend == "qwen" and self.settings.llm.backend == "mock":
            self.reranker = EmbeddingReranker(self.embedder)
        else:
            self.reranker = create_reranker(self.settings.reranker, embedder=self.embedder)

        self.retriever = HybridGraphRetriever(
            vector_store=self.vector_store,
            embedder=self.embedder,
            bm25_retriever=self.bm25,
            entity_linker=self.linker,
            reasoner=self.reasoner,
            reranker=self.reranker,
            dense_top_k=self.settings.retrieval.dense_top_k,
            bm25_top_k=self.settings.retrieval.bm25_top_k,
            rerank_candidates=self.settings.retrieval.rerank_candidates,
            rrf_k=self.settings.retrieval.rrf_k,
            max_hops=self.settings.kg.max_hops,
            max_kg_triplets=self.settings.kg.max_triplets,
        )
        self.pipeline = HybridGraphRAGPipeline(
            retriever=self.retriever,
            llm=self.llm,
            top_k=self.settings.retrieval.top_k,
            memory_config=self.settings.memory,
            guard_config=self.settings.guard,
        )
        self.extractor = AutoKGExtractor(
            graph_store=self.kg_store,
            llm=self.llm,
            entity_linker=self.linker,
        )

    @staticmethod
    def format_alerts_html(alerts: list[dict[str, Any]], refused: bool, refusal_reason: str) -> str:
        if refused:
            return (
                "<div style='padding:12px 16px;background:#fefcbf;border-left:5px solid #d69e2e;"
                "border-radius:6px;margin-bottom:8px;'>"
                f"<b>⚠️ 安全拒识触发</b>：{html.escape(refusal_reason or '超出知识库覆盖范围或证据不足')}</div>"
            )
        if not alerts:
            return (
                "<div style='padding:10px 14px;background:#f0fff4;border-left:5px solid #38a169;"
                "border-radius:6px;color:#22543d;'>✅ 未检测到十八反、十九畏或明确妊娠禁忌冲突。</div>"
            )
        items = "".join(
            f"<li><b>[{html.escape(a['rule_type'])}·{html.escape(a['severity'])}]</b> "
            f"{html.escape(a['path_description'])} — {html.escape(a.get('note', ''))}</li>"
            for a in alerts
        )
        return (
            "<div style='padding:12px 16px;background:#fff5f5;border-left:5px solid #e53e3e;"
            "border-radius:6px;color:#742a2a;'>"
            f"<b>🚨 检测到配伍/用药禁忌告警（{len(alerts)} 项）</b><ul style='margin:6px 0 0 18px;'>{items}</ul></div>"
        )

    @staticmethod
    def format_citations_markdown(res: dict[str, Any]) -> str:
        parts: list[str] = []
        if res.get("kg_texts"):
            parts.append("### 🔗 知识图谱推理路径 `[KG-j]`")
            for idx, line in enumerate(res["kg_texts"], start=1):
                parts.append(f"- **`[KG-{idx}]`** {line.split(']', 1)[-1].strip()}")

        if res.get("retrieved_docs"):
            parts.append("\n### 📚 混合检索文献证据 `[Doc-i]`")
            for idx, doc in enumerate(res["retrieved_docs"], start=1):
                snippet = doc["text"].replace("\n", " ")[:240]
                score = float(doc.get("score", 0.0))
                parts.append(
                    f"- **`[Doc-{idx}]`** `{doc.get('doc_id', '')}` ({doc.get('source', '')}, score={score:.4f})：{snippet}"
                )

        crep = res.get("citation_report") or {}
        parts.append(
            f"\n> 引用核验：已引用 `{crep.get('valid_refs', [])}` | "
            f"拦截非法引用 `{crep.get('invalid_refs', [])}` | "
            f"支撑率 `{crep.get('support_ratio', 1.0) * 100:.1f}%`"
        )
        return "\n".join(parts) if parts else "暂无检索引用。"

    @staticmethod
    def format_diagnostics_markdown(res: dict[str, Any]) -> str:
        ents = "、".join(
            f"`{le['canonical']}` ({le['entity_type']}/{le['method']})"
            for le in res.get("linked_entities", [])
        ) or "无"
        lines = [
            f"- **模型后端**：`{res.get('model_name', '')}` | **检索模式**：`{res.get('mode', '')}`",
            f"- **改写后独立查询**：{res.get('rewritten_query', res.get('question', ''))}",
            f"- **链接知识图谱实体**：{ents}",
            f"- **上下文 Token 估算**：`{res.get('context_tokens', 0)}` tokens",
        ]
        if res.get("long_context_stats"):
            lines.append(f"- **>32K 长文档分段统计**：`{res['long_context_stats']}`")
        if res.get("thinking"):
            lines.append(f"\n### 🧠 思维链推理轨迹 (`<think>`)\n```text\n{res['thinking']}\n```")
        return "\n".join(lines)

    def format_ui_bundle(self, res: dict[str, Any], include_plotly_fig: bool = False) -> dict[str, Any]:
        alerts_html = self.format_alerts_html(
            res.get("alerts", []), res.get("refused", False), res.get("refusal_reason", "")
        )
        citations_md = self.format_citations_markdown(res)
        diag_md = self.format_diagnostics_markdown(res)
        subgraph_html = render_subgraph_html(
            self.kg_store,
            res.get("kg_paths", []),
            res.get("linked_entities", []),
            res.get("alerts", []),
        )
        out = {
            "result": res,
            "alerts_html": alerts_html,
            "citations_md": citations_md,
            "diagnostics_md": diag_md,
            "subgraph_html": subgraph_html,
        }
        if include_plotly_fig:
            out["plotly_fig"] = build_subgraph_figure(
                self.kg_store,
                res.get("kg_paths", []),
                res.get("linked_entities", []),
                res.get("alerts", []),
            )
        return out

    def handle_chat(
        self,
        question: str,
        session_id: str = "ui",
        mode: str = "hybrid_guarded",
        enable_thinking: bool = False,
        extra_long_context: str = "",
        include_plotly_fig: bool = False,
    ) -> dict[str, Any]:
        res = self.pipeline.chat(
            question=question,
            session_id=session_id,
            mode=mode,
            enable_thinking=enable_thinking,
            extra_long_context=extra_long_context or None,
        )
        return self.format_ui_bundle(res, include_plotly_fig=include_plotly_fig)

    def handle_stream_chat(
        self,
        question: str,
        session_id: str = "ui",
        mode: str = "hybrid_guarded",
        enable_thinking: bool = False,
        extra_long_context: str = "",
    ) -> Iterator[dict[str, Any]]:
        for ev in self.pipeline.stream_chat(
            question=question,
            session_id=session_id,
            mode=mode,
            enable_thinking=enable_thinking,
            extra_long_context=extra_long_context or None,
        ):
            if ev["type"] == "token":
                yield {"type": "token", "delta": ev["delta"]}
            else:
                yield {"type": "final", **self.format_ui_bundle(ev["result"])}

    def handle_auto_extract(
        self,
        text: str,
        source_name: str = "在线上传古籍/医案",
        save_to_disk: bool = True,
    ) -> dict[str, Any]:
        report = self.extractor.extract_and_ingest(text, source_name=source_name, commit=True)
        # Refresh entity linker & reasoner immediately so new triplets are queryable right away
        self.linker = TCMEntityLinker(
            graph_store=self.kg_store,
            embedder=self.embedder,
            semantic_threshold=self.settings.kg.entity_link_threshold,
            legacy_ner_dir=self.settings.paths.legacy_ner_dir or None,
        )
        self.retriever.entity_linker = self.linker
        if save_to_disk and isinstance(self.kg_store, NetworkXGraphStore):
            self.kg_store.save(self.settings.paths.kg_file)
        return {
            "report": report.model_dump(mode="json"),
            "kg_stats": self.kg_store.stats(),
        }
