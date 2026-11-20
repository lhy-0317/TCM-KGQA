"""v0.2 Hybrid GraphRAG Pipeline integrating Entity Linking, Multi-hop KG, RRF, and Reranking."""

from __future__ import annotations

from typing import Any

from src.models.llm import BaseLLM
from src.retrieval.hybrid_retriever import HybridGraphRetriever, HybridRetrievalResult

GRAPHRAG_SYSTEM_PROMPT = """你是一名严谨的中医中药领域智能专家助手。请严格遵循以下规范回答用户问题：
1. 必须优先依据下方【配伍禁忌告警】、【知识图谱多跳路径 [KG-j]】与【文献参考资料 [Doc-i]】进行推理与作答。
2. 在回答中引用具体事实或药理依据时，必须用 [KG-j] 或 [Doc-i] 标注对应来源编号，禁止捏造不存在的编号。
3. 若发现十八反、十九畏或妊娠禁忌告警，必须在回答最前面醒目提示风险及具体多跳路径。
4. 若参考资料与图谱中均无足够依据（或问题属于非中医领域），请明确拒答并说明依据不足，严禁编造。
5. 回答结构建议采用：【辨证与方药解析】【配伍与禁忌校验】【安全提示】."""


class HybridGraphRAGPipeline:
    """v0.2 Hybrid GraphRAG pipeline supporting `kg_only`, `hybrid`, and `hybrid_rerank`."""

    def __init__(
        self,
        retriever: HybridGraphRetriever,
        llm: BaseLLM,
        top_k: int = 5,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k

    def _build_context_block(self, res: HybridRetrievalResult) -> tuple[str, list[str]]:
        sections: list[str] = []

        if res.linked_entities:
            ent_str = "、".join(
                f"{le.canonical}({le.entity_type}, {le.method})" for le in res.linked_entities
            )
            sections.append(f"【识别与链接实体】\n{ent_str}")

        if res.kg_result.alerts:
            alert_lines = [
                f"- [{a.rule_type}·{a.severity}] {a.path_description} ({a.note})"
                for a in res.kg_result.alerts
            ]
            sections.append("【配伍禁忌告警】\n" + "\n".join(alert_lines))

        kg_lines = res.kg_result.to_kg_context_lines()
        if kg_lines:
            sections.append("【知识图谱多跳路径】\n" + "\n".join(kg_lines))

        if res.docs:
            doc_lines = [
                f"[Doc-{i}] ({d.get('doc_id', '')}) {d['text']}"
                for i, d in enumerate(res.docs, start=1)
            ]
            sections.append("【文献参考资料】\n" + "\n".join(doc_lines))

        if not kg_lines and not res.docs:
            sections.append("未检索到相关的中医文献或知识图谱依据。")

        return "\n\n".join(sections), kg_lines

    def answer(
        self,
        question: str,
        mode: str = "hybrid_rerank",
        top_k: int | None = None,
        enable_thinking: bool | None = None,
    ) -> dict[str, Any]:
        """Answer a TCM question under the selected retrieval ablation mode."""
        k = top_k or self.top_k
        use_vector = mode in ("hybrid", "hybrid_rerank")
        use_bm25 = mode in ("hybrid", "hybrid_rerank")
        use_kg = mode in ("kg_only", "hybrid", "hybrid_rerank")
        use_reranker = mode == "hybrid_rerank"

        ret = self.retriever.retrieve(
            query=question,
            top_k=k,
            use_vector=use_vector,
            use_bm25=use_bm25,
            use_kg=use_kg,
            use_reranker=use_reranker,
        )
        context_block, kg_lines = self._build_context_block(ret)
        user_content = (
            f"{context_block}\n\n"
            f"用户问题：{question}\n\n"
            "请严格依据上述证据回答，并使用 [KG-j] 与 [Doc-i] 标注来源。"
        )
        messages = [
            {"role": "system", "content": GRAPHRAG_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        llm_resp = self.llm.generate(messages, enable_thinking=enable_thinking)

        refusal_cues = ("无法给出确定性结论", "超出", "未检索到", "无法确认", "不能确定", "依据不足")
        refused = any(cue in llm_resp.text for cue in refusal_cues)

        return {
            "question": question,
            "mode": mode,
            "answer": llm_resp.text,
            "thinking": llm_resp.thinking,
            "linked_entities": [le.model_dump() for le in ret.linked_entities],
            "alerts": [a.model_dump() for a in ret.kg_result.alerts],
            "kg_paths": [gp.model_dump() for gp in ret.kg_result.graph_paths],
            "kg_texts": kg_lines,
            "retrieved_docs": ret.docs,
            "retrieved_doc_ids": [d.get("doc_id", "") for d in ret.docs],
            "refused": refused,
            "latency_ms": llm_resp.latency_ms,
            "usage": llm_resp.usage,
            "model_name": llm_resp.model_name,
        }
