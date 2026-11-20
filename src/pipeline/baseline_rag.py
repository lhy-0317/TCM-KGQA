"""v0.1 Baseline Vector RAG Pipeline (single-turn dense retrieval + Qwen3.5)."""

from __future__ import annotations

from typing import Any

from src.models.embedding import BaseEmbedder
from src.models.llm import BaseLLM
from src.retrieval.vector_store import VectorStore

BASELINE_SYSTEM_PROMPT = (
    "你是一名专业的中医中药智能助手。请严格依据下方提供的参考资料回答用户问题，"
    "在引用资料结论时使用 [Doc-编号] 标记来源。如果参考资料中未包含足够信息，"
    "请明确说明依据不足并拒绝编造。"
)


class BaselineRAGPipeline:
    """v0.1 Single-turn dense-retrieval baseline RAG pipeline."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: BaseEmbedder,
        llm: BaseLLM,
        top_k: int = 5,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.llm = llm
        self.top_k = top_k

    def answer(
        self,
        question: str,
        top_k: int | None = None,
        use_rag: bool = True,
    ) -> dict[str, Any]:
        """Answer a single TCM question with optional dense retrieval."""
        k = top_k or self.top_k
        retrieved: list[dict[str, Any]] = []
        if use_rag and len(self.vector_store) > 0:
            q_vec = self.embedder.encode_queries([question])
            retrieved = self.vector_store.search(q_vec, top_k=k)

        if use_rag:
            if retrieved:
                ctx_lines = [
                    f"[Doc-{i}] ({d.get('doc_id', '')}) {d['text']}"
                    for i, d in enumerate(retrieved, start=1)
                ]
                context_block = "\n".join(ctx_lines)
            else:
                context_block = "未检索到相关参考文档。"
            user_content = (
                f"参考资料：\n{context_block}\n\n"
                f"用户问题：{question}\n\n"
                "请结合参考资料准确回答，并标注对应的 [Doc-i] 引用。"
            )
            messages = [
                {"role": "system", "content": BASELINE_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ]
        else:
            messages = [
                {"role": "system", "content": "你是一名专业的中医中药智能助手。请直接准确回答问题。"},
                {"role": "user", "content": f"用户问题：{question}"},
            ]

        llm_resp = self.llm.generate(messages)
        refusal_cues = ("无法给出确定性结论", "超出", "未检索到", "无法确认", "不能确定", "依据不足")
        refused = any(cue in llm_resp.text for cue in refusal_cues)

        return {
            "question": question,
            "answer": llm_resp.text,
            "thinking": llm_resp.thinking,
            "retrieved_docs": retrieved,
            "retrieved_doc_ids": [d.get("doc_id", "") for d in retrieved],
            "refused": refused,
            "latency_ms": llm_resp.latency_ms,
            "usage": llm_resp.usage,
            "model_name": llm_resp.model_name,
        }
