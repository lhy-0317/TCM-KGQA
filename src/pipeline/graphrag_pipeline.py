"""v0.3 Hybrid GraphRAG Pipeline with multi-turn memory, >32K context, citation guard, and refusal."""

from __future__ import annotations

from typing import Any, Iterator

from src.config import GuardConfig, MemoryConfig
from src.data.preprocess import split_text_semantic
from src.models.llm import BaseLLM, split_thinking_trace
from src.pipeline.citation_guard import CitationVerifier, RefusalGuard
from src.pipeline.memory import (
    ConversationalQueryRewriter,
    LongContextMemoryManager,
    estimate_tokens,
)
from src.retrieval.hybrid_retriever import HybridGraphRetriever, HybridRetrievalResult

GRAPHRAG_SYSTEM_PROMPT = """你是一名严谨的中医中药领域智能专家助手。请严格遵循以下规范回答用户问题：
1. 必须优先依据下方【配伍禁忌告警】、【知识图谱多跳路径 [KG-j]】与【文献参考资料 [Doc-i]】进行推理与作答。
2. 在回答中引用具体事实或药理依据时，必须用 [KG-j] 或 [Doc-i] 标注对应来源编号，禁止捏造不存在的编号。
3. 若发现十八反、十九畏或妊娠禁忌告警，必须在回答最前面醒目提示风险及具体多跳路径。
4. 若参考资料与图谱中均无足够依据（或问题属于非中医领域），请明确拒答并说明依据不足，严禁编造。
5. 请先在开头直接给出明确核心结论（若为选择题须首行标明选项，如“答案：B”），再按【辨证与方药解析】【配伍与禁忌校验】【安全提示】精炼作答，避免冗长重复。"""


class HybridGraphRAGPipeline:
    """Hybrid GraphRAG pipeline supporting single-turn eval and guarded multi-turn >32K chat."""

    def __init__(
        self,
        retriever: HybridGraphRetriever,
        llm: BaseLLM,
        top_k: int = 5,
        memory_config: MemoryConfig | None = None,
        guard_config: GuardConfig | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.memory_config = memory_config or MemoryConfig()
        self.guard_config = guard_config or GuardConfig()

        self.memory = LongContextMemoryManager(
            max_context_tokens=self.memory_config.max_context_tokens,
            history_window_turns=self.memory_config.history_window_turns,
            history_token_budget=self.memory_config.history_token_budget,
            long_doc_token_budget=self.memory_config.long_doc_token_budget,
        )
        self.rewriter = ConversationalQueryRewriter(
            llm=llm,
            use_llm_rewrite=self.memory_config.use_llm_rewrite,
        )
        self.citation_verifier = CitationVerifier()
        self.refusal_guard = RefusalGuard(
            score_threshold=self.guard_config.refusal_score_threshold,
            append_disclaimer=self.guard_config.append_disclaimer,
        )

    def clear_session(self, session_id: str = "default") -> None:
        self.memory.clear_session(session_id)

    def _build_context_block(
        self,
        res: HybridRetrievalResult,
        extra_segments: list[str] | None = None,
    ) -> tuple[str, list[str], int]:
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

        doc_lines: list[str] = []
        for i, d in enumerate(res.docs, start=1):
            doc_lines.append(f"[Doc-{i}] ({d.get('doc_id', '')}) {d['text']}")

        doc_offset = len(res.docs)
        if extra_segments:
            for j, seg in enumerate(extra_segments, start=1):
                doc_lines.append(f"[Doc-{doc_offset + j}] (长上下文补充文献) {seg}")

        if doc_lines:
            sections.append("【文献参考资料】\n" + "\n".join(doc_lines))

        if not kg_lines and not doc_lines:
            sections.append("未检索到相关的中医文献或知识图谱依据。")

        return "\n\n".join(sections), kg_lines, len(res.docs) + len(extra_segments or [])

    def _prepare_turn(
        self,
        question: str,
        session_id: str | None,
        mode: str,
        top_k: int | None,
        extra_long_context: str | None,
        enable_guard: bool,
    ) -> dict[str, Any]:
        k = top_k or self.top_k
        use_vector = mode in ("hybrid", "hybrid_rerank", "hybrid_guarded")
        use_bm25 = mode in ("hybrid", "hybrid_rerank", "hybrid_guarded")
        use_kg = mode in ("kg_only", "hybrid", "hybrid_rerank", "hybrid_guarded")
        use_reranker = mode in ("hybrid_rerank", "hybrid_guarded")

        rewritten_query = question
        history_msgs: list[dict[str, str]] = []
        if session_id:
            sess = self.memory.get_session(session_id)
            raw_links = self.retriever.entity_linker.link(question) if use_kg else []
            rewritten_query = self.rewriter.rewrite(
                question,
                sess,
                current_entities=[le.canonical for le in raw_links],
            )
            history_msgs = self.memory.build_history_messages(session_id)

        ret = self.retriever.retrieve(
            query=rewritten_query,
            top_k=k,
            use_vector=use_vector,
            use_bm25=use_bm25,
            use_kg=use_kg,
            use_reranker=use_reranker,
        )

        # Evaluate RefusalGuard before generation
        should_refuse, refusal_reason = (False, "")
        if enable_guard and self.guard_config.enable_refusal_guard:
            should_refuse, refusal_reason = self.refusal_guard.evaluate(
                query=rewritten_query,
                linked_entities=ret.linked_entities,
                kg_triplets_count=len(ret.kg_result.graph_paths),
                docs=ret.docs,
                max_relevance_score=ret.max_relevance_score,
                has_extra_long_context=bool(extra_long_context and extra_long_context.strip()),
            )

        extra_segments: list[str] = []
        long_stats: dict[str, int] = {}
        if extra_long_context and extra_long_context.strip() and not should_refuse:
            packed_text, long_stats = self.memory.select_long_context_segments(
                rewritten_query, extra_long_context
            )
            extra_segments = split_text_semantic(packed_text, chunk_size=1200, overlap=0) or [packed_text]

        context_block, kg_lines, total_doc_slots = self._build_context_block(ret, extra_segments)
        user_content = (
            f"{context_block}\n\n"
            f"用户问题：{rewritten_query}\n\n"
            "请严格依据上述证据回答，并使用 [KG-j] 与 [Doc-i] 标注来源。"
        )
        messages = (
            [{"role": "system", "content": GRAPHRAG_SYSTEM_PROMPT}]
            + history_msgs
            + [{"role": "user", "content": user_content}]
        )
        ctx_tokens = sum(estimate_tokens(m["content"]) for m in messages)

        return {
            "rewritten_query": rewritten_query,
            "ret": ret,
            "should_refuse": should_refuse,
            "refusal_reason": refusal_reason,
            "kg_lines": kg_lines,
            "total_doc_slots": total_doc_slots,
            "long_stats": long_stats,
            "messages": messages,
            "context_tokens": ctx_tokens,
        }

    def chat(
        self,
        question: str,
        session_id: str = "default",
        mode: str = "hybrid_guarded",
        top_k: int | None = None,
        extra_long_context: str | None = None,
        enable_thinking: bool | None = None,
    ) -> dict[str, Any]:
        """Stateful multi-turn QA with query rewriting, >32K context budgeting, and citation/refusal guards."""
        prep = self._prepare_turn(
            question=question,
            session_id=session_id,
            mode=mode,
            top_k=top_k,
            extra_long_context=extra_long_context,
            enable_guard=True,
        )
        ret: HybridRetrievalResult = prep["ret"]
        kg_lines: list[str] = prep["kg_lines"]

        if prep["should_refuse"]:
            final_answer = self.refusal_guard.format_refusal_answer(question, prep["refusal_reason"])
            citation_rep = self.citation_verifier.verify(final_answer, 0, 0)
            result = {
                "question": question,
                "rewritten_query": prep["rewritten_query"],
                "mode": mode,
                "answer": final_answer,
                "thinking": "",
                "linked_entities": [le.model_dump() for le in ret.linked_entities],
                "alerts": [],
                "kg_paths": [],
                "kg_texts": [],
                "retrieved_docs": ret.docs,
                "retrieved_doc_ids": [d.get("doc_id", "") for d in ret.docs],
                "citation_report": {
                    "cited_refs": [],
                    "valid_refs": [],
                    "invalid_refs": [],
                    "support_ratio": 1.0,
                },
                "refused": True,
                "refusal_reason": prep["refusal_reason"],
                "long_context_stats": prep["long_stats"],
                "context_tokens": prep["context_tokens"],
                "latency_ms": 0.0,
                "usage": {},
                "model_name": self.llm.model_name,
            }
            self.memory.add_turn(session_id, question, final_answer, entities=[])
            return result

        llm_resp = self.llm.generate(prep["messages"], enable_thinking=enable_thinking)
        citation_rep = self.citation_verifier.verify(
            llm_resp.text,
            num_docs=prep["total_doc_slots"],
            num_kg=len(kg_lines),
            strip_invalid=self.guard_config.verify_citations,
        )
        refusal_cues = ("无法给出确定性结论", "超出", "未检索到", "无法确认", "不能确定", "依据不足")
        refused = any(cue in citation_rep.cleaned_answer for cue in refusal_cues)
        final_answer = self.refusal_guard.finalize_answer(citation_rep.cleaned_answer, refused=refused)

        self.memory.add_turn(
            session_id,
            question,
            final_answer,
            entities=[le.canonical for le in ret.linked_entities],
        )

        return {
            "question": question,
            "rewritten_query": prep["rewritten_query"],
            "mode": mode,
            "answer": final_answer,
            "thinking": llm_resp.thinking,
            "linked_entities": [le.model_dump() for le in ret.linked_entities],
            "alerts": [a.model_dump() for a in ret.kg_result.alerts],
            "kg_paths": [gp.model_dump() for gp in ret.kg_result.graph_paths],
            "kg_texts": kg_lines,
            "retrieved_docs": ret.docs,
            "retrieved_doc_ids": [d.get("doc_id", "") for d in ret.docs],
            "citation_report": {
                "cited_refs": citation_rep.cited_refs,
                "valid_refs": citation_rep.valid_refs,
                "invalid_refs": citation_rep.invalid_refs,
                "support_ratio": citation_rep.support_ratio,
            },
            "refused": refused,
            "refusal_reason": "",
            "long_context_stats": prep["long_stats"],
            "context_tokens": prep["context_tokens"],
            "latency_ms": llm_resp.latency_ms,
            "usage": llm_resp.usage,
            "model_name": llm_resp.model_name,
        }

    def stream_chat(
        self,
        question: str,
        session_id: str = "default",
        mode: str = "hybrid_guarded",
        top_k: int | None = None,
        extra_long_context: str | None = None,
        enable_thinking: bool | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream partial response deltas followed by a final verified result dictionary."""
        prep = self._prepare_turn(
            question=question,
            session_id=session_id,
            mode=mode,
            top_k=top_k,
            extra_long_context=extra_long_context,
            enable_guard=True,
        )
        ret: HybridRetrievalResult = prep["ret"]
        kg_lines: list[str] = prep["kg_lines"]

        if prep["should_refuse"]:
            final_answer = self.refusal_guard.format_refusal_answer(question, prep["refusal_reason"])
            yield {"type": "token", "delta": final_answer}
            self.memory.add_turn(session_id, question, final_answer, entities=[])
            yield {
                "type": "final",
                "result": {
                    "question": question,
                    "rewritten_query": prep["rewritten_query"],
                    "mode": mode,
                    "answer": final_answer,
                    "thinking": "",
                    "linked_entities": [le.model_dump() for le in ret.linked_entities],
                    "alerts": [],
                    "kg_paths": [],
                    "kg_texts": [],
                    "retrieved_docs": ret.docs,
                    "retrieved_doc_ids": [d.get("doc_id", "") for d in ret.docs],
                    "citation_report": {"cited_refs": [], "valid_refs": [], "invalid_refs": [], "support_ratio": 1.0},
                    "refused": True,
                    "refusal_reason": prep["refusal_reason"],
                    "long_context_stats": prep["long_stats"],
                    "context_tokens": prep["context_tokens"],
                    "latency_ms": 0.0,
                    "model_name": self.llm.model_name,
                },
            }
            return

        acc = ""
        for delta in self.llm.stream_generate(prep["messages"], enable_thinking=enable_thinking):
            acc += delta
            yield {"type": "token", "delta": delta}

        clean_ans, thinking = split_thinking_trace(acc)
        citation_rep = self.citation_verifier.verify(
            clean_ans,
            num_docs=prep["total_doc_slots"],
            num_kg=len(kg_lines),
            strip_invalid=self.guard_config.verify_citations,
        )
        refusal_cues = ("无法给出确定性结论", "超出", "未检索到", "无法确认", "不能确定", "依据不足")
        refused = any(cue in citation_rep.cleaned_answer for cue in refusal_cues)
        final_answer = self.refusal_guard.finalize_answer(citation_rep.cleaned_answer, refused=refused)

        self.memory.add_turn(
            session_id,
            question,
            final_answer,
            entities=[le.canonical for le in ret.linked_entities],
        )
        yield {
            "type": "final",
            "result": {
                "question": question,
                "rewritten_query": prep["rewritten_query"],
                "mode": mode,
                "answer": final_answer,
                "thinking": thinking,
                "linked_entities": [le.model_dump() for le in ret.linked_entities],
                "alerts": [a.model_dump() for a in ret.kg_result.alerts],
                "kg_paths": [gp.model_dump() for gp in ret.kg_result.graph_paths],
                "kg_texts": kg_lines,
                "retrieved_docs": ret.docs,
                "retrieved_doc_ids": [d.get("doc_id", "") for d in ret.docs],
                "citation_report": {
                    "cited_refs": citation_rep.cited_refs,
                    "valid_refs": citation_rep.valid_refs,
                    "invalid_refs": citation_rep.invalid_refs,
                    "support_ratio": citation_rep.support_ratio,
                },
                "refused": refused,
                "refusal_reason": "",
                "long_context_stats": prep["long_stats"],
                "context_tokens": prep["context_tokens"],
                "latency_ms": 0.0,
                "model_name": self.llm.model_name,
            },
        }

    def answer(
        self,
        question: str,
        mode: str = "hybrid_rerank",
        top_k: int | None = None,
        enable_thinking: bool | None = None,
        extra_long_context: str | None = None,
    ) -> dict[str, Any]:
        """Single-turn QA entrypoint preserving compatibility across v0.2/v0.3 ablation modes."""
        enable_guard = mode == "hybrid_guarded"
        prep = self._prepare_turn(
            question=question,
            session_id=None,
            mode=mode,
            top_k=top_k,
            extra_long_context=extra_long_context,
            enable_guard=enable_guard,
        )
        ret: HybridRetrievalResult = prep["ret"]
        kg_lines: list[str] = prep["kg_lines"]

        if prep["should_refuse"]:
            final_answer = self.refusal_guard.format_refusal_answer(question, prep["refusal_reason"])
            return {
                "question": question,
                "rewritten_query": prep["rewritten_query"],
                "mode": mode,
                "answer": final_answer,
                "thinking": "",
                "linked_entities": [le.model_dump() for le in ret.linked_entities],
                "alerts": [],
                "kg_paths": [],
                "kg_texts": [],
                "retrieved_docs": ret.docs,
                "retrieved_doc_ids": [d.get("doc_id", "") for d in ret.docs],
                "citation_report": {"cited_refs": [], "valid_refs": [], "invalid_refs": [], "support_ratio": 1.0},
                "refused": True,
                "refusal_reason": prep["refusal_reason"],
                "context_tokens": prep["context_tokens"],
                "latency_ms": 0.0,
                "usage": {},
                "model_name": self.llm.model_name,
            }

        llm_resp = self.llm.generate(prep["messages"], enable_thinking=enable_thinking)
        citation_rep = self.citation_verifier.verify(
            llm_resp.text,
            num_docs=prep["total_doc_slots"],
            num_kg=len(kg_lines),
            strip_invalid=enable_guard and self.guard_config.verify_citations,
        )
        refusal_cues = ("无法给出确定性结论", "超出", "未检索到", "无法确认", "不能确定", "依据不足")
        final_text = citation_rep.cleaned_answer if enable_guard else llm_resp.text
        refused = any(cue in final_text for cue in refusal_cues)
        if enable_guard:
            final_text = self.refusal_guard.finalize_answer(final_text, refused=refused)

        return {
            "question": question,
            "rewritten_query": prep["rewritten_query"],
            "mode": mode,
            "answer": final_text,
            "thinking": llm_resp.thinking,
            "linked_entities": [le.model_dump() for le in ret.linked_entities],
            "alerts": [a.model_dump() for a in ret.kg_result.alerts],
            "kg_paths": [gp.model_dump() for gp in ret.kg_result.graph_paths],
            "kg_texts": kg_lines,
            "retrieved_docs": ret.docs,
            "retrieved_doc_ids": [d.get("doc_id", "") for d in ret.docs],
            "citation_report": {
                "cited_refs": citation_rep.cited_refs,
                "valid_refs": citation_rep.valid_refs,
                "invalid_refs": citation_rep.invalid_refs,
                "support_ratio": citation_rep.support_ratio,
            },
            "refused": refused,
            "refusal_reason": "",
            "context_tokens": prep["context_tokens"],
            "latency_ms": llm_resp.latency_ms,
            "usage": llm_resp.usage,
            "model_name": llm_resp.model_name,
        }
