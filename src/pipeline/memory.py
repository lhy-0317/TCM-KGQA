"""Multi-turn conversation memory, query coreference rewriting, and >32K long-context budgeting."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from src.data.preprocess import split_text_semantic
from src.models.llm import BaseLLM

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_COREF_PRONOUNS = ("它", "它们", "该方", "此方", "这个方子", "这首方", "这味药", "那味药", "该药", "此药")
_ELLIPSIS_CUES = ("那", "那么", "如果", "能否", "能一起", "同服", "孕妇", "禁忌", "组成", "出处", "用量", "还有")


def estimate_tokens(text: str) -> int:
    """Estimate token count for mixed Chinese/English text without loading external tokenizers."""
    if not text:
        return 0
    cjk_count = len(_CJK_RE.findall(text))
    non_cjk_count = len(text) - cjk_count
    # Qwen BPE averages ~1.25-1.35 tokens per Chinese char and ~0.35 tokens per ASCII char
    return max(1, int(math.ceil(cjk_count * 1.3 + non_cjk_count * 0.35)))


@dataclass
class ConversationTurn:
    user: str
    assistant: str
    entities: list[str] = field(default_factory=list)


@dataclass
class SessionMemory:
    turns: list[ConversationTurn] = field(default_factory=list)
    compressed_summary: str = ""
    recent_entities: list[str] = field(default_factory=list)


class LongContextMemoryManager:
    """Manage multi-turn history and >32K token external document context within token budgets."""

    def __init__(
        self,
        max_context_tokens: int = 32768,
        history_window_turns: int = 6,
        history_token_budget: int = 4096,
        long_doc_token_budget: int = 24576,
    ) -> None:
        self.max_context_tokens = max_context_tokens
        self.history_window_turns = history_window_turns
        self.history_token_budget = history_token_budget
        self.long_doc_token_budget = long_doc_token_budget
        self._sessions: dict[str, SessionMemory] = {}

    def get_session(self, session_id: str) -> SessionMemory:
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionMemory()
        return self._sessions[session_id]

    def clear_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def add_turn(
        self,
        session_id: str,
        user_msg: str,
        assistant_msg: str,
        entities: list[str] | None = None,
    ) -> None:
        sess = self.get_session(session_id)
        ents = list(dict.fromkeys(entities or []))
        sess.turns.append(ConversationTurn(user=user_msg, assistant=assistant_msg, entities=ents))
        for e in ents:
            if e in sess.recent_entities:
                sess.recent_entities.remove(e)
            sess.recent_entities.append(e)
        sess.recent_entities = sess.recent_entities[-10:]

        # Compress overflow turns beyond sliding window into summary
        while len(sess.turns) > self.history_window_turns:
            dropped = sess.turns.pop(0)
            ent_tag = f"（涉及实体：{'、'.join(dropped.entities)}）" if dropped.entities else ""
            digest = f"- 曾问：{dropped.user[:60]}{ent_tag}；答要：{dropped.assistant[:80]}"
            sess.compressed_summary = (
                f"{sess.compressed_summary}\n{digest}".strip()
                if sess.compressed_summary
                else digest
            )
            # Keep compressed summary bounded
            if estimate_tokens(sess.compressed_summary) > 1024:
                lines = sess.compressed_summary.splitlines()
                sess.compressed_summary = "\n".join(lines[-8:])

    def build_history_messages(self, session_id: str) -> list[dict[str, str]]:
        sess = self.get_session(session_id)
        msgs: list[dict[str, str]] = []
        used_tokens = 0

        if sess.compressed_summary:
            summary_msg = f"【早期对话摘要】\n{sess.compressed_summary}"
            used_tokens += estimate_tokens(summary_msg)
            msgs.append({"role": "system", "content": summary_msg})

        selected_turns: list[ConversationTurn] = []
        for turn in reversed(sess.turns):
            cost = estimate_tokens(turn.user) + estimate_tokens(turn.assistant)
            if used_tokens + cost > self.history_token_budget and selected_turns:
                break
            used_tokens += cost
            selected_turns.append(turn)

        for turn in reversed(selected_turns):
            msgs.append({"role": "user", "content": turn.user})
            msgs.append({"role": "assistant", "content": turn.assistant})

        return msgs

    def select_long_context_segments(
        self,
        query: str,
        extra_long_context: str,
        token_budget: int | None = None,
    ) -> tuple[str, dict[str, int]]:
        """Segment and rank arbitrarily long (>32K tokens) user-supplied texts to fit token budget."""
        budget = token_budget or self.long_doc_token_budget
        raw_tokens = estimate_tokens(extra_long_context)
        if raw_tokens <= budget:
            return extra_long_context.strip(), {
                "raw_tokens": raw_tokens,
                "kept_tokens": raw_tokens,
                "total_segments": 1,
                "selected_segments": 1,
            }

        segments = split_text_semantic(extra_long_context, chunk_size=500, overlap=50)
        q_bigrams = {query[i : i + 2] for i in range(max(0, len(query) - 1))}
        q_chars = set(_CJK_RE.findall(query))

        scored: list[tuple[int, float, str]] = []
        for idx, seg in enumerate(segments):
            bi_score = sum(1 for bg in q_bigrams if bg in seg) * 2.5
            ch_score = sum(1 for ch in q_chars if ch in seg) * 0.2
            # Slight anchor preference for opening/closing context if ties
            pos_bonus = 0.2 if idx == 0 or idx == len(segments) - 1 else 0.0
            scored.append((idx, bi_score + ch_score + pos_bonus, seg))

        # Greedily pick top-scoring segments within token budget, then restore document order
        scored_desc = sorted(scored, key=lambda x: x[1], reverse=True)
        chosen: list[tuple[int, str]] = []
        used = 0
        for idx, _, seg in scored_desc:
            t_cost = estimate_tokens(seg)
            if used + t_cost <= budget:
                chosen.append((idx, seg))
                used += t_cost

        chosen.sort(key=lambda x: x[0])
        merged = "\n...\n".join(seg for _, seg in chosen)
        return merged, {
            "raw_tokens": raw_tokens,
            "kept_tokens": used,
            "total_segments": len(segments),
            "selected_segments": len(chosen),
        }


class ConversationalQueryRewriter:
    """Resolve multi-turn coreferences and ellipsis into standalone retrieval queries."""

    def __init__(self, llm: BaseLLM | None = None, use_llm_rewrite: bool = False) -> None:
        self.llm = llm
        self.use_llm_rewrite = use_llm_rewrite

    def _needs_rewrite(self, query: str, recent_entities: list[str], has_history: bool) -> bool:
        if not has_history and not recent_entities:
            return False
        if any(p in query for p in _COREF_PRONOUNS):
            return True
        if len(query) <= 22 and any(cue in query for cue in _ELLIPSIS_CUES):
            return True
        return False

    def rewrite(
        self,
        query: str,
        session: SessionMemory,
        current_entities: list[str] | None = None,
    ) -> str:
        """Rewrite follow-up `query` using conversation history and active TCM entities."""
        if not self._needs_rewrite(query, session.recent_entities, bool(session.turns)):
            return query

        # Deterministic coreference substitution using most recent TCM entity
        active_ents = [e for e in session.recent_entities if e not in (current_entities or [])]
        if not active_ents:
            active_ents = list(session.recent_entities)
        if not active_ents:
            return query

        if self.use_llm_rewrite and self.llm is not None and self.llm.model_name != "mock-grounded-qwen3.5":
            hist_str = "\n".join(
                f"用户：{t.user}\n助手：{t.assistant[:100]}" for t in session.turns[-3:]
            )
            prompt = (
                "请根据对话历史将用户的最新追问改写为一个指代明确、可独立用于检索的中医问题，只输出改写后的问题。\n"
                f"历史：\n{hist_str}\n最新追问：{query}"
            )
            try:
                resp = self.llm.generate(
                    [{"role": "user", "content": prompt}],
                    max_new_tokens=96,
                    temperature=0.0,
                    enable_thinking=False,
                )
                rewritten = resp.text.strip().splitlines()[0].strip()
                if rewritten and len(rewritten) >= 4:
                    return rewritten
            except Exception:
                pass

        primary_ent = active_ents[-1]
        rewritten = query
        replaced = False
        for pron in ("它们", "上述药物", "上述方剂", "这个方子", "这首方", "该方", "此方", "这味药", "那味药", "该药", "此药", "它"):
            if pron in rewritten:
                target = "、".join(active_ents[-2:]) if pron in ("它们", "上述药物", "上述方剂") else primary_ent
                rewritten = rewritten.replace(pron, target)
                replaced = True
        if not replaced:
            context_ents = "、".join(active_ents[-2:])
            rewritten = f"关于{context_ents}：{query}"
        return rewritten
