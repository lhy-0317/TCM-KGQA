"""Citation verification and conservative OOD/low-confidence refusal guard."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.kg.schema import LinkedEntity

_CITATION_TAG_RE = re.compile(r"\[(Doc-\d+|KG-\d+)\]")
_FAKE_ENTITY_TERM_RE = re.compile(r"([\u4e00-\u9fff]{2,5}(?:草|汤|丸|散|丹|膏))")

OOD_DOMAIN_MARKERS = (
    "python",
    "java",
    "javascript",
    "c++",
    "冒泡排序",
    "快速排序",
    "代码",
    "股票",
    "上证指数",
    "茅台",
    "比特币",
    "世界杯",
    "足球",
    "cuda",
    "docker",
    "linux",
    "黑洞",
    "霍金辐射",
    "量子",
    "火影忍者",
    "鸣人",
    "佐助",
)

TCM_INTENT_MARKERS = (
    "中医",
    "中药",
    "方剂",
    "药材",
    "功效",
    "主治",
    "性味",
    "归经",
    "证候",
    "辨证",
    "治法",
    "组成",
    "配伍",
    "禁忌",
    "十八反",
    "十九畏",
    "妊娠",
    "孕妇",
    "伤寒",
    "金匮",
    "温病",
    "脉",
    "舌",
    "咳嗽",
    "失眠",
    "发热",
    "恶寒",
    "腹痛",
    "泄泻",
    "汤",
    "丸",
    "散",
)

SAFETY_DISCLAIMER = "【安全提示】以上回答基于中医典籍与知识图谱生成，仅供参考，实际临床诊疗与处方用药请遵执业中医师指导。"


@dataclass
class CitationReport:
    """Verification report checking inline `[Doc-i]` and `[KG-j]` markers against retrieved context."""

    cited_refs: list[str] = field(default_factory=list)
    valid_refs: list[str] = field(default_factory=list)
    invalid_refs: list[str] = field(default_factory=list)
    support_ratio: float = 1.0
    cleaned_answer: str = ""


class CitationVerifier:
    """Verify inline citation indices against actual retrieved documents and KG paths."""

    def verify(
        self,
        answer: str,
        num_docs: int,
        num_kg: int,
        strip_invalid: bool = True,
    ) -> CitationReport:
        found = list(dict.fromkeys(_CITATION_TAG_RE.findall(answer)))
        valid_pool = {f"Doc-{i}" for i in range(1, num_docs + 1)} | {
            f"KG-{i}" for i in range(1, num_kg + 1)
        }

        valid = [ref for ref in found if ref in valid_pool]
        invalid = [ref for ref in found if ref not in valid_pool]

        cleaned = answer
        if strip_invalid and invalid:
            for bad in invalid:
                cleaned = cleaned.replace(f"[{bad}]", "")
            cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()

        support_ratio = (len(valid) / len(found)) if found else 1.0
        return CitationReport(
            cited_refs=found,
            valid_refs=valid,
            invalid_refs=invalid,
            support_ratio=support_ratio,
            cleaned_answer=cleaned,
        )


class RefusalGuard:
    """Multi-signal refusal guard rejecting out-of-domain and ungrounded queries."""

    def __init__(self, score_threshold: float = 0.18, append_disclaimer: bool = True) -> None:
        self.score_threshold = score_threshold
        self.append_disclaimer = append_disclaimer

    def evaluate(
        self,
        query: str,
        linked_entities: list[LinkedEntity],
        kg_triplets_count: int,
        docs: list[dict[str, Any]],
        max_relevance_score: float,
        has_extra_long_context: bool = False,
    ) -> tuple[bool, str]:
        """Return `(should_refuse, reason)` before expensive generation or when ungrounded."""
        q_lower = query.lower()
        exact_entities = [le for le in linked_entities if le.method != "semantic"]

        # Signal 1: Explicit non-TCM OOD domain and no exact/alias linked TCM entities
        if any(m in q_lower for m in OOD_DOMAIN_MARKERS) and not exact_entities:
            return True, "问题属于非中医中药专业领域（域外问题），知识库无法提供可靠支撑。"

        if has_extra_long_context:
            return False, ""

        # Signal 2: Queries naming an unknown/fabricated herb or formula (e.g. 玄虚草, 九转还魂草)
        # that does not match any exact/alias KG entity AND does not appear verbatim in retrieved docs
        if not exact_entities:
            candidate_terms = _FAKE_ENTITY_TERM_RE.findall(query)
            doc_blob = "\n".join(f"{d.get('title', '')} {d.get('text', '')}" for d in docs)
            ignore_prefixes = ("如何", "怎么", "什么", "哪首", "哪种", "用何", "为何", "哪个", "哪些", "有何", "是否")
            ignore_suffixes = ("中药", "方剂", "草药")
            unrecognized_terms = [
                t
                for t in candidate_terms
                if len(t) >= 3
                and t not in doc_blob
                and not any(t.endswith(s) for s in ignore_suffixes)
                and not any(t.startswith(p) for p in ignore_prefixes)
            ]
            if unrecognized_terms:
                return (
                    True,
                    f"未在权威中药/方剂知识图谱或文献库中查到“{'、'.join(unrecognized_terms)}”，为防止模型幻觉已拒绝编造。",
                )

        if not linked_entities and kg_triplets_count == 0:
            # Signal 3: Zero entity hit AND weak retrieval score AND lacking TCM domain intent
            has_tcm_intent = any(m in query for m in TCM_INTENT_MARKERS)
            if not has_tcm_intent or max_relevance_score < self.score_threshold:
                return (
                    True,
                    f"检索相关性（{max_relevance_score:.3f}）低于置信阈值（{self.score_threshold:.3f}）且未匹配知识图谱实体，依据不足。",
                )

        return False, ""

    def format_refusal_answer(self, query: str, reason: str) -> str:
        return (
            f"抱歉，无法给出确定性结论并已触发保守拒识。\n\n"
            f"- **原因说明**：{reason}\n"
            f"- **系统覆盖范围**：本系统专注于中医中药（中药性味归经、经典方剂、辨证论治、十八反/十九畏配伍禁忌及临床文献检索）。"
            f"若您有具体中医问题，请补充明确症状、中药名或方剂名。"
        )

    def finalize_answer(self, answer: str, refused: bool) -> str:
        if refused or not self.append_disclaimer:
            return answer
        if "仅供参考" in answer or "执业中医师" in answer or "安全提示" in answer:
            return answer
        return f"{answer.rstrip()}\n\n{SAFETY_DISCLAIMER}"
