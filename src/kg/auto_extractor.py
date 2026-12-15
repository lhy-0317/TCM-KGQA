"""LLM-driven & pattern-backed automatic KG triplet extraction from TCM texts."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from src.kg.entity_linker import TCMEntityLinker
from src.kg.graph_store import BaseGraphStore
from src.kg.schema import Entity, EntityType, Relation, RelationType
from src.models.llm import BaseLLM

_JSON_BLOCK_RE = re.compile(r"\{.*\}", flags=re.DOTALL)

EXTRACT_PROMPT = """你是一名中医药知识图谱构建专家。请从给定中医文本中抽取结构化三元组，严格输出合法 JSON，格式如下：
{
  "triplets": [
    {
      "head": "实体1",
      "head_type": "Formula|Herb|Syndrome|Symptom|Treatment|Classic|Meridian",
      "relation": "COMPOSED_OF|TREATS_SYNDROME|HAS_SYMPTOM|USES_TREATMENT|FROM_CLASSIC|BELONGS_TO_MERIDIAN|INCOMPATIBLE_18_FAN|INCOMPATIBLE_19_WEI|PREGNANCY_FORBIDDEN",
      "tail": "实体2",
      "tail_type": "Formula|Herb|Syndrome|Symptom|Treatment|Classic|Meridian",
      "properties": {}
    }
  ]
}
请仅基于文本事实抽取，不要编造。

文本：
"""


class ExtractedTriplet(BaseModel):
    head: str
    head_type: EntityType = EntityType.CONCEPT
    relation: RelationType = RelationType.RELATED_TO
    tail: str
    tail_type: EntityType = EntityType.CONCEPT
    properties: dict[str, Any] = Field(default_factory=dict)


class ExtractionReport(BaseModel):
    source_name: str
    method: str  # llm | rule_fallback
    extracted_count: int = 0
    added_entities: int = 0
    added_relations: int = 0
    skipped_duplicates: int = 0
    triplets: list[ExtractedTriplet] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class AutoKGExtractor:
    """Automatically extract TCM entities and relations from unstructured classics/cases into KG."""

    def __init__(
        self,
        graph_store: BaseGraphStore,
        llm: BaseLLM | None = None,
        entity_linker: TCMEntityLinker | None = None,
    ) -> None:
        self.graph_store = graph_store
        self.llm = llm
        self.entity_linker = entity_linker

    def _normalize_name(self, raw_name: str) -> str:
        name = raw_name.strip(" ：:，,。.;；\"'“”[]（）()")
        if self.entity_linker is not None and name in self.entity_linker._surface_to_canonicals:
            cands = self.entity_linker._surface_to_canonicals[name]
            if len(cands) == 1:
                return cands[0]
        return name

    @staticmethod
    def _parse_entity_type(val: str) -> EntityType:
        try:
            return EntityType(val)
        except ValueError:
            return EntityType.CONCEPT

    @staticmethod
    def _parse_relation_type(val: str) -> RelationType:
        try:
            return RelationType(val)
        except ValueError:
            return RelationType.RELATED_TO

    def _rule_extract(self, text: str) -> list[ExtractedTriplet]:
        """Deterministic Chinese TCM pattern extractor used offline or as LLM fallback."""
        triplets: list[ExtractedTriplet] = []
        formula_re = re.compile(r"([\u4e00-\u9fff]{2,8}[汤丸散饮膏丹])")

        for sent in re.split(r"[。；\n]+", text):
            sent = sent.strip()
            if not sent:
                continue

            f_match = formula_re.search(sent)
            active_formula = f_match.group(1) if f_match else None

            if active_formula:
                # 出自《Classic》
                for m in re.finditer(r"出自(《[^》]+》)", sent):
                    triplets.append(
                        ExtractedTriplet(
                            head=active_formula,
                            head_type=EntityType.FORMULA,
                            relation=RelationType.FROM_CLASSIC,
                            tail=m.group(1),
                            tail_type=EntityType.CLASSIC,
                        )
                    )

                # 由A、B、C组成
                for m in re.finditer(r"(?:主要由|由)([^。；\n]+?)(?:组成|构成|配伍而成)", sent):
                    for item in re.split(r"[、，,和与及]+", m.group(1)):
                        herb = re.sub(r"[（(][^）)]*[）)]|\d+g", "", item).strip()
                        if 2 <= len(herb) <= 6:
                            triplets.append(
                                ExtractedTriplet(
                                    head=active_formula,
                                    head_type=EntityType.FORMULA,
                                    relation=RelationType.COMPOSED_OF,
                                    tail=herb,
                                    tail_type=EntityType.HERB,
                                )
                            )

                # 主治Syndrome
                for m in re.finditer(r"(?:主治|适用于)([^，。；\n]+?[证症])", sent):
                    triplets.append(
                        ExtractedTriplet(
                            head=active_formula,
                            head_type=EntityType.FORMULA,
                            relation=RelationType.TREATS_SYNDROME,
                            tail=m.group(1).strip(),
                            tail_type=EntityType.SYNDROME,
                        )
                    )

                # 功用/治法Treatment
                for m in re.finditer(r"(?:功用|治法|功效)(?:为|是|：)?([^，。；\n]+)", sent):
                    triplets.append(
                        ExtractedTriplet(
                            head=active_formula,
                            head_type=EntityType.FORMULA,
                            relation=RelationType.USES_TREATMENT,
                            tail=m.group(1).strip(),
                            tail_type=EntityType.TREATMENT,
                        )
                    )

            # Herb归Meridian经
            for m in re.finditer(r"([\u4e00-\u9fff]{2,5})归([^。；\n]+?)经", sent):
                herb = m.group(1).strip()
                for mer in re.split(r"[、，,]+", m.group(2)):
                    mer_clean = mer.strip().rstrip("经")
                    if mer_clean:
                        triplets.append(
                            ExtractedTriplet(
                                head=herb,
                                head_type=EntityType.HERB,
                                relation=RelationType.BELONGS_TO_MERIDIAN,
                                tail=f"{mer_clean}经",
                                tail_type=EntityType.MERIDIAN,
                            )
                        )

            # 十八反 / 十九畏 explicit rules
            for m in re.finditer(r"([\u4e00-\u9fff]{2,4})(反|畏)([\u4e00-\u9fff]{2,4})", sent):
                rel_t = (
                    RelationType.INCOMPATIBLE_18_FAN
                    if m.group(2) == "反"
                    else RelationType.INCOMPATIBLE_19_WEI
                )
                triplets.append(
                    ExtractedTriplet(
                        head=m.group(1),
                        head_type=EntityType.HERB,
                        relation=rel_t,
                        tail=m.group(3),
                        tail_type=EntityType.HERB,
                        properties={"rule_text": m.group(0)},
                    )
                )

        return triplets

    def _llm_extract(self, text: str) -> list[ExtractedTriplet] | None:
        if self.llm is None or self.llm.model_name == "mock-grounded-qwen3.5":
            return None
        try:
            resp = self.llm.generate(
                [{"role": "user", "content": EXTRACT_PROMPT + text}],
                max_new_tokens=1024,
                temperature=0.0,
                enable_thinking=False,
            )
            m = _JSON_BLOCK_RE.search(resp.text)
            if not m:
                return None
            payload = json.loads(m.group(0))
            raw_list = payload.get("triplets", [])
            parsed: list[ExtractedTriplet] = []
            for item in raw_list:
                if not isinstance(item, dict) or not item.get("head") or not item.get("tail"):
                    continue
                parsed.append(
                    ExtractedTriplet(
                        head=str(item["head"]).strip(),
                        head_type=self._parse_entity_type(str(item.get("head_type", "Concept"))),
                        relation=self._parse_relation_type(str(item.get("relation", "RELATED_TO"))),
                        tail=str(item["tail"]).strip(),
                        tail_type=self._parse_entity_type(str(item.get("tail_type", "Concept"))),
                        properties=dict(item.get("properties") or {}),
                    )
                )
            return parsed
        except Exception:
            return None

    def extract_and_ingest(
        self,
        text: str,
        source_name: str = "uploaded_document",
        commit: bool = True,
    ) -> ExtractionReport:
        """Extract triplets from `text`, normalize entities, deduplicate, and optionally commit to KG."""
        llm_triplets = self._llm_extract(text)
        if llm_triplets is not None:
            raw_triplets = llm_triplets
            method = "llm"
        else:
            raw_triplets = self._rule_extract(text)
            method = "rule_fallback"

        normalized: list[ExtractedTriplet] = []
        added_entities = 0
        added_relations = 0
        skipped_dups = 0
        warnings: list[str] = []

        for trip in raw_triplets:
            h = self._normalize_name(trip.head)
            t = self._normalize_name(trip.tail)
            if not h or not t or h == t:
                continue
            props = dict(trip.properties)
            props["extracted_source"] = source_name
            norm_trip = ExtractedTriplet(
                head=h,
                head_type=trip.head_type,
                relation=trip.relation,
                tail=t,
                tail_type=trip.tail_type,
                properties=props,
            )
            normalized.append(norm_trip)

            if commit:
                for ent_name, ent_type in ((h, norm_trip.head_type), (t, norm_trip.tail_type)):
                    if self.graph_store.get_entity(ent_name) is None:
                        added_entities += 1
                    self.graph_store.upsert_entity(Entity(name=ent_name, entity_type=ent_type))

                existing = self.graph_store.get_neighbors(
                    h, direction="out", relation_types={norm_trip.relation.value}
                )
                already_exists = any(r.tail == t for r in existing)
                if already_exists:
                    skipped_dups += 1
                else:
                    self.graph_store.upsert_relation(
                        Relation(head=h, relation=norm_trip.relation, tail=t, properties=props)
                    )
                    added_relations += 1

                # Scan for potential incompatibility warnings when adding COMPOSED_OF herbs
                if norm_trip.relation == RelationType.COMPOSED_OF:
                    incompat = self.graph_store.get_neighbors(
                        t,
                        direction="out",
                        relation_types={
                            RelationType.INCOMPATIBLE_18_FAN.value,
                            RelationType.INCOMPATIBLE_19_WEI.value,
                        },
                    )
                    if incompat:
                        warnings.append(
                            f"方剂【{h}】新抽取组成药【{t}】在图谱中存在配伍禁忌关联（如 {incompat[0].tail}）。"
                        )

        return ExtractionReport(
            source_name=source_name,
            method=method,
            extracted_count=len(normalized),
            added_entities=added_entities,
            added_relations=added_relations,
            skipped_duplicates=skipped_dups,
            triplets=normalized,
            warnings=warnings,
        )
