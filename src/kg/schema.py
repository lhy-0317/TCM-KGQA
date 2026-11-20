"""Pydantic schemas and ontology definitions for the TCM Knowledge Graph."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class EntityType(str, Enum):
    HERB = "Herb"
    FORMULA = "Formula"
    SYNDROME = "Syndrome"
    SYMPTOM = "Symptom"
    TREATMENT = "Treatment"
    CLASSIC = "Classic"
    MERIDIAN = "Meridian"
    CONCEPT = "Concept"


class RelationType(str, Enum):
    COMPOSED_OF = "COMPOSED_OF"
    TREATS_SYNDROME = "TREATS_SYNDROME"
    HAS_SYMPTOM = "HAS_SYMPTOM"
    USES_TREATMENT = "USES_TREATMENT"
    FROM_CLASSIC = "FROM_CLASSIC"
    BELONGS_TO_MERIDIAN = "BELONGS_TO_MERIDIAN"
    INCOMPATIBLE_18_FAN = "INCOMPATIBLE_18_FAN"
    INCOMPATIBLE_19_WEI = "INCOMPATIBLE_19_WEI"
    PREGNANCY_FORBIDDEN = "PREGNANCY_FORBIDDEN"
    ALIAS_OF = "ALIAS_OF"
    RELATED_TO = "RELATED_TO"


RELATION_LABELS_ZH: dict[str, str] = {
    RelationType.COMPOSED_OF.value: "组成",
    RelationType.TREATS_SYNDROME.value: "主治证候",
    RelationType.HAS_SYMPTOM.value: "表现症状",
    RelationType.USES_TREATMENT.value: "治法",
    RelationType.FROM_CLASSIC.value: "出自典籍",
    RelationType.BELONGS_TO_MERIDIAN.value: "归经",
    RelationType.INCOMPATIBLE_18_FAN.value: "十八反",
    RelationType.INCOMPATIBLE_19_WEI.value: "十九畏",
    RelationType.PREGNANCY_FORBIDDEN.value: "妊娠禁忌",
    RelationType.ALIAS_OF.value: "别名",
    RelationType.RELATED_TO.value: "相关",
}


class Entity(BaseModel):
    name: str
    entity_type: EntityType = EntityType.CONCEPT
    aliases: list[str] = Field(default_factory=list)
    properties: dict[str, Any] = Field(default_factory=dict)


class Relation(BaseModel):
    head: str
    relation: RelationType
    tail: str
    properties: dict[str, Any] = Field(default_factory=dict)

    def to_zh_text(self) -> str:
        rel_zh = RELATION_LABELS_ZH.get(self.relation.value, self.relation.value)
        role = self.properties.get("role")
        suffix = f"（{role}）" if role else ""
        return f"{self.head} --[{rel_zh}{suffix}]--> {self.tail}"


class LinkedEntity(BaseModel):
    surface: str
    canonical: str
    entity_type: str
    confidence: float = 1.0
    method: str = "exact"  # exact | alias | bert_ner | semantic


class GraphPath(BaseModel):
    kg_id: str = ""
    hop: int = 1
    triplets: list[Relation] = Field(default_factory=list)
    score: float = 1.0
    summary: str = ""


class ContraindicationAlert(BaseModel):
    rule_type: str  # 十八反 | 十九畏 | 妊娠禁忌
    severity: str  # 禁用 | 慎用
    herb_a: str
    herb_b: str | None = None
    source_a: str
    source_b: str | None = None
    path_description: str
    note: str = ""
