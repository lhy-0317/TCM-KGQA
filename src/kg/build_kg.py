"""Construct the authoritative TCM Knowledge Graph from structured seed data."""

from __future__ import annotations

from src.data.tcm_seed_data import (
    EIGHTEEN_INCOMPATIBILITIES,
    NINETEEN_ANTAGONISMS,
    TCM_FORMULAS,
    TCM_HERBS,
)
from src.kg.graph_store import BaseGraphStore
from src.kg.schema import Entity, EntityType, Relation, RelationType


def build_tcm_kg(store: BaseGraphStore) -> dict[str, int]:
    """Populate `store` with TCM herbs, formulas, syndromes, symptoms, classics, and safety rules."""
    for herb in TCM_HERBS:
        store.upsert_entity(
            Entity(
                name=herb["name"],
                entity_type=EntityType.HERB,
                aliases=list(herb.get("aliases", [])),
                properties={
                    "id": herb["id"],
                    "nature_flavor": herb["nature_flavor"],
                    "meridians": herb["meridians"],
                    "efficacy": herb["efficacy"],
                    "indications": herb["indications"],
                    "pregnancy_taboo": herb["pregnancy_taboo"],
                    "doc_id": f"TCM-{herb['id']}",
                },
            )
        )
        for m in herb.get("meridians", []):
            meridian_name = f"{m}经"
            store.upsert_entity(Entity(name=meridian_name, entity_type=EntityType.MERIDIAN))
            store.upsert_relation(
                Relation(
                    head=herb["name"],
                    relation=RelationType.BELONGS_TO_MERIDIAN,
                    tail=meridian_name,
                )
            )
        taboo = herb.get("pregnancy_taboo", "无")
        if taboo in ("禁用", "慎用"):
            store.upsert_entity(Entity(name="妊娠禁忌", entity_type=EntityType.CONCEPT))
            store.upsert_relation(
                Relation(
                    head=herb["name"],
                    relation=RelationType.PREGNANCY_FORBIDDEN,
                    tail="妊娠禁忌",
                    properties={"severity": taboo},
                )
            )

    for formula in TCM_FORMULAS:
        store.upsert_entity(
            Entity(
                name=formula["name"],
                entity_type=EntityType.FORMULA,
                aliases=list(formula.get("aliases", [])),
                properties={
                    "id": formula["id"],
                    "source": formula["source"],
                    "category": formula["category"],
                    "syndrome": formula["syndrome"],
                    "treatment": formula["treatment"],
                    "contraindication_notes": formula["contraindication_notes"],
                    "doc_id": f"TCM-{formula['id']}",
                },
            )
        )

        # Classic source
        classic_name = formula["source"]
        store.upsert_entity(Entity(name=classic_name, entity_type=EntityType.CLASSIC))
        store.upsert_relation(
            Relation(
                head=formula["name"],
                relation=RelationType.FROM_CLASSIC,
                tail=classic_name,
            )
        )

        # Syndrome & treatment
        syn_name = formula["syndrome"]
        store.upsert_entity(Entity(name=syn_name, entity_type=EntityType.SYNDROME))
        store.upsert_relation(
            Relation(
                head=formula["name"],
                relation=RelationType.TREATS_SYNDROME,
                tail=syn_name,
            )
        )

        treat_name = formula["treatment"]
        store.upsert_entity(Entity(name=treat_name, entity_type=EntityType.TREATMENT))
        store.upsert_relation(
            Relation(
                head=formula["name"],
                relation=RelationType.USES_TREATMENT,
                tail=treat_name,
            )
        )

        # Symptoms linked to both syndrome and formula for crisp 1-hop & 2-hop traversal
        for symp in formula.get("symptoms", []):
            store.upsert_entity(Entity(name=symp, entity_type=EntityType.SYMPTOM))
            store.upsert_relation(
                Relation(
                    head=syn_name,
                    relation=RelationType.HAS_SYMPTOM,
                    tail=symp,
                )
            )
            store.upsert_relation(
                Relation(
                    head=formula["name"],
                    relation=RelationType.HAS_SYMPTOM,
                    tail=symp,
                )
            )

        # Herb composition with Jun-Chen-Zuo-Shi role & dosage
        for comp in formula.get("composition", []):
            herb_name = comp["herb"]
            if store.get_entity(herb_name) is None:
                store.upsert_entity(Entity(name=herb_name, entity_type=EntityType.HERB))
            store.upsert_relation(
                Relation(
                    head=formula["name"],
                    relation=RelationType.COMPOSED_OF,
                    tail=herb_name,
                    properties={"role": comp.get("role", ""), "dosage": comp.get("dosage", "")},
                )
            )

    # 18 Incompatibilities (bidirectional)
    for rule in EIGHTEEN_INCOMPATIBILITIES:
        a_members = rule.get("herb_a_members", [rule["herb_a"]])
        for h_a in a_members:
            if store.get_entity(h_a) is None:
                store.upsert_entity(Entity(name=h_a, entity_type=EntityType.HERB))
            for h_b in rule["incompatible_with"]:
                if store.get_entity(h_b) is None:
                    store.upsert_entity(Entity(name=h_b, entity_type=EntityType.HERB))
                props = {"rule_text": rule["rule_text"], "severity": rule["severity"], "group": rule["group"]}
                store.upsert_relation(
                    Relation(head=h_a, relation=RelationType.INCOMPATIBLE_18_FAN, tail=h_b, properties=props)
                )
                store.upsert_relation(
                    Relation(head=h_b, relation=RelationType.INCOMPATIBLE_18_FAN, tail=h_a, properties=props)
                )

    # 19 Antagonisms (bidirectional)
    for h_a, h_b, desc in NINETEEN_ANTAGONISMS:
        for h in (h_a, h_b):
            if store.get_entity(h) is None:
                store.upsert_entity(Entity(name=h, entity_type=EntityType.HERB))
        props = {"rule_text": desc, "severity": "慎用/禁忌"}
        store.upsert_relation(
            Relation(head=h_a, relation=RelationType.INCOMPATIBLE_19_WEI, tail=h_b, properties=props)
        )
        store.upsert_relation(
            Relation(head=h_b, relation=RelationType.INCOMPATIBLE_19_WEI, tail=h_a, properties=props)
        )

    return store.stats()
