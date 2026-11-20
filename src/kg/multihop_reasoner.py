"""Multi-hop KG traversal and TCM incompatibility / pregnancy safety reasoning."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.kg.graph_store import BaseGraphStore
from src.kg.schema import (
    ContraindicationAlert,
    EntityType,
    GraphPath,
    LinkedEntity,
    Relation,
    RelationType,
)

PREGNANCY_QUERY_CUES = ("孕妇", "妊娠", "怀孕", "孕期", "安胎", "胎儿")


@dataclass
class MultiHopResult:
    """Output bundle from multi-hop KG traversal and safety verification."""

    alerts: list[ContraindicationAlert] = field(default_factory=list)
    graph_paths: list[GraphPath] = field(default_factory=list)
    triplets: list[Relation] = field(default_factory=list)
    sub_entities: list[str] = field(default_factory=list)

    def to_kg_context_lines(self) -> list[str]:
        """Format graph paths as `[KG-i] ...` context entries."""
        lines: list[str] = []
        for gp in self.graph_paths:
            lines.append(f"[{gp.kg_id}] {gp.summary}")
        return lines


class MultiHopReasoner:
    """Perform 1~3 hop TCM graph reasoning and automatic incompatibility detection."""

    def __init__(self, graph_store: BaseGraphStore) -> None:
        self.graph_store = graph_store

    def check_contraindications(
        self,
        linked_entities: list[LinkedEntity],
        query_text: str,
    ) -> tuple[list[ContraindicationAlert], list[Relation]]:
        """Detect 18 Incompatibilities, 19 Antagonisms, and pregnancy contraindications across herbs and formulas."""
        # Map herb_name -> list of (source_label, composition_relation_if_any)
        herb_sources: dict[str, list[tuple[str, Relation | None]]] = {}

        for le in linked_entities:
            if le.entity_type == EntityType.HERB.value:
                herb_sources.setdefault(le.canonical, []).append(("直接提及", None))
            elif le.entity_type == EntityType.FORMULA.value:
                comp_rels = self.graph_store.get_neighbors(
                    le.canonical,
                    direction="out",
                    relation_types={RelationType.COMPOSED_OF.value},
                )
                for rel in comp_rels:
                    herb_sources.setdefault(rel.tail, []).append((le.canonical, rel))

        alerts: list[ContraindicationAlert] = []
        alert_triplets: list[Relation] = []
        seen_pairs: set[tuple[str, str, str]] = set()

        herb_list = sorted(herb_sources.keys())
        for h_a in herb_list:
            incompat_rels = self.graph_store.get_neighbors(
                h_a,
                direction="out",
                relation_types={
                    RelationType.INCOMPATIBLE_18_FAN.value,
                    RelationType.INCOMPATIBLE_19_WEI.value,
                },
            )
            for inc_rel in incompat_rels:
                h_b = inc_rel.tail
                if h_b not in herb_sources:
                    continue
                pair_key = tuple(sorted((h_a, h_b)) + [inc_rel.relation.value])
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)

                rule_type = (
                    "十八反"
                    if inc_rel.relation == RelationType.INCOMPATIBLE_18_FAN
                    else "十九畏"
                )
                severity = str(inc_rel.properties.get("severity", "禁用"))
                rule_text = str(inc_rel.properties.get("rule_text", ""))

                for src_a, comp_a in herb_sources[h_a]:
                    for src_b, comp_b in herb_sources[h_b]:
                        if src_a == "直接提及" and src_b == "直接提及":
                            path_desc = f"{h_a} --[{rule_type}]--> {h_b}"
                            note = rule_text
                        elif src_a == src_b:
                            path_desc = (
                                f"{src_a} --[组成]--> {h_a} --[{rule_type}]--> {h_b} <--[组成]-- {src_b}"
                            )
                            note = f"同方内配伍（{rule_text} 若为古方相反相成特例须严密监护）"
                        else:
                            left = f"{src_a} --[组成]--> {h_a}" if comp_a else h_a
                            right = f"{h_b} <--[组成]-- {src_b}" if comp_b else h_b
                            path_desc = f"{left} --[{rule_type}]--> {right}"
                            note = rule_text

                        alerts.append(
                            ContraindicationAlert(
                                rule_type=rule_type,
                                severity=severity,
                                herb_a=h_a,
                                herb_b=h_b,
                                source_a=src_a,
                                source_b=src_b,
                                path_description=path_desc,
                                note=note,
                            )
                        )
                        if comp_a is not None:
                            alert_triplets.append(comp_a)
                        alert_triplets.append(inc_rel)
                        if comp_b is not None:
                            alert_triplets.append(comp_b)

        # Pregnancy check when pregnancy context is mentioned
        if any(cue in query_text for cue in PREGNANCY_QUERY_CUES):
            for h_name in herb_list:
                preg_rels = self.graph_store.get_neighbors(
                    h_name,
                    direction="out",
                    relation_types={RelationType.PREGNANCY_FORBIDDEN.value},
                )
                for p_rel in preg_rels:
                    severity = str(p_rel.properties.get("severity", "慎用"))
                    for src_name, comp_rel in herb_sources[h_name]:
                        prefix = f"{src_name} --[组成]--> " if comp_rel else ""
                        path_desc = f"{prefix}{h_name} --[妊娠禁忌({severity})]--> 妊娠禁忌"
                        alerts.append(
                            ContraindicationAlert(
                                rule_type="妊娠禁忌",
                                severity=severity,
                                herb_a=h_name,
                                herb_b=None,
                                source_a=src_name,
                                source_b=None,
                                path_description=path_desc,
                                note=f"{h_name}属妊娠{severity}药物。",
                            )
                        )
                        if comp_rel is not None:
                            alert_triplets.append(comp_rel)
                        alert_triplets.append(p_rel)

        return alerts, alert_triplets

    def reason(
        self,
        query: str,
        linked_entities: list[LinkedEntity],
        max_hops: int = 2,
        max_triplets: int = 12,
    ) -> MultiHopResult:
        """Execute multi-hop graph traversal, inter-entity path discovery, and contraindication alerts."""
        if not linked_entities:
            return MultiHopResult()

        alerts, alert_triplets = self.check_contraindications(linked_entities, query)

        # Seed priority: Formula / Herb / Syndrome first; fall back to Symptoms if none
        core_seeds = [
            le.canonical
            for le in linked_entities
            if le.entity_type in (EntityType.FORMULA.value, EntityType.HERB.value, EntityType.SYNDROME.value)
        ]
        all_seeds = core_seeds or [le.canonical for le in linked_entities]

        # Build prioritized GraphPath items starting with safety alerts
        graph_paths: list[GraphPath] = []
        seen_summaries: set[str] = set()

        for alert in alerts:
            summary = f"【{alert.rule_type}·{alert.severity}】{alert.path_description}（{alert.note}）"
            if summary not in seen_summaries:
                seen_summaries.add(summary)
                graph_paths.append(
                    GraphPath(
                        kg_id=f"KG-{len(graph_paths) + 1}",
                        hop=2 if alert.source_b and alert.source_a != "直接提及" else 1,
                        triplets=[],
                        score=2.0,
                        summary=summary,
                    )
                )

        # Connecting paths between pairs of linked entities (multi-hop discovery)
        connecting_rels: list[Relation] = []
        if len(all_seeds) >= 2:
            for i in range(min(len(all_seeds), 4)):
                for j in range(i + 1, min(len(all_seeds), 4)):
                    chain = self.graph_store.shortest_path_relations(
                        all_seeds[i],
                        all_seeds[j],
                        max_hops=max_hops + 1,
                        exclude_node_types={EntityType.CLASSIC.value, EntityType.MERIDIAN.value},
                    )
                    if chain:
                        connecting_rels.extend(chain)
                        chain_str = " ; ".join(r.to_zh_text() for r in chain)
                        if chain_str not in seen_summaries:
                            seen_summaries.add(chain_str)
                            graph_paths.append(
                                GraphPath(
                                    kg_id=f"KG-{len(graph_paths) + 1}",
                                    hop=len(chain),
                                    triplets=chain,
                                    score=1.5,
                                    summary=f"关联推理路径：{chain_str}",
                                )
                            )

        # K-hop neighborhood traversal
        k_hop_rels = self.graph_store.query_k_hop(
            all_seeds[:5],
            max_hops=max_hops,
            max_edges=max(max_triplets * 2, 24),
        )

        # Rank k-hop triplets by query relevance and safety/composition informativeness
        q_chars = {c for c in query if "\u4e00" <= c <= "\u9fff"}
        rel_priority = {
            RelationType.INCOMPATIBLE_18_FAN.value: 3.0,
            RelationType.INCOMPATIBLE_19_WEI.value: 3.0,
            RelationType.PREGNANCY_FORBIDDEN.value: 2.5,
            RelationType.COMPOSED_OF.value: 2.0,
            RelationType.TREATS_SYNDROME.value: 2.0,
            RelationType.USES_TREATMENT.value: 1.8,
            RelationType.FROM_CLASSIC.value: 1.6,
            RelationType.BELONGS_TO_MERIDIAN.value: 1.4,
            RelationType.HAS_SYMPTOM.value: 1.2,
        }

        def _score_rel(r: Relation) -> float:
            text = r.to_zh_text()
            char_overlap = sum(1 for ch in q_chars if ch in text) * 0.25
            seed_bonus = 1.0 if (r.head in all_seeds or r.tail in all_seeds) else 0.0
            return rel_priority.get(r.relation.value, 1.0) + char_overlap + seed_bonus

        merged_rels: list[Relation] = []
        seen_edge_sigs: set[tuple[str, str, str]] = set()
        for r in alert_triplets + connecting_rels + sorted(k_hop_rels, key=_score_rel, reverse=True):
            sig = (r.head, r.relation.value, r.tail)
            if sig not in seen_edge_sigs:
                seen_edge_sigs.add(sig)
                merged_rels.append(r)

        selected_rels = merged_rels[:max_triplets]
        for rel in selected_rels:
            if len(graph_paths) >= max_triplets + len(alerts):
                break
            summary = rel.to_zh_text()
            if summary not in seen_summaries:
                seen_summaries.add(summary)
                hop_num = 1 if (rel.head in all_seeds or rel.tail in all_seeds) else 2
                graph_paths.append(
                    GraphPath(
                        kg_id=f"KG-{len(graph_paths) + 1}",
                        hop=hop_num,
                        triplets=[rel],
                        score=_score_rel(rel),
                        summary=summary,
                    )
                )

        # Also add concise entity property summary for direct Herb queries (nature_flavor/efficacy)
        for le in linked_entities:
            ent = self.graph_store.get_entity(le.canonical)
            if ent and ent.entity_type == EntityType.HERB and ent.properties.get("efficacy"):
                nf = ent.properties.get("nature_flavor", "")
                eff = ent.properties.get("efficacy", "")
                summary = f"{ent.name}（属性）：性味{nf}；功效：{eff}"
                if summary not in seen_summaries:
                    seen_summaries.add(summary)
                    graph_paths.append(
                        GraphPath(
                            kg_id=f"KG-{len(graph_paths) + 1}",
                            hop=1,
                            triplets=[],
                            score=1.7,
                            summary=summary,
                        )
                    )

        sub_entities: list[str] = []
        seen_ent: set[str] = set()
        for r in selected_rels:
            for node_name in (r.head, r.tail):
                if node_name not in seen_ent:
                    seen_ent.add(node_name)
                    sub_entities.append(node_name)

        return MultiHopResult(
            alerts=alerts,
            graph_paths=graph_paths,
            triplets=selected_rels,
            sub_entities=sub_entities,
        )
