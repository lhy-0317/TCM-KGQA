"""Dual-backend Knowledge Graph store: zero-config NetworkX JSON and optional Neo4j."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
from typing import Any

import networkx as nx

from src.config import KGConfig
from src.kg.schema import Entity, EntityType, Relation, RelationType

_VALID_REL_RE = re.compile(r"^[A-Z0-9_]+$")


class BaseGraphStore(ABC):
    """Abstract interface for TCM knowledge graph persistence and traversal."""

    @abstractmethod
    def upsert_entity(self, entity: Entity) -> None: ...

    @abstractmethod
    def upsert_relation(self, relation: Relation) -> None: ...

    @abstractmethod
    def get_entity(self, name: str) -> Entity | None: ...

    @abstractmethod
    def get_all_entities(self) -> list[Entity]: ...

    @abstractmethod
    def get_neighbors(
        self,
        name: str,
        direction: str = "both",
        relation_types: set[str] | None = None,
    ) -> list[Relation]: ...

    @abstractmethod
    def query_k_hop(
        self,
        seed_names: list[str],
        max_hops: int = 2,
        max_edges: int = 30,
    ) -> list[Relation]: ...

    @abstractmethod
    def shortest_path_relations(
        self,
        source_name: str,
        target_name: str,
        max_hops: int = 3,
        exclude_node_types: set[str] | None = None,
    ) -> list[Relation]: ...

    @abstractmethod
    def stats(self) -> dict[str, int]: ...

    @abstractmethod
    def save(self, path: str | Path) -> None: ...

    @abstractmethod
    def clear(self) -> None: ...


class NetworkXGraphStore(BaseGraphStore):
    """Zero-config in-memory MultiDiGraph with UTF-8 JSON persistence."""

    def __init__(self) -> None:
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()

    def clear(self) -> None:
        self.graph.clear()

    def upsert_entity(self, entity: Entity) -> None:
        if self.graph.has_node(entity.name):
            node_data = self.graph.nodes[entity.name]
            existing_aliases = set(node_data.get("aliases", []))
            existing_aliases.update(entity.aliases)
            merged_props = dict(node_data.get("properties", {}))
            merged_props.update(entity.properties)
            # Upgrade generic Concept to concrete type if specified
            current_type = node_data.get("entity_type", EntityType.CONCEPT.value)
            new_type = (
                entity.entity_type.value
                if current_type == EntityType.CONCEPT.value
                or entity.entity_type != EntityType.CONCEPT
                else current_type
            )
            self.graph.nodes[entity.name].update(
                {
                    "entity_type": new_type,
                    "aliases": sorted(existing_aliases),
                    "properties": merged_props,
                }
            )
        else:
            self.graph.add_node(
                entity.name,
                entity_type=entity.entity_type.value,
                aliases=sorted(set(entity.aliases)),
                properties=dict(entity.properties),
            )

    def upsert_relation(self, relation: Relation) -> None:
        if not self.graph.has_node(relation.head):
            self.upsert_entity(Entity(name=relation.head))
        if not self.graph.has_node(relation.tail):
            self.upsert_entity(Entity(name=relation.tail))

        rel_key = relation.relation.value
        if self.graph.has_edge(relation.head, relation.tail, key=rel_key):
            existing = self.graph[relation.head][relation.tail][rel_key].get("properties", {})
            existing.update(relation.properties)
            self.graph[relation.head][relation.tail][rel_key]["properties"] = existing
        else:
            self.graph.add_edge(
                relation.head,
                relation.tail,
                key=rel_key,
                relation=rel_key,
                properties=dict(relation.properties),
            )

    def get_entity(self, name: str) -> Entity | None:
        if not self.graph.has_node(name):
            return None
        data = self.graph.nodes[name]
        return Entity(
            name=name,
            entity_type=EntityType(data.get("entity_type", EntityType.CONCEPT.value)),
            aliases=list(data.get("aliases", [])),
            properties=dict(data.get("properties", {})),
        )

    def get_all_entities(self) -> list[Entity]:
        entities: list[Entity] = []
        for name, data in self.graph.nodes(data=True):
            entities.append(
                Entity(
                    name=name,
                    entity_type=EntityType(data.get("entity_type", EntityType.CONCEPT.value)),
                    aliases=list(data.get("aliases", [])),
                    properties=dict(data.get("properties", {})),
                )
            )
        return entities

    def get_neighbors(
        self,
        name: str,
        direction: str = "both",
        relation_types: set[str] | None = None,
    ) -> list[Relation]:
        if not self.graph.has_node(name):
            return []

        rels: list[Relation] = []
        if direction in ("out", "both"):
            for u, v, _, data in self.graph.out_edges(name, keys=True, data=True):
                r_name = data.get("relation", RelationType.RELATED_TO.value)
                if relation_types and r_name not in relation_types:
                    continue
                rels.append(
                    Relation(
                        head=u,
                        relation=RelationType(r_name),
                        tail=v,
                        properties=dict(data.get("properties", {})),
                    )
                )
        if direction in ("in", "both"):
            for u, v, _, data in self.graph.in_edges(name, keys=True, data=True):
                r_name = data.get("relation", RelationType.RELATED_TO.value)
                if relation_types and r_name not in relation_types:
                    continue
                rels.append(
                    Relation(
                        head=u,
                        relation=RelationType(r_name),
                        tail=v,
                        properties=dict(data.get("properties", {})),
                    )
                )
        return rels

    def query_k_hop(
        self,
        seed_names: list[str],
        max_hops: int = 2,
        max_edges: int = 30,
    ) -> list[Relation]:
        visited_nodes: set[str] = set()
        seen_edges: set[tuple[str, str, str]] = set()
        collected: list[Relation] = []
        queue: deque[tuple[str, int]] = deque()

        for seed in seed_names:
            if self.graph.has_node(seed) and seed not in visited_nodes:
                visited_nodes.add(seed)
                queue.append((seed, 0))

        while queue and len(collected) < max_edges:
            node, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for rel in self.get_neighbors(node, direction="both"):
                edge_sig = (rel.head, rel.relation.value, rel.tail)
                if edge_sig not in seen_edges:
                    seen_edges.add(edge_sig)
                    collected.append(rel)
                    if len(collected) >= max_edges:
                        break
                nxt = rel.tail if rel.head == node else rel.head
                if nxt not in visited_nodes:
                    visited_nodes.add(nxt)
                    queue.append((nxt, depth + 1))

        return collected

    def shortest_path_relations(
        self,
        source_name: str,
        target_name: str,
        max_hops: int = 3,
        exclude_node_types: set[str] | None = None,
    ) -> list[Relation]:
        if not (self.graph.has_node(source_name) and self.graph.has_node(target_name)):
            return []
        if source_name == target_name:
            return []
        if exclude_node_types:
            keep = [
                n
                for n, d in self.graph.nodes(data=True)
                if n in (source_name, target_name)
                or d.get("entity_type") not in exclude_node_types
            ]
            undirected = self.graph.subgraph(keep).to_undirected(as_view=True)
        else:
            undirected = self.graph.to_undirected(as_view=True)
        try:
            node_path = nx.shortest_path(undirected, source=source_name, target=target_name)
        except nx.NetworkXNoPath:
            return []

        if len(node_path) - 1 > max_hops:
            return []

        chain: list[Relation] = []
        for a, b in zip(node_path[:-1], node_path[1:]):
            edge_found: Relation | None = None
            if self.graph.has_edge(a, b):
                key, data = next(iter(self.graph[a][b].items()))
                edge_found = Relation(
                    head=a,
                    relation=RelationType(data.get("relation", key)),
                    tail=b,
                    properties=dict(data.get("properties", {})),
                )
            elif self.graph.has_edge(b, a):
                key, data = next(iter(self.graph[b][a].items()))
                edge_found = Relation(
                    head=b,
                    relation=RelationType(data.get("relation", key)),
                    tail=a,
                    properties=dict(data.get("properties", {})),
                )
            if edge_found:
                chain.append(edge_found)
        return chain

    def stats(self) -> dict[str, int]:
        type_counts: dict[str, int] = {}
        for _, data in self.graph.nodes(data=True):
            et = data.get("entity_type", EntityType.CONCEPT.value)
            type_counts[f"nodes_{et}"] = type_counts.get(f"nodes_{et}", 0) + 1
        return {
            "num_nodes": self.graph.number_of_nodes(),
            "num_edges": self.graph.number_of_edges(),
            **type_counts,
        }

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        entities = [e.model_dump(mode="json") for e in self.get_all_entities()]
        relations: list[dict[str, Any]] = []
        for u, v, key, data in self.graph.edges(keys=True, data=True):
            relations.append(
                {
                    "head": u,
                    "relation": data.get("relation", key),
                    "tail": v,
                    "properties": data.get("properties", {}),
                }
            )
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"entities": entities, "relations": relations}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "NetworkXGraphStore":
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"KG file not found: {in_path}")
        with open(in_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        store = cls()
        for ent in payload.get("entities", []):
            store.upsert_entity(Entity(**ent))
        for rel in payload.get("relations", []):
            store.upsert_relation(Relation(**rel))
        return store


class Neo4jGraphStore(BaseGraphStore):
    """Production-ready Neo4j backend using the official driver & parameterized Cypher."""

    def __init__(self, uri: str, user: str, password: str) -> None:
        from neo4j import GraphDatabase  # type: ignore

        self._driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self) -> None:
        self._driver.close()

    def clear(self) -> None:
        with self._driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")

    def upsert_entity(self, entity: Entity) -> None:
        with self._driver.session() as session:
            session.run(
                """
                MERGE (e:Entity {name: $name})
                SET e.entity_type = $entity_type,
                    e.aliases = $aliases,
                    e.properties_json = $props_json
                """,
                name=entity.name,
                entity_type=entity.entity_type.value,
                aliases=entity.aliases,
                props_json=json.dumps(entity.properties, ensure_ascii=False),
            )

    def upsert_relation(self, relation: Relation) -> None:
        rel_label = relation.relation.value
        if not _VALID_REL_RE.match(rel_label):
            raise ValueError(f"Unsafe relation label: {rel_label}")
        with self._driver.session() as session:
            session.run(
                f"""
                MERGE (h:Entity {{name: $head}})
                MERGE (t:Entity {{name: $tail}})
                MERGE (h)-[r:{rel_label}]->(t)
                SET r.properties_json = $props_json
                """,
                head=relation.head,
                tail=relation.tail,
                props_json=json.dumps(relation.properties, ensure_ascii=False),
            )

    def get_entity(self, name: str) -> Entity | None:
        with self._driver.session() as session:
            rec = session.run(
                "MATCH (e:Entity {name: $name}) RETURN e.name AS name, e.entity_type AS et, "
                "e.aliases AS aliases, e.properties_json AS pj",
                name=name,
            ).single()
            if not rec:
                return None
            return Entity(
                name=rec["name"],
                entity_type=EntityType(rec["et"] or EntityType.CONCEPT.value),
                aliases=list(rec["aliases"] or []),
                properties=json.loads(rec["pj"] or "{}"),
            )

    def get_all_entities(self) -> list[Entity]:
        with self._driver.session() as session:
            rows = session.run(
                "MATCH (e:Entity) RETURN e.name AS name, e.entity_type AS et, "
                "e.aliases AS aliases, e.properties_json AS pj"
            )
            return [
                Entity(
                    name=r["name"],
                    entity_type=EntityType(r["et"] or EntityType.CONCEPT.value),
                    aliases=list(r["aliases"] or []),
                    properties=json.loads(r["pj"] or "{}"),
                )
                for r in rows
            ]

    def get_neighbors(
        self,
        name: str,
        direction: str = "both",
        relation_types: set[str] | None = None,
    ) -> list[Relation]:
        rels: list[Relation] = []
        with self._driver.session() as session:
            if direction in ("out", "both"):
                rows = session.run(
                    "MATCH (h:Entity {name: $name})-[r]->(t:Entity) "
                    "RETURN h.name AS head, type(r) AS rel, t.name AS tail, r.properties_json AS pj",
                    name=name,
                )
                for r in rows:
                    if relation_types and r["rel"] not in relation_types:
                        continue
                    rels.append(
                        Relation(
                            head=r["head"],
                            relation=RelationType(r["rel"]),
                            tail=r["tail"],
                            properties=json.loads(r["pj"] or "{}"),
                        )
                    )
            if direction in ("in", "both"):
                rows = session.run(
                    "MATCH (h:Entity)-[r]->(t:Entity {name: $name}) "
                    "RETURN h.name AS head, type(r) AS rel, t.name AS tail, r.properties_json AS pj",
                    name=name,
                )
                for r in rows:
                    if relation_types and r["rel"] not in relation_types:
                        continue
                    rels.append(
                        Relation(
                            head=r["head"],
                            relation=RelationType(r["rel"]),
                            tail=r["tail"],
                            properties=json.loads(r["pj"] or "{}"),
                        )
                    )
        return rels

    def query_k_hop(
        self,
        seed_names: list[str],
        max_hops: int = 2,
        max_edges: int = 30,
    ) -> list[Relation]:
        hops = max(1, min(3, int(max_hops)))
        with self._driver.session() as session:
            rows = session.run(
                f"""
                MATCH p = (s:Entity)-[*1..{hops}]-(m:Entity)
                WHERE s.name IN $seeds
                UNWIND relationships(p) AS r
                WITH DISTINCT startNode(r) AS h, r, endNode(r) AS t
                RETURN h.name AS head, type(r) AS rel, t.name AS tail, r.properties_json AS pj
                LIMIT $limit
                """,
                seeds=seed_names,
                limit=max_edges,
            )
            return [
                Relation(
                    head=r["head"],
                    relation=RelationType(r["rel"]),
                    tail=r["tail"],
                    properties=json.loads(r["pj"] or "{}"),
                )
                for r in rows
            ]

    def shortest_path_relations(
        self,
        source_name: str,
        target_name: str,
        max_hops: int = 3,
        exclude_node_types: set[str] | None = None,
    ) -> list[Relation]:
        hops = max(1, min(4, int(max_hops)))
        excluded = list(exclude_node_types or [])
        with self._driver.session() as session:
            rec = session.run(
                f"""
                MATCH p = shortestPath((a:Entity {{name: $src}})-[*1..{hops}]-(b:Entity {{name: $dst}}))
                WHERE ALL(n IN nodes(p)[1..-1] WHERE NOT n.entity_type IN $excluded)
                UNWIND relationships(p) AS r
                RETURN startNode(r).name AS head, type(r) AS rel, endNode(r).name AS tail, r.properties_json AS pj
                """,
                src=source_name,
                dst=target_name,
                excluded=excluded,
            ).data()
            return [
                Relation(
                    head=r["head"],
                    relation=RelationType(r["rel"]),
                    tail=r["tail"],
                    properties=json.loads(r["pj"] or "{}"),
                )
                for r in rec
            ]

    def stats(self) -> dict[str, int]:
        with self._driver.session() as session:
            n_cnt = session.run("MATCH (n:Entity) RETURN count(n) AS c").single()["c"]
            e_cnt = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
            return {"num_nodes": int(n_cnt), "num_edges": int(e_cnt)}

    def save(self, path: str | Path) -> None:
        # Neo4j persists in DB; optionally dump snapshot to JSON for portability
        nx_copy = NetworkXGraphStore()
        for ent in self.get_all_entities():
            nx_copy.upsert_entity(ent)
            for rel in self.get_neighbors(ent.name, direction="out"):
                nx_copy.upsert_relation(rel)
        nx_copy.save(path)


def create_graph_store(config: KGConfig, kg_file: Path) -> BaseGraphStore:
    """Create or load the configured graph store backend."""
    if config.backend.lower().strip() == "neo4j":
        return Neo4jGraphStore(config.neo4j_uri, config.neo4j_user, config.neo4j_password)
    if kg_file.exists():
        return NetworkXGraphStore.load(kg_file)
    return NetworkXGraphStore()
