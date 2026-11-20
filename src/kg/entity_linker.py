"""TCM Entity Linking & Disambiguation (dictionary aliases, optional BERT-NER, and semantic linking)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.kg.graph_store import BaseGraphStore
from src.kg.schema import Entity, EntityType, LinkedEntity
from src.models.embedding import BaseEmbedder


class TCMEntityLinker:
    """Resolve surface mentions and symptom descriptions to canonical KG entities."""

    def __init__(
        self,
        graph_store: BaseGraphStore,
        embedder: BaseEmbedder | None = None,
        semantic_threshold: float = 0.45,
        legacy_ner_dir: str | None = None,
    ) -> None:
        self.graph_store = graph_store
        self.embedder = embedder
        self.semantic_threshold = semantic_threshold

        self._entities: list[Entity] = self.graph_store.get_all_entities()
        self._entity_map: dict[str, Entity] = {e.name: e for e in self._entities}

        # Build surface -> candidate canonical names mapping (handles ambiguity + aliases)
        self._surface_to_canonicals: dict[str, list[str]] = {}
        for ent in self._entities:
            if ent.entity_type in (EntityType.MERIDIAN, EntityType.CLASSIC, EntityType.CONCEPT):
                # Avoid false linking on short generic concepts unless needed
                if ent.entity_type == EntityType.CONCEPT and ent.name != "妊娠禁忌":
                    continue
            surfaces = [ent.name] + list(ent.aliases)
            for surf in surfaces:
                surf_clean = surf.strip()
                if len(surf_clean) < 2:
                    continue
                self._surface_to_canonicals.setdefault(surf_clean, [])
                if ent.name not in self._surface_to_canonicals[surf_clean]:
                    self._surface_to_canonicals[surf_clean].append(ent.name)

        # Longest-match order
        self._sorted_surfaces: list[str] = sorted(
            self._surface_to_canonicals.keys(),
            key=len,
            reverse=True,
        )

        # Optional legacy BERT_NER integration from previous course project
        self._ner_model = None
        self._ner_tokenizer = None
        self._ner_id2label: dict[int, str] = {}
        if legacy_ner_dir and Path(legacy_ner_dir).exists():
            self._try_load_legacy_bert_ner(legacy_ner_dir)

        # Precompute semantic embeddings for Herb / Formula / Syndrome disambiguation & fallback
        self._semantic_entities: list[Entity] = []
        self._semantic_matrix: np.ndarray | None = None
        if self.embedder is not None and self._entities:
            self._build_semantic_index()

    def _try_load_legacy_bert_ner(self, model_dir: str) -> None:
        try:
            import torch
            from transformers import BertForTokenClassification, BertTokenizerFast

            self._ner_tokenizer = BertTokenizerFast.from_pretrained(model_dir)
            self._ner_model = BertForTokenClassification.from_pretrained(model_dir)
            self._ner_id2label = self._ner_model.config.id2label
            self._ner_device = "cuda" if torch.cuda.is_available() else "cpu"
            self._ner_model.to(self._ner_device).eval()
        except Exception:
            self._ner_model = None

    def _entity_profile_text(self, ent: Entity) -> str:
        parts = [ent.name]
        if ent.aliases:
            parts.append("别名:" + "、".join(ent.aliases))
        props = ent.properties or {}
        for key in ("syndrome", "treatment", "efficacy", "indications", "nature_flavor"):
            val = props.get(key)
            if val:
                parts.append(str(val))
        return " ".join(parts)

    def _build_semantic_index(self) -> None:
        assert self.embedder is not None
        candidates = [
            e
            for e in self._entities
            if e.entity_type in (EntityType.HERB, EntityType.FORMULA, EntityType.SYNDROME)
        ]
        if not candidates:
            return
        profiles = [self._entity_profile_text(e) for e in candidates]
        self._semantic_entities = candidates
        self._semantic_matrix = self.embedder.encode_documents(profiles)

    def _disambiguate(self, query: str, candidate_names: list[str]) -> tuple[str, float]:
        if len(candidate_names) == 1 or self.embedder is None:
            return candidate_names[0], 1.0
        q_vec = self.embedder.encode_queries([query])[0]
        best_name = candidate_names[0]
        best_score = -1.0
        cand_texts = [
            self._entity_profile_text(self._entity_map[name])
            for name in candidate_names
            if name in self._entity_map
        ]
        if not cand_texts:
            return candidate_names[0], 0.8
        cand_vecs = self.embedder.encode_documents(cand_texts)
        sims = cand_vecs @ q_vec
        for name, sim in zip(candidate_names, sims):
            if float(sim) > best_score:
                best_score = float(sim)
                best_name = name
        return best_name, max(0.5, float(best_score))

    def _extract_legacy_ner_spans(self, text: str) -> list[str]:
        if self._ner_model is None or self._ner_tokenizer is None:
            return []
        import torch

        encoding = self._ner_tokenizer(
            text, max_length=128, padding="max_length", truncation=True, return_tensors="pt"
        )
        with torch.no_grad():
            outputs = self._ner_model(
                input_ids=encoding["input_ids"].to(self._ner_device),
                attention_mask=encoding["attention_mask"].to(self._ner_device),
            )
        preds = torch.argmax(outputs.logits, dim=-1).squeeze().cpu().numpy()
        tokens = self._ner_tokenizer.convert_ids_to_tokens(encoding["input_ids"][0])

        spans: list[str] = []
        curr, curr_lbl = "", ""
        for tok, p in zip(tokens, preds):
            if tok in ("[CLS]", "[SEP]", "[PAD]"):
                continue
            lbl = self._ner_id2label.get(int(p), "O")
            if lbl.startswith("B-"):
                if curr:
                    spans.append(curr)
                curr = tok.replace("##", "")
                curr_lbl = lbl
            elif lbl.startswith("I-") and curr_lbl and curr_lbl[2:] == lbl[2:]:
                curr += tok.replace("##", "")
            else:
                if curr:
                    spans.append(curr)
                curr, curr_lbl = "", ""
        if curr:
            spans.append(curr)
        return spans

    def link(self, query: str, semantic_top_k: int = 3) -> list[LinkedEntity]:
        """Extract and link TCM entities from `query` using longest-match + disambiguation + semantic fallback."""
        linked: dict[str, LinkedEntity] = {}
        occupied: list[tuple[int, int]] = []

        def _is_occupied(start: int, end: int) -> bool:
            return any(not (end <= s or start >= e) for s, e in occupied)

        # Layer 1: Exact dictionary & processed-alias longest match
        for surface in self._sorted_surfaces:
            idx = query.find(surface)
            while idx != -1:
                end = idx + len(surface)
                if not _is_occupied(idx, end):
                    occupied.append((idx, end))
                    candidates = self._surface_to_canonicals[surface]
                    if len(candidates) == 1:
                        canon = candidates[0]
                        conf = 1.0
                        method = "exact" if surface == canon else "alias"
                    else:
                        canon, conf = self._disambiguate(query, candidates)
                        method = "disambiguated"

                    ent = self._entity_map[canon]
                    if canon not in linked or conf > linked[canon].confidence:
                        linked[canon] = LinkedEntity(
                            surface=surface,
                            canonical=canon,
                            entity_type=ent.entity_type.value,
                            confidence=conf,
                            method=method,
                        )
                idx = query.find(surface, end)

        # Layer 2: Optional legacy BERT_NER mentions mapped semantically
        for span in self._extract_legacy_ner_spans(query):
            if span in self._surface_to_canonicals:
                canon = self._surface_to_canonicals[span][0]
                if canon not in linked:
                    ent = self._entity_map[canon]
                    linked[canon] = LinkedEntity(
                        surface=span,
                        canonical=canon,
                        entity_type=ent.entity_type.value,
                        confidence=0.9,
                        method="bert_ner",
                    )

        # Layer 3: Semantic fallback if no Herb/Formula/Syndrome matched (e.g. natural symptom query)
        has_core_entity = any(
            le.entity_type in (EntityType.HERB.value, EntityType.FORMULA.value, EntityType.SYNDROME.value)
            for le in linked.values()
        )
        if not has_core_entity and self._semantic_matrix is not None and self.embedder is not None:
            q_vec = self.embedder.encode_queries([query])[0]
            sims = self._semantic_matrix @ q_vec
            top_indices = np.argsort(-sims)[:semantic_top_k]
            for idx in top_indices:
                score = float(sims[int(idx)])
                if score >= self.semantic_threshold:
                    ent = self._semantic_entities[int(idx)]
                    if ent.name not in linked:
                        linked[ent.name] = LinkedEntity(
                            surface=query[:20],
                            canonical=ent.name,
                            entity_type=ent.entity_type.value,
                            confidence=score,
                            method="semantic",
                        )

        # Sort core entities (Formula/Herb/Syndrome) before raw symptoms
        priority = {
            EntityType.FORMULA.value: 0,
            EntityType.HERB.value: 1,
            EntityType.SYNDROME.value: 2,
            EntityType.SYMPTOM.value: 3,
        }
        return sorted(
            linked.values(),
            key=lambda x: (priority.get(x.entity_type, 9), -x.confidence),
        )
