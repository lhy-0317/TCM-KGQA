"""Demonstrate automated TCM KG triplet extraction from classical texts and medical records."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_settings
from src.kg.auto_extractor import AutoKGExtractor
from src.kg.build_kg import build_tcm_kg
from src.kg.entity_linker import TCMEntityLinker
from src.kg.graph_store import NetworkXGraphStore, create_graph_store
from src.models.embedding import HashingTfidfEmbedder
from src.models.llm import create_llm

SAMPLE_CLASSIC_TEXT = """
温胆汤出自《三因极一病证方论》，由半夏、竹茹、枳实、陈皮、甘草、茯苓组成。
温胆汤功用为理气化痰，和胃利胆，主治胆郁痰扰证，常见胆怯易惊、虚烦不宁、失眠多梦。
竹茹归肺、胃经，清热化痰除烦止呕。
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Run automatic TCM KG triplet extraction.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--backend", choices=["mock", "local", "openai"], default="mock")
    parser.add_argument("--input-file", type=str, default=None, help="Optional UTF-8 text file to ingest")
    parser.add_argument("--save", action="store_true", help="Persist updated KG to kg_file")
    args = parser.parse_args()

    settings = load_settings(args.config)
    settings.llm.backend = args.backend

    kg_store = create_graph_store(settings.kg, settings.paths.kg_file)
    if kg_store.stats().get("num_nodes", 0) == 0:
        build_tcm_kg(kg_store)

    llm = create_llm(settings.llm)
    linker = TCMEntityLinker(kg_store, embedder=HashingTfidfEmbedder(256))
    extractor = AutoKGExtractor(graph_store=kg_store, llm=llm, entity_linker=linker)

    if args.input_file:
        with open(args.input_file, "r", encoding="utf-8") as f:
            text = f.read()
        source_name = args.input_file
    else:
        text = SAMPLE_CLASSIC_TEXT
        source_name = "demo_wendan_tang"

    before_stats = kg_store.stats()
    report = extractor.extract_and_ingest(text, source_name=source_name, commit=True)
    after_stats = kg_store.stats()

    if args.save and isinstance(kg_store, NetworkXGraphStore):
        kg_store.save(settings.paths.kg_file)

    print("=== Auto KG Extraction Report ===")
    print(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2))
    print(f"KG Stats Before: {before_stats}")
    print(f"KG Stats After : {after_stats}")


if __name__ == "__main__":
    main()
