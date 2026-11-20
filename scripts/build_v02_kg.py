"""Build v0.2 TCM Knowledge Graph (NetworkX JSON + optional Neo4j export) and BM25 index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_settings
from src.data.preprocess import build_corpus_chunks, load_chunks
from src.kg.build_kg import build_tcm_kg
from src.kg.graph_store import Neo4jGraphStore, NetworkXGraphStore
from src.retrieval.bm25_retriever import TCMBM25Retriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Build v0.2 TCM Knowledge Graph and BM25 index.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--export-neo4j", action="store_true", help="Also push KG to configured Neo4j instance")
    args = parser.parse_args()

    settings = load_settings(args.config)

    # 1. Build NetworkX KG JSON
    nx_store = NetworkXGraphStore()
    stats = build_tcm_kg(nx_store)
    nx_store.save(settings.paths.kg_file)
    print(f"[v0.2] Saved NetworkX KG to {settings.paths.kg_file}: {stats}")

    # 2. Optional Neo4j sync (replaces legacy py2neo CreateKG.py)
    if args.export_neo4j:
        neo = Neo4jGraphStore(
            uri=settings.kg.neo4j_uri,
            user=settings.kg.neo4j_user,
            password=settings.kg.neo4j_password,
        )
        neo.clear()
        neo_stats = build_tcm_kg(neo)
        neo.close()
        print(f"[v0.2] Exported KG to Neo4j ({settings.kg.neo4j_uri}): {neo_stats}")

    # 3. Build TCM-BM25 sparse index
    if not settings.paths.chunks_file.exists():
        build_corpus_chunks(
            raw_dir=settings.paths.raw_dir,
            output_file=settings.paths.chunks_file,
            chunk_size=settings.data.chunk_size,
            chunk_overlap=settings.data.chunk_overlap,
            min_chunk_length=settings.data.min_chunk_length,
        )
    chunks = load_chunks(settings.paths.chunks_file)
    bm25 = TCMBM25Retriever().fit(chunks)
    bm25.save(settings.paths.bm25_file)
    print(f"[v0.2] Saved TCM-BM25 index to {settings.paths.bm25_file} (docs={len(bm25)})")


if __name__ == "__main__":
    main()
