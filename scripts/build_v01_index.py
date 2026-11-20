"""Build v0.1 cleaned TCM corpus chunks and persistent vector store index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_settings
from src.data.preprocess import build_corpus_chunks, load_chunks
from src.models.embedding import create_embedder
from src.retrieval.vector_store import VectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Build v0.1 corpus chunks and vector index.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--embedder", choices=["tfidf", "qwen", "openai", "sentence_transformer"], default=None)
    parser.add_argument("--max-external", type=int, default=None)
    args = parser.parse_args()

    settings = load_settings(args.config)
    if args.embedder:
        settings.embedding.backend = args.embedder

    stats = build_corpus_chunks(
        raw_dir=settings.paths.raw_dir,
        output_file=settings.paths.chunks_file,
        chunk_size=settings.data.chunk_size,
        chunk_overlap=settings.data.chunk_overlap,
        min_chunk_length=settings.data.min_chunk_length,
        max_external_docs=args.max_external,
    )
    print(f"[v0.1] Preprocessed chunks: {stats}")

    chunks = load_chunks(settings.paths.chunks_file)
    embedder = create_embedder(
        settings.embedding,
        api_key=settings.llm.api_key,
        api_base_url=settings.llm.api_base_url,
    )
    store = VectorStore.from_documents(chunks, embedder)
    store.save(settings.paths.vector_index_dir)
    print(f"[v0.1] VectorStore saved to {settings.paths.vector_index_dir} (count={len(store)}, dim={store.dim})")


if __name__ == "__main__":
    main()
