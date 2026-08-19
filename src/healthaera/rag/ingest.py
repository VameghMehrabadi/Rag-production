"""Ingestion pipeline + CLI.

    python -m healthaera.rag.ingest --corpus corpus/
    python -m healthaera.rag.search "first line treatment for hypertension"

Walks the corpus directory (.md / .txt), chunks, embeds, upserts to Qdrant,
and maintains the lexical BM25 index. Idempotent per document: re-ingesting
replaces prior chunks for changed files.
"""

import argparse
import sys
from pathlib import Path

from healthaera.rag.chunking import Chunk, chunk_document
from healthaera.rag.embeddings import EmbeddingClient
from healthaera.rag.lexical import LexicalIndex
from healthaera.rag.store import VectorStore

DEFAULT_LEXICAL_PATH = Path("data/bm25_index.jsonl")
CORPUS_EXTENSIONS = {".md", ".txt"}


def ingest_directory(
    corpus_dir: Path,
    store: VectorStore,
    embeddings: EmbeddingClient,
    lexical: LexicalIndex,
) -> tuple[int, int]:
    """Returns (documents, chunks) ingested."""
    store.ensure_collection()
    docs = 0
    all_chunks: list[Chunk] = []
    for path in sorted(corpus_dir.rglob("*")):
        if path.suffix.lower() not in CORPUS_EXTENSIONS or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        chunks = chunk_document(path.relative_to(corpus_dir), text)
        if not chunks:
            continue
        store.delete_document(chunks[0].doc_id)
        all_chunks.extend(chunks)
        docs += 1

    if all_chunks:
        vectors = embeddings.embed([c.text for c in all_chunks])
        store.upsert_chunks(all_chunks, vectors)
        lexical.add(
            [
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "doc_title": c.doc_title,
                    "section_path": c.section_path,
                    "text": c.text,
                }
                for c in all_chunks
            ]
        )
    return docs, len(all_chunks)


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest corpus into RAG stores")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--lexical-index", type=Path, default=DEFAULT_LEXICAL_PATH)
    args = parser.parse_args()

    from healthaera.evals.__main__ import load_dotenv

    load_dotenv()

    if not args.corpus.is_dir():
        print(f"corpus directory not found: {args.corpus}", file=sys.stderr)
        return 2

    store = VectorStore()
    embeddings = EmbeddingClient()
    lexical = LexicalIndex.load(args.lexical_index)
    docs, chunks = ingest_directory(args.corpus, store, embeddings, lexical)
    lexical.save(args.lexical_index)
    print(f"ingested {docs} documents / {chunks} chunks "
          f"(vector store: {store.count()} points, lexical: {len(lexical)} records)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
