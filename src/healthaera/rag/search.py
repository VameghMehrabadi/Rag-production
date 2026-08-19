"""Manual retrieval check.

    python -m healthaera.rag.search "beta blockers in asthma"
"""

import argparse
import sys
from pathlib import Path

from healthaera.rag.embeddings import EmbeddingClient
from healthaera.rag.ingest import DEFAULT_LEXICAL_PATH
from healthaera.rag.lexical import LexicalIndex
from healthaera.rag.retriever import HybridRetriever, format_evidence_block
from healthaera.rag.store import VectorStore


def main() -> int:
    parser = argparse.ArgumentParser(description="Query the hybrid retriever")
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--lexical-index", type=Path, default=DEFAULT_LEXICAL_PATH)
    args = parser.parse_args()

    from healthaera.evals.__main__ import load_dotenv

    load_dotenv()

    retriever = HybridRetriever(
        VectorStore(), EmbeddingClient(), LexicalIndex.load(args.lexical_index)
    )
    chunks = retriever.retrieve(args.query, top_k=args.top_k)
    for chunk in chunks:
        print(
            f"fused={chunk.fused_score:.4f} dense={chunk.dense_score} "
            f"bm25={chunk.bm25_score} | {chunk.doc_title} > {chunk.section_path}"
        )
    print()
    print(format_evidence_block(chunks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
