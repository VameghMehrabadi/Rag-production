"""Hybrid retrieval: dense (Qdrant) + lexical (BM25), fused with Reciprocal
Rank Fusion. Produces citation-ready evidence chunks and the evidence block
that gets injected into model context as tagged data (LIB-009 territory).
"""

from dataclasses import dataclass

from healthaera.rag.embeddings import EmbeddingClient
from healthaera.rag.lexical import LexicalIndex
from healthaera.rag.store import VectorStore

RRF_K = 60  # standard damping constant
CANDIDATE_POOL = 20  # candidates fetched per retrieval arm before fusion


@dataclass
class EvidenceChunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    section_path: str
    text: str
    fused_score: float
    dense_score: float | None = None
    bm25_score: float | None = None


class HybridRetriever:
    def __init__(
        self,
        store: VectorStore,
        embeddings: EmbeddingClient,
        lexical: LexicalIndex,
    ):
        self._store = store
        self._embeddings = embeddings
        self._lexical = lexical

    def retrieve(self, query: str, top_k: int = 6) -> list[EvidenceChunk]:
        dense_hits = self._store.search(
            self._embeddings.embed_one(query), limit=CANDIDATE_POOL
        )
        lexical_hits = self._lexical.search(query, limit=CANDIDATE_POOL)

        fused: dict[str, dict] = {}
        for rank, hit in enumerate(dense_hits):
            entry = fused.setdefault(hit["chunk_id"], {"payload": hit, "score": 0.0})
            entry["score"] += 1.0 / (RRF_K + rank + 1)
            entry["payload"] = {**hit, **entry["payload"]}
        for rank, hit in enumerate(lexical_hits):
            entry = fused.setdefault(hit["chunk_id"], {"payload": hit, "score": 0.0})
            entry["score"] += 1.0 / (RRF_K + rank + 1)
            entry["payload"] = {**entry["payload"], **hit}

        ranked = sorted(fused.values(), key=lambda e: e["score"], reverse=True)[:top_k]
        return [
            EvidenceChunk(
                chunk_id=e["payload"]["chunk_id"],
                doc_id=e["payload"].get("doc_id", ""),
                doc_title=e["payload"].get("doc_title", ""),
                section_path=e["payload"].get("section_path", ""),
                text=e["payload"]["text"],
                fused_score=e["score"],
                dense_score=e["payload"].get("dense_score"),
                bm25_score=e["payload"].get("bm25_score"),
            )
            for e in ranked
        ]


def format_evidence_block(chunks: list[EvidenceChunk]) -> str:
    """Render retrieved evidence as clearly delimited DATA with stable source
    tags ([S1], [S2], ...) the model can cite. The behavioral rules for using
    this block (grounding, citation, data-not-instructions) live in LIB-009
    prompt components — this function only guarantees the structure."""
    if not chunks:
        return "<retrieved_evidence>\n(no evidence retrieved)\n</retrieved_evidence>"
    lines = ["<retrieved_evidence>"]
    for i, chunk in enumerate(chunks, start=1):
        lines.append(
            f'[S{i}] source="{chunk.doc_title}" section="{chunk.section_path}"'
        )
        lines.append(chunk.text.strip())
        lines.append("")
    lines.append("</retrieved_evidence>")
    return "\n".join(lines)
