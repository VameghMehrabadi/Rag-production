"""Qdrant vector store wrapper.

Location is env-driven:
- QDRANT_URL=http://localhost:6333  -> Docker/server (production-like)
- QDRANT_URL=:memory:               -> in-process (tests, no Docker)
"""

import os
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from healthaera.rag.chunking import Chunk
from healthaera.rag.embeddings import EMBEDDING_DIMENSIONS

DEFAULT_COLLECTION = "healthaera_evidence"


def _point_id(chunk_id: str) -> str:
    """Qdrant requires UUID or int ids; derive a stable UUID from chunk id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class VectorStore:
    def __init__(
        self,
        url: str | None = None,
        collection: str = DEFAULT_COLLECTION,
    ):
        url = url or os.environ.get("QDRANT_URL", "http://localhost:6333")
        if url == ":memory:":
            self._client = QdrantClient(location=":memory:")
        else:
            self._client = QdrantClient(url=url)
        self._collection = collection

    def ensure_collection(self) -> None:
        if not self._client.collection_exists(self._collection):
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(
                    size=EMBEDDING_DIMENSIONS, distance=Distance.COSINE
                ),
            )

    def upsert_chunks(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        assert len(chunks) == len(vectors)
        points = [
            PointStruct(
                id=_point_id(chunk.chunk_id),
                vector=vector,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "doc_title": chunk.doc_title,
                    "section_path": chunk.section_path,
                    "text": chunk.text,
                    "seq": chunk.seq,
                    **chunk.metadata,
                },
            )
            for chunk, vector in zip(chunks, vectors)
        ]
        self._client.upsert(collection_name=self._collection, points=points)

    def delete_document(self, doc_id: str) -> None:
        self._client.delete(
            collection_name=self._collection,
            points_selector=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            ),
        )

    def search(self, vector: list[float], limit: int = 10) -> list[dict]:
        """Return payloads with dense similarity scores, best first."""
        hits = self._client.query_points(
            collection_name=self._collection, query=vector, limit=limit
        ).points
        return [{**(hit.payload or {}), "dense_score": hit.score} for hit in hits]

    def count(self) -> int:
        return self._client.count(self._collection).count
