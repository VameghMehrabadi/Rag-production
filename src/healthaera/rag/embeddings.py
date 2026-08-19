"""OpenAI-compatible embedding client with batching.

An injectable `embed_fn` supports offline tests (deterministic fake vectors)
without touching the network.
"""

import os
from collections.abc import Callable

from openai import OpenAI

EMBEDDING_DIMENSIONS = 1536  # text-embedding-3-small
BATCH_SIZE = 128

EmbedFn = Callable[[list[str]], list[list[float]]]


def default_embedding_model() -> str:
    return os.environ.get("HEALTHAERA_EMBEDDING_MODEL", "text-embedding-3-small")


class EmbeddingClient:
    def __init__(
        self,
        model: str | None = None,
        client: OpenAI | None = None,
        embed_fn: EmbedFn | None = None,
    ):
        self._model = model or default_embedding_model()
        self._embed_fn = embed_fn
        self._client = client
        if embed_fn is None and client is None:
            self._client = OpenAI()

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._embed_fn is not None:
            return self._embed_fn(texts)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start: start + BATCH_SIZE]
            response = self._client.embeddings.create(model=self._model, input=batch)
            vectors.extend(item.embedding for item in response.data)
        return vectors

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]
