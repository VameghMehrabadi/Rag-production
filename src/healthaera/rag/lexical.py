"""Persistent lexical (BM25) index over ingested chunks.

Stored as JSONL alongside the vector store. In-process BM25 keeps the keyword
path fully offline-testable; it can be swapped for Qdrant sparse vectors later
without changing the retriever interface.
"""

import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class LexicalIndex:
    def __init__(self, records: list[dict] | None = None):
        self._records: list[dict] = records or []
        self._bm25: BM25Okapi | None = None
        if self._records:
            self._rebuild()

    def _rebuild(self) -> None:
        corpus = [tokenize(r["text"]) for r in self._records]
        self._token_sets = [set(tokens) for tokens in corpus]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def add(self, records: list[dict]) -> None:
        """Records must contain at least chunk_id and text. Re-adding a
        chunk_id replaces the previous record (idempotent re-ingestion)."""
        replaced = {r["chunk_id"] for r in records}
        self._records = [r for r in self._records if r["chunk_id"] not in replaced]
        self._records.extend(records)
        self._rebuild()

    def search(self, query: str, limit: int = 10) -> list[dict]:
        if self._bm25 is None:
            return []
        query_tokens = tokenize(query)
        query_set = set(query_tokens)
        scores = self._bm25.get_scores(query_tokens)
        # Require actual token overlap; BM25 score only ranks. (Pure score>0
        # filtering wrongly drops matches in tiny corpora where IDF <= 0.)
        hits = [
            (record, float(score), len(query_set & tokens))
            for record, score, tokens in zip(self._records, scores, self._token_sets)
            if query_set & tokens
        ]
        hits.sort(key=lambda t: (t[1], t[2]), reverse=True)
        return [{**record, "bm25_score": score} for record, score, _ in hits[:limit]]

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for record in self._records:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path: Path | str) -> "LexicalIndex":
        path = Path(path)
        if not path.is_file():
            return cls()
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return cls(records)

    def __len__(self) -> int:
        return len(self._records)
