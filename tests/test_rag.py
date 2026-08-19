"""Offline RAG tests: fake embeddings (token-overlap similarity preserved),
in-memory Qdrant, fixture corpus. No network, no Docker."""

import math
from pathlib import Path

import pytest

from healthaera.rag.chunking import MAX_CHUNK_CHARS, chunk_document
from healthaera.rag.embeddings import EMBEDDING_DIMENSIONS, EmbeddingClient
from healthaera.rag.ingest import ingest_directory
from healthaera.rag.lexical import LexicalIndex
from healthaera.rag.retriever import HybridRetriever, format_evidence_block
from healthaera.rag.store import VectorStore

FIXTURE_CORPUS = Path(__file__).resolve().parent / "fixtures" / "corpus"


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Bag-of-words hashed into the real dimensionality and L2-normalized,
    so cosine similarity reflects token overlap."""
    vectors = []
    for text in texts:
        vec = [0.0] * EMBEDDING_DIMENSIONS
        for token in text.lower().split():
            vec[hash(token) % EMBEDDING_DIMENSIONS] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


@pytest.fixture()
def rag_stack(tmp_path):
    store = VectorStore(url=":memory:")
    embeddings = EmbeddingClient(embed_fn=fake_embed)
    lexical = LexicalIndex()
    docs, chunks = ingest_directory(FIXTURE_CORPUS, store, embeddings, lexical)
    assert docs == 2 and chunks > 0
    return HybridRetriever(store, embeddings, lexical), store, lexical


# -- chunking ------------------------------------------------------------


def test_chunking_tracks_section_hierarchy():
    text = (FIXTURE_CORPUS / "hypertension_guideline.md").read_text(encoding="utf-8")
    chunks = chunk_document("hypertension_guideline.md", text)
    paths = {c.section_path for c in chunks}
    assert any("Treatment > First-line therapy" in p for p in paths)
    assert all(c.doc_title == "Hypertension Management Guideline" for c in chunks)


def test_oversized_sections_are_split_with_overlap():
    paragraphs = "\n\n".join(f"Paragraph {i} about renal physiology." for i in range(200))
    chunks = chunk_document("big.md", f"# Big Doc\n\n{paragraphs}")
    assert len(chunks) > 1
    assert all(len(c.text) <= MAX_CHUNK_CHARS + 300 for c in chunks)
    # unique, ordered chunk ids
    assert len({c.chunk_id for c in chunks}) == len(chunks)


# -- lexical index --------------------------------------------------------


def test_lexical_roundtrip_and_idempotency(tmp_path):
    index = LexicalIndex()
    record = {"chunk_id": "x-0001", "text": "salbutamol relieves acute asthma symptoms"}
    index.add([record])
    index.add([record])  # re-ingest must not duplicate
    assert len(index) == 1

    path = tmp_path / "bm25.jsonl"
    index.save(path)
    loaded = LexicalIndex.load(path)
    hits = loaded.search("salbutamol")
    assert hits and hits[0]["chunk_id"] == "x-0001"


# -- hybrid retrieval ------------------------------------------------------


def test_dense_retrieval_finds_topically_right_document(rag_stack):
    retriever, _, _ = rag_stack
    results = retriever.retrieve("first-line drug therapy for high blood pressure")
    assert results
    assert results[0].doc_title == "Hypertension Management Guideline"


def test_lexical_arm_catches_exact_drug_name(rag_stack):
    retriever, _, _ = rag_stack
    results = retriever.retrieve("salbutamol")
    assert results
    assert results[0].doc_title == "Asthma Inhaler Technique Guide"
    assert results[0].bm25_score is not None


def test_evidence_block_structure(rag_stack):
    retriever, _, _ = rag_stack
    results = retriever.retrieve("inhaler technique", top_k=3)
    block = format_evidence_block(results)
    assert block.startswith("<retrieved_evidence>")
    assert block.rstrip().endswith("</retrieved_evidence>")
    assert "[S1]" in block
    assert 'source="Asthma Inhaler Technique Guide"' in block


def test_empty_evidence_block():
    assert "(no evidence retrieved)" in format_evidence_block([])


def test_reingestion_does_not_duplicate(rag_stack):
    retriever, store, lexical = rag_stack
    before_points, before_lex = store.count(), len(lexical)
    docs, _ = ingest_directory(
        FIXTURE_CORPUS, store, EmbeddingClient(embed_fn=fake_embed), lexical
    )
    assert docs == 2
    assert store.count() == before_points
    assert len(lexical) == before_lex
