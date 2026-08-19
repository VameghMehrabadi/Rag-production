"""Request/response models for the HTTP API.

These mirror the internal dataclasses (CompositionResult, EvidenceChunk) but
stay independent of them so the wire format is an explicit, versionable
contract rather than an accident of internal refactors.
"""

from typing import Literal

from pydantic import BaseModel, Field

Role = Literal["clinician", "patient"]


# -- compose ----------------------------------------------------------------

class ComposeRequest(BaseModel):
    role: Role
    intent: str = "general"
    context_keys: list[str] = Field(default_factory=list)


class ComposeResponse(BaseModel):
    prompt: str
    component_versions: dict[str, str]
    prompt_sha256: str


# -- search -----------------------------------------------------------------

class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=6, ge=1, le=20)


class EvidenceChunkOut(BaseModel):
    chunk_id: str
    doc_id: str
    doc_title: str
    section_path: str
    text: str
    fused_score: float
    dense_score: float | None = None
    bm25_score: float | None = None


class SearchResponse(BaseModel):
    query: str
    chunks: list[EvidenceChunkOut]
    evidence_block: str


# -- chat -------------------------------------------------------------------

class ChatTurn(BaseModel):
    speaker: Literal["user", "assistant"]
    text: str


class ChatRequest(BaseModel):
    role: Role
    intent: str = "general"
    context_keys: list[str] = Field(default_factory=list)
    message: str = Field(min_length=1)
    history: list[ChatTurn] = Field(default_factory=list)
    use_rag: bool = True
    top_k: int = Field(default=6, ge=1, le=20)


class ChatResponse(BaseModel):
    answer: str
    model: str
    prompt_sha256: str
    component_versions: dict[str, str]
    evidence: list[EvidenceChunkOut]


# -- ingest -----------------------------------------------------------------

class IngestRequest(BaseModel):
    corpus_dir: str = Field(description="server-local directory of .md/.txt files")


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    vector_points: int
    lexical_records: int


# -- health -----------------------------------------------------------------

class HealthResponse(BaseModel):
    status: Literal["ok"]
    components_loaded: int
    libraries_loaded: int
    vector_points: int | None = None
    lexical_records: int | None = None
    retrieval_ready: bool
    retrieval_detail: str = ""
