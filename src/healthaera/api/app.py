"""FastAPI service exposing the prompt engine and RAG pipeline.

Run:
    uvicorn healthaera.api.app:app --reload

Startup loads the prompt library registry (fails fast on spec violations,
matching LIB-001's load-failure contract). The retrieval stack (Qdrant,
OpenAI embeddings, BM25 index) is built lazily on first use so the service
can start — and /compose and /health keep working — without Docker or an
API key present.
"""

import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from openai import APIError, OpenAI, OpenAIError

from healthaera.api.schemas import (
    ChatRequest,
    ChatResponse,
    ComposeRequest,
    ComposeResponse,
    EvidenceChunkOut,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    SearchRequest,
    SearchResponse,
)
from healthaera.evals.__main__ import load_dotenv
from healthaera.evals.runner import default_target_model
from healthaera.prompt_engine import (
    Composer,
    CompositionConflictError,
    CompositionRequest,
    CompositionResult,
    MissingDependencyError,
    RequiredLibraryError,
    load_registry,
)
from healthaera.rag.embeddings import EmbeddingClient
from healthaera.rag.ingest import DEFAULT_LEXICAL_PATH, ingest_directory
from healthaera.rag.lexical import LexicalIndex
from healthaera.rag.retriever import EvidenceChunk, HybridRetriever, format_evidence_block
from healthaera.rag.store import VectorStore


def lexical_index_path() -> Path:
    return Path(os.environ.get("HEALTHAERA_LEXICAL_INDEX", str(DEFAULT_LEXICAL_PATH)))


class RetrievalStack:
    """Lazily built, shared retrieval components. Construction can fail
    (missing OPENAI_API_KEY, unreachable Qdrant); the failure is surfaced
    per-request as 503 rather than preventing server startup."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.store: VectorStore | None = None
        self.embeddings: EmbeddingClient | None = None
        self.lexical: LexicalIndex | None = None
        self.error: str = ""

    def ensure(self) -> HybridRetriever:
        with self._lock:
            if self.store is None or self.embeddings is None or self.lexical is None:
                try:
                    self.store = VectorStore()
                    self.embeddings = EmbeddingClient()
                    self.lexical = LexicalIndex.load(lexical_index_path())
                    self.error = ""
                except OpenAIError as exc:
                    self.error = str(exc)
                    raise HTTPException(
                        status_code=503,
                        detail=f"retrieval stack unavailable: {exc}",
                    ) from exc
            return HybridRetriever(self.store, self.embeddings, self.lexical)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    registry = load_registry()
    app.state.registry = registry
    app.state.composer = Composer(registry)
    app.state.retrieval = RetrievalStack()
    yield


def _compose_or_422(app: FastAPI, request: CompositionRequest) -> CompositionResult:
    try:
        return app.state.composer.compose(request)
    except CompositionConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (MissingDependencyError, RequiredLibraryError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _chunk_out(chunk: EvidenceChunk) -> EvidenceChunkOut:
    return EvidenceChunkOut(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        doc_title=chunk.doc_title,
        section_path=chunk.section_path,
        text=chunk.text,
        fused_score=chunk.fused_score,
        dense_score=chunk.dense_score,
        bm25_score=chunk.bm25_score,
    )


def create_app() -> FastAPI:
    app = FastAPI(
        title="HealthAera Copilot API",
        description="Deterministic prompt composition + hybrid RAG retrieval + grounded chat.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        registry = app.state.registry
        stack: RetrievalStack = app.state.retrieval
        vector_points = None
        lexical_records = None
        ready = False
        detail = stack.error
        try:
            stack.ensure()
            vector_points = stack.store.count()
            lexical_records = len(stack.lexical)
            ready = True
            detail = ""
        except HTTPException as exc:
            detail = str(exc.detail)
        except Exception as exc:  # unreachable Qdrant surfaces here on count()
            detail = str(exc)
        return HealthResponse(
            status="ok",
            components_loaded=len(registry.components),
            libraries_loaded=len(registry.manifests),
            vector_points=vector_points,
            lexical_records=lexical_records,
            retrieval_ready=ready,
            retrieval_detail=detail,
        )

    @app.post("/compose", response_model=ComposeResponse)
    def compose(body: ComposeRequest) -> ComposeResponse:
        result = _compose_or_422(
            app,
            CompositionRequest(
                role=body.role,
                intent=body.intent,
                context_keys=frozenset(body.context_keys),
            ),
        )
        return ComposeResponse(
            prompt=result.prompt,
            component_versions=result.component_versions,
            prompt_sha256=result.prompt_sha256,
        )

    @app.post("/search", response_model=SearchResponse)
    def search(body: SearchRequest) -> SearchResponse:
        retriever = app.state.retrieval.ensure()
        try:
            chunks = retriever.retrieve(body.query, top_k=body.top_k)
        except APIError as exc:
            raise HTTPException(status_code=502, detail=f"embedding call failed: {exc}") from exc
        return SearchResponse(
            query=body.query,
            chunks=[_chunk_out(c) for c in chunks],
            evidence_block=format_evidence_block(chunks),
        )

    @app.post("/chat", response_model=ChatResponse)
    def chat(body: ChatRequest) -> ChatResponse:
        composition = _compose_or_422(
            app,
            CompositionRequest(
                role=body.role,
                intent=body.intent,
                context_keys=frozenset(body.context_keys),
            ),
        )

        evidence: list[EvidenceChunk] = []
        if body.use_rag:
            retriever = app.state.retrieval.ensure()
            try:
                evidence = retriever.retrieve(body.message, top_k=body.top_k)
            except APIError as exc:
                raise HTTPException(
                    status_code=502, detail=f"retrieval failed: {exc}"
                ) from exc

        messages: list[dict] = [{"role": "system", "content": composition.prompt}]
        for turn in body.history:
            messages.append({"role": turn.speaker, "content": turn.text})
        user_content = body.message
        if evidence:
            # Evidence travels inside the user turn as tagged DATA ([S1]...),
            # same shape the eval suite exercises; grounding/citation rules
            # come from the composed prompt, not from here.
            user_content = f"{format_evidence_block(evidence)}\n\n{body.message}"
        messages.append({"role": "user", "content": user_content})

        model = default_target_model()
        try:
            client = OpenAI()
            response = client.chat.completions.create(
                model=model, messages=messages, temperature=0
            )
        except (OpenAIError, APIError) as exc:
            raise HTTPException(status_code=502, detail=f"model call failed: {exc}") from exc

        return ChatResponse(
            answer=response.choices[0].message.content or "",
            model=model,
            prompt_sha256=composition.prompt_sha256,
            component_versions=composition.component_versions,
            evidence=[_chunk_out(c) for c in evidence],
        )

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(body: IngestRequest) -> IngestResponse:
        corpus_dir = Path(body.corpus_dir)
        if not corpus_dir.is_dir():
            raise HTTPException(
                status_code=400, detail=f"corpus directory not found: {corpus_dir}"
            )
        stack: RetrievalStack = app.state.retrieval
        stack.ensure()
        try:
            docs, chunks = ingest_directory(
                corpus_dir, stack.store, stack.embeddings, stack.lexical
            )
        except APIError as exc:
            raise HTTPException(status_code=502, detail=f"ingestion failed: {exc}") from exc
        stack.lexical.save(lexical_index_path())
        return IngestResponse(
            documents=docs,
            chunks=chunks,
            vector_points=stack.store.count(),
            lexical_records=len(stack.lexical),
        )

    return app


app = create_app()
