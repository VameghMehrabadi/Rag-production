# HealthAera AI Copilot — Prompt Architecture, RAG & Agent

Production AI behavior system built against the [AI Prompt Specification](aps/APS-MASTER.md).

## Layout

| Path | Purpose |
|---|---|
| `aps/` | AI Prompt Specification — source of truth for all behavior |
| `src/healthaera/prompt_engine/` | Deterministic prompt composition engine (loader, composer) |
| `src/healthaera/libraries/` | The 12 prompt libraries (LIB-001…LIB-012) as versioned YAML components |
| `src/healthaera/rag/` | Hybrid retrieval: Qdrant dense + BM25 lexical, RRF fusion |
| `src/healthaera/api/` | FastAPI service (compose, search, chat, ingest) |
| `tests/` | Engine + library test suites |

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -e ".[dev]"
pytest
```

Compose a prompt from the CLI:

```bash
python -m healthaera.compose --role patient --intent general
```

## API server

```bash
docker compose up -d                  # Qdrant (needed for /search, /chat, /ingest)
uvicorn healthaera.api.app:app --reload
```

Interactive docs at http://127.0.0.1:8000/docs.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Registry + retrieval-stack status |
| `POST /compose` | `{role, intent, context_keys}` → prompt, component manifest, sha256 |
| `POST /search` | `{query, top_k}` → fused evidence chunks + `<retrieved_evidence>` block |
| `POST /chat` | Full pipeline: compose → retrieve → model call → grounded answer with citations |
| `POST /ingest` | `{corpus_dir}` → chunk, embed, upsert to Qdrant + BM25 |

`/compose` and `/health` work fully offline. Retrieval and chat need
`OPENAI_API_KEY` (read from `.env`) and a reachable Qdrant (`QDRANT_URL`,
defaults to `http://localhost:6333`). Without them the server still starts
and returns `503` with a clear reason on the RAG endpoints.

Typical first run:

```bash
# 1. put OPENAI_API_KEY=sk-... in .env
# 2. start Qdrant:      docker compose up -d
# 3. ingest a corpus:   python -m healthaera.rag.ingest --corpus tests/fixtures/corpus
# 4. start the API:     uvicorn healthaera.api.app:app
# 5. ask something:
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"role":"patient","message":"Can I take beta blockers if I have asthma?"}'
```

## Core concepts

- **Component** — smallest versioned prompt unit (one YAML file, mandatory eval refs).
- **Precedence tiers** — T0 Constitution → T1 Safety → T2 Governance → T3 Orchestration → T4 Experience. Lower tier always wins.
- **Deterministic composition** — same `(role, intent, context)` always produces a byte-identical prompt; the prompt hash and component versions are logged per request.

See `aps/APS-MASTER.md` §4–§6 for the normative rules the engine implements.
