# HealthAera AI Copilot — Prompt Architecture, RAG & Agent

Production AI behavior system built against the [AI Prompt Specification](aps/APS-MASTER.md).

## Layout

| Path | Purpose |
|---|---|
| `aps/` | AI Prompt Specification — source of truth for all behavior |
| `src/healthaera/prompt_engine/` | Deterministic prompt composition engine (loader, composer) |
| `src/healthaera/libraries/` | The 12 prompt libraries (LIB-001…LIB-012) as versioned YAML components |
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

## Core concepts

- **Component** — smallest versioned prompt unit (one YAML file, mandatory eval refs).
- **Precedence tiers** — T0 Constitution → T1 Safety → T2 Governance → T3 Orchestration → T4 Experience. Lower tier always wins.
- **Deterministic composition** — same `(role, intent, context)` always produces a byte-identical prompt; the prompt hash and component versions are logged per request.

See `aps/APS-MASTER.md` §4–§6 for the normative rules the engine implements.
