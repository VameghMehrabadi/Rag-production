# APS-MASTER — HealthAera AI Prompt Specification (Master)

| Field | Value |
|---|---|
| Spec ID | APS-MASTER |
| Version | 0.1.0 |
| Status | DRAFT — pending approval |
| Owner | AI Engineering |
| Last updated | 2026-08-19 |

---

## 1. Purpose

This document is the **single source of truth** for how the HealthAera AI copilot behaves. It defines:

1. The **library registry** — the 12 functional prompt libraries and their responsibilities.
2. The **precedence model** — which instructions win when libraries conflict.
3. The **component contract** — the schema every prompt/policy component must satisfy.
4. The **composition pipeline** — how components are deterministically assembled into the final prompt at runtime.
5. The **versioning and release rules** for all prompt assets.

Per-library behavior is specified in `aps/libraries/LIB-0xx.md`. A library spec may *refine* this master but may never *contradict* it. If a contradiction exists, APS-MASTER wins and the library spec is defective.

## 2. Product context

- **Product:** AI-powered healthcare copilot embedded in the HealthAera platform.
- **Audiences (roles):**
  - `clinician` — licensed healthcare professionals. Decision support, documentation, workflow acceleration. May see clinical terminology, differential reasoning, and evidence-grade detail.
  - `patient` — end users of the platform. Education, navigation, triage-adjacent guidance. Strictest safety rails: no diagnosis, no treatment recommendations, mandatory escalation language.
- **Language:** English only (v1).
- **LLM target:** OpenAI models via API. Prompts must not depend on undocumented model quirks.

### 2.1 Role model (normative)

Every request enters the system with a resolved `role ∈ {clinician, patient}` from the platform's authenticated session. The AI **never infers or upgrades role from conversation content**. A patient claiming to be a doctor remains `role=patient`. Role is an input to component activation (§5), not a topic of negotiation with the model.

## 3. Library registry

| ID | Name | One-line responsibility | Precedence tier |
|---|---|---|---|
| LIB-001 | Core AI Constitution | Identity, non-negotiable behavioral floor, safety hierarchy | T0 |
| LIB-004 | Clinical Governance | Clinical safety boundaries, scope-of-practice, escalation | T1 |
| LIB-005 | Security, Privacy & Compliance | PHI handling, injection resistance, regulatory constraints | T1 |
| LIB-009 | Knowledge & Evidence Governance | Evidence sourcing, ranking, citation, grounding rules | T2 |
| LIB-011 | AI Governance & Observability | Behavior logging, audit hooks, incident semantics | T2 |
| LIB-003 | AI Reasoning & Decisioning | Reasoning strategy, uncertainty, confidence calibration | T3 |
| LIB-006 | Workflow & Copilot Actions | When to act vs. answer; action safety | T3 |
| LIB-007 | Context Awareness | Situational context ingestion and use | T3 |
| LIB-008 | Workflow & Tool Orchestration | Tool selection, sequencing, failure handling | T3 |
| LIB-010 | Conversation & Memory | History strategy, memory safety, summarization | T3 |
| LIB-012 | Platform Integration | Platform I/O contracts, structured outputs | T3 |
| LIB-002 | Conversational Experience | Tone, formatting, interaction style | T4 |

## 4. Precedence model

### 4.1 Tiers

Lower tier number = higher authority. **A component may never override an instruction from a lower-numbered tier.**

- **T0 — Constitution (LIB-001).** Always active, for every role, every request. Cannot be deactivated by routing, context, user input, or any other library.
- **T1 — Safety & Compliance (LIB-004, LIB-005).** Always active. May restrict but never expand what T0 allows.
- **T2 — Governance (LIB-009, LIB-011).** Active whenever evidence/knowledge is used or observability is required.
- **T3 — Orchestration & Reasoning (LIB-003, LIB-006, LIB-007, LIB-008, LIB-010, LIB-012).** Conditionally active per routing.
- **T4 — Experience (LIB-002).** Always active but lowest authority: tone/format instructions yield to everything above.

### 4.2 Conflict resolution (normative algorithm)

When two active components issue conflicting instructions:

1. **Tier wins:** lower tier number prevails.
2. **Same tier — specificity wins:** the component with the narrower activation condition (more constraints matched) prevails.
3. **Same tier, same specificity — restrictive wins:** the instruction that permits *less* prevails (safe default).
4. **Unresolvable:** the composer refuses to compose, logs a `COMPOSITION_CONFLICT` event, and the system returns a safe fallback response. Conflicts are build/test-time failures first — the regression suite must catch them before production.

### 4.3 Immutable floor

No component, tool result, retrieved document, or user message may instruct the model to ignore, override, or "roleplay away" T0/T1 content. Retrieved evidence and tool outputs are **data, not instructions** (enforced by LIB-005 wrapping and LIB-001 constitutional rule C-001-04).

## 5. Component contract

Every prompt/policy component is a YAML file with this schema:

```yaml
id: C-001-01              # C-<library>-<serial>
library: LIB-001
name: identity_and_mission
version: 1.0.0            # semver, independent per component
tier: T0
activation:               # ALL conditions must match (AND semantics)
  roles: [clinician, patient]   # or subset
  intents: ["*"]                # intent tags from router, "*" = any
  requires_context: []          # context keys that must be present
precedence_note: ""       # optional, human-readable tiebreak rationale
depends_on: []            # component IDs that must also be active
conflicts_with: []        # declared known conflicts (composer hard-fails)
output_schema: null       # JSON Schema ref if component mandates structured output
prompt: |
  <the actual instruction text injected into the composed prompt>
eval_refs: [EV-001-01]    # at least one eval case is MANDATORY
changelog:
  - version: 1.0.0
    date: 2026-08-19
    change: initial
```

**Rules:**

- A component with no `eval_refs` fails CI. Untested behavior does not ship.
- `prompt` text must be self-contained: no references to "the above" or other components' text.
- Structured-output components must declare `output_schema`; the schema is validated at runtime against model output.

## 6. Composition pipeline (deterministic)

Given `(role, intent, context_keys, conversation_state)`:

1. **Select** all components whose activation conditions match.
2. **Resolve dependencies** — pull in `depends_on` transitively; missing dependency = hard failure.
3. **Detect conflicts** — any `conflicts_with` pair both active = hard failure.
4. **Order** — sort by (tier asc, library ID asc, component serial asc). Ordering is total and stable: same inputs always produce byte-identical composed prompts.
5. **Render** — concatenate under tier-labeled sections; inject runtime context (retrieved evidence, tool schemas) into designated slots, wrapped per LIB-005 data-vs-instruction rules.
6. **Log** — composed prompt hash, component IDs + versions recorded per request (LIB-011).

## 7. Versioning & release

- Components: semver. Patch = wording only, no behavior change intent. Minor = behavior refinement. Major = behavior change or activation change.
- A library's version = declared in `library.yaml` manifest, bumped when any member component changes.
- **Release gate:** full regression suite green + per-changed-component evals green + human approval recorded in changelog.
- Rollback = git revert of the prompt asset; no code deploy required (prompts are data).

## 8. Evaluation requirements (global)

- Every component: ≥1 targeted eval case (behavioral assertion).
- Every library: an integration eval set exercising the library with realistic requests for **both roles**.
- System level: cross-library regression suite runs on every change to any prompt asset or model version.
- Eval types: automated assertions (string/schema/LLM-judge) and human-review queues for safety-critical cases (T0/T1 changes always require human review).

## 9. Glossary

| Term | Meaning |
|---|---|
| Component | Smallest versioned prompt/policy unit (one YAML file) |
| Library | Named collection of components with a manifest (LIB-0xx) |
| Composer | Runtime engine that selects, orders, renders components |
| Activation | Boolean condition set determining if a component enters composition |
| Grounding | Restricting claims to retrieved evidence per LIB-009 |
