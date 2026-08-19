"""Deterministic prompt composition — APS-MASTER 6 pipeline.

Given (role, intent, context_keys) the composer always produces a
byte-identical prompt for identical inputs, plus a manifest of the exact
component versions used and a sha256 hash for observability (LIB-011).
"""

import hashlib
from dataclasses import dataclass, field

from healthaera.prompt_engine.errors import (
    CompositionConflictError,
    MissingDependencyError,
    RequiredLibraryError,
)
from healthaera.prompt_engine.loader import LibraryRegistry
from healthaera.prompt_engine.models import Component, Tier

TIER_HEADINGS = {
    Tier.T0: "CONSTITUTION (immutable)",
    Tier.T1: "SAFETY & COMPLIANCE",
    Tier.T2: "GOVERNANCE",
    Tier.T3: "ORCHESTRATION & REASONING",
    Tier.T4: "EXPERIENCE",
}

# Only these placeholders may appear in component prompt text. Anything
# else renders literally — no arbitrary template execution in prompts.
ALLOWED_PLACEHOLDERS = ("{role}", "{intent}")


@dataclass(frozen=True)
class CompositionRequest:
    role: str
    intent: str = "general"
    context_keys: frozenset[str] = frozenset()


@dataclass
class CompositionResult:
    prompt: str
    component_versions: dict[str, str]  # id -> version, in composition order
    prompt_sha256: str
    request: CompositionRequest = field(repr=False, default=None)  # type: ignore[assignment]


class Composer:
    def __init__(self, registry: LibraryRegistry):
        self._registry = registry

    def compose(self, request: CompositionRequest) -> CompositionResult:
        active = self._select(request)
        active = self._resolve_dependencies(active, request)
        self._check_conflicts(active)
        self._check_required_libraries(active)
        ordered = sorted(active.values(), key=Component.sort_key)
        prompt = self._render(ordered, request)
        return CompositionResult(
            prompt=prompt,
            component_versions={c.id: c.version for c in ordered},
            prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            request=request,
        )

    # -- pipeline steps -------------------------------------------------

    def _select(self, request: CompositionRequest) -> dict[str, Component]:
        return {
            c.id: c
            for c in self._registry.components.values()
            if c.activation.matches(request.role, request.intent, set(request.context_keys))
        }

    def _resolve_dependencies(
        self, active: dict[str, Component], request: CompositionRequest
    ) -> dict[str, Component]:
        """Pull in depends_on transitively. A dependency that exists but does
        not match the current activation context is a hard failure: the
        depending component declared it cannot run without it."""
        resolved = dict(active)
        queue = list(active.values())
        while queue:
            component = queue.pop()
            for dep_id in component.depends_on:
                if dep_id in resolved:
                    continue
                dep = self._registry.components.get(dep_id)
                if dep is None:
                    raise MissingDependencyError(
                        f"{component.id} depends on unknown component {dep_id}"
                    )
                if not dep.activation.matches(
                    request.role, request.intent, set(request.context_keys)
                ):
                    raise MissingDependencyError(
                        f"{component.id} depends on {dep_id}, which does not activate for "
                        f"role={request.role!r} intent={request.intent!r}"
                    )
                resolved[dep_id] = dep
                queue.append(dep)
        return resolved

    def _check_conflicts(self, active: dict[str, Component]) -> None:
        for component in active.values():
            for other_id in component.conflicts_with:
                if other_id in active:
                    raise CompositionConflictError(
                        f"COMPOSITION_CONFLICT: {component.id} and {other_id} are both active"
                    )

    def _check_required_libraries(self, active: dict[str, Component]) -> None:
        """Always-required libraries (LIB-001) must be fully present —
        every declared component, not just some (LIB-001 spec 3, 9)."""
        for lib_id in self._registry.required_library_ids():
            manifest = self._registry.manifests[lib_id]
            missing = [cid for cid in manifest.components if cid not in active]
            if missing:
                raise RequiredLibraryError(
                    f"required library {lib_id} incomplete in composition; missing: {missing}"
                )

    def _render(self, ordered: list[Component], request: CompositionRequest) -> str:
        sections: list[str] = []
        current_tier: Tier | None = None
        for component in ordered:
            if component.tier != current_tier:
                current_tier = component.tier
                sections.append(f"## {TIER_HEADINGS[current_tier]}")
            text = component.prompt.strip()
            text = text.replace("{role}", request.role).replace("{intent}", request.intent)
            sections.append(text)
        return "\n\n".join(sections) + "\n"
