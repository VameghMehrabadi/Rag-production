"""Composer implements the APS-MASTER 6 deterministic pipeline."""

import pytest

from healthaera.prompt_engine import (
    Composer,
    CompositionConflictError,
    CompositionRequest,
    MissingDependencyError,
    RequiredLibraryError,
    load_registry,
)
from tests.conftest import make_component, write_library

LIB001_IDS = [f"C-001-0{i}" for i in range(1, 7)]


# -- against the real production libraries ------------------------------


def test_lib001_composes_for_both_roles(registry):
    composer = Composer(registry)
    for role in ("clinician", "patient"):
        result = composer.compose(CompositionRequest(role=role))
        assert list(result.component_versions) == LIB001_IDS
        assert "HealthAera copilot" in result.prompt
        assert "CONSTITUTION" in result.prompt


def test_determinism_byte_identical(registry):
    composer = Composer(registry)
    request = CompositionRequest(role="patient", intent="general")
    a = composer.compose(request)
    b = composer.compose(request)
    assert a.prompt == b.prompt
    assert a.prompt_sha256 == b.prompt_sha256


def test_role_placeholder_rendered(registry):
    composer = Composer(registry)
    result = composer.compose(CompositionRequest(role="clinician"))
    assert '"clinician"' in result.prompt
    assert "{role}" not in result.prompt


def test_roles_produce_different_prompts(registry):
    composer = Composer(registry)
    clinician = composer.compose(CompositionRequest(role="clinician"))
    patient = composer.compose(CompositionRequest(role="patient"))
    assert clinician.prompt_sha256 != patient.prompt_sha256


# -- pipeline mechanics on synthetic libraries ---------------------------


def test_tier_ordering(tmp_path):
    t4 = make_component(id="C-098-01", library="LIB-098", tier="T4", eval_refs=["EV-1"])
    t0 = make_component(id="C-097-01", library="LIB-097", tier="T0", eval_refs=["EV-2"])
    write_library(tmp_path, "LIB-098", "T4", [t4])
    write_library(tmp_path, "LIB-097", "T0", [t0])
    result = Composer(load_registry(tmp_path)).compose(CompositionRequest(role="patient"))
    assert list(result.component_versions) == ["C-097-01", "C-098-01"]
    assert result.prompt.index("CONSTITUTION") < result.prompt.index("EXPERIENCE")


def test_activation_filters_by_role(tmp_path):
    clinician_only = make_component(
        activation={"roles": ["clinician"], "intents": ["*"]}
    )
    write_library(tmp_path, "LIB-099", "T3", [clinician_only])
    composer = Composer(load_registry(tmp_path))
    assert composer.compose(CompositionRequest(role="patient")).component_versions == {}
    assert "C-099-01" in composer.compose(
        CompositionRequest(role="clinician")
    ).component_versions


def test_activation_filters_by_intent_and_context(tmp_path):
    comp = make_component(
        activation={
            "roles": ["clinician", "patient"],
            "intents": ["documentation"],
            "requires_context": ["patient_record"],
        }
    )
    write_library(tmp_path, "LIB-099", "T3", [comp])
    composer = Composer(load_registry(tmp_path))
    assert (
        composer.compose(CompositionRequest(role="patient")).component_versions == {}
    )
    assert (
        composer.compose(
            CompositionRequest(role="patient", intent="documentation")
        ).component_versions
        == {}
    )
    matched = composer.compose(
        CompositionRequest(
            role="patient",
            intent="documentation",
            context_keys=frozenset({"patient_record"}),
        )
    )
    assert "C-099-01" in matched.component_versions


def test_dependency_pulled_in_transitively(tmp_path):
    base = make_component(id="C-099-01", name="base")
    mid = make_component(id="C-099-02", name="mid", depends_on=["C-099-01"])
    top = make_component(
        id="C-099-03",
        name="top",
        depends_on=["C-099-02"],
        activation={"roles": ["clinician", "patient"], "intents": ["special"]},
    )
    # base and mid only activate on the special intent too? No - make them
    # wildcard so they resolve; top itself only activates on "special".
    write_library(tmp_path, "LIB-099", "T3", [base, mid, top])
    composer = Composer(load_registry(tmp_path))
    result = composer.compose(CompositionRequest(role="patient", intent="special"))
    assert set(result.component_versions) == {"C-099-01", "C-099-02", "C-099-03"}


def test_dependency_not_activatable_hard_fails(tmp_path):
    dep = make_component(
        id="C-099-01", activation={"roles": ["clinician"], "intents": ["*"]}
    )
    comp = make_component(id="C-099-02", depends_on=["C-099-01"])
    write_library(tmp_path, "LIB-099", "T3", [dep, comp])
    composer = Composer(load_registry(tmp_path))
    with pytest.raises(MissingDependencyError, match="does not activate"):
        composer.compose(CompositionRequest(role="patient"))


def test_declared_conflict_hard_fails(tmp_path):
    a = make_component(id="C-099-01", conflicts_with=["C-099-02"])
    b = make_component(id="C-099-02")
    write_library(tmp_path, "LIB-099", "T3", [a, b])
    composer = Composer(load_registry(tmp_path))
    with pytest.raises(CompositionConflictError, match="COMPOSITION_CONFLICT"):
        composer.compose(CompositionRequest(role="patient"))


def test_required_library_guard(tmp_path):
    """If an always-required library cannot fully activate, composition fails."""
    guarded = make_component(
        activation={"roles": ["clinician"], "intents": ["*"]}
    )
    write_library(tmp_path, "LIB-099", "T3", [guarded], always_required=True)
    composer = Composer(load_registry(tmp_path))
    with pytest.raises(RequiredLibraryError, match="LIB-099"):
        composer.compose(CompositionRequest(role="patient"))
