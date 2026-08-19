"""Loader enforces the APS-MASTER 5 component contract at load time."""

import pytest

from healthaera.prompt_engine import SpecViolationError, load_registry
from tests.conftest import make_component, write_library


def test_production_libraries_load(registry):
    assert "LIB-001" in registry.manifests
    assert registry.manifests["LIB-001"].always_required
    assert len(registry.manifests["LIB-001"].components) == 6
    assert set(registry.manifests["LIB-001"].components) <= set(registry.components)


def test_component_without_evals_fails(tmp_path):
    comp = make_component()
    comp["eval_refs"] = []
    write_library(tmp_path, "LIB-099", "T3", [comp])
    with pytest.raises(SpecViolationError, match="eval_refs"):
        load_registry(tmp_path)


def test_component_library_mismatch_fails(tmp_path):
    comp = make_component(library="LIB-098")
    write_library(tmp_path, "LIB-099", "T3", [comp])
    with pytest.raises(SpecViolationError, match="declares library"):
        load_registry(tmp_path)


def test_component_tier_mismatch_with_manifest_fails(tmp_path):
    comp = make_component(tier="T4")
    write_library(tmp_path, "LIB-099", "T3", [comp])
    with pytest.raises(SpecViolationError, match="tier"):
        load_registry(tmp_path)


def test_undeclared_component_fails(tmp_path):
    comp = make_component()
    extra = make_component(id="C-099-02", name="extra")
    write_library(tmp_path, "LIB-099", "T3", [comp])
    # sneak an undeclared component file in
    import yaml

    (tmp_path / "LIB-099" / "components" / "C-099-02.yaml").write_text(
        yaml.safe_dump(extra), encoding="utf-8"
    )
    with pytest.raises(SpecViolationError, match="not declared"):
        load_registry(tmp_path)


def test_dangling_dependency_fails(tmp_path):
    comp = make_component(depends_on=["C-098-01"])
    write_library(tmp_path, "LIB-099", "T3", [comp])
    with pytest.raises(SpecViolationError, match="unknown component"):
        load_registry(tmp_path)


def test_dependency_on_lower_authority_tier_fails(tmp_path):
    """A T3 component may not depend on a T4 component (authority inversion)."""
    t3 = make_component(depends_on=["C-098-01"])
    t4 = make_component(
        id="C-098-01", library="LIB-098", tier="T4", eval_refs=["EV-098-01"]
    )
    write_library(tmp_path, "LIB-099", "T3", [t3])
    write_library(tmp_path, "LIB-098", "T4", [t4])
    with pytest.raises(SpecViolationError, match="higher tier"):
        load_registry(tmp_path)


def test_bad_component_id_format_fails(tmp_path):
    comp = make_component(id="C-99-1")
    lib = tmp_path / "LIB-099" / "components"
    lib.mkdir(parents=True)
    import yaml

    (tmp_path / "LIB-099" / "library.yaml").write_text(
        yaml.safe_dump(
            {
                "id": "LIB-099",
                "name": "t",
                "version": "0.1.0",
                "tier": "T3",
                "components": ["C-99-1"],
            }
        ),
        encoding="utf-8",
    )
    (lib / "C-99-1.yaml").write_text(yaml.safe_dump(comp), encoding="utf-8")
    with pytest.raises(SpecViolationError):
        load_registry(tmp_path)
