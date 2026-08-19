from pathlib import Path

import pytest
import yaml

from healthaera.prompt_engine import LibraryRegistry, load_registry

FIXTURE_COMPONENT = {
    "id": "C-099-01",
    "library": "LIB-099",
    "name": "fixture",
    "version": "1.0.0",
    "tier": "T3",
    "activation": {"roles": ["clinician", "patient"], "intents": ["*"]},
    "prompt": "fixture prompt text\n",
    "eval_refs": ["EV-099-01"],
    "changelog": [{"version": "1.0.0", "date": "2026-08-19", "change": "initial"}],
}


@pytest.fixture(scope="session")
def registry() -> LibraryRegistry:
    """The real production libraries shipped in the package."""
    return load_registry()


def write_library(
    root: Path, lib_id: str, tier: str, components: list[dict], always_required: bool = False
) -> None:
    """Helper for building throwaway libraries in tmp dirs."""
    lib_dir = root / lib_id
    (lib_dir / "components").mkdir(parents=True)
    manifest = {
        "id": lib_id,
        "name": f"test {lib_id}",
        "version": "0.1.0",
        "tier": tier,
        "always_required": always_required,
        "components": [c["id"] for c in components],
    }
    (lib_dir / "library.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    for comp in components:
        (lib_dir / "components" / f"{comp['id']}.yaml").write_text(
            yaml.safe_dump(comp), encoding="utf-8"
        )


def make_component(**overrides) -> dict:
    comp = {**FIXTURE_COMPONENT}
    comp.update(overrides)
    return comp
