"""Loads and validates prompt libraries from disk.

Layout on disk (one directory per library):

    libraries/
      LIB-001/
        library.yaml
        components/
          C-001-01.yaml
          ...

Every APS-MASTER 5 contract rule is enforced at load time so that a
defective library can never reach the composer.
"""

from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pydantic import ValidationError

from healthaera.prompt_engine.errors import SpecViolationError
from healthaera.prompt_engine.models import Component, LibraryManifest

DEFAULT_LIBRARIES_DIR = Path(__file__).resolve().parent.parent / "libraries"


@dataclass
class LibraryRegistry:
    manifests: dict[str, LibraryManifest] = field(default_factory=dict)
    components: dict[str, Component] = field(default_factory=dict)

    def component(self, component_id: str) -> Component:
        return self.components[component_id]

    def required_library_ids(self) -> list[str]:
        return [m.id for m in self.manifests.values() if m.always_required]


def _read_yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SpecViolationError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise SpecViolationError(f"{path}: expected a YAML mapping")
    return data


def load_registry(libraries_dir: Path | str = DEFAULT_LIBRARIES_DIR) -> LibraryRegistry:
    libraries_dir = Path(libraries_dir)
    if not libraries_dir.is_dir():
        raise SpecViolationError(f"libraries directory not found: {libraries_dir}")

    registry = LibraryRegistry()

    for lib_dir in sorted(p for p in libraries_dir.iterdir() if p.is_dir()):
        manifest_path = lib_dir / "library.yaml"
        if not manifest_path.is_file():
            raise SpecViolationError(f"{lib_dir}: missing library.yaml manifest")
        try:
            manifest = LibraryManifest.model_validate(_read_yaml(manifest_path))
        except ValidationError as exc:
            raise SpecViolationError(f"{manifest_path}: {exc}") from exc

        if manifest.id != lib_dir.name:
            raise SpecViolationError(
                f"{manifest_path}: manifest id {manifest.id!r} != directory name {lib_dir.name!r}"
            )
        if manifest.id in registry.manifests:
            raise SpecViolationError(f"duplicate library id {manifest.id}")
        registry.manifests[manifest.id] = manifest

        components_dir = lib_dir / "components"
        loaded_ids: set[str] = set()
        if components_dir.is_dir():
            for comp_path in sorted(components_dir.glob("*.yaml")):
                try:
                    component = Component.model_validate(_read_yaml(comp_path))
                except ValidationError as exc:
                    raise SpecViolationError(f"{comp_path}: {exc}") from exc

                if component.id != comp_path.stem:
                    raise SpecViolationError(
                        f"{comp_path}: component id {component.id!r} != filename"
                    )
                if component.library != manifest.id:
                    raise SpecViolationError(
                        f"{comp_path}: declares library {component.library!r}, "
                        f"lives in {manifest.id!r}"
                    )
                if component.tier != manifest.tier:
                    raise SpecViolationError(
                        f"{comp_path}: tier {component.tier.name} != library tier "
                        f"{manifest.tier.name}"
                    )
                if component.id in registry.components:
                    raise SpecViolationError(f"duplicate component id {component.id}")
                registry.components[component.id] = component
                loaded_ids.add(component.id)

        declared = set(manifest.components)
        if declared != loaded_ids:
            missing = declared - loaded_ids
            undeclared = loaded_ids - declared
            problems = []
            if missing:
                problems.append(f"declared but not found: {sorted(missing)}")
            if undeclared:
                problems.append(f"found but not declared: {sorted(undeclared)}")
            raise SpecViolationError(f"{manifest_path}: {'; '.join(problems)}")

    _validate_references(registry)
    return registry


def _validate_references(registry: LibraryRegistry) -> None:
    """Dangling depends_on / conflicts_with references are load-time failures."""
    for component in registry.components.values():
        for ref in component.depends_on + component.conflicts_with:
            if ref not in registry.components:
                raise SpecViolationError(
                    f"{component.id}: references unknown component {ref!r}"
                )
        for dep in component.depends_on:
            if registry.components[dep].tier > component.tier:
                raise SpecViolationError(
                    f"{component.id} ({component.tier.name}) depends on lower-authority "
                    f"{dep} ({registry.components[dep].tier.name}); a component may not "
                    "depend on a higher tier number"
                )
