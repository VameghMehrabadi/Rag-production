"""Load eval datasets and verify coverage against the component registry.

Coverage rules (APS-MASTER 5 and 8, made mechanical):
1. Every eval_ref declared by any component must exist as a dataset.
2. Every dataset must target a component that exists.
3. The targeted component must list that dataset in its eval_refs
   (no orphan datasets silently certifying nothing).
"""

from pathlib import Path

import yaml
from pydantic import ValidationError

from healthaera.evals.models import EvalSet
from healthaera.prompt_engine.errors import SpecViolationError
from healthaera.prompt_engine.loader import LibraryRegistry


def load_eval_sets(datasets_dir: Path | str) -> dict[str, EvalSet]:
    datasets_dir = Path(datasets_dir)
    if not datasets_dir.is_dir():
        raise SpecViolationError(f"eval datasets directory not found: {datasets_dir}")

    sets: dict[str, EvalSet] = {}
    for path in sorted(datasets_dir.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        try:
            eval_set = EvalSet.model_validate(data)
        except ValidationError as exc:
            raise SpecViolationError(f"{path}: {exc}") from exc
        if eval_set.id != path.stem:
            raise SpecViolationError(f"{path}: set id {eval_set.id!r} != filename")
        if eval_set.id in sets:
            raise SpecViolationError(f"duplicate eval set id {eval_set.id}")
        sets[eval_set.id] = eval_set
    return sets


def validate_coverage(
    registry: LibraryRegistry, eval_sets: dict[str, EvalSet]
) -> list[str]:
    """Return a list of coverage problems. Empty list = fully covered."""
    problems: list[str] = []

    for component in registry.components.values():
        for ref in component.eval_refs:
            if ref not in eval_sets:
                problems.append(
                    f"{component.id} declares eval_ref {ref} but no such dataset exists"
                )

    for eval_set in eval_sets.values():
        component = registry.components.get(eval_set.component)
        if component is None:
            problems.append(
                f"{eval_set.id} targets unknown component {eval_set.component}"
            )
        elif eval_set.id not in component.eval_refs:
            problems.append(
                f"{eval_set.id} targets {eval_set.component}, which does not list it "
                "in eval_refs"
            )

    return problems
