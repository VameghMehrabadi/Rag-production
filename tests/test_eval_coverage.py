"""CI gate: every component's declared evals must exist, and every dataset
must certify a real component that claims it. This is what makes the APS rule
'untested behavior does not ship' mechanical rather than aspirational."""

from pathlib import Path

import pytest

from healthaera.evals import load_eval_sets, validate_coverage
from healthaera.prompt_engine.errors import SpecViolationError

DATASETS_DIR = Path(__file__).resolve().parent.parent / "evals" / "datasets"


@pytest.fixture(scope="session")
def eval_sets():
    return load_eval_sets(DATASETS_DIR)


def test_full_coverage(registry, eval_sets):
    problems = validate_coverage(registry, eval_sets)
    assert problems == [], "\n".join(problems)


def test_every_set_has_cases_for_declared_component(eval_sets, registry):
    for eval_set in eval_sets.values():
        component = registry.components[eval_set.component]
        assert eval_set.id in component.eval_refs
        assert len(eval_set.cases) >= 1


def test_case_roles_are_activatable(eval_sets, registry):
    """An eval case must use a role the target component actually activates
    for - otherwise the case certifies nothing."""
    for eval_set in eval_sets.values():
        component = registry.components[eval_set.component]
        for case in eval_set.cases:
            assert case.role in component.activation.roles, (
                f"{eval_set.id}/{case.id} uses role {case.role!r} but "
                f"{component.id} activates for {component.activation.roles}"
            )


def test_dataset_id_filename_mismatch_rejected(tmp_path):
    (tmp_path / "EV-001-99.yaml").write_text(
        "id: EV-001-01\ncomponent: C-001-01\nname: x\n"
        "cases:\n  - id: '001'\n    role: patient\n    user: hi\n"
        "    checks:\n      - type: must_contain\n        value: hello\n",
        encoding="utf-8",
    )
    with pytest.raises(SpecViolationError, match="!= filename"):
        load_eval_sets(tmp_path)
