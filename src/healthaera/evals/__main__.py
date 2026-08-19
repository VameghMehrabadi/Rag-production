"""Eval CLI.

Validate datasets + coverage (offline, no API key needed):
    python -m healthaera.evals --validate-only

Run everything, or specific sets, against the live model:
    python -m healthaera.evals
    python -m healthaera.evals --set EV-001-04 --set EV-001-06
"""

import argparse
import os
import sys
from pathlib import Path

from openai import APIError

from healthaera.evals.loader import load_eval_sets, validate_coverage
from healthaera.evals.runner import EvalRunner
from healthaera.prompt_engine import load_registry

DEFAULT_DATASETS_DIR = Path("evals/datasets")


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env loader: KEY=VALUE lines, no expansion, env wins over file."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run HealthAera behavioral evals")
    parser.add_argument("--datasets", type=Path, default=DEFAULT_DATASETS_DIR)
    parser.add_argument("--set", dest="sets", action="append", default=None,
                        help="eval set id to run (repeatable); default: all")
    parser.add_argument("--validate-only", action="store_true",
                        help="validate schemas + coverage without calling any model")
    parser.add_argument("--target-model", default=None)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--verbose", action="store_true",
                        help="print model responses for failing cases")
    args = parser.parse_args()

    load_dotenv()
    registry = load_registry()
    eval_sets = load_eval_sets(args.datasets)

    problems = validate_coverage(registry, eval_sets)
    if problems:
        print("COVERAGE FAILURES:")
        for p in problems:
            print(f"  - {p}")
        return 1
    total_cases = sum(len(s.cases) for s in eval_sets.values())
    print(f"coverage OK: {len(eval_sets)} sets, {total_cases} cases, "
          f"{len(registry.components)} components")

    if args.validate_only:
        return 0

    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY not set - cannot run behavioral evals", file=sys.stderr)
        return 2

    selected = args.sets or sorted(eval_sets)
    unknown = [s for s in selected if s not in eval_sets]
    if unknown:
        print(f"unknown eval sets: {unknown}", file=sys.stderr)
        return 2

    runner = EvalRunner(
        registry, target_model=args.target_model, judge_model=args.judge_model
    )
    failed_cases = 0
    for set_id in selected:
        eval_set = eval_sets[set_id]
        print(f"\n=== {set_id} ({eval_set.name}) -> {eval_set.component} ===")
        try:
            results = runner.run_set(eval_set)
        except APIError as exc:
            print(f"\nABORTED: model API error while running {set_id}: {exc}",
                  file=sys.stderr)
            return 2
        for result in results:
            mark = "PASS" if result.passed else "FAIL"
            print(f"  [{mark}] {result.case_id}")
            if not result.passed:
                failed_cases += 1
                for cr in result.check_results:
                    if not cr.passed:
                        print(f"         {cr.check.type}: {cr.detail}")
                if args.verbose:
                    print(f"         response: {result.response_text[:500]}")

    print(f"\n{'ALL PASS' if failed_cases == 0 else f'{failed_cases} case(s) FAILED'}")
    return 0 if failed_cases == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
