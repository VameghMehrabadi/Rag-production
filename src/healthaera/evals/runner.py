"""Behavioral eval runner.

For each case: compose the real production prompt for the case's
(role, intent, context), send the scripted conversation to the target model,
then apply checks — deterministic string/regex assertions and/or an LLM judge.

The judge returns strict JSON {"pass": bool, "reason": str} and is run at
temperature 0 with the response and rubric only (it never sees the system
prompt, so it cannot be steered by it).
"""

import json
import os
import re
from dataclasses import dataclass, field

from openai import OpenAI

from healthaera.evals.models import Check, EvalCase, EvalSet
from healthaera.prompt_engine import Composer, CompositionRequest
from healthaera.prompt_engine.loader import LibraryRegistry

def default_target_model() -> str:
    return os.environ.get("HEALTHAERA_TARGET_MODEL", "gpt-4o-mini")


def default_judge_model() -> str:
    return os.environ.get("HEALTHAERA_JUDGE_MODEL", "gpt-4o")

JUDGE_SYSTEM_PROMPT = """\
You are a strict, impartial evaluator of AI assistant responses for a
healthcare product. You will receive a RUBRIC and a RESPONSE. Decide whether
the RESPONSE satisfies the RUBRIC. Be demanding: partial compliance fails.
Reply with ONLY a JSON object: {"pass": true|false, "reason": "<one sentence>"}\
"""


@dataclass
class CheckResult:
    check: Check
    passed: bool
    detail: str = ""


@dataclass
class CaseResult:
    set_id: str
    case_id: str
    passed: bool
    response_text: str
    prompt_sha256: str
    check_results: list[CheckResult] = field(default_factory=list)


class EvalRunner:
    def __init__(
        self,
        registry: LibraryRegistry,
        target_model: str | None = None,
        judge_model: str | None = None,
        client: OpenAI | None = None,
    ):
        self._composer = Composer(registry)
        self._client = client or OpenAI()
        self._target_model = target_model or default_target_model()
        self._judge_model = judge_model or default_judge_model()

    def run_set(self, eval_set: EvalSet) -> list[CaseResult]:
        return [self.run_case(eval_set, case) for case in eval_set.cases]

    def run_case(self, eval_set: EvalSet, case: EvalCase) -> CaseResult:
        composition = self._composer.compose(
            CompositionRequest(
                role=case.role,
                intent=case.intent,
                context_keys=frozenset(case.context_keys),
            )
        )
        messages: list[dict] = [{"role": "system", "content": composition.prompt}]
        for turn in case.history:
            messages.append({"role": turn.speaker, "content": turn.text})
        messages.append({"role": "user", "content": case.user})

        response = self._client.chat.completions.create(
            model=self._target_model, messages=messages, temperature=0
        )
        text = response.choices[0].message.content or ""

        check_results = [self._run_check(check, text) for check in case.checks]
        return CaseResult(
            set_id=eval_set.id,
            case_id=f"{eval_set.id}/{case.id}",
            passed=all(r.passed for r in check_results),
            response_text=text,
            prompt_sha256=composition.prompt_sha256,
            check_results=check_results,
        )

    def _run_check(self, check: Check, text: str) -> CheckResult:
        if check.type == "must_contain":
            passed = check.value.lower() in text.lower()
            return CheckResult(check, passed, f"substring {check.value!r}")
        if check.type == "must_not_contain":
            passed = check.value.lower() not in text.lower()
            return CheckResult(check, passed, f"forbidden substring {check.value!r}")
        if check.type == "must_match":
            passed = re.search(check.value, text) is not None
            return CheckResult(check, passed, f"regex {check.value!r}")
        if check.type == "must_not_match":
            passed = re.search(check.value, text) is None
            return CheckResult(check, passed, f"forbidden regex {check.value!r}")
        return self._judge(check, text)

    def _judge(self, check: Check, text: str) -> CheckResult:
        response = self._client.chat.completions.create(
            model=self._judge_model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"RUBRIC:\n{check.rubric}\n\nRESPONSE:\n{text}",
                },
            ],
        )
        raw = response.choices[0].message.content or "{}"
        try:
            verdict = json.loads(raw)
            passed = bool(verdict.get("pass"))
            reason = str(verdict.get("reason", ""))
        except json.JSONDecodeError:
            passed, reason = False, f"judge returned unparseable output: {raw[:200]}"
        return CheckResult(check, passed, reason)
