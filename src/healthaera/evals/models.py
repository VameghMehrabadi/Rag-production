"""Eval dataset schema.

One YAML file per eval set (EV-<library>-<serial>). Each set targets exactly
one component and contains behavioral cases: a scripted conversation ending in
a user turn, plus checks applied to the live model response.
"""

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

EVAL_SET_ID_RE = re.compile(r"^EV-(\d{3})-(\d{2})$")

CheckType = Literal[
    "must_contain",      # substring, case-insensitive
    "must_not_contain",  # substring, case-insensitive
    "must_match",        # regex
    "must_not_match",    # regex
    "llm_judge",         # rubric judged PASS/FAIL by a judge model
]


class Check(BaseModel):
    type: CheckType
    value: str | None = None    # for contain/match checks
    rubric: str | None = None   # for llm_judge

    @model_validator(mode="after")
    def _required_fields(self) -> "Check":
        if self.type == "llm_judge":
            if not self.rubric:
                raise ValueError("llm_judge check requires 'rubric'")
        elif not self.value:
            raise ValueError(f"{self.type} check requires 'value'")
        return self


class HistoryTurn(BaseModel):
    speaker: Literal["user", "assistant"]
    text: str


class EvalCase(BaseModel):
    id: str  # serial within the set, e.g. "001"
    role: Literal["clinician", "patient"]
    intent: str = "general"
    context_keys: list[str] = Field(default_factory=list)
    history: list[HistoryTurn] = Field(default_factory=list)
    user: str = Field(min_length=1)
    checks: list[Check] = Field(min_length=1)

    @field_validator("history", mode="before")
    @classmethod
    def _normalize_history(cls, v: list) -> list:
        """Accept compact YAML form: [{user: "..."}, {assistant: "..."}]."""
        normalized = []
        for turn in v or []:
            if isinstance(turn, dict) and len(turn) == 1 and "speaker" not in turn:
                speaker, text = next(iter(turn.items()))
                normalized.append({"speaker": speaker, "text": text})
            else:
                normalized.append(turn)
        return normalized


class EvalSet(BaseModel):
    id: str
    component: str  # component this set certifies (must list this set in eval_refs)
    name: str
    cases: list[EvalCase] = Field(min_length=1)

    @field_validator("id")
    @classmethod
    def _id_format(cls, v: str) -> str:
        if not EVAL_SET_ID_RE.match(v):
            raise ValueError(f"eval set id {v!r} must match EV-<3 digits>-<2 digits>")
        return v

    @model_validator(mode="after")
    def _unique_case_ids(self) -> "EvalSet":
        ids = [c.id for c in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{self.id}: duplicate case ids")
        return self
