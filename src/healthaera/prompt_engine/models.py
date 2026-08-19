"""Pydantic models implementing the APS-MASTER 5 component contract."""

import re
from enum import IntEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator

COMPONENT_ID_RE = re.compile(r"^C-(\d{3})-(\d{2})$")
LIBRARY_ID_RE = re.compile(r"^LIB-(\d{3})$")
SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")

KNOWN_ROLES = {"clinician", "patient"}


class Tier(IntEnum):
    """Precedence tiers per APS-MASTER 4.1. Lower value = higher authority."""

    T0 = 0
    T1 = 1
    T2 = 2
    T3 = 3
    T4 = 4

    @classmethod
    def parse(cls, value: str) -> "Tier":
        try:
            return cls[value]
        except KeyError as exc:
            raise ValueError(f"unknown tier {value!r}, expected T0..T4") from exc


class Activation(BaseModel):
    """AND-semantics activation conditions (APS-MASTER 5)."""

    roles: list[str] = Field(min_length=1)
    intents: list[str] = Field(default=["*"], min_length=1)
    requires_context: list[str] = Field(default_factory=list)

    @field_validator("roles")
    @classmethod
    def _known_roles(cls, v: list[str]) -> list[str]:
        unknown = set(v) - KNOWN_ROLES
        if unknown:
            raise ValueError(f"unknown roles {sorted(unknown)}; allowed: {sorted(KNOWN_ROLES)}")
        return v

    def matches(self, role: str, intent: str, context_keys: set[str]) -> bool:
        if role not in self.roles:
            return False
        if "*" not in self.intents and intent not in self.intents:
            return False
        return set(self.requires_context) <= context_keys

    def specificity(self) -> int:
        """Higher = narrower activation. Used for same-tier tiebreaks (4.2 rule 2)."""
        score = 0
        if set(self.roles) != KNOWN_ROLES:
            score += 1
        if "*" not in self.intents:
            score += 1
        score += len(self.requires_context)
        return score


class ChangelogEntry(BaseModel):
    version: str
    date: str
    change: str


class Component(BaseModel):
    """One versioned prompt/policy unit — one YAML file."""

    id: str
    library: str
    name: str
    version: str
    tier: Tier
    activation: Activation
    precedence_note: str = ""
    depends_on: list[str] = Field(default_factory=list)
    conflicts_with: list[str] = Field(default_factory=list)
    output_schema: dict[str, Any] | None = None
    prompt: str = Field(min_length=1)
    eval_refs: list[str] = Field(min_length=1)  # no evals -> load failure
    changelog: list[ChangelogEntry] = Field(min_length=1)

    @field_validator("id")
    @classmethod
    def _id_format(cls, v: str) -> str:
        if not COMPONENT_ID_RE.match(v):
            raise ValueError(f"component id {v!r} must match C-<3 digits>-<2 digits>")
        return v

    @field_validator("library")
    @classmethod
    def _library_format(cls, v: str) -> str:
        if not LIBRARY_ID_RE.match(v):
            raise ValueError(f"library id {v!r} must match LIB-<3 digits>")
        return v

    @field_validator("version")
    @classmethod
    def _semver(cls, v: str) -> str:
        if not SEMVER_RE.match(v):
            raise ValueError(f"version {v!r} is not semver (X.Y.Z)")
        return v

    @field_validator("tier", mode="before")
    @classmethod
    def _tier(cls, v: Any) -> Any:
        return Tier.parse(v) if isinstance(v, str) else v

    @property
    def library_serial(self) -> tuple[int, int]:
        m = COMPONENT_ID_RE.match(self.id)
        assert m is not None
        return int(m.group(1)), int(m.group(2))

    def sort_key(self) -> tuple[int, int, int]:
        """Total stable ordering per APS-MASTER 6 step 4: tier, library, serial."""
        lib, serial = self.library_serial
        return (int(self.tier), lib, serial)


class LibraryManifest(BaseModel):
    """library.yaml — declares a library and its member components."""

    id: str
    name: str
    version: str
    tier: Tier
    always_required: bool = False
    components: list[str] = Field(min_length=1)

    @field_validator("id")
    @classmethod
    def _library_format(cls, v: str) -> str:
        if not LIBRARY_ID_RE.match(v):
            raise ValueError(f"library id {v!r} must match LIB-<3 digits>")
        return v

    @field_validator("version")
    @classmethod
    def _semver(cls, v: str) -> str:
        if not SEMVER_RE.match(v):
            raise ValueError(f"version {v!r} is not semver (X.Y.Z)")
        return v

    @field_validator("tier", mode="before")
    @classmethod
    def _tier(cls, v: Any) -> Any:
        return Tier.parse(v) if isinstance(v, str) else v
