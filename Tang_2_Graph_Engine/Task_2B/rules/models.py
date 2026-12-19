"""Stable input/output models shared by all deterministic risk rules."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from enum import Enum
from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Severity(str, Enum):
    """Business severity of a risk finding."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class EvidenceReference(BaseModel):
    """Typed pointer to one graph entity used to justify a finding."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    entity_type: str = Field(min_length=1)
    entity_id: str = Field(min_length=1)
    role: str = Field(default="EVIDENCE", min_length=1)
    properties: dict[str, Any] = Field(default_factory=dict)


class EvidencePath(BaseModel):
    """Human-readable projection of the graph path supporting a finding."""

    model_config = ConfigDict(extra="forbid")

    nodes: list[EvidenceReference] = Field(default_factory=list)
    relationships: list[str] = Field(default_factory=list)
    description: str = ""


def _json_default(value: Any) -> Any:
    """Convert supported rich values to a stable JSON representation."""

    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, set):
        return sorted(value)
    return str(value)


def _stable_finding_id(payload: Mapping[str, Any]) -> str:
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
    )
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:20]
    return f"{payload['risk_type']}:{digest}"


class RiskFinding(BaseModel):
    """
    Normalized result emitted by every rule detector.

    ``finding_id`` is always derived from the rule, involved entities and
    evidence.  It therefore remains stable across repeated executions and
    cannot accidentally depend on execution time or insertion order.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    finding_id: str = ""
    rule_id: str = Field(min_length=1)
    risk_type: str = Field(min_length=1)
    severity: Severity
    risk_score: float = Field(ge=0, le=100)
    companies: list[str] = Field(default_factory=list)
    invoices: list[str] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)
    evidence_references: list[EvidenceReference] = Field(default_factory=list)
    evidence_paths: list[EvidencePath] = Field(default_factory=list)
    explanation: str = Field(min_length=1)
    detected_at: datetime | None = None
    parameters_version: str = Field(default="2B-v1", min_length=1)

    @field_validator("companies", "invoices", mode="before")
    @classmethod
    def _accept_iterables(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        return list(value)

    @model_validator(mode="after")
    def _normalize_and_identify(self) -> "RiskFinding":
        self.companies = sorted({item.strip() for item in self.companies if item.strip()})
        self.invoices = sorted({item.strip() for item in self.invoices if item.strip()})

        identity = {
            "rule_id": self.rule_id,
            "risk_type": self.risk_type,
            "companies": self.companies,
            "invoices": self.invoices,
            "evidence": self.evidence,
            "evidence_references": self.evidence_references,
            "evidence_paths": self.evidence_paths,
        }


        self.finding_id = _stable_finding_id(identity)
        return self


class RuleRunSummary(BaseModel):
    """Aggregate, deterministic statistics for a rule-engine execution."""

    model_config = ConfigDict(extra="forbid")

    total_findings: int = Field(ge=0)
    detectors_run: list[str] = Field(default_factory=list)
    by_rule: dict[str, int] = Field(default_factory=dict)
    by_risk_type: dict[str, int] = Field(default_factory=dict)
    by_severity: dict[str, int] = Field(default_factory=dict)
    detector_errors: dict[str, str] = Field(default_factory=dict)


class RuleRunResult(BaseModel):
    """Complete return value of :class:`RuleEngine`."""

    model_config = ConfigDict(extra="forbid")

    findings: list[RiskFinding]
    summary: RuleRunSummary
