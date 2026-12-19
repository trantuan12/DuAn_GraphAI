"""Typed contracts shared by the investigation agents."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RegistryEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tax_id: str
    status: Literal["ACTIVE", "INACTIVE", "NOT_FOUND", "UNAVAILABLE", "UNKNOWN"]
    legal_name: str | None = None
    registered_address: str | None = None
    source: str
    checked_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    raw_reference: str | None = None


class GraphSignal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tax_id: str
    in_degree: int = 0
    out_degree: int = 0
    pagerank: float = 0.0
    betweenness: float = 0.0
    topology_risk: float = Field(default=0.0, ge=0, le=100)
    fuzzy_risk: float = Field(default=0.0, ge=0, le=100)
    exclusion_discount: float = Field(default=0.0, ge=0, le=1)
    gnn_risk: float = Field(default=0.0, ge=0, le=100)
    gnn_explanation_path: list[str] = Field(default_factory=list)
    gnn_model_status: str = "unavailable"
    evidence_path_count: int = 0
    shared_identity_count: int = 0
    payment_event_count: int = 0


class EvidenceNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    labels: list[str]
    properties: dict[str, Any] = Field(default_factory=dict)
    source_reference: dict[str, Any] = Field(default_factory=dict)


class EvidenceEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    source: str
    target: str
    type: str
    properties: dict[str, Any] = Field(default_factory=dict)


class EvidencePath(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_ids: list[str]
    edge_ids: list[str]
    description: str


class EvidenceContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    finding_id: str
    nodes: list[EvidenceNode] = Field(default_factory=list)
    edges: list[EvidenceEdge] = Field(default_factory=list)
    paths: list[EvidencePath] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    query_metadata: dict[str, Any] = Field(default_factory=dict)


class LocalReasoningDraft(BaseModel):
    """Validated, evidence-bound draft produced by the local language model."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    finding_id: str = Field(min_length=1, max_length=256)
    decision: Literal["REVIEW", "HOLD", "ESCALATE"]
    confidence: float = Field(ge=0, le=1)
    explanation_vi: str = Field(min_length=1, max_length=4000)
    cited_node_ids: list[str] = Field(default_factory=list, max_length=80)
    cited_edge_ids: list[str] = Field(default_factory=list, max_length=120)
    missing_evidence: list[str] = Field(default_factory=list, max_length=50)
    model: str = Field(min_length=1, max_length=256)
    prompt_version: str = Field(min_length=1, max_length=64)
    latency_ms: float = Field(ge=0)

    @field_validator("cited_node_ids", "cited_edge_ids", "missing_evidence")
    @classmethod
    def _unique_values(cls, values: list[str]) -> list[str]:
        cleaned = [value.strip() for value in values]
        if any(not value for value in cleaned):
            raise ValueError("Values must be non-empty strings")
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("Duplicate values are not allowed")
        return cleaned


class RiskAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    assessment_id: str
    finding_id: str
    risk_score: float = Field(ge=0, le=100)
    confidence: float = Field(ge=0, le=1)
    decision: Literal["REVIEW", "HOLD", "ESCALATE"]
    explanation_vi: str
    registry_evidence: list[RegistryEvidence] = Field(default_factory=list)
    graph_signals: list[GraphSignal] = Field(default_factory=list)
    source_finding: dict[str, Any]
    evidence_context: EvidenceContext | None = None
    neuro_symbolic_score: float | None = Field(default=None, ge=0, le=100)
    gnn_summary: dict[str, Any] = Field(default_factory=dict)
    ensemble_summary: dict[str, Any] = Field(default_factory=dict)
