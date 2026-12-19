"""Detector contract for the milestone 2B rule engine."""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

from .config import RuleConfig
from .models import RiskFinding
from .repository import GraphRepository


@runtime_checkable
class RuleDetector(Protocol):
    """A deterministic, independently testable risk detector."""

    rule_id: str
    risk_type: str

    def detect(
        self,
        repository: GraphRepository,
        config: RuleConfig,
    ) -> Sequence[RiskFinding]: ...
