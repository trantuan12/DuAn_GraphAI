"""Orchestration, deduplication and summaries for deterministic rules."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any

from .base import RuleDetector
from .config import RuleConfig
from .models import RiskFinding, RuleRunResult, RuleRunSummary, Severity
from .repository import GraphRepository


_SEVERITY_ORDER = {
    Severity.CRITICAL: 0,
    Severity.HIGH: 1,
    Severity.MEDIUM: 2,
    Severity.LOW: 3,
}


class RuleEngine:
    """Run a collection of detectors against one read-only repository."""

    def __init__(
        self,
        repository: GraphRepository,
        detectors: Iterable[RuleDetector],
        config: RuleConfig | None = None,
        *,
        continue_on_error: bool = False,
    ) -> None:
        self.repository = repository
        self.detectors = tuple(detectors)
        self.config = config or RuleConfig()
        self.continue_on_error = continue_on_error
        self._validate_detectors()

    def _validate_detectors(self) -> None:
        rule_ids = [detector.rule_id for detector in self.detectors]
        duplicates = sorted(rule_id for rule_id, count in Counter(rule_ids).items() if count > 1)
        if duplicates:
            raise ValueError(f"Duplicate detector rule_id(s): {', '.join(duplicates)}")

    def run(self, selected_rules: Iterable[str] | None = None) -> RuleRunResult:
        selected = set(selected_rules) if selected_rules is not None else None
        detectors = [
            detector
            for detector in self.detectors
            if selected is None or detector.rule_id in selected or detector.risk_type in selected
        ]

        if selected is not None:
            matched = {value for detector in detectors for value in (detector.rule_id, detector.risk_type)}
            unknown = sorted(selected - matched)
            if unknown:
                raise ValueError(f"Unknown rule selection(s): {', '.join(unknown)}")

        findings: list[RiskFinding] = []
        errors: dict[str, str] = {}
        for detector in sorted(detectors, key=lambda item: item.rule_id):
            try:
                produced = detector.detect(self.repository, self.config)
                findings.extend(self._coerce_finding(item) for item in produced)
            except Exception as exc:
                if not self.continue_on_error:
                    raise
                errors[detector.rule_id] = f"{type(exc).__name__}: {exc}"

        deduplicated = self._deduplicate(findings)
        ordered = sorted(
            deduplicated,
            key=lambda finding: (
                _SEVERITY_ORDER[finding.severity],
                -finding.risk_score,
                finding.rule_id,
                finding.finding_id,
            ),
        )
        return RuleRunResult(
            findings=ordered,
            summary=self._summarize(ordered, detectors, errors),
        )

    @staticmethod
    def _coerce_finding(value: RiskFinding | dict[str, Any]) -> RiskFinding:
        if isinstance(value, RiskFinding):
            return value
        return RiskFinding.model_validate(value)

    @staticmethod
    def _deduplicate(findings: Iterable[RiskFinding]) -> list[RiskFinding]:
        """Keep the strongest deterministic result for each content ID."""

        unique: dict[str, RiskFinding] = {}
        for finding in findings:
            current = unique.get(finding.finding_id)
            if current is None or finding.risk_score > current.risk_score:
                unique[finding.finding_id] = finding
        return list(unique.values())

    @staticmethod
    def _summarize(
        findings: list[RiskFinding],
        detectors: list[RuleDetector],
        errors: dict[str, str],
    ) -> RuleRunSummary:
        return RuleRunSummary(
            total_findings=len(findings),
            detectors_run=[detector.rule_id for detector in sorted(detectors, key=lambda item: item.rule_id)],
            by_rule=dict(sorted(Counter(item.rule_id for item in findings).items())),
            by_risk_type=dict(sorted(Counter(item.risk_type for item in findings).items())),
            by_severity=dict(sorted(Counter(item.severity.value for item in findings).items())),
            detector_errors=dict(sorted(errors.items())),
        )
