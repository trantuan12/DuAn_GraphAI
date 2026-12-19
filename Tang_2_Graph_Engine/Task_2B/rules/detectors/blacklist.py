"""Flag companies present in a versioned external-risk snapshot."""

from __future__ import annotations

from datetime import date

from ..config import RuleConfig
from ..models import RiskFinding, Severity
from ..repository import GraphRepository


class BlacklistDetector:
    rule_id = "R006"
    risk_type = "BLACKLISTED_COMPANY"

    def detect(self, repository: GraphRepository, config: RuleConfig, *, as_of_date: date | None = None) -> list[RiskFinding]:
        cutoff = as_of_date if as_of_date is not None else config.blacklist_as_of_date
        findings: list[RiskFinding] = []
        for match in repository.blacklist_matches():
            if cutoff is not None and match.effective_date is not None and match.effective_date > cutoff:
                continue
            findings.append(
                RiskFinding(
                    rule_id=self.rule_id,
                    risk_type=self.risk_type,
                    severity=Severity.CRITICAL,
                    risk_score=96,
                    companies=[match.tax_id],
                    invoices=list(match.related_invoice_keys),
                    evidence={
                        "entry_key": match.entry_key,
                        "status": match.status,
                        "source": match.source,
                        "effective_date": (
                            match.effective_date.isoformat() if match.effective_date else None
                        ),
                        "reason": match.reason,
                    },
                    explanation=(
                        f"Doanh nghiệp {match.tax_id} xuất hiện trong danh sách cảnh báo "
                        f"{match.source or 'không xác định nguồn'}; cần xác minh trước xử lý."
                    ),
                    parameters_version=config.parameters_version,
                )
            )
        return findings
