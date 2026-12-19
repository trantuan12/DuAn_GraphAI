"""Detect invoices with distinct keys but identical business content."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from ..config import RuleConfig
from ..models import RiskFinding, Severity
from ..repository import DuplicateInvoiceCandidate, GraphRepository


def _rounded(value: float | None, tolerance: float) -> float | None:
    if value is None:
        return None
    if tolerance <= 0:
        return value
    return round(value / tolerance) * tolerance


def _fingerprint(invoice: DuplicateInvoiceCandidate, tolerance: float) -> tuple[Any, ...]:
    items = tuple(sorted(
        (
            item.item_code or "",
            (item.item_name or "").strip().casefold(),
            item.unit or "",
            _rounded(item.quantity, tolerance),
            _rounded(item.unit_price, tolerance),
            _rounded(item.total_amount, tolerance),
            item.tax_rate or "",
        )
        for item in invoice.items
    ))
    return (
        invoice.seller_tax_id,
        invoice.buyer_tax_id,
        _rounded(invoice.total_before_tax, tolerance),
        _rounded(invoice.total_tax, tolerance),
        _rounded(invoice.total_amount, tolerance),
        items,
    )


class DuplicateInvoiceDetector:
    rule_id = "R005"
    risk_type = "DUPLICATE_INVOICE"

    def detect(self, repository: GraphRepository, config: RuleConfig) -> list[RiskFinding]:
        groups: dict[tuple[Any, ...], list[DuplicateInvoiceCandidate]] = defaultdict(list)
        for invoice in repository.duplicate_invoice_candidates():
            groups[_fingerprint(invoice, config.duplicate_amount_tolerance)].append(invoice)

        findings: list[RiskFinding] = []
        for candidates in groups.values():
            dated = sorted(
                (item for item in candidates if item.issue_date is not None),
                key=lambda item: (item.issue_date, item.invoice_key),
            )
            candidate_sets: set[tuple[str, ...]] = set()
            left = 0
            for right, current in enumerate(dated):
                while (
                    current.issue_date - dated[left].issue_date
                ).days > config.duplicate_date_window_days:
                    left += 1
                window = dated[left : right + 1]
                if len(window) >= 2:
                    candidate_sets.add(tuple(sorted(item.invoice_key for item in window)))

            undated = sorted(item.invoice_key for item in candidates if item.issue_date is None)
            if len(undated) >= 2:
                candidate_sets.add(tuple(undated))
            maximal = [
                item for item in candidate_sets
                if not any(set(item) < set(other) for other in candidate_sets)
            ]

            by_key = {item.invoice_key: item for item in candidates}
            for invoice_keys in sorted(maximal):
                selected = [by_key[key] for key in invoice_keys]
                dates = [item.issue_date for item in selected if item.issue_date is not None]
                findings.append(
                RiskFinding(
                    rule_id=self.rule_id,
                    risk_type=self.risk_type,
                    severity=Severity.HIGH,
                    risk_score=min(98.0, 88.0 + len(selected) * 2.0),
                    companies=[selected[0].seller_tax_id, selected[0].buyer_tax_id],
                    invoices=list(invoice_keys),
                    evidence={
                        "duplicate_count": len(selected),
                        "issue_date": min(dates).isoformat() if dates else None,
                        "date_from": min(dates).isoformat() if dates else None,
                        "date_to": max(dates).isoformat() if dates else None,
                        "total_amount": selected[0].total_amount,
                        "item_count": len(selected[0].items),
                    },
                    explanation=(
                        f"Phát hiện {len(selected)} hóa đơn khác khóa nhưng trùng nội dung nghiệp vụ."
                    ),
                    parameters_version=config.parameters_version,
                )
                )
        return sorted(findings, key=lambda item: item.finding_id)
