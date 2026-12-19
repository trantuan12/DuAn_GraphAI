"""Detect groups of sub-threshold invoices in a short time window."""

from __future__ import annotations

from collections import defaultdict
from datetime import date

from ..config import RuleConfig
from ..models import RiskFinding, Severity
from ..repository import B2BInvoice, GraphRepository


class SplitInvoicingDetector:
    rule_id = "R003"
    risk_type = "SPLIT_INVOICING"

    @staticmethod
    def _amount(invoice: B2BInvoice) -> float:
        """Use the VAT-inclusive payable amount, with a legacy fallback."""

        if invoice.total_amount and invoice.total_amount > 0:
            return invoice.total_amount
        return float(invoice.total_before_tax or 0)

    @staticmethod
    def _threshold(invoice: B2BInvoice, config: RuleConfig) -> float:
        if invoice.issue_date and invoice.issue_date < config.split_threshold_effective_date:
            return config.split_legacy_threshold
        return config.split_invoice_threshold

    def detect(self, repository: GraphRepository, config: RuleConfig) -> list[RiskFinding]:
        grouped: dict[tuple[str, str], list[B2BInvoice]] = defaultdict(list)
        for invoice in repository.b2b_invoices():
            amount = self._amount(invoice)
            if invoice.issue_date is None or amount <= 0:
                continue
            if amount <= config.split_candidate_max_amount:
                grouped[(invoice.seller_tax_id, invoice.buyer_tax_id)].append(invoice)

        findings: list[RiskFinding] = []
        for (seller, buyer), invoices in sorted(grouped.items()):
            invoices.sort(key=lambda item: (item.issue_date or date.min, item.invoice_key))
            candidate_sets: set[tuple[str, ...]] = set()
            left = 0
            for right, current in enumerate(invoices):
                while (
                    current.issue_date - invoices[left].issue_date
                ).days > config.split_window_days:
                    left += 1
                window = invoices[left : right + 1]
                threshold = min(self._threshold(item, config) for item in window)
                if (
                    len(window) >= config.split_min_invoice_count
                    and sum(self._amount(item) for item in window) >= threshold
                ):
                    candidate_sets.add(tuple(item.invoice_key for item in window))

            maximal = [
                candidate for candidate in candidate_sets
                if not any(set(candidate) < set(other) for other in candidate_sets)
            ]
            invoice_by_key = {item.invoice_key: item for item in invoices}
            for candidate in sorted(maximal):
                selected = [invoice_by_key[key] for key in candidate]
                total = sum(self._amount(item) for item in selected)
                subtotal = sum(item.total_before_tax or 0 for item in selected)
                threshold = min(self._threshold(item, config) for item in selected)
                first_date = min(item.issue_date for item in selected if item.issue_date)
                last_date = max(item.issue_date for item in selected if item.issue_date)
                score = min(96.0, 72.0 + len(selected) * 2.0 + total / max(threshold, 1))
                findings.append(
                    RiskFinding(
                        rule_id=self.rule_id,
                        risk_type=self.risk_type,
                        severity=Severity.HIGH if score >= 80 else Severity.MEDIUM,
                        risk_score=score,
                        companies=[seller, buyer],
                        invoices=list(candidate),
                        evidence={
                            "seller_tax_id": seller,
                            "buyer_tax_id": buyer,
                            "invoice_count": len(selected),
                            "total_amount_including_tax": total,
                            "total_before_tax": subtotal,
                            "threshold": threshold,
                            "threshold_effective_date": config.split_threshold_effective_date.isoformat(),
                            "window_days": (last_date - first_date).days,
                            "date_from": first_date.isoformat(),
                            "date_to": last_date.isoformat(),
                        },
                        explanation=(
                            f"Phát hiện {len(selected)} hóa đơn dưới ngưỡng trong "
                            f"{(last_date - first_date).days + 1} ngày giữa {seller} và {buyer}."
                        ),
                        parameters_version=config.parameters_version,
                    )
                )
        return findings
