"""Compare invoice, purchase-order and goods-receipt values."""

from __future__ import annotations

from collections import defaultdict

from ..config import RuleConfig
from ..models import RiskFinding, Severity
from ..repository import GraphRepository


def _outside_tolerance(left: float, right: float, config: RuleConfig) -> bool:
    difference = abs(left - right)
    allowed = max(
        config.three_way_absolute_tolerance,
        max(abs(left), abs(right)) * config.three_way_relative_tolerance,
    )
    return difference > allowed


class ThreeWayMatchingDetector:
    rule_id = "R007"
    risk_type = "THREE_WAY_MISMATCH"

    def detect(self, repository: GraphRepository, config: RuleConfig) -> list[RiskFinding]:
        findings: list[RiskFinding] = []
        groups = defaultdict(list)
        for record in repository.three_way_records():
            groups[(record.po_number, record.seller_tax_id, record.buyer_tax_id)].append(record)

        for (po_number, seller_tax_id, buyer_tax_id), records in sorted(groups.items()):
            # Neo4j returns one row for each invoice/receipt combination.  Use
            # business identifiers to avoid multiplying cumulative values.
            invoices = {record.invoice_key: record.invoice_amount for record in records}
            receipts = {
                record.receipt_number: record.accepted_amount
                for record in records
                if record.receipt_number is not None and record.accepted_amount is not None
            }
            po_amount = max(record.po_amount for record in records)
            invoice_total = sum(invoices.values())
            accepted_total = sum(receipts.values())
            mismatch_types: list[str] = []
            if not receipts:
                mismatch_types.append("MISSING_GOODS_RECEIPT")
            else:
                if _outside_tolerance(invoice_total, accepted_total, config):
                    mismatch_types.append("DELIVERY_VALUE_MISMATCH")
                if invoice_total > po_amount and _outside_tolerance(invoice_total, po_amount, config):
                    mismatch_types.append("PO_OVERBILLING")
                if accepted_total > po_amount and _outside_tolerance(accepted_total, po_amount, config):
                    mismatch_types.append("PO_OVERRECEIPT")
            if not mismatch_types:
                continue

            critical = "MISSING_GOODS_RECEIPT" in mismatch_types
            findings.append(
                RiskFinding(
                    rule_id=self.rule_id,
                    risk_type=self.risk_type,
                    severity=Severity.CRITICAL if critical else Severity.HIGH,
                    risk_score=94 if critical else 88,
                    companies=[seller_tax_id, buyer_tax_id],
                    invoices=sorted(invoices),
                    evidence={
                        "po_number": po_number,
                        "receipt_numbers": sorted(receipts),
                        "invoice_amount": invoice_total,
                        "po_amount": po_amount,
                        "accepted_amount": accepted_total if receipts else None,
                        "invoice_count": len(invoices),
                        "receipt_count": len(receipts),
                        "is_partial_delivery": max(invoice_total, accepted_total) < po_amount,
                        "mismatch_types": mismatch_types,
                    },
                    explanation=(
                        "Đối soát Hóa đơn – Đơn mua – Phiếu nhận hàng phát hiện: "
                        + ", ".join(mismatch_types)
                    ),
                    parameters_version=config.parameters_version,
                )
            )
        return findings
