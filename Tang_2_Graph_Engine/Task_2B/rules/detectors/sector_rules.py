"""Deterministic risk rules for Retail/POS and Construction subgraphs."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Iterable

from ..config import RuleConfig
from ..models import EvidenceReference, RiskFinding, Severity
from ..repository import ConstructionContextRecord, GraphRepository, RetailContextRecord


def _records(repository: GraphRepository, method: str) -> list[Any]:
    reader = getattr(repository, method, None)
    return list(reader()) if callable(reader) else []


def _finding(
    *, rule_id: str, risk_type: str, score: float, severity: Severity,
    companies: Iterable[str], invoices: Iterable[str], evidence: dict[str, Any],
    refs: list[EvidenceReference], explanation: str, config: RuleConfig,
) -> RiskFinding:
    return RiskFinding(
        rule_id=rule_id, risk_type=risk_type, risk_score=score, severity=severity,
        companies=[value for value in companies if value], invoices=list(invoices),
        evidence=evidence, evidence_references=refs, explanation=explanation,
        parameters_version=config.parameters_version,
    )


class _SectorDetector:
    rule_id: str
    risk_type: str


class PosDuplicateTimestampDetector(_SectorDetector):
    rule_id, risk_type = "R101", "POS_DUPLICATE_TIMESTAMP"

    def detect(self, repository: GraphRepository, config: RuleConfig) -> list[RiskFinding]:
        groups: dict[tuple[str, Any], list[RetailContextRecord]] = defaultdict(list)
        for row in _records(repository, "retail_context_records"):
            groups[(row.device_id, row.issued_at)].append(row)
        return [
            _finding(
                rule_id=self.rule_id, risk_type=self.risk_type, score=82, severity=Severity.HIGH,
                companies={row.seller_tax_id for row in rows},
                invoices={row.invoice_key for row in rows},
                evidence={"device_id": key[0], "issued_at": key[1], "receipt_ids": [row.receipt_id for row in rows]},
                refs=[EvidenceReference(entity_type="POSDevice", entity_id=key[0], role="SOURCE_DEVICE")],
                explanation="Một thiết bị POS phát sinh nhiều biên lai tại cùng thời điểm.", config=config,
            )
            for key, rows in groups.items() if key[1] is not None and len(rows) > 1
        ]


class RetailAmountMismatchDetector(_SectorDetector):
    rule_id, risk_type = "R102", "RETAIL_AMOUNT_MISMATCH"

    def detect(self, repository: GraphRepository, config: RuleConfig) -> list[RiskFinding]:
        return [
            _finding(
                rule_id=self.rule_id, risk_type=self.risk_type, score=88, severity=Severity.HIGH,
                companies=[row.seller_tax_id], invoices=[row.invoice_key],
                evidence={"receipt_id": row.receipt_id, "receipt_amount": row.receipt_amount, "invoice_amount": row.invoice_amount},
                refs=[EvidenceReference(entity_type="SaleReceipt", entity_id=row.receipt_id), EvidenceReference(entity_type="Invoice", entity_id=row.invoice_key)],
                explanation="Số tiền trên biên lai POS không khớp hóa đơn điện tử.", config=config,
            )
            for row in _records(repository, "retail_context_records")
            if abs(row.receipt_amount - row.invoice_amount) > config.retail_amount_tolerance
        ]


class PosBurstDetector(_SectorDetector):
    rule_id, risk_type = "R103", "POS_DAILY_BURST"

    def detect(self, repository: GraphRepository, config: RuleConfig) -> list[RiskFinding]:
        groups: dict[tuple[str, Any], list[RetailContextRecord]] = defaultdict(list)
        for row in _records(repository, "retail_context_records"):
            groups[(row.device_id, row.issued_at.date() if row.issued_at else None)].append(row)
        return [
            _finding(
                rule_id=self.rule_id, risk_type=self.risk_type, score=72, severity=Severity.MEDIUM,
                companies={row.seller_tax_id for row in rows}, invoices={row.invoice_key for row in rows},
                evidence={"device_id": key[0], "date": key[1], "receipt_count": len(rows)},
                refs=[EvidenceReference(entity_type="POSDevice", entity_id=key[0])],
                explanation="Số biên lai trong ngày của thiết bị POS vượt ngưỡng giám sát.", config=config,
            )
            for key, rows in groups.items()
            if key[1] is not None and len(rows) >= config.retail_burst_receipt_count
        ]


class SharedPosDeviceDetector(_SectorDetector):
    rule_id, risk_type = "R104", "SHARED_POS_DEVICE"

    def detect(self, repository: GraphRepository, config: RuleConfig) -> list[RiskFinding]:
        groups: dict[str, list[RetailContextRecord]] = defaultdict(list)
        for row in _records(repository, "retail_context_records"):
            groups[row.device_id].append(row)
        return [
            _finding(
                rule_id=self.rule_id, risk_type=self.risk_type, score=90, severity=Severity.CRITICAL,
                companies={row.seller_tax_id for row in rows}, invoices={row.invoice_key for row in rows},
                evidence={"device_id": device_id, "seller_count": len({row.seller_tax_id for row in rows})},
                refs=[EvidenceReference(entity_type="POSDevice", entity_id=device_id, role="SHARED_RESOURCE")],
                explanation="Một thiết bị POS được liên kết với hóa đơn của nhiều doanh nghiệp bán.", config=config,
            )
            for device_id, rows in groups.items() if len({row.seller_tax_id for row in rows if row.seller_tax_id}) > 1
        ]


class UncodedPosInvoiceDetector(_SectorDetector):
    rule_id, risk_type = "R105", "UNCODED_POS_INVOICE"

    def detect(self, repository: GraphRepository, config: RuleConfig) -> list[RiskFinding]:
        return [
            _finding(
                rule_id=self.rule_id, risk_type=self.risk_type, score=65, severity=Severity.MEDIUM,
                companies=[row.seller_tax_id], invoices=[row.invoice_key],
                evidence={"receipt_id": row.receipt_id, "device_id": row.device_id},
                refs=[EvidenceReference(entity_type="Invoice", entity_id=row.invoice_key)],
                explanation="Hóa đơn gắn với giao dịch POS nhưng chưa có dấu hiệu mã cơ quan thuế.", config=config,
            )
            for row in _records(repository, "retail_context_records") if row.has_tax_authority_code is False
        ]


class _ConstructionDetector(_SectorDetector):
    def rows(self, repository: GraphRepository) -> list[ConstructionContextRecord]:
        return _records(repository, "construction_context_records")

    def make(self, row: ConstructionContextRecord, config: RuleConfig, explanation: str, evidence: dict[str, Any], score: float = 88) -> RiskFinding:
        return _finding(
            rule_id=self.rule_id, risk_type=self.risk_type, score=score, severity=Severity.HIGH,
            companies=[row.seller_tax_id], invoices=[row.invoice_key], evidence=evidence,
            refs=[EvidenceReference(entity_type="ConstructionProject", entity_id=row.project_id), EvidenceReference(entity_type="Invoice", entity_id=row.invoice_key)],
            explanation=explanation, config=config,
        )


class AcceptanceAmountMismatchDetector(_ConstructionDetector):
    rule_id, risk_type = "R201", "ACCEPTANCE_AMOUNT_MISMATCH"
    def detect(self, repository: GraphRepository, config: RuleConfig) -> list[RiskFinding]:
        return [self.make(row, config, "Giá trị đề nghị thanh toán lệch biên bản nghiệm thu.", {"progress_amount": row.progress_amount, "accepted_amount": row.accepted_amount}) for row in self.rows(repository) if row.accepted_amount is not None and abs(row.progress_amount - row.accepted_amount) > config.construction_amount_tolerance]


class InvoiceBeforeAcceptanceDetector(_ConstructionDetector):
    rule_id, risk_type = "R202", "INVOICE_BEFORE_ACCEPTANCE"
    def detect(self, repository: GraphRepository, config: RuleConfig) -> list[RiskFinding]:
        return [self.make(row, config, "Hóa đơn được lập trước ngày nghiệm thu công việc.", {"invoice_date": row.invoice_date, "accepted_date": row.accepted_date}) for row in self.rows(repository) if row.invoice_date and row.accepted_date and row.invoice_date < row.accepted_date]


class DuplicateProgressBillingDetector(_ConstructionDetector):
    rule_id, risk_type = "R203", "DUPLICATE_PROGRESS_BILLING"
    def detect(self, repository: GraphRepository, config: RuleConfig) -> list[RiskFinding]:
        groups: dict[str, list[ConstructionContextRecord]] = defaultdict(list)
        for row in self.rows(repository): groups[row.progress_id].append(row)
        findings = []
        for progress_id, rows in groups.items():
            keys = {row.invoice_key for row in rows}
            if len(keys) > 1:
                first = rows[0]
                findings.append(_finding(rule_id=self.rule_id, risk_type=self.risk_type, score=94, severity=Severity.CRITICAL, companies={row.seller_tax_id for row in rows}, invoices=keys, evidence={"progress_id": progress_id}, refs=[EvidenceReference(entity_type="ProgressPayment", entity_id=progress_id)], explanation="Một đợt thanh toán tiến độ được xuất nhiều hóa đơn.", config=config))
        return findings


class ConstructionOverbillingDetector(_ConstructionDetector):
    rule_id, risk_type = "R204", "CONSTRUCTION_OVERBILLING"
    def detect(self, repository: GraphRepository, config: RuleConfig) -> list[RiskFinding]:
        groups: dict[str, list[ConstructionContextRecord]] = defaultdict(list)
        for row in self.rows(repository):
            if row.acceptance_id: groups[row.acceptance_id].append(row)
        findings = []
        for acceptance_id, rows in groups.items():
            accepted = rows[0].accepted_amount
            billed = sum(row.invoice_amount for row in rows)
            if accepted is not None and billed - accepted > config.construction_amount_tolerance:
                first = rows[0]
                findings.append(self.make(first, config, "Tổng giá trị hóa đơn vượt giá trị đã nghiệm thu.", {"acceptance_id": acceptance_id, "billed_amount": billed, "accepted_amount": accepted}, 96))
        return findings


class MissingAcceptanceDetector(_ConstructionDetector):
    rule_id, risk_type = "R205", "MISSING_ACCEPTANCE"
    def detect(self, repository: GraphRepository, config: RuleConfig) -> list[RiskFinding]:
        return [self.make(row, config, "Thanh toán xây dựng chưa có biên bản nghiệm thu liên kết.", {"progress_id": row.progress_id}, 92) for row in self.rows(repository) if row.acceptance_id is None]


class CrossProjectInvoiceDetector(_ConstructionDetector):
    rule_id, risk_type = "R206", "CROSS_PROJECT_INVOICE"
    def detect(self, repository: GraphRepository, config: RuleConfig) -> list[RiskFinding]:
        groups: dict[str, list[ConstructionContextRecord]] = defaultdict(list)
        for row in self.rows(repository): groups[row.invoice_key].append(row)
        findings = []
        for invoice_key, rows in groups.items():
            projects = {row.project_id for row in rows}
            if len(projects) > 1:
                first = rows[0]
                findings.append(self.make(first, config, "Cùng một hóa đơn được phân bổ cho nhiều dự án xây dựng.", {"project_ids": sorted(projects)}, 97))
        return findings


def sector_detectors() -> tuple[_SectorDetector, ...]:
    return (
        PosDuplicateTimestampDetector(), RetailAmountMismatchDetector(), PosBurstDetector(),
        SharedPosDeviceDetector(), UncodedPosInvoiceDetector(), AcceptanceAmountMismatchDetector(),
        InvoiceBeforeAcceptanceDetector(), DuplicateProgressBillingDetector(),
        ConstructionOverbillingDetector(), MissingAcceptanceDetector(), CrossProjectInvoiceDetector(),
    )
