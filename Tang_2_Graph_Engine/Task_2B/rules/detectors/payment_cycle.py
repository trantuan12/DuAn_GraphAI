"""Detect invoice cycles with linked payment records; flag them for review."""

from __future__ import annotations

from collections import defaultdict
from datetime import timedelta
from typing import Any

from ..config import RuleConfig
from ..models import EvidencePath, EvidenceReference, RiskFinding, Severity
from ..repository import GraphRepository, InvoiceRef, PaymentRecord, TradeEdge


def _canonical_cycle(nodes: list[str]) -> tuple[str, ...]:
    """Canonicalize directed rotations while preserving edge direction."""
    rotations = [tuple(nodes[index:] + nodes[:index]) for index in range(len(nodes))]
    return min(rotations)


def _records(repository: GraphRepository, method: str) -> list[Any]:
    reader = getattr(repository, method, None)
    return list(reader()) if callable(reader) else []


class PaymentCycleDetector:
    """
    R008: Phát hiện chu trình hóa đơn có bản ghi thanh toán trên mỗi chặng.

    - Bản ghi thanh toán chưa chứng minh nguồn tiền, quyền sở hữu tài khoản,
      đối soát ngân hàng hoặc cùng một khoản tiền thực sự quay vòng.
    - Thiếu thanh toán là thiếu bằng chứng (missing evidence), không suy diễn dòng tiền.
    - Finding lưu trữ chi tiết typed EvidenceReference và EvidencePath đa bước.
    """

    rule_id = "R008"
    risk_type = "PAYMENT_SUPPORTED_CYCLE"

    def detect(self, repository: GraphRepository, config: RuleConfig) -> list[RiskFinding]:
        qualified: dict[tuple[str, str], TradeEdge] = {}
        adjacency: dict[str, set[str]] = defaultdict(set)

        for edge in repository.trade_edges():
            repeated = edge.invoice_count >= config.cycle_min_invoices_per_edge
            material_single = (
                edge.invoice_count == 1
                and edge.total_amount >= config.cycle_single_invoice_min_amount
            )
            if not repeated and not material_single:
                continue
            qualified[(edge.seller_tax_id, edge.buyer_tax_id)] = edge
            adjacency[edge.seller_tax_id].add(edge.buyer_tax_id)

        # 1. Tìm chu trình hóa đơn ứng viên
        cycles: set[tuple[str, ...]] = set()
        for start in sorted(adjacency):
            self._dfs(start, start, [start], adjacency, config, cycles)

        if not cycles:
            return []

        # 2. Đọc và lập chỉ mục dữ liệu thanh toán
        payments: list[PaymentRecord] = _records(repository, "payment_records")
        payments_by_edge: dict[tuple[str, str], list[PaymentRecord]] = defaultdict(list)

        for p in payments:
            if not p.from_account or not p.to_account or p.amount <= 0 or not p.payment_date:
                continue
            # Giao dịch thương mại: seller bán cho buyer; payment: buyer chuyển tiền cho seller
            edge_key = (p.seller_tax_id, p.buyer_tax_id)
            payments_by_edge[edge_key].append(p)

        findings: list[RiskFinding] = []

        # 3. Kiểm tra từng chu trình xem có dòng tiền quay vòng tương ứng không
        for cycle in sorted(cycles):
            cycle_len = len(cycle)
            cycle_edges: list[TradeEdge] = [
                qualified[(cycle[i], cycle[(i + 1) % cycle_len])]
                for i in range(cycle_len)
            ]

            # A witness is one linked invoice/payment pair per edge, all within one window.
            candidates: list[list[tuple[PaymentRecord, InvoiceRef]]] = []
            for edge in cycle_edges:
                invoices = {inv.invoice_key: inv for inv in edge.invoices if inv.issue_date}
                matches = [
                    (payment, invoices[payment.invoice_key])
                    for payment in payments_by_edge.get((edge.seller_tax_id, edge.buyer_tax_id), [])
                    if payment.invoice_key in invoices
                ]
                candidates.append(sorted(matches, key=lambda pair: (
                    pair[0].payment_date, pair[0].payment_id, pair[0].invoice_key,
                    pair[0].transaction_key,
                )))
            if any(not matches for matches in candidates):
                continue

            # The earliest date of any valid selection must be one candidate boundary.
            starts = sorted({min(payment.payment_date, invoice.issue_date)
                             for matches in candidates for payment, invoice in matches})
            for start in starts:
                end = start + timedelta(days=config.cycle_temporal_window_days)
                selection = [next(((payment, invoice) for payment, invoice in matches
                                   if start <= payment.payment_date <= end
                                   and start <= invoice.issue_date <= end), None)
                             for matches in candidates]
                if all(pair is not None for pair in selection):
                    break
            else:
                continue

            edge_witness_payments = [payment for payment, _ in selection]
            edge_witness_invoices = [invoice.invoice_key for _, invoice in selection]
            all_dates = [value for payment, invoice in selection
                         for value in (payment.payment_date, invoice.issue_date)]
            date_from, date_to = min(all_dates), max(all_dates)
            window_days = (date_to - date_from).days

            # 5. Xây dựng Subgraph Bằng chứng Kiểm toán (Audit Evidence Subgraph)
            witness_companies = list(cycle)
            witness_invoices = sorted({inv for inv in edge_witness_invoices if inv})
            witness_payment_ids = sorted({p.payment_id for p in edge_witness_payments})
            witness_accounts = sorted({
                acc for p in edge_witness_payments for acc in (p.from_account, p.to_account) if acc
            })

            total_invoiced = sum(invoice.total_amount for _, invoice in selection)
            total_settled = sum(p.amount for p in edge_witness_payments)

            # Evidence references
            refs: list[EvidenceReference] = []
            for company_id in witness_companies:
                refs.append(EvidenceReference(
                    entity_type="Company",
                    entity_id=company_id,
                    role="PARTICIPATING_COMPANY",
                    properties={},
                ))
            for inv_key in witness_invoices:
                refs.append(EvidenceReference(
                    entity_type="Invoice",
                    entity_id=inv_key,
                    role="CYCLE_INVOICE",
                    properties={},
                ))
            for p in edge_witness_payments:
                refs.append(EvidenceReference(
                    entity_type="Payment",
                    entity_id=p.payment_id,
                    role="SETTLEMENT_PAYMENT",
                    properties={
                        "amount": p.amount,
                        "currency": p.currency,
                        "date": p.payment_date.isoformat() if p.payment_date else None,
                        "reference": p.reference,
                        "from_account": p.from_account,
                        "to_account": p.to_account,
                    },
                ))
                refs.append(EvidenceReference(
                    entity_type="CommercialTransaction",
                    entity_id=p.transaction_key,
                    role="COMMERCIAL_TRANSACTION",
                    properties={},
                ))
            for acct in witness_accounts:
                refs.append(EvidenceReference(
                    entity_type="BankAccount",
                    entity_id=acct,
                    role="SETTLEMENT_ACCOUNT",
                    properties={},
                ))

            # Evidence paths mô tả từng chặng thanh toán khép kín
            evidence_paths: list[EvidencePath] = []
            for i, p in enumerate(edge_witness_payments):
                seller = cycle[i]
                buyer = cycle[(i + 1) % cycle_len]
                path_nodes = [
                    EvidenceReference(entity_type="BankAccount", entity_id=str(p.from_account), role="SOURCE_ACCOUNT"),
                    EvidenceReference(entity_type="Payment", entity_id=p.payment_id, role="SETTLEMENT_PAYMENT"),
                    EvidenceReference(entity_type="CommercialTransaction", entity_id=p.transaction_key, role="COMMERCIAL_TRANSACTION"),
                    EvidenceReference(entity_type="Invoice", entity_id=p.invoice_key, role="SETTLED_INVOICE"),
                    EvidenceReference(entity_type="Company", entity_id=buyer, role="INVOICE_BUYER"),
                ]
                evidence_paths.append(EvidencePath(
                    nodes=path_nodes,
                    relationships=["FROM_ACCOUNT", "SETTLES", "DOCUMENTED_BY", "RECEIVED_BY"],
                    description=(
                        f"Chặng {seller} → {buyer}: Hóa đơn {p.invoice_key} liên kết bản ghi "
                        f"thanh toán {p.payment_id} ({p.amount:,.0f} {p.currency}); "
                        "FROM_ACCOUNT đi ngược chiều từ tài khoản nguồn tới Payment."
                    ),
                ))

            score = max(90.0, 99.0 - (cycle_len - 3) * 2.0)
            finding = RiskFinding(
                rule_id=self.rule_id,
                risk_type=self.risk_type,
                severity=Severity.CRITICAL,
                risk_score=score,
                companies=witness_companies,
                invoices=witness_invoices,
                evidence={
                    "cycle_order": list(cycle) + [cycle[0]],
                    "cycle_length": cycle_len,
                    "total_invoiced_value": total_invoiced,
                    "total_settled_amount": total_settled,
                    "payment_ids": witness_payment_ids,
                    "bank_accounts": witness_accounts,
                    "temporal_window_days": window_days,
                    "date_from": date_from.isoformat(),
                    "date_to": date_to.isoformat(),
                    "payment_records_complete": True,
                    "payment_flow_confirmed": False,
                    "account_ownership_verified": False,
                    "audit_status": "REQUIRES_REVIEW",
                },
                evidence_references=refs,
                evidence_paths=evidence_paths,
                explanation=(
                    f"Chu trình hóa đơn có bản ghi thanh toán liên kết qua {cycle_len} bên, cần kiểm tra nguồn tiền: "
                    + " → ".join(list(cycle) + [cycle[0]])
                ),
                parameters_version=config.parameters_version,
            )
            findings.append(finding)

        return findings

    @staticmethod
    def _dfs(
        start: str,
        current: str,
        path: list[str],
        adjacency: dict[str, set[str]],
        config: RuleConfig,
        cycles: set[tuple[str, ...]],
    ) -> None:
        for neighbour in sorted(adjacency.get(current, set())):
            if neighbour == start:
                if len(path) >= config.cycle_min_length:
                    cycles.add(_canonical_cycle(path))
                continue
            if neighbour in path or len(path) >= config.cycle_max_length:
                continue
            PaymentCycleDetector._dfs(
                start,
                neighbour,
                path + [neighbour],
                adjacency,
                config,
                cycles,
            )
