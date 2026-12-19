from __future__ import annotations

import tempfile
import unittest
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from Tang_1_Data_Ingestion.invoice_parser import parse_einvoice_xml
from Tang_2_Graph_Engine.Task_2B.rules.config import RuleConfig
from Tang_2_Graph_Engine.Task_2B.rules.detectors.circular_invoicing import CircularInvoicingDetector
from Tang_2_Graph_Engine.Task_2B.rules.detectors.duplicate_invoice import DuplicateInvoiceDetector
from Tang_2_Graph_Engine.Task_2B.rules.detectors.shared_bank import SharedBankDetector
from Tang_2_Graph_Engine.Task_2B.rules.detectors.shell_company import ShellCompanyDetector
from Tang_2_Graph_Engine.Task_2B.rules.detectors.split_invoicing import SplitInvoicingDetector
from Tang_2_Graph_Engine.Task_2B.rules.detectors.three_way_matching import ThreeWayMatchingDetector
from Tang_2_Graph_Engine.Task_2B.rules.models import RiskFinding, Severity
from Tang_2_Graph_Engine.Task_2B.rules.repository import (
    B2BInvoice,
    CompanyProfile,
    DuplicateInvoiceCandidate,
    InvoiceItemFingerprint,
    InvoiceRef,
    SharedBankGroup,
    ThreeWayRecord,
    TradeEdge,
)
from Tang_3_Multi_Agent.workflow import InvestigationWorkflow
from Tang_4_Dashboard.tickets import TicketStore


BASE = date(2026, 1, 10)


@dataclass
class MemoryRepository:
    trade_edges_data: list[TradeEdge] = field(default_factory=list)
    shared_bank_groups_data: list[SharedBankGroup] = field(default_factory=list)
    b2b_invoices_data: list[B2BInvoice] = field(default_factory=list)
    company_profiles_data: list[CompanyProfile] = field(default_factory=list)
    duplicate_candidates_data: list[DuplicateInvoiceCandidate] = field(default_factory=list)
    three_way_records_data: list[ThreeWayRecord] = field(default_factory=list)

    def trade_edges(self): return list(self.trade_edges_data)
    def shared_bank_groups(self): return list(self.shared_bank_groups_data)
    def b2b_invoices(self): return list(self.b2b_invoices_data)
    def company_profiles(self): return list(self.company_profiles_data)
    def duplicate_invoice_candidates(self): return list(self.duplicate_candidates_data)
    def three_way_records(self): return list(self.three_way_records_data)
    def blacklist_matches(self): return []


def edge(source: str, target: str, day: int = 0) -> TradeEdge:
    return TradeEdge(source, target, (InvoiceRef(f"{source}-{target}", BASE + timedelta(days=day), 100_000_000_000),))


def profile(tax_id: str, address: str, capital: float = 100_000_000) -> CompanyProfile:
    return CompanyProfile(tax_id, tax_id, address, "Nguyễn Văn A", capital, BASE, True, (), 2, 900_000_000, 1, 100_000_000)


def duplicate(key: str, day: int, swapped: bool = False) -> DuplicateInvoiceCandidate:
    first = InvoiceItemFingerprint(1 if not swapped else 2, "A", "Tư vấn", "gói", 1, 50, 50, "10%")
    second = InvoiceItemFingerprint(2 if not swapped else 1, "B", "Triển khai", "lần", 1, 30, 30, "10%")
    return DuplicateInvoiceCandidate(key, "S", "B", BASE + timedelta(days=day), 80, 8, 88, (second, first) if swapped else (first, second))


class TestReportRemediation(unittest.TestCase):
    def test_xml_repairs_bare_ampersand_and_accepts_total_tag_variant(self):
        xml = """<HDon><DLHDon><TTChung><KHHDon>A</KHHDon><SHDon>1</SHDon><NLap>2026-01-10</NLap></TTChung><NDHDon><NBan><MST>0100000001</MST><Ten>A & B</Ten></NBan><NMua><MST>0100000002</MST></NMua><DSHHDVu><HHDVu><STT>1</STT><THHDVu>Setup & Support</THHDVu><ThTien>100</ThTien></HHDVu></DSHHDVu><TToan><TgTCThue>100</TgTCThue><TgTThue>10</TgTThue><TgTTToan>110</TgTTToan></TToan></NDHDon></DLHDon></HDon>""".encode("utf-8")
        record = parse_einvoice_xml(xml)
        self.assertEqual(record.total_amount, 110)
        self.assertEqual(record.seller.name, "A & B")
        self.assertEqual(record.provenance.normalization_actions, ["ESCAPED_BARE_AMPERSANDS:2"])

    def test_xml_dtd_is_rejected_before_repair(self):
        with self.assertRaisesRegex(ValueError, "DOCTYPE/ENTITY"):
            parse_einvoice_xml(b"<!DOCTYPE x [<!ENTITY e SYSTEM 'file:///x'>]><x>&e;</x>")

    def test_long_single_invoice_cycle_and_temporal_filter(self):
        nodes = [f"C{i}" for i in range(7)]
        coherent = [edge(nodes[i], nodes[(i + 1) % 7]) for i in range(7)]
        self.assertEqual(len(CircularInvoicingDetector().detect(MemoryRepository(trade_edges_data=coherent), RuleConfig())), 1)
        incoherent = coherent[:-1] + [edge(nodes[-1], nodes[0], 365)]
        self.assertEqual(CircularInvoicingDetector().detect(MemoryRepository(trade_edges_data=incoherent), RuleConfig()), [])

    def test_public_payment_accounts_are_whitelisted(self):
        groups = [
            SharedBankGroup("711100001", "Kho bạc Nhà nước", ("A", "B", "C")),
            SharedBankGroup("VNPAY_GATEWAY", "Cổng thu hộ", ("A", "B", "C")),
        ]
        self.assertEqual(SharedBankDetector().detect(MemoryRepository(shared_bank_groups_data=groups), RuleConfig()), [])

    def test_split_rule_uses_vat_inclusive_total_and_extended_window(self):
        invoices = [B2BInvoice(f"I{i}", "S", "B", BASE + timedelta(days=day), 22_000_001, None) for i, day in enumerate((0, 4, 8))]
        findings = SplitInvoicingDetector().detect(MemoryRepository(b2b_invoices_data=invoices), RuleConfig())
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].evidence["total_amount_including_tax"], 66_000_003)

    def test_address_variants_cluster(self):
        profiles = [
            profile("A", "Số 10 Phạm Hùng, Q. Cầu Giấy, Hà Nội"),
            profile("B", "Số 10 Phạm Hùng, Quận Cầu Giấy, Hà Nội"),
            profile("C", "Tầng 2, số 10 Phạm Hùng, District Cầu Giấy, Hà Nội"),
        ]
        self.assertEqual(len(ShellCompanyDetector().detect(MemoryRepository(company_profiles_data=profiles), RuleConfig())), 1)

    def test_duplicate_is_order_independent_and_date_tolerant(self):
        findings = DuplicateInvoiceDetector().detect(
            MemoryRepository(duplicate_candidates_data=[duplicate("A", 0), duplicate("B", 1, True)]),
            RuleConfig(),
        )
        self.assertEqual(len(findings), 1)

    def test_partial_delivery_is_not_a_mismatch(self):
        record = ThreeWayRecord("INV-1", 400, "S", "B", "PO-1", 1000, "GR-1", 400)
        self.assertEqual(ThreeWayMatchingDetector().detect(MemoryRepository(three_way_records_data=[record]), RuleConfig()), [])

    def test_multi_agent_workflow_and_ticket_audit(self):
        finding = RiskFinding(rule_id="R001", risk_type="CIRCULAR_INVOICING", severity=Severity.HIGH, risk_score=80, companies=["A", "B", "C"], explanation="cycle")
        repo = MemoryRepository(trade_edges_data=[edge("A", "B"), edge("B", "C"), edge("C", "A")])
        state = InvestigationWorkflow(repo).run([finding])
        self.assertEqual(len(state["assessments"]), 1)
        with tempfile.TemporaryDirectory() as directory:
            store = TicketStore(Path(directory) / "tickets.json")
            tickets = store.upsert_from_assessments(state["assessments"])
            changed = store.transition(tickets[0].ticket_id, "INVESTIGATING", "auditor")
            self.assertEqual(changed.status, "INVESTIGATING")
            self.assertEqual(changed.events[-1].actor, "auditor")


if __name__ == "__main__":
    unittest.main()
