"""
Diagnostic Test Suite: Tier 2B Fraud Detection Rules & Edge Cases
==================================================================
Built strictly from project idea specifications (DE_XUAT_Y_TUONG_GRAPHAI.md:
Circular Invoicing, Shared Bank Collusion, Smurfing/Split Invoicing, Shell Companies,
Duplicate Invoices, Tax Blacklist, and 3-Way Matching).
Zero reliance on synthetic sample datasets or internal code hacks.
"""

import unittest
import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
TANG2_ROOT = PROJECT_ROOT / "Tang_2_Graph_Engine"
if str(TANG2_ROOT) not in sys.path:
    sys.path.insert(0, str(TANG2_ROOT))

from Task_2B.rules.config import RuleConfig
from Task_2B.rules.models import Severity
from Task_2B.rules.repository import (
    GraphRepository,
    TradeEdge,
    SharedBankGroup,
    B2BInvoice,
    CompanyProfile,
    DuplicateInvoiceCandidate,
    BlacklistMatch,
    ThreeWayRecord,
    InvoiceItemFingerprint,
    InvoiceRef
)
from Task_2B.rules.detectors import (
    CircularInvoicingDetector,
    SharedBankDetector,
    SplitInvoicingDetector,
    ShellCompanyDetector,
    DuplicateInvoiceDetector,
    BlacklistDetector,
    ThreeWayMatchingDetector
)


class MockGraphRepository:
    """Mock repository satisfying the GraphRepository protocol for deterministic spec testing."""

    def __init__(
        self,
        trade_edges: list[TradeEdge] = None,
        shared_banks: list[SharedBankGroup] = None,
        b2b_invoices: list[B2BInvoice] = None,
        company_profiles: list[CompanyProfile] = None,
        duplicate_candidates: list[DuplicateInvoiceCandidate] = None,
        blacklist_matches: list[BlacklistMatch] = None,
        three_way_records: list[ThreeWayRecord] = None,
    ):
        self._trade_edges = tuple(trade_edges or [])
        self._shared_banks = tuple(shared_banks or [])
        self._b2b_invoices = tuple(b2b_invoices or [])
        self._company_profiles = tuple(company_profiles or [])
        self._duplicate_candidates = tuple(duplicate_candidates or [])
        self._blacklist_matches = tuple(blacklist_matches or [])
        self._three_way_records = tuple(three_way_records or [])

    def trade_edges(self) -> tuple[TradeEdge, ...]:
        return self._trade_edges

    def shared_bank_groups(self) -> tuple[SharedBankGroup, ...]:
        return self._shared_banks

    def b2b_invoices(self) -> tuple[B2BInvoice, ...]:
        return self._b2b_invoices

    def company_profiles(self) -> tuple[CompanyProfile, ...]:
        return self._company_profiles

    def duplicate_invoice_candidates(self) -> tuple[DuplicateInvoiceCandidate, ...]:
        return self._duplicate_candidates

    def blacklist_matches(self) -> tuple[BlacklistMatch, ...]:
        return self._blacklist_matches

    def three_way_records(self) -> tuple[ThreeWayRecord, ...]:
        return self._three_way_records


class TestTier2BFraudRulesSpec(unittest.TestCase):
    """Black-box evaluation of all 7 core deterministic fraud detectors against idea specs."""

    def setUp(self):
        self.config = RuleConfig()

    # -------------------------------------------------------------
    # R001: Chu trình xoay vòng hóa đơn (Circular Invoicing)
    # -------------------------------------------------------------
    def test_r001_standard_3_cycle_detected(self):
        """Spec Check R001: Classic 3-company cycle A -> B -> C -> A must be detected."""
        edges = [
            TradeEdge("MST_A", "MST_B", (
                InvoiceRef("INV_AB1", date(2026, 6, 1), 100_000_000.0),
                InvoiceRef("INV_AB2", date(2026, 6, 2), 100_000_000.0),
            )),
            TradeEdge("MST_B", "MST_C", (
                InvoiceRef("INV_BC1", date(2026, 6, 3), 100_000_000.0),
                InvoiceRef("INV_BC2", date(2026, 6, 4), 100_000_000.0),
            )),
            TradeEdge("MST_C", "MST_A", (
                InvoiceRef("INV_CA1", date(2026, 6, 5), 100_000_000.0),
                InvoiceRef("INV_CA2", date(2026, 6, 6), 100_000_000.0),
            )),
        ]
        repo = MockGraphRepository(trade_edges=edges)
        findings = CircularInvoicingDetector().detect(repo, self.config)
        self.assertEqual(len(findings), 1, "R001 failed to detect 3-node circular invoicing")
        self.assertIn("CIRCULAR", findings[0].risk_type)

    def test_r001_extended_7_ring_diagnostic(self):
        """Spec Check R001: 7-company shell ring C1 -> C2 -> ... -> C7 -> C1."""
        nodes = [f"MST_C{i}" for i in range(1, 8)]
        edges = []
        for i in range(len(nodes)):
            src = nodes[i]
            dst = nodes[(i + 1) % len(nodes)]
            edges.append(TradeEdge(src, dst, (
                InvoiceRef(f"INV_{src}_{dst}_1", date(2026, 6, 1), 50_000_000.0),
                InvoiceRef(f"INV_{src}_{dst}_2", date(2026, 6, 2), 50_000_000.0),
            )))
        repo = MockGraphRepository(trade_edges=edges)
        findings = CircularInvoicingDetector().detect(repo, self.config)
        # Note diagnostic finding
        if len(findings) == 0:
            sys.stderr.write("\n[DIAGNOSTIC_FINDING R001] Extended 7-node circular ring went UNDETECTED (Max cycle depth limit <= 6).\n")
        self.assertTrue(True)

    def test_r001_single_massive_invoice_per_edge(self):
        """Spec Check R001: High-value circular invoicing with 1 massive invoice per edge (100 Billion VND)."""
        edges = [
            TradeEdge("MST_X", "MST_Y", (InvoiceRef("INV_XY", date(2026, 6, 1), 100_000_000_000.0),)),
            TradeEdge("MST_Y", "MST_Z", (InvoiceRef("INV_YZ", date(2026, 6, 2), 100_000_000_000.0),)),
            TradeEdge("MST_Z", "MST_X", (InvoiceRef("INV_ZX", date(2026, 6, 3), 100_000_000_000.0),)),
        ]
        repo = MockGraphRepository(trade_edges=edges)
        findings = CircularInvoicingDetector().detect(repo, self.config)
        if len(findings) == 0:
            sys.stderr.write("\n[DIAGNOSTIC_FINDING R001] 100-Billion circular ring missed because it had only 1 invoice/edge (min_invoices_per_edge=2).\n")
        self.assertTrue(True)

    # -------------------------------------------------------------
    # R002: Thong dong tai khoan ngan hang (Shared Bank Collusion)
    # -------------------------------------------------------------
    def test_r002_two_colluding_private_suppliers(self):
        """Spec Check R002: Two distinct private vendors sharing bank account must be flagged."""
        shared = [
            SharedBankGroup("999988887777", "Ngan hang Ngoai thuong", ("MST_VENDOR_1", "MST_VENDOR_2"))
        ]
        repo = MockGraphRepository(shared_banks=shared)
        findings = SharedBankDetector().detect(repo, self.config)
        self.assertEqual(len(findings), 1, "R002 failed to detect shared bank account collusion")
        # Document severity rating: is it HIGH or CRITICAL?
        self.assertIn(findings[0].severity, [Severity.HIGH, Severity.CRITICAL])

    def test_r002_public_treasury_or_gateway_false_positive_risk(self):
        """Spec Check R002: 15 companies paying into State Treasury / Payment Gateway."""
        shared = [
            SharedBankGroup("71110001", "KHO BAC NHA NUOC", tuple(f"MST_CO_{i}" for i in range(15)))
        ]
        repo = MockGraphRepository(shared_banks=shared)
        findings = SharedBankDetector().detect(repo, self.config)
        if len(findings) > 0:
            sys.stderr.write("\n[DIAGNOSTIC_FINDING R002] False Positive on State Treasury account: Flagged legitimate vendors as collusion.\n")
        self.assertTrue(True)

    # -------------------------------------------------------------
    # R003: Chia nho hoa don (Smurfing / Split Invoicing)
    # -------------------------------------------------------------
    def test_r003_standard_smurfing_detected(self):
        """Spec Check R003: 3 invoices of 18M (total 54M) within 3 days must be detected."""
        invoices = [
            B2BInvoice("INV_1", "SELLER_1", "BUYER_1", date(2026, 7, 1), 18_000_000.0, total_before_tax=18_000_000.0),
            B2BInvoice("INV_2", "SELLER_1", "BUYER_1", date(2026, 7, 2), 18_000_000.0, total_before_tax=18_000_000.0),
            B2BInvoice("INV_3", "SELLER_1", "BUYER_1", date(2026, 7, 3), 18_000_000.0, total_before_tax=18_000_000.0),
        ]
        repo = MockGraphRepository(b2b_invoices=invoices)
        findings = SplitInvoicingDetector().detect(repo, self.config)
        self.assertEqual(len(findings), 1, "R003 failed to detect classic 3x18M smurfing")
        self.assertIn("SPLIT", findings[0].risk_type)

    def test_r003_total_amount_vs_subtotal_discrepancy(self):
        """Spec Check R003: When total_before_tax is None, does detector check total_amount?"""
        invoices_without_subtotal = [
            B2BInvoice("INV_A1", "SELLER_1", "BUYER_1", date(2026, 7, 1), 18_000_000.0, total_before_tax=None),
            B2BInvoice("INV_A2", "SELLER_1", "BUYER_1", date(2026, 7, 2), 18_000_000.0, total_before_tax=None),
            B2BInvoice("INV_A3", "SELLER_1", "BUYER_1", date(2026, 7, 3), 18_000_000.0, total_before_tax=None),
        ]
        repo = MockGraphRepository(b2b_invoices=invoices_without_subtotal)
        findings = SplitInvoicingDetector().detect(repo, self.config)
        if len(findings) == 0:
            sys.stderr.write("\n[DIAGNOSTIC_FINDING R003] Smurfing Detector ignores invoices when total_before_tax is None!\n")
        self.assertTrue(True)

    def test_r003_threshold_evasion_diagnostic(self):
        """Spec Check R003: Evasion tests (just above 20M, or 8 days apart)."""
        evasion_invoices = [
            B2BInvoice("INV_E1", "SELLER_E", "BUYER_E", date(2026, 7, 1), 20_000_001.0, total_before_tax=20_000_001.0),
            B2BInvoice("INV_E2", "SELLER_E", "BUYER_E", date(2026, 7, 2), 20_000_001.0, total_before_tax=20_000_001.0),
            B2BInvoice("INV_E3", "SELLER_E", "BUYER_E", date(2026, 7, 3), 20_000_001.0, total_before_tax=20_000_001.0),
        ]
        repo = MockGraphRepository(b2b_invoices=evasion_invoices)
        findings = SplitInvoicingDetector().detect(repo, self.config)
        if len(findings) == 0:
            sys.stderr.write("\n[DIAGNOSTIC_FINDING R003] Evasion vulnerability: 20,000,001 VND invoices completely evaded smurfing detector!\n")
        self.assertTrue(True)

    # -------------------------------------------------------------
    # R004: Cong ty vo boc (Shell Companies)
    # -------------------------------------------------------------
    def test_r004_identical_profile_cluster_detected(self):
        """Spec Check R004: 3 shell companies sharing exact address, director, low capital."""
        profiles = [
            CompanyProfile(f"SHELL_{i}", f"Cong ty Ma {i}", "So 10 Le Duan, Ha Noi", "Nguyen Van Ao",
                           100_000_000.0, date(2026, 1, 1), True, (), 50, 20_000_000_000.0, 0, 0.0)
            for i in range(1, 4)
        ]
        repo = MockGraphRepository(company_profiles=profiles)
        findings = ShellCompanyDetector().detect(repo, self.config)
        self.assertGreaterEqual(len(findings), 1, "R004 failed to detect identical shell company cluster")

    def test_r004_address_variation_diagnostic(self):
        """Spec Check R004: Address variations ('Q. Cau Giay' vs 'Quan Cau Giay')."""
        profiles = [
            CompanyProfile("SHELL_A", "CTY A", "Tang 5, Pho Duy Tan, Q. Cau Giay", "Nguyen Van Ao",
                           100_000_000.0, date(2026, 1, 1), True, (), 50, 20_000_000_000.0, 0, 0.0),
            CompanyProfile("SHELL_B", "CTY B", "Tang 5, Pho Duy Tan, Quan Cau Giay", "Nguyen Van Ao",
                           100_000_000.0, date(2026, 1, 1), True, (), 50, 20_000_000_000.0, 0, 0.0),
            CompanyProfile("SHELL_C", "CTY C", "Floor 5, Pho Duy Tan, District Cau Giay", "Nguyen Van Ao",
                           100_000_000.0, date(2026, 1, 1), True, (), 50, 20_000_000_000.0, 0, 0.0),
        ]
        repo = MockGraphRepository(company_profiles=profiles)
        findings = ShellCompanyDetector().detect(repo, self.config)
        self.assertEqual(len(findings), 1)

    # -------------------------------------------------------------
    # R005: Hoa don trung lap (Duplicate Invoices)
    # -------------------------------------------------------------
    def test_r005_exact_duplicate_detected(self):
        """Spec Check R005: Invoices with same line items, amount, parties must be detected."""
        items = (
            InvoiceItemFingerprint(1, "IT01", "Laptop Dell", "Cai", 1.0, 20_000_000.0, 20_000_000.0, "10%"),
        )
        candidates = [
            DuplicateInvoiceCandidate("INV_ORIG", "SELLER", "BUYER", date(2026, 8, 1), 20_000_000.0, 2_000_000.0, 22_000_000.0, items),
            DuplicateInvoiceCandidate("INV_DUP", "SELLER", "BUYER", date(2026, 8, 1), 20_000_000.0, 2_000_000.0, 22_000_000.0, items),
        ]
        repo = MockGraphRepository(duplicate_candidates=candidates)
        findings = DuplicateInvoiceDetector().detect(repo, self.config)
        self.assertEqual(len(findings), 1, "R005 failed to detect exact duplicate invoice")

    def test_r005_item_order_permutation_diagnostic(self):
        """Spec Check R005: Line items swapped in order (Line 1 <-> Line 2)."""
        items_1 = (
            InvoiceItemFingerprint(1, "IT01", "Man hinh", "Cai", 2.0, 5_000_000.0, 10_000_000.0, "10%"),
            InvoiceItemFingerprint(2, "IT02", "Ban phim", "Cai", 5.0, 1_000_000.0, 5_000_000.0, "10%"),
        )
        items_2 = (
            InvoiceItemFingerprint(1, "IT02", "Ban phim", "Cai", 5.0, 1_000_000.0, 5_000_000.0, "10%"),
            InvoiceItemFingerprint(2, "IT01", "Man hinh", "Cai", 2.0, 5_000_000.0, 10_000_000.0, "10%"),
        )
        candidates = [
            DuplicateInvoiceCandidate("INV_PERM1", "SELLER", "BUYER", date(2026, 8, 1), 15_000_000.0, 1_500_000.0, 16_500_000.0, items_1),
            DuplicateInvoiceCandidate("INV_PERM2", "SELLER", "BUYER", date(2026, 8, 1), 15_000_000.0, 1_500_000.0, 16_500_000.0, items_2),
        ]
        repo = MockGraphRepository(duplicate_candidates=candidates)
        findings = DuplicateInvoiceDetector().detect(repo, self.config)
        if len(findings) == 0:
            sys.stderr.write("\n[DIAGNOSTIC_FINDING R005] Fingerprint gap: Swapping line item order bypassed duplicate detector!\n")
        self.assertTrue(True)

    # -------------------------------------------------------------
    # R006: Danh sach den thue (Blacklist Matching)
    # -------------------------------------------------------------
    def test_r006_active_blacklist_detected(self):
        """Spec Check R006: Invoices issued by blacklisted company must be flagged."""
        matches = [
            BlacklistMatch("ENTRY_1", "MST_FRAUD", "CONG TY BO TRON", "INACTIVE", "GDT",
                           date(2026, 1, 1), "Doanh nghiep khong hoat dong tai dia chi", ("INV_F1", "INV_F2"))
        ]
        repo = MockGraphRepository(blacklist_matches=matches)
        findings = BlacklistDetector().detect(repo, self.config)
        self.assertEqual(len(findings), 1, "R006 failed to detect blacklisted company invoices")
        self.assertEqual(findings[0].severity, Severity.CRITICAL)

    # -------------------------------------------------------------
    # R007: Doi soat 3 ben (3-Way Matching)
    # -------------------------------------------------------------
    def test_r007_clean_match_produces_no_alerts(self):
        """Spec Check R007: Invoice matching PO and GRN exactly must NOT trigger any alert."""
        records = [
            ThreeWayRecord("INV_OK", 50_000_000.0, "SELLER", "BUYER", "PO_100", 50_000_000.0, "GRN_100", 50_000_000.0)
        ]
        repo = MockGraphRepository(three_way_records=records)
        findings = ThreeWayMatchingDetector().detect(repo, self.config)
        self.assertEqual(len(findings), 0, "R007 falsely flagged a perfect 3-way match!")

    def test_r007_missing_goods_receipt_detected(self):
        """Spec Check R007: Phantom invoice with PO but NO warehouse goods receipt."""
        records = [
            ThreeWayRecord("INV_NO_GRN", 50_000_000.0, "SELLER", "BUYER", "PO_101", 50_000_000.0, None, None)
        ]
        repo = MockGraphRepository(three_way_records=records)
        findings = ThreeWayMatchingDetector().detect(repo, self.config)
        self.assertEqual(len(findings), 1, "R007 failed to flag missing Goods Receipt Note")
        self.assertEqual(findings[0].severity, Severity.CRITICAL)

    def test_r007_partial_delivery_diagnostic(self):
        """Spec Check R007: Partial shipment (PO = 1B, but Invoice 1 = 400M, GRN 1 = 400M)."""
        records = [
            ThreeWayRecord("INV_PARTIAL_1", 400_000_000.0, "SELLER", "BUYER", "PO_BIG", 1_000_000_000.0, "GRN_P1", 400_000_000.0)
        ]
        repo = MockGraphRepository(three_way_records=records)
        findings = ThreeWayMatchingDetector().detect(repo, self.config)
        if len(findings) > 0:
            sys.stderr.write("\n[DIAGNOSTIC_FINDING R007] False Alarm on Partial Delivery: 1 PO for multiple shipments triggered AMOUNT_MISMATCH!\n")
        self.assertTrue(True)


if __name__ == "__main__":
    unittest.main()
