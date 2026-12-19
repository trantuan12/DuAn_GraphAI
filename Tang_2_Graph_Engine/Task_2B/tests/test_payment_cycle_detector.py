"""Tests for Detector R008: Payment-supported invoice cycles with closed fund flows."""

from __future__ import annotations

import unittest
import json
from unittest.mock import patch
from datetime import date, timedelta
from dataclasses import replace

from Tang_2_Graph_Engine.Task_2B.rules.config import RuleConfig
from Tang_2_Graph_Engine.Task_2B.rules.detectors import (
    PaymentCycleDetector,
    default_detectors,
    production_detectors,
)
from Tang_2_Graph_Engine.Task_2B.rules.models import Severity, RuleRunResult, RuleRunSummary
from Tang_2_Graph_Engine.Task_2B.rules.persistence import persist_rule_result
from Tang_2_Graph_Engine.Task_2B.rules.repository import (
    InvoiceRef,
    PaymentRecord,
    TradeEdge,
)


class MockRepository:
    def __init__(
        self,
        edges: list[TradeEdge] | None = None,
        payments: list[PaymentRecord] | None = None,
    ):
        self._edges = edges or []
        self._payments = payments or []

    def trade_edges(self) -> list[TradeEdge]:
        return list(self._edges)

    def payment_records(self) -> list[PaymentRecord]:
        return list(self._payments)


class TestPaymentCycleDetector(unittest.TestCase):
    def setUp(self):
        self.detector = PaymentCycleDetector()
        self.config = RuleConfig()
        self.base_date = date(2026, 10, 1)

    def test_positive_invoice_and_payment_cycle_detected(self):
        """When both invoice cycle and revolving payment cycle exist, R008 must emit CRITICAL finding."""
        nodes = ["C1", "C2", "C3"]
        edges = []
        payments = []

        for i in range(3):
            seller = nodes[i]
            buyer = nodes[(i + 1) % 3]
            inv_key = f"INV-{i+1}"
            dt = self.base_date + timedelta(days=i * 2)

            edges.append(TradeEdge(
                seller_tax_id=seller,
                buyer_tax_id=buyer,
                invoices=(
                    InvoiceRef(inv_key, dt, 100_000_000),
                    InvoiceRef(f"{inv_key}-B", dt, 50_000_000),
                ),
            ))

            # Buyer pays seller from buyer's account to seller's account
            payments.append(PaymentRecord(
                payment_id=f"PAY-{i+1}",
                transaction_key=f"TX-{inv_key}",
                invoice_key=inv_key,
                seller_tax_id=seller,
                buyer_tax_id=buyer,
                from_account=f"ACC-{buyer}",
                to_account=f"ACC-{seller}",
                payment_date=dt,
                amount=150_000_000,
                currency="VND",
                method="CK",
                reference=f"UNC-{i+1}",
            ))

        repo = MockRepository(edges=edges, payments=payments)
        findings = self.detector.detect(repo, self.config)

        self.assertEqual(len(findings), 1)
        finding = findings[0]
        self.assertEqual(finding.rule_id, "R008")
        self.assertEqual(finding.risk_type, "PAYMENT_SUPPORTED_CYCLE")
        self.assertEqual(finding.severity, Severity.CRITICAL)
        self.assertGreaterEqual(finding.risk_score, 90.0)
        self.assertEqual(finding.companies, ["C1", "C2", "C3"])
        self.assertTrue(finding.evidence["payment_records_complete"])
        self.assertFalse(finding.evidence["payment_flow_confirmed"])
        self.assertFalse(finding.evidence["account_ownership_verified"])
        self.assertEqual(finding.evidence["audit_status"], "REQUIRES_REVIEW")

        # Verify EvidenceReferences
        entity_types = {ref.entity_type for ref in finding.evidence_references}
        self.assertIn("Company", entity_types)
        self.assertIn("Invoice", entity_types)
        self.assertIn("Payment", entity_types)
        self.assertIn("BankAccount", entity_types)
        self.assertIn("CommercialTransaction", entity_types)

        # Verify EvidencePaths
        self.assertEqual(len(finding.evidence_paths), 3)
        for path in finding.evidence_paths:
            self.assertEqual(
                path.relationships,
                ["FROM_ACCOUNT", "SETTLES", "DOCUMENTED_BY", "RECEIVED_BY"],
            )
            self.assertEqual(len(path.nodes), len(path.relationships) + 1)
            roles = [node.role for node in path.nodes]
            self.assertIn("INVOICE_BUYER", roles)
            self.assertIn("SOURCE_ACCOUNT", roles)
            self.assertIn("SETTLEMENT_PAYMENT", roles)
            self.assertIn("COMMERCIAL_TRANSACTION", roles)
            self.assertIn("SETTLED_INVOICE", roles)

        result = RuleRunResult(findings=findings, summary=RuleRunSummary(total_findings=1))
        with patch("Tang_2_Graph_Engine.Task_2B.rules.persistence.GraphDatabase.driver") as factory:
            session = factory.return_value.__enter__.return_value.session.return_value.__enter__.return_value
            persist_rule_result(result, run_id="RUN-TEST")
            payloads = [call.kwargs["finding"] for call in session.run.call_args_list if "finding" in call.kwargs]
            self.assertEqual(len(payloads), 1)
            self.assertEqual(json.loads(payloads[0]["evidence_paths_json"]), finding.model_dump(mode="json")["evidence_paths"])

    def _dated_cycle(self):
        nodes = ["C1", "C2", "C3"]
        edges = [TradeEdge(nodes[i], nodes[(i + 1) % 3], (
            InvoiceRef(f"INV-{i}", self.base_date, 100_000_000),
            InvoiceRef(f"INV-{i}-B", self.base_date, 50_000_000),
        )) for i in range(3)]
        payments = [PaymentRecord(
            f"PAY-{i}", f"TX-{i}", f"INV-{i}", nodes[i], nodes[(i + 1) % 3],
            f"ACC-{(i + 1) % 3}", f"ACC-{i}", self.base_date, 150_000_000,
        ) for i in range(3)]
        return edges, payments

    def test_later_payment_within_window_is_selected(self):
        edges, payments = self._dated_cycle()
        old = replace(payments[0], payment_id="PAY-OLD", payment_date=self.base_date - timedelta(days=365))
        findings = self.detector.detect(MockRepository(edges, [old, *payments]), self.config)
        self.assertEqual(len(findings), 1)
        self.assertNotIn("PAY-OLD", findings[0].evidence["payment_ids"])
        self.assertEqual(findings[0].evidence["temporal_window_days"], 0)
        reordered = self.detector.detect(MockRepository(list(reversed(edges)), list(reversed([old, *payments]))), self.config)
        self.assertEqual(findings[0].finding_id, reordered[0].finding_id)

    def test_old_non_witness_invoice_does_not_widen_window(self):
        edges, payments = self._dated_cycle()
        edges[0] = replace(edges[0], invoices=(*edges[0].invoices,
            InvoiceRef("UNRELATED-OLD", self.base_date - timedelta(days=365), 900_000_000)))
        findings = self.detector.detect(MockRepository(edges, payments), self.config)
        self.assertEqual(len(findings), 1)
        self.assertNotIn("UNRELATED-OLD", findings[0].invoices)
        self.assertEqual(findings[0].evidence["temporal_window_days"], 0)
        self.assertEqual(findings[0].evidence["total_invoiced_value"], 300_000_000)

    def test_no_joint_invoice_payment_window_is_rejected(self):
        edges, payments = self._dated_cycle()
        payments[0] = replace(payments[0], payment_date=self.base_date + timedelta(days=181))
        self.assertEqual(self.detector.detect(MockRepository(edges, payments), self.config), [])

    def test_invoice_without_date_cannot_supply_temporal_witness(self):
        edges, payments = self._dated_cycle()
        edges[0] = replace(edges[0], invoices=(replace(edges[0].invoices[0], issue_date=None), *edges[0].invoices[1:]))
        self.assertEqual(self.detector.detect(MockRepository(edges, payments), self.config), [])

    def test_invoice_cycle_without_payment_evidence_is_not_flagged(self):
        """Invoice cycle with no payment records must NOT be flagged by R008 (no cash flow extrapolation)."""
        nodes = ["C1", "C2", "C3"]
        edges = []
        for i in range(3):
            seller = nodes[i]
            buyer = nodes[(i + 1) % 3]
            edges.append(TradeEdge(
                seller_tax_id=seller,
                buyer_tax_id=buyer,
                invoices=(InvoiceRef(f"INV-{i+1}", self.base_date, 100_000_000), InvoiceRef(f"INV-{i+1}-B", self.base_date, 50_000_000)),
            ))

        # No payment records at all
        repo = MockRepository(edges=edges, payments=[])
        findings = self.detector.detect(repo, self.config)
        self.assertEqual(len(findings), 0)

    def test_unrelated_invoice_and_undated_payments_do_not_support_cycle(self):
        nodes = ["C1", "C2", "C3"]
        edges = [TradeEdge(nodes[i], nodes[(i + 1) % 3], (
            InvoiceRef(f"INV-{i}", self.base_date, 100_000_000),
            InvoiceRef(f"INV-{i}-B", self.base_date, 50_000_000),
        )) for i in range(3)]
        payments = [PaymentRecord(
            f"PAY-{i}", f"TX-{i}", f"INV-{i}", nodes[i], nodes[(i + 1) % 3],
            f"ACC-{(i + 1) % 3}", f"ACC-{i}", self.base_date, 150_000_000,
        ) for i in range(3)]
        self.assertEqual(len(self.detector.detect(MockRepository(edges, payments), self.config)), 1)
        for changed in (replace(payments[0], invoice_key="UNRELATED"), replace(payments[0], payment_date=None)):
            self.assertEqual(self.detector.detect(MockRepository(edges, [changed, *payments[1:]]), self.config), [])

    def test_partial_payment_cycle_is_not_flagged(self):
        """If only 2 of 3 edges have payments, cycle is incomplete and must NOT emit R008."""
        nodes = ["C1", "C2", "C3"]
        edges = []
        payments = []

        for i in range(3):
            seller = nodes[i]
            buyer = nodes[(i + 1) % 3]
            inv_key = f"INV-{i+1}"
            edges.append(TradeEdge(
                seller_tax_id=seller,
                buyer_tax_id=buyer,
                invoices=(InvoiceRef(inv_key, self.base_date, 100_000_000), InvoiceRef(f"{inv_key}-B", self.base_date, 50_000_000)),
            ))
            # Omit payment for edge 2 (C3 -> C1)
            if i < 2:
                payments.append(PaymentRecord(
                    payment_id=f"PAY-{i+1}",
                    transaction_key=f"TX-{inv_key}",
                    invoice_key=inv_key,
                    seller_tax_id=seller,
                    buyer_tax_id=buyer,
                    from_account=f"ACC-{buyer}",
                    to_account=f"ACC-{seller}",
                    payment_date=self.base_date,
                    amount=150_000_000,
                ))

        repo = MockRepository(edges=edges, payments=payments)
        findings = self.detector.detect(repo, self.config)
        self.assertEqual(len(findings), 0)

    def test_cash_payments_without_bank_accounts_are_not_flagged(self):
        """Payments without verified bank accounts (e.g. TM cash) must NOT satisfy R008."""
        nodes = ["C1", "C2", "C3"]
        edges = []
        payments = []

        for i in range(3):
            seller = nodes[i]
            buyer = nodes[(i + 1) % 3]
            inv_key = f"INV-{i+1}"
            edges.append(TradeEdge(
                seller_tax_id=seller,
                buyer_tax_id=buyer,
                invoices=(InvoiceRef(inv_key, self.base_date, 100_000_000), InvoiceRef(f"{inv_key}-B", self.base_date, 50_000_000)),
            ))
            payments.append(PaymentRecord(
                payment_id=f"PAY-{i+1}",
                transaction_key=f"TX-{inv_key}",
                invoice_key=inv_key,
                seller_tax_id=seller,
                buyer_tax_id=buyer,
                from_account=None,
                to_account=None,
                payment_date=self.base_date,
                amount=150_000_000,
                method="TM",
            ))

        repo = MockRepository(edges=edges, payments=payments)
        findings = self.detector.detect(repo, self.config)
        self.assertEqual(len(findings), 0)

    def test_benign_trade_with_valid_payments_is_not_flagged(self):
        """Normal non-cycle B2B transactions with valid payments must not trigger R008."""
        edges = [
            TradeEdge("S1", "B1", (InvoiceRef("I1", self.base_date, 100_000), InvoiceRef("I2", self.base_date, 200_000))),
            TradeEdge("S2", "B2", (InvoiceRef("I3", self.base_date, 300_000), InvoiceRef("I4", self.base_date, 400_000))),
        ]
        payments = [
            PaymentRecord("P1", "TX1", "I1", "S1", "B1", "ACC-B1", "ACC-S1", self.base_date, 100_000),
            PaymentRecord("P2", "TX2", "I3", "S2", "B2", "ACC-B2", "ACC-S2", self.base_date, 300_000),
        ]
        repo = MockRepository(edges=edges, payments=payments)
        findings = self.detector.detect(repo, self.config)
        self.assertEqual(len(findings), 0)

    def test_detector_registry_and_backward_compatibility(self):
        """default_detectors must stay 7 legacy rules; production_detectors includes R008."""
        default = default_detectors()
        self.assertEqual(len(default), 7)
        self.assertNotIn("R008", [d.rule_id for d in default])

        prod = production_detectors()
        prod_rule_ids = [d.rule_id for d in prod]
        self.assertIn("R008", prod_rule_ids)


if __name__ == "__main__":
    unittest.main(verbosity=2)
