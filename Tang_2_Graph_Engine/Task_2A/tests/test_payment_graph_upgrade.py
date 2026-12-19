"""Tests for Payment graph upgrade: FROM_ACCOUNT, TO_ACCOUNT, idempotency, and v3 synthetic data."""

from __future__ import annotations

import unittest
import os
from uuid import uuid4

from neo4j import GraphDatabase

from Tang_2_Graph_Engine.Task_2A.loader.graph_loader import GraphLoader
from Tang_2_Graph_Engine.Task_2A.schema.commerce_schema import CYPHER_MERGE_PAYMENTS
from Tang_2_Graph_Engine.Task_2A.synthetic.v3_enrichment import build_v3_datasets, _detect_invoice_cycles


class TestPaymentSchemaAndLoader(unittest.TestCase):
    @unittest.skipUnless(os.getenv("NEO4J_TEST_URI"), "Set NEO4J_TEST_URI to run rollback-only Neo4j integration")
    def test_live_retarget_retains_other_payment_allocations(self):
        prefix = f"TEST-{uuid4()}"
        rows = [{"payment_id": f"{prefix}-P", "allocation_id": f"{prefix}-A{i}",
                 "transaction_key": f"{prefix}-T{i}", "payment_date": "2026-10-25",
                 "amount": 100, "allocated_amount": 50} for i in (1, 2)]
        auth = (os.getenv("NEO4J_TEST_USERNAME", "neo4j"), os.environ["NEO4J_TEST_PASSWORD"])
        with GraphDatabase.driver(os.environ["NEO4J_TEST_URI"], auth=auth) as driver:
            with driver.session(database=os.getenv("NEO4J_TEST_DATABASE", "neo4j")) as session:
                with session.begin_transaction() as tx:
                    try:
                        tx.run("UNWIND $keys AS key CREATE (:CommercialTransaction {transaction_key: key})",
                               keys=[f"{prefix}-T{i}" for i in (1, 2, 3)]).consume()
                        def targets():
                            return {record["key"] for record in tx.run(
                                "MATCH (:Payment {payment_id: $id})-[:SETTLES]->(t) RETURN t.transaction_key AS key",
                                id=f"{prefix}-P")}
                        tx.run(CYPHER_MERGE_PAYMENTS, rows=rows).consume()
                        self.assertEqual(targets(), {f"{prefix}-T1", f"{prefix}-T2"})
                        tx.run(CYPHER_MERGE_PAYMENTS, rows=rows).consume()
                        self.assertEqual(targets(), {f"{prefix}-T1", f"{prefix}-T2"})
                        tx.run(CYPHER_MERGE_PAYMENTS, rows=[dict(rows[0], transaction_key=f"{prefix}-T3")]).consume()
                        self.assertEqual(targets(), {f"{prefix}-T2", f"{prefix}-T3"})
                    finally:
                        tx.rollback()

    def test_allocation_retarget_prunes_only_unsupported_settlements(self):
        # Offline query-contract check; executing the update requires live Neo4j.
        update = CYPHER_MERGE_PAYMENTS.index("MERGE (allocation)-[:ALLOCATED_TO]->(tx)")
        cleanup = CYPHER_MERGE_PAYMENTS.index("DELETE stale_settlement")
        self.assertLess(update, cleanup)
        self.assertIn(
            "WHERE NOT EXISTS {\n  MATCH (payment)-[:HAS_ALLOCATION]->(:PaymentAllocation)-[:ALLOCATED_TO]->(settled_tx)\n}",
            CYPHER_MERGE_PAYMENTS,
        )
        self.assertIn("MERGE (allocation:PaymentAllocation {allocation_id: row.allocation_id})", CYPHER_MERGE_PAYMENTS)
        self.assertNotIn("DELETE allocation", CYPHER_MERGE_PAYMENTS)

    def test_cypher_merge_payments_structure_and_idempotency(self):
        """CYPHER_MERGE_PAYMENTS must use MERGE for idempotent relationship creation."""
        self.assertIn("MERGE (payment)-[:FROM_ACCOUNT]->(src)", CYPHER_MERGE_PAYMENTS)
        self.assertIn("MERGE (payment)-[:TO_ACCOUNT]->(dst)", CYPHER_MERGE_PAYMENTS)
        self.assertIn("OPTIONAL MATCH (src:BankAccount", CYPHER_MERGE_PAYMENTS)
        self.assertIn("OPTIONAL MATCH (dst:BankAccount", CYPHER_MERGE_PAYMENTS)
        self.assertIn("SET payment.has_unresolved_account = true", CYPHER_MERGE_PAYMENTS)

    def test_unresolved_account_does_not_create_silent_empty_nodes(self):
        """When an account does not exist, loader must explicitly detect it, not create empty nodes."""
        loader = GraphLoader()
        existing_accounts = {"ACC-111", "ACC-222"}
        payments = [
            {
                "payment_id": "PAY-01",
                "transaction_key": "TX-01",
                "from_account_number": "ACC-111",
                "to_account_number": "ACC-222",
            },
            {
                "payment_id": "PAY-02",
                "transaction_key": "TX-02",
                "from_account_number": "ACC-111",
                "to_account_number": "ACC-UNKNOWN",
            },
        ]
        unresolved = loader.verify_payment_accounts(payments, existing_accounts, strict=False)
        self.assertEqual(len(unresolved), 1)
        self.assertEqual(unresolved[0]["payment_id"], "PAY-02")
        self.assertIn("to_account:ACC-UNKNOWN", unresolved[0]["missing_accounts"])

        with self.assertRaisesRegex(ValueError, "Tài khoản thanh toán tham chiếu không tồn tại"):
            loader.verify_payment_accounts(payments, existing_accounts, strict=True)


class TestPaymentSyntheticEnrichment(unittest.TestCase):
    def test_dense_enrichment_retains_first_two_canonical_cycles_only(self):
        invoices = [{"invoice_key": f"{a}{b}", "seller_tax_id": a}
                    for a in "ABCD" for b in "ABCD" if a != b]
        buyers = {row["invoice_key"]: {"buyer_tax_id": row["invoice_key"][1]} for row in invoices}
        self.assertEqual(_detect_invoice_cycles(invoices, buyers), [("A", "B", "C"), ("A", "B", "C", "D")])

    def setUp(self):
        # Ring 1: C1 -> C2 -> C3 -> C1 (Cycle 1)
        # Ring 2: C4 -> C5 -> C6 -> C4 (Cycle 2)
        # Benign: C7 -> C8 (Linear)
        self.companies = [
            {"tax_id": f"C{i}", "address": f"Address {i}", "director_name": f"Director {i}", "industry_code": "6200"}
            for i in range(1, 9)
        ]
        self.invoices = [
            # Cycle 1 invoices
            {"invoice_key": "INV-1", "seller_tax_id": "C1", "issue_date": "2026-10-01", "total_amount": 1000},
            {"invoice_key": "INV-2", "seller_tax_id": "C2", "issue_date": "2026-10-02", "total_amount": 1000},
            {"invoice_key": "INV-3", "seller_tax_id": "C3", "issue_date": "2026-10-03", "total_amount": 1000},
            # Cycle 2 invoices
            {"invoice_key": "INV-4", "seller_tax_id": "C4", "issue_date": "2026-10-04", "total_amount": 2000},
            {"invoice_key": "INV-5", "seller_tax_id": "C5", "issue_date": "2026-10-05", "total_amount": 2000},
            {"invoice_key": "INV-6", "seller_tax_id": "C6", "issue_date": "2026-10-06", "total_amount": 2000},
            # Benign linear invoices
            {"invoice_key": "INV-7", "seller_tax_id": "C7", "issue_date": "2026-10-07", "total_amount": 500},
        ]
        self.rel_received = [
            # Cycle 1
            {"invoice_key": "INV-1", "buyer_tax_id": "C2"},
            {"invoice_key": "INV-2", "buyer_tax_id": "C3"},
            {"invoice_key": "INV-3", "buyer_tax_id": "C1"},
            # Cycle 2
            {"invoice_key": "INV-4", "buyer_tax_id": "C5"},
            {"invoice_key": "INV-5", "buyer_tax_id": "C6"},
            {"invoice_key": "INV-6", "buyer_tax_id": "C4"},
            # Benign
            {"invoice_key": "INV-7", "buyer_tax_id": "C8"},
        ]
        self.rel_uses_bank = [
            {"tax_id": f"C{i}", "account_number": f"ACC-00{i}"} for i in range(1, 9)
        ]

    def test_synthetic_is_deterministic(self):
        """Synthetic enrichment must produce identical results with same seed."""
        res1 = build_v3_datasets(self.companies, self.invoices, self.rel_received, self.rel_uses_bank, seed=42)
        res2 = build_v3_datasets(self.companies, self.invoices, self.rel_received, self.rel_uses_bank, seed=42)
        self.assertEqual(res1["payments.json"], res2["payments.json"])

    def test_positive_cycle_has_revolving_payments(self):
        """Cycle 1 must have complete revolving payment support (from_account and to_account on all edges)."""
        datasets = build_v3_datasets(self.companies, self.invoices, self.rel_received, self.rel_uses_bank, seed=42)
        payments = {p["reference"]: p for p in datasets["payments.json"]}

        # C1 -> C2 invoice: buyer C2 pays seller C1
        p1 = payments["UNC|INV-1"]
        self.assertEqual(p1["from_account_number"], "ACC-002")
        self.assertEqual(p1["to_account_number"], "ACC-001")
        self.assertEqual(p1["method"], "CK")

        # C2 -> C3 invoice: buyer C3 pays seller C2
        p2 = payments["UNC|INV-2"]
        self.assertEqual(p2["from_account_number"], "ACC-003")
        self.assertEqual(p2["to_account_number"], "ACC-002")

        # C3 -> C1 invoice: buyer C1 pays seller C3
        p3 = payments["UNC|INV-3"]
        self.assertEqual(p3["from_account_number"], "ACC-001")
        self.assertEqual(p3["to_account_number"], "ACC-003")

    def test_unsupported_cycle_has_missing_money_flow_evidence(self):
        """Cycle 2 must have no bank transfer accounts, representing missing payment evidence."""
        datasets = build_v3_datasets(self.companies, self.invoices, self.rel_received, self.rel_uses_bank, seed=42)
        payments = {p["payment_id"]: p for p in datasets["payments.json"]}

        for inv_key in ["INV-4", "INV-5", "INV-6"]:
            pay = payments[f"PAY|{inv_key}"]
            self.assertIsNone(pay["from_account_number"])
            self.assertIsNone(pay["to_account_number"])
            self.assertEqual(pay["method"], "TM")

    def test_benign_trade_has_valid_payments_without_cycle(self):
        """Benign operational trade must have valid payment links without forming a cycle."""
        datasets = build_v3_datasets(self.companies, self.invoices, self.rel_received, self.rel_uses_bank, seed=42)
        payments = {p["reference"]: p for p in datasets["payments.json"]}

        # C7 -> C8 invoice: buyer C8 pays seller C7
        p7 = payments["UNC|INV-7"]
        self.assertEqual(p7["from_account_number"], "ACC-008")
        self.assertEqual(p7["to_account_number"], "ACC-007")
        self.assertEqual(p7["method"], "CK")

    def test_no_ground_truth_label_leakage(self):
        """Operational graph datasets must not leak ground-truth risk labels."""
        datasets = build_v3_datasets(self.companies, self.invoices, self.rel_received, self.rel_uses_bank, seed=42)
        for key in ["payments.json", "commercial_transactions.json", "business_events.json"]:
            for record in datasets[key]:
                self.assertNotIn("risk_label", record)
                self.assertNotIn("fraud_type", record)


if __name__ == "__main__":
    unittest.main(verbosity=2)
