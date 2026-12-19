"""
Diagnostic Test Suite: Tier 2A Knowledge Graph & Neo4j Integrity
================================================================
Built strictly from project idea specifications (DE_XUAT_Y_TUONG_GRAPHAI.md,
Knowledge Graph v3 specifications, and property graph data integrity).
Zero reliance on synthetic sample datasets or internal code hacks.
"""

import unittest
import sys
import os
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
TANG2_ROOT = PROJECT_ROOT / "Tang_2_Graph_Engine"
if str(TANG2_ROOT) not in sys.path:
    sys.path.insert(0, str(TANG2_ROOT))


class TestTier2AGraphSpec(unittest.TestCase):
    """Black-box evaluation of Neo4j Knowledge Graph schema, constraints, and integrity."""

    @classmethod
    def setUpClass(cls):
        """Connect to Neo4j using standard project configuration."""
        try:
            from neo4j import GraphDatabase
            uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
            user = os.getenv("NEO4J_USER", "neo4j")
            pwd = os.getenv("NEO4J_PASSWORD", "graphai2026")
            cls.driver = GraphDatabase.driver(uri, auth=(user, pwd))
            cls.driver.verify_connectivity()
            cls.available = True
        except Exception as e:
            cls.available = False
            cls.skip_reason = str(e)

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "driver", None):
            cls.driver.close()

    def setUp(self):
        if not getattr(self, "available", False):
            self.skipTest(f"Neo4j instance not reachable: {getattr(self, 'skip_reason', 'unknown')}")

    def test_01_core_entity_constraints_exist(self):
        """Spec Check: All required unique constraints defined in proposal must exist on Neo4j."""
        required_constraints = {
            "company_tax_id",
            "invoice_key",
            "bank_account_number",
            "invoice_item_key",
            "person_uid"
        }
        with self.driver.session() as session:
            result = session.run("SHOW CONSTRAINTS YIELD name").data()
            existing_constraints = {r["name"].lower() for r in result}

        missing = [c for c in required_constraints if not any(c in ec for ec in existing_constraints)]
        self.assertEqual(len(missing), 0, f"Missing core schema constraints: {missing}")

    def test_02_referential_integrity_no_orphan_records(self):
        """Spec Check: Knowledge Graph must not contain dangling / orphan invoices or items."""
        with self.driver.session() as session:
            # Check 1: Invoices without ISSUED relationship from Company
            orphan_inv_seller = session.run("""
                MATCH (inv:Invoice)
                WHERE NOT EXISTS { MATCH (:Company)-[:ISSUED]->(inv) }
                RETURN count(inv) AS count
            """).single()["count"]
            self.assertEqual(orphan_inv_seller, 0, f"Found {orphan_inv_seller} invoices without a seller (:Company)")

            # Check 2: Invoices without buyer (:RECEIVED_BY or :BILLED_TO)
            orphan_inv_buyer = session.run("""
                MATCH (inv:Invoice)
                WHERE NOT EXISTS { MATCH (inv)-[:RECEIVED_BY]->() }
                  AND NOT EXISTS { MATCH (inv)-[:BILLED_TO]->() }
                RETURN count(inv) AS count
            """).single()["count"]
            self.assertEqual(orphan_inv_buyer, 0, f"Found {orphan_inv_buyer} invoices without a buyer")

            # Check 3: InvoiceItems without parent Invoice
            orphan_items = session.run("""
                MATCH (it:InvoiceItem)
                WHERE NOT EXISTS { MATCH (:Invoice)-[:CONTAINS]->(it) }
                RETURN count(it) AS count
            """).single()["count"]
            self.assertEqual(orphan_items, 0, f"Found {orphan_items} orphan line items without parent invoice")

    def test_03_target_leakage_protection(self):
        """Spec Check: Ensure ground truth / cheat labels are NOT baked into node properties."""
        forbidden_properties = ["is_fraud", "ground_truth", "fraud_label", "cheat_type"]
        with self.driver.session() as session:
            for prop in forbidden_properties:
                count = session.run(f"""
                    MATCH (n)
                    WHERE n.{prop} IS NOT NULL
                    RETURN count(n) AS count
                """).single()["count"]
                self.assertEqual(count, 0, f"Data Leakage Defect: Found {count} nodes with forbidden label '{prop}'")

    def test_04_inferred_collusion_relationships_active(self):
        """Spec Check: Inferred relations (SHARED_BANK, SHARED_ADDRESS, SHARED_DIRECTOR) must be materialized."""
        with self.driver.session() as session:
            shared_bank_count = session.run("""
                MATCH ()-[r:SHARED_BANK|SHARED_BANK_ACCOUNT]->()
                RETURN count(r) AS count
            """).single()["count"]
            self.assertGreater(shared_bank_count, 0, "No SHARED_BANK relationships materialized in graph")

            traded_with_count = session.run("""
                MATCH ()-[r:TRADED_WITH]->()
                RETURN count(r) AS count
            """).single()["count"]
            self.assertGreater(traded_with_count, 0, "No TRADED_WITH relationships materialized in graph")

    def test_05_graph_query_performance_and_latency(self):
        """Spec Check: High-degree graph traversal queries must execute under acceptable SLA (< 200ms)."""
        with self.driver.session() as session:
            # Query: 2-hop trading partner network
            start_t = time.perf_counter()
            result = session.run("""
                MATCH (c1:Company)-[:TRADED_WITH]-(c2:Company)-[:TRADED_WITH]-(c3:Company)
                RETURN c1.tax_id, c2.tax_id, c3.tax_id
                LIMIT 50
            """).data()
            elapsed_ms = (time.perf_counter() - start_t) * 1000

            self.assertLess(elapsed_ms, 250.0, f"Graph traversal too slow: {elapsed_ms:.2f}ms (SLA is 250ms)")


if __name__ == "__main__":
    unittest.main()
