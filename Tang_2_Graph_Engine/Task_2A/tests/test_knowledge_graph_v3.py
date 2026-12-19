"""Contract tests for the modular Knowledge Graph v3 design."""

from __future__ import annotations

import unittest

from Tang_2_Graph_Engine.Task_2A.schema.graph_schema import SCHEMA_CONSTRAINTS
from Tang_2_Graph_Engine.Task_2A.synthetic.v3_enrichment import build_v3_datasets


class TestKnowledgeGraphV3(unittest.TestCase):
    def test_required_domain_nodes_have_unique_constraints(self):
        required = ("transaction_key", "address_key", "project_id", "pos_device_id", "invoice_version_id")
        for name in required:
            self.assertTrue(any(name in query for query in SCHEMA_CONSTRAINTS), name)

    def test_enrichment_builds_transaction_and_sector_context(self):
        companies = [{
            "tax_id": "0101234567", "address": "1 Nguyen Trai", "director_name": "Nguyen A",
            "industry_code": "4100",
        }]
        invoices = [{
            "invoice_key": "0101234567|1C26ABC|1", "seller_tax_id": "0101234567",
            "invoice_series": "1C26ABC", "issue_date": "2026-10-15", "currency": "VND",
            "total_before_tax": 100, "total_amount": 110, "payment_method": "CK",
            "tax_authority_code": "CODE",
        }]
        relations = [{"invoice_key": invoices[0]["invoice_key"], "buyer_tax_id": "0109999999"}]
        datasets = build_v3_datasets(companies, invoices, relations)
        self.assertEqual(datasets["company_sectors.json"][0]["sector_codes"], ["CONSTRUCTION"])
        self.assertEqual(len(datasets["commercial_transactions.json"]), 1)
        self.assertEqual(len(datasets["construction_context.json"]), 1)
        self.assertNotIn("risk_label", datasets["commercial_transactions.json"][0])


if __name__ == "__main__":
    unittest.main()
