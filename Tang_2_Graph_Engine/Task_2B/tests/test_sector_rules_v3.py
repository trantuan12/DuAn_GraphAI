"""Independent tests for the v3 sector-aware rule pack."""

from __future__ import annotations

import unittest
from datetime import date, datetime, timezone

from Tang_2_Graph_Engine.Task_2B.rules.config import RuleConfig
from Tang_2_Graph_Engine.Task_2B.rules.detectors.sector_rules import (
    AcceptanceAmountMismatchDetector,
    RetailAmountMismatchDetector,
    sector_detectors,
)
from Tang_2_Graph_Engine.Task_2B.rules.repository import ConstructionContextRecord, RetailContextRecord


class Repository:
    def retail_context_records(self):
        return [RetailContextRecord("R1", "I1", "POS1", "S1", datetime(2026, 10, 15, tzinfo=timezone.utc), 100, 120, "C1", True)]

    def construction_context_records(self):
        return [ConstructionContextRecord("P1", "W1", "A1", "G1", "I2", "C2", date(2026, 10, 15), date(2026, 10, 15), 150, 100, 150)]


class TestSectorRulesV3(unittest.TestCase):
    def test_rule_ids_are_complete_and_unique(self):
        self.assertEqual(
            [rule.rule_id for rule in sector_detectors()],
            ["R101", "R102", "R103", "R104", "R105", "R201", "R202", "R203", "R204", "R205", "R206"],
        )

    def test_retail_mismatch_contains_typed_evidence(self):
        finding = RetailAmountMismatchDetector().detect(Repository(), RuleConfig())[0]
        self.assertEqual(finding.risk_type, "RETAIL_AMOUNT_MISMATCH")
        self.assertEqual({ref.entity_type for ref in finding.evidence_references}, {"SaleReceipt", "Invoice"})

    def test_construction_mismatch_is_detected(self):
        finding = AcceptanceAmountMismatchDetector().detect(Repository(), RuleConfig())[0]
        self.assertEqual(finding.invoices, ["I2"])
        self.assertEqual(finding.evidence["accepted_amount"], 100)


if __name__ == "__main__":
    unittest.main()
