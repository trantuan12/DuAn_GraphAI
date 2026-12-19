"""Kiểm thử chất lượng và hợp đồng dữ liệu cho cột mốc 2A."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from Tang_2_Graph_Engine.Task_2A.loader.graph_loader import (  # noqa: E402
    GraphLoader,
    build_invoice_key as loader_invoice_key,
)
from Tang_2_Graph_Engine.Task_2A.schema.graph_schema import (  # noqa: E402
    SCHEMA_CONSTRAINTS,
    clear_all_data,
    initialize_schema,
)
from Tang_2_Graph_Engine.Task_2A.config.neo4j_config import Neo4jConfig
from Tang_2_Graph_Engine.Task_2A.synthetic.graph_data_generator import (  # noqa: E402
    SyntheticGraphGenerator,
    build_invoice_key as generator_invoice_key,
)


class _ConsumedResult:
    def consume(self):
        return self


class _RecordingTransaction:
    def __init__(self):
        self.calls = []

    def run(self, query, parameters):
        self.calls.append((query, parameters))
        return _ConsumedResult()


class TestDatasetQuality(unittest.TestCase):
    def _generate(self):
        generator = SyntheticGraphGenerator(
            num_companies=100,
            num_persons=10,
            num_normal_invoices=100,
            seed=2026,
        )
        generator.generate_all()
        return generator

    def test_invoice_key_contract_is_shared(self):
        expected = "0101234567|1C26ABC|42"
        self.assertEqual(generator_invoice_key("0101234567", "1C26ABC", "42"), expected)
        self.assertEqual(loader_invoice_key("0101234567", "1C26ABC", "42"), expected)

    def test_dataset_validation_and_amounts(self):
        generator = self._generate()
        counts = generator.validate()
        self.assertEqual(counts["invoices"], len(generator.invoices))
        item_totals = {}
        for item in generator.invoice_items:
            item_totals[item["invoice_key"]] = (
                item_totals.get(item["invoice_key"], 0) + item["total_amount"]
            )
        for invoice in generator.invoices:
            self.assertAlmostEqual(
                item_totals[invoice["invoice_key"]], invoice["total_before_tax"], places=2
            )

    def test_same_seed_is_reproducible(self):
        first = self._generate()
        second = self._generate()
        first_json = json.dumps(
            [first.companies, first.invoices, first.fraud_labels],
            ensure_ascii=False,
            sort_keys=True,
        )
        second_json = json.dumps(
            [second.companies, second.invoices, second.fraud_labels],
            ensure_ascii=False,
            sort_keys=True,
        )
        self.assertEqual(first_json, second_json)

    def test_export_manifest_and_checksum_verification(self):
        generator = self._generate()
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir)
            generator.export_to_json(output)
            GraphLoader._verify_manifest(output)
            manifest = json.loads((output / "generation_manifest.json").read_text("utf-8"))
            self.assertEqual(manifest["schema_version"], "2.1")
            self.assertEqual(manifest["seed"], 2026)

            with (output / "companies.json").open("a", encoding="utf-8") as stream:
                stream.write(" ")
            with self.assertRaisesRegex(ValueError, "Checksum không khớp"):
                GraphLoader._verify_manifest(output)


class TestLoaderContract(unittest.TestCase):
    def test_invoice_without_registry_status_does_not_reactivate_companies(self):
        tx = _RecordingTransaction()
        GraphLoader._write_single_invoice(tx, {
            "seller": {"tax_id": "0101234567"},
            "buyer": {"tax_id": "0107654321"},
            "invoice_series": "C26TAA",
            "invoice_number": "1",
            "issue_date": "2026-10-25",
        })
        companies = [row for query, params in tx.calls
                     if "MERGE (comp:Company" in query for row in params["companies"]]
        self.assertEqual({row["tax_id"] for row in companies}, {"0101234567", "0107654321"})
        for row in companies:
            self.assertIsNone(row["is_active"])

    def test_config_reads_current_environment_and_legacy_import_is_shared(self):
        from Tang_2_Graph_Engine.config.neo4j_config import Neo4jConfig as LegacyConfig
        self.assertIs(LegacyConfig, Neo4jConfig)
        with patch.dict("os.environ", {"NEO4J_URI": "bolt://first:7687", "NEO4J_USER": "tester"}, clear=True):
            self.assertEqual(Neo4jConfig().uri, "bolt://first:7687")
            self.assertEqual(Neo4jConfig().username, "tester")
            self.assertEqual(Neo4jConfig().password, "")
        with patch.dict("os.environ", {"NEO4J_URI": "bolt://second:7687", "NEO4J_PASSWORD": "secret"}, clear=True):
            self.assertEqual(Neo4jConfig().uri, "bolt://second:7687")
            self.assertNotIn("secret", repr(Neo4jConfig()))
        with self.assertRaises(ValueError):
            Neo4jConfig(batch_size=0)

    def test_existing_schema_reports_no_new_objects_and_awaits_indexes(self):
        with patch("Tang_2_Graph_Engine.Task_2A.schema.graph_schema.GraphDatabase.driver") as factory:
            session = factory.return_value.session.return_value.__enter__.return_value
            session.run.return_value.consume.return_value = SimpleNamespace(
                counters=SimpleNamespace(constraints_added=0, indexes_added=0)
            )
            stats = initialize_schema(Neo4jConfig())
            self.assertEqual(stats["constraints_created"], 0)
            self.assertEqual(stats["indexes_created"], 0)
            session.run.assert_any_call("CALL db.awaitIndexes(300)")
            factory.return_value.close.assert_called_once()

    def test_demo_invoice_is_mapped_atomically_with_safe_key(self):
        from Tang_1_Data_Ingestion.invoice_parser import parse_einvoice_xml

        sample_path = PROJECT_ROOT / "Tang_1_Data_Ingestion" / "fixtures" / "demo.xml"
        record = parse_einvoice_xml(sample_path).model_dump(mode="json")
        tx = _RecordingTransaction()

        GraphLoader._write_single_invoice(tx, record)

        invoice_calls = [
            params for query, params in tx.calls if "MERGE (i:Invoice" in query
        ]
        self.assertEqual(len(invoice_calls), 1)
        invoice = invoice_calls[0]["invoices"][0]
        self.assertEqual(
            invoice["invoice_key"],
            "0000000001|C26TST|000017",
        )
        self.assertEqual(invoice["seller_tax_id"], "0000000001")

        person_rel_calls = [
            params for query, params in tx.calls if "MATCH (p:Person" in query
        ]
        self.assertEqual(len(person_rel_calls), 1)

        cleanup = [(query, params) for query, params in tx.calls if "DETACH DELETE item" in query]
        self.assertEqual(len(cleanup), 1)
        self.assertEqual(cleanup[0][1]["item_keys"], [f"0000000001|C26TST|000017|L{i}" for i in range(1, len(record["items"]) + 1)])
        self.assertTrue(any("DELETE previous" in query for query, _ in tx.calls))

    def test_destructive_clear_requires_explicit_confirmation(self):
        with self.assertRaisesRegex(ValueError, "confirm=True"):
            clear_all_data()

    def test_invoice_item_has_unique_constraint(self):
        self.assertTrue(any("invoice_item_key" in query for query in SCHEMA_CONSTRAINTS))


if __name__ == "__main__":
    unittest.main(verbosity=2)
