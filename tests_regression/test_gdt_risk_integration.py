"""Regression tests for GDT risk index, cached VietQR wrapper, and Neo4j BlacklistEntry sync."""

from __future__ import annotations

import csv
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from Tang_2_Graph_Engine.Task_2A.loader.gdt_blacklist_loader import sync_gdt_blacklist_to_neo4j
from Tang_2_Graph_Engine.Task_2A.schema.graph_schema import CYPHER_MERGE_BLACKLIST_ENTRY
from Tang_3_Multi_Agent.gdt_risk_index import GdtTaxRiskIndex
from Tang_3_Multi_Agent.inspector import (
    CachedRealTaxIdRegistryProvider,
    RegistryEvidence,
    build_workflow_registry_provider,
    clear_workflow_registry_cache,
)

CSV_COLUMNS = [
    "province",
    "tax_id",
    "enterprise_name",
    "notice_id",
    "notice_date",
    "notice_title",
    "authority",
    "event_hint",
    "origin",
    "business_role",
    "document_format",
    "document_page_or_sheet",
    "source_url",
    "local_file",
    "archive_member",
    "review",
]


def _write_sample_gdt_csv(path: Path) -> None:
    rows = [
        {
            "province": "Hà Nội",
            "tax_id": "0101248141",
            "enterprise_name": "Công ty Cổ phần Mẫu A",
            "notice_id": "n-1",
            "notice_date": "2024-05-10",
            "notice_title": "100/QĐ-CT",
            "authority": "Cục Thuế TP Hà Nội",
            "event_hint": "consult_document",
            "origin": "structured_cell",
            "business_role": "enterprise_list",
            "document_format": "xls",
            "document_page_or_sheet": "Sheet1:1",
            "source_url": "https://www.gdt.gov.vn/wps/wcm/connect/a.xls",
            "local_file": "documents/a.xls",
            "archive_member": "",
            "review": "structured_cell",
        },
        {
            "province": "TP. Hồ Chí Minh",
            "tax_id": "0101248141",
            "enterprise_name": "Công ty Cổ phần Mẫu A",
            "notice_id": "n-2",
            "notice_date": "2025-11-20",
            "notice_title": "200/TB-CT",
            "authority": "Cục Thuế TP HCM",
            "event_hint": "amendment_mentioned",
            "origin": "pdf_explicit_mst",
            "business_role": "notice",
            "document_format": "pdf",
            "document_page_or_sheet": "p.1",
            "source_url": "javascript:alert(1)",
            "local_file": "documents/b.pdf",
            "archive_member": "",
            "review": "pdf_explicit_mst",
        },
        {
            "province": "An Giang",
            "tax_id": "1600123456",
            "enterprise_name": "Doanh nghiệp OCR B",
            "notice_id": "n-3",
            "notice_date": "2023-08-01",
            "notice_title": "300/QĐ-CT",
            "authority": "Cục Thuế An Giang",
            "event_hint": "warning_mentioned",
            "origin": "pdf_table_candidate",
            "business_role": "enterprise_list",
            "document_format": "pdf",
            "document_page_or_sheet": "p.3",
            "source_url": "https://www.gdt.gov.vn/wps/wcm/connect/c.pdf",
            "local_file": "documents/c.pdf",
            "archive_member": "",
            "review": "review_against_original",
        },
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


class TestGdtRiskIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.tmp.cleanup)
        self.csv_path = Path(self.tmp.name) / "doanh_nghiep_gdt.csv"
        _write_sample_gdt_csv(self.csv_path)

    def test_index_lookup_filters_unsafe_urls_and_tracks_review_flags(self) -> None:
        index = GdtTaxRiskIndex(self.csv_path)
        res = index.lookup("0101248141")
        self.assertTrue(res["available"])
        self.assertTrue(res["matched"])
        self.assertEqual(res["notice_count"], 2)
        self.assertEqual(res["amendment_count"], 1)
        self.assertEqual(res["review_against_original_count"], 0)
        self.assertEqual(res["latest_notice_date"], "2025-11-20")
        self.assertEqual(res["notices"][0]["source_url"], "")
        self.assertTrue(res["notices"][1]["source_url"].startswith("https://"))

        ocr_res = index.lookup("1600123456")
        self.assertTrue(ocr_res["matched"])
        self.assertEqual(ocr_res["review_against_original_count"], 1)

        missing = index.lookup("9999999999")
        self.assertTrue(missing["available"])
        self.assertFalse(missing["matched"])

    def test_missing_csv_degrades_gracefully(self) -> None:
        index = GdtTaxRiskIndex(Path(self.tmp.name) / "does_not_exist.csv")
        res = index.lookup("0101248141")
        self.assertFalse(res["available"])
        self.assertFalse(res["matched"])
        self.assertEqual(index.iter_blacklist_candidates(), [])

    def test_blacklist_candidates_exclude_review_and_amendments_by_default(self) -> None:
        index = GdtTaxRiskIndex(self.csv_path)
        default_candidates = index.iter_blacklist_candidates()
        self.assertEqual([c["tax_id"] for c in default_candidates], ["0101248141"])
        self.assertEqual(default_candidates[0]["effective_date"], "2024-05-10")
        self.assertEqual(default_candidates[0]["status"], "HIGH_TAX_RISK")

        all_candidates = index.iter_blacklist_candidates(include_review_rows=True, include_amendments=True)
        self.assertEqual([c["tax_id"] for c in all_candidates], ["0101248141", "1600123456"])
        self.assertEqual(all_candidates[1]["status"], "REVIEW_AGAINST_ORIGINAL")

    def test_sync_gdt_blacklist_to_neo4j_matches_existing_companies_only(self) -> None:
        mock_session = MagicMock()
        mock_session.run.return_value.data.return_value = [
            {"tax_id": "0101248141"},
            {"tax_id": "1600123456"},
            {"tax_id": "REAL-COMP-123"},
        ]
        mock_driver = MagicMock()
        mock_driver.session.return_value.__enter__.return_value = mock_session

        stats = sync_gdt_blacklist_to_neo4j(mock_driver, "neo4j", csv_path=self.csv_path)
        self.assertTrue(stats["available"])
        self.assertEqual(stats["candidate_tax_ids"], 1)
        self.assertEqual(stats["matched_companies"], 1)
        self.assertEqual(stats["entries_merged"], 1)

        merge_calls = [
            call for call in mock_session.run.call_args_list
            if call.args and call.args[0] == CYPHER_MERGE_BLACKLIST_ENTRY
        ]
        self.assertEqual(len(merge_calls), 1)
        merged_entries = merge_calls[0].args[1]["entries"]
        self.assertEqual(len(merged_entries), 1)
        self.assertEqual(merged_entries[0]["entry_key"], "GDT_DNRRVT:0101248141")

    def test_cached_registry_provider_skips_synthetic_and_caches_real_mst(self) -> None:
        calls: list[str] = []

        class StubProvider:
            def lookup(self, tax_id: str) -> RegistryEvidence:
                calls.append(tax_id)
                return RegistryEvidence(tax_id=tax_id, status="ACTIVE", source="Stub")

        cached = CachedRealTaxIdRegistryProvider(StubProvider(), ttl_seconds=60.0)
        syn = cached.lookup("REAL-COMP-ABC")
        self.assertEqual(syn.status, "UNAVAILABLE")
        self.assertEqual(syn.source, "NON_STANDARD_TAX_ID")
        self.assertEqual(calls, [])

        first = cached.lookup("0101248141")
        second = cached.lookup("0101248141")
        self.assertEqual(first.status, "ACTIVE")
        self.assertEqual(second.status, "ACTIVE")
        self.assertEqual(calls, ["0101248141"])

    def test_workflow_registry_provider_env_toggle(self) -> None:
        clear_workflow_registry_cache()
        old_flag = os.environ.get("GRAPHAI_WORKFLOW_VIETQR_ENABLED")
        old_url = os.environ.get("GRAPHAI_REGISTRY_API_URL")
        try:
            os.environ["GRAPHAI_REGISTRY_API_URL"] = ""
            os.environ["GRAPHAI_WORKFLOW_VIETQR_ENABLED"] = "false"
            disabled = build_workflow_registry_provider()
            self.assertEqual(disabled.lookup("0101248141").source, "NO_REGISTRY_PROVIDER_CONFIGURED")
        finally:
            if old_flag is None:
                os.environ.pop("GRAPHAI_WORKFLOW_VIETQR_ENABLED", None)
            else:
                os.environ["GRAPHAI_WORKFLOW_VIETQR_ENABLED"] = old_flag
            if old_url is None:
                os.environ.pop("GRAPHAI_REGISTRY_API_URL", None)
            else:
                os.environ["GRAPHAI_REGISTRY_API_URL"] = old_url
            clear_workflow_registry_cache()


if __name__ == "__main__":
    unittest.main()
