"""Regression tests for Web UI real-dataset upload, AI schema mapping, and Tier 2A loader."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from Tang_1_Data_Ingestion.real_dataset_adapter import (
    DatasetMapping,
    normalize_dataset_to_batch,
    preview_dataset,
)
from Tang_2_Graph_Engine.Task_2A.loader.real_dataset_loader import load_normalized_batch
from Tang_4_Dashboard import server

ROOT = Path(__file__).resolve().parents[1]
REAL_DATA_DIR = ROOT / "DU LIEU KIEM TRA" / "25-11" / "real_datasets"


class _FakeUrllibResp:
    def __init__(self, payload: dict):
        self.raw = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return self.raw.read()


class RealDatasetAdapterTests(unittest.TestCase):
    def test_preview_and_normalize_custom_csv_with_ai_mapper_and_ssrf_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "custom_invoices.csv"
            csv_path.write_text(
                "vendor_nm,client_nm,inv_no,tx_dt,total_amt,risk_label\n"
                "Cong Ty Alpha,Cong Ty Beta,HD-1001,2026-03-10,150000000,fraud\n",
                encoding="utf-8",
            )
            # SSRF guard blocks external Ollama URL cleanly (falls back safely without making external call)
            with patch.dict(os.environ, {"GRAPHAI_OLLAMA_URL": "http://192.168.1.99:11434/api/generate"}):
                with patch("Tang_1_Data_Ingestion.real_dataset_adapter.urlopen") as mocked_open:
                    prev_blocked = preview_dataset(csv_path, "custom_invoices.csv", use_ai_mapper=True)
                    mocked_open.assert_not_called()
                    self.assertIn("valueerror", (prev_blocked.ai_mapper_note or "").lower())
                    self.assertEqual(prev_blocked.mapping_source, "heuristic_alias")

            # Label leakage stripped from preview
            self.assertNotIn("risk_label", prev_blocked.sample_rows[0])

            # Mock local Ollama AI mapper suggesting exact CSV column names + hallucinated field dropped
            ai_json = {
                "response": json.dumps({
                    "seller_name": "vendor_nm",
                    "buyer_name": "client_nm",
                    "invoice_number": "inv_no",
                    "issue_date": "tx_dt",
                    "total_amount": "total_amt",
                    "currency": "NOT_A_REAL_COLUMN",
                })
            }
            with patch.dict(os.environ, {"GRAPHAI_OLLAMA_URL": "http://127.0.0.1:11434/api/generate"}):
                with patch("Tang_1_Data_Ingestion.real_dataset_adapter.urlopen", return_value=_FakeUrllibResp(ai_json)):
                    prev_ai = preview_dataset(csv_path, "custom_invoices.csv", use_ai_mapper=True)

            self.assertEqual(prev_ai.mapping_source, "ollama_ai_mapper")
            self.assertEqual(prev_ai.mapping.seller_name, "vendor_nm")
            self.assertIsNone(prev_ai.mapping.currency)

            batch = normalize_dataset_to_batch(csv_path, "custom_invoices.csv", mapping=prev_ai.mapping, max_rows=10)
            self.assertEqual(len(batch.companies), 2)
            self.assertEqual(len(batch.invoices), 1)
            self.assertEqual(batch.invoices[0].total_amount, 150000000.0)
            self.assertEqual(batch.payments[0].amount, 150000000.0)

    def test_synthetic_zip_presets_chicago_uci_and_icij(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Chicago zip fixture
            chi_zip = root / "chicago.zip"
            with zipfile.ZipFile(chi_zip, "w") as zf:
                zf.writestr(
                    "payments.csv",
                    "VOUCHER NUMBER,AMOUNT,CHECK DATE,DEPARTMENT NAME,CONTRACT NUMBER,VENDOR NAME,CASHED\n"
                    "PV-99,12500.50,04/06/2025,DEPT FINANCE,CT-77,ACME CORP,True\n",
                )
            p_chi = preview_dataset(chi_zip, "chicago.zip")
            self.assertEqual(p_chi.dataset_kind, "chicago_payments")
            b_chi = normalize_dataset_to_batch(chi_zip, "chicago.zip", max_rows=10)
            self.assertEqual(len(b_chi.purchase_orders), 1)
            self.assertEqual(b_chi.purchase_orders[0].po_number, "CT-77")

            # UCI retail zip fixture (with credit note adjustment)
            uci_zip = root / "uci.zip"
            with zipfile.ZipFile(uci_zip, "w") as zf:
                zf.writestr(
                    "online_retail_II.csv",
                    "Invoice,StockCode,Description,Quantity,InvoiceDate,Price,Customer ID,Country\n"
                    "489434,85048,GLASS BALL,10,2025-12-01 07:45:00,6.50,13085.0,United Kingdom\n"
                    "C489435,85048,GLASS BALL,-2,2025-12-02 08:00:00,6.50,13085.0,United Kingdom\n",
                )
            p_uci = preview_dataset(uci_zip, "uci.zip")
            self.assertEqual(p_uci.dataset_kind, "uci_online_retail")
            b_uci = normalize_dataset_to_batch(uci_zip, "uci.zip", max_rows=10)
            statuses = {inv.invoice_number: inv.lifecycle_status for inv in b_uci.invoices}
            self.assertEqual(statuses["489434"], "VALID")
            self.assertEqual(statuses["C489435"], "ADJUSTED")

            # ICIJ zip fixture
            icij_zip = root / "icij.zip"
            with zipfile.ZipFile(icij_zip, "w") as zf:
                zf.writestr("nodes-entities.csv", "node_id,name,jurisdiction,jurisdiction_description,address\n101,VIETNAM SHELL LTD,VGB,British Virgin Islands,Hanoi Vietnam\n")
                zf.writestr("nodes-officers.csv", "node_id,name,countries\n201,NGUYEN VAN A,Vietnam\n")
                zf.writestr("nodes-addresses.csv", "node_id,address\n301,10 Ly Thuong Kiet Hanoi\n")
                zf.writestr("relationships.csv", "node_id_start,node_id_end,rel_type\n201,101,director_of\n101,301,registered_address\n")
            p_icij = preview_dataset(icij_zip, "icij.zip")
            self.assertEqual(p_icij.dataset_kind, "icij_offshore_leaks")
            b_icij = normalize_dataset_to_batch(icij_zip, "icij.zip", max_rows=10, filter_country="vietnam")
            self.assertEqual(len(b_icij.companies), 1)
            self.assertEqual(len(b_icij.directs_rels), 1)
            self.assertEqual(len(b_icij.addresses), 1)

    def test_real_downloaded_files_streaming_smoke_if_present(self) -> None:
        if not REAL_DATA_DIR.exists():
            self.skipTest("Optional local real_datasets folder not present")

        checks = [
            ("HMRC_spending_over_25000_for_August_2026.csv", "hmrc_uk_spend"),
            ("archive (2).zip", "chicago_payments"),
            ("archive.zip", "uci_online_retail"),
            ("full-oldb.LATEST.zip", "icij_offshore_leaks"),
            ("targets.simple.csv", "opensanctions_blacklist"),
            ("train-00001-of-00002.parquet", "rvl_cdip_parquet"),
        ]
        for fname, expected_kind in checks:
            fpath = REAL_DATA_DIR / fname
            if not fpath.exists():
                continue
            with self.subTest(file=fname):
                prev = preview_dataset(fpath, fname, use_ai_mapper=False)
                self.assertEqual(prev.dataset_kind, expected_kind)
                batch = normalize_dataset_to_batch(fpath, fname, max_rows=8)
                self.assertGreaterEqual(len(batch.companies), 1)


class LoaderAndEndpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(server.app)
        self.addCleanup(self.client.close)

    def test_loader_preserves_existing_data_by_default_and_clears_only_when_requested(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hmrc.csv"
            p.write_text(
                "Entity,Supplier,Transaction number,Date,Amount,Description,Supplier Postcode\n"
                "HMRC,ACME LTD,TX-1,03/08/2026,50000.00,IT Consulting,SW1A 1AA\n",
                encoding="utf-8",
            )
            batch = normalize_dataset_to_batch(p, "hmrc.csv", max_rows=10)

        driver = MagicMock()
        session = driver.session.return_value.__enter__.return_value
        stats_add = load_normalized_batch(driver, "neo4j", batch, clear_existing=False)
        self.assertEqual(stats_add["companies_merged"], 2)
        self.assertEqual(stats_add["invoices_merged"], 1)
        cyphers_add = [str(c.args[0]) for c in session.run.call_args_list if c.args]
        self.assertFalse(any("DETACH DELETE" in q for q in cyphers_add))

        session.reset_mock()
        stats_clr = load_normalized_batch(driver, "neo4j", batch, clear_existing=True)
        cyphers_clr = [str(c.args[0]) for c in session.run.call_args_list if c.args]
        self.assertTrue(any("DETACH DELETE" in q and "IN TRANSACTIONS" in q and "CALL (n)" in q for q in cyphers_clr))
        self.assertEqual(stats_clr["loader_config"]["shared_edge_strategy"], "hybrid_star")

        # Regression: lossless mega-hub full spanning star (no 100-company cutoff) with scoped Neo4j 5 CALL (...)
        shared_queries = [
            q for q in cyphers_clr
            if any(rel in q for rel in ("SHARED_ADDRESS", "SHARED_DIRECTOR", "SHARED_BANK_ACCOUNT"))
        ]
        self.assertEqual(len(shared_queries), 3)
        for q in shared_queries:
            self.assertIn("IN TRANSACTIONS OF 500 ROWS", q)
            self.assertIn("size(companies) <= 12", q)
            self.assertIn("range(1, size(companies) - 1)", q)
            self.assertNotIn("CASE WHEN size(companies) - 1 < 100", q)
            self.assertRegex(q, r"CALL \([^)]+\) \{")

        # Configurable strategy & loader env overrides
        for strat in ("full_star", "clique", "skip"):
            session.reset_mock()
            stats_s = load_normalized_batch(driver, "neo4j", batch, shared_edge_strategy=strat)
            self.assertEqual(stats_s["loader_config"]["shared_edge_strategy"], strat)
            qs = [str(c.args[0]) for c in session.run.call_args_list if c.args]
            s_queries = [q for q in qs if "SHARED_ADDRESS" in q or "SHARED_DIRECTOR" in q or "SHARED_BANK_ACCOUNT" in q]
            self.assertEqual(len(s_queries), 0 if strat == "skip" else 3)

        with self.assertRaises(ValueError):
            load_normalized_batch(driver, "neo4j", batch, shared_edge_strategy="bad_strategy")

        with patch.dict(
            os.environ,
            {
                "GRAPHAI_LOADER_BATCH_SIZE": "1000",
                "GRAPHAI_LOADER_TX_BATCH_SIZE": "750",
                "GRAPHAI_SHARED_PAIRWISE_LIMIT": "8",
                "GRAPHAI_SHARED_EDGE_STRATEGY": "full_star",
            },
            clear=False,
        ):
            session.reset_mock()
            stats_env = load_normalized_batch(driver, "neo4j", batch)
            self.assertEqual(stats_env["loader_config"]["batch_size"], 1000)
            self.assertEqual(stats_env["loader_config"]["tx_batch_size"], 750)
            self.assertEqual(stats_env["loader_config"]["pairwise_group_limit"], 8)
            self.assertEqual(stats_env["loader_config"]["shared_edge_strategy"], "full_star")

    def test_ingest_max_rows_cap_env_override_supports_above_5000(self) -> None:
        from Tang_1_Data_Ingestion.real_dataset_adapter import get_ingest_max_rows_cap

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "many.csv"
            lines = ["Entity,Supplier,Transaction number,Date,Amount,Description,Supplier Postcode"]
            lines.extend(
                f"HMRC,SUP-{i},TX-{i},03/08/2026,1000.00,Item,SW1A"
                for i in range(6005)
            )
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with patch.dict(os.environ, {"GRAPHAI_INGEST_MAX_ROWS_CAP": "10000"}, clear=False):
                self.assertEqual(get_ingest_max_rows_cap(), 10000)
                batch = normalize_dataset_to_batch(p, "many.csv", max_rows=6005)
                self.assertEqual(len(batch.invoices), 6005)

    def test_endpoint_routes_count_and_preview_ingest_rbac(self) -> None:
        self.assertEqual(len(server.app.routes), 18)

        # HTML includes the new upload card
        html = self.client.get("/").text
        self.assertIn('id="real-dataset-section"', html)
        self.assertIn('id="btn-real-ingest-commit"', html)

        csv_bytes = (
            b"Entity,Supplier,Transaction number,Date,Amount,Description,Supplier Postcode\n"
            b"HMRC,TEST SUPPLIER PLC,51000999,05/08/2026,32000.00,Cloud Hosting,EC1A 1BB\n"
        )
        with patch.dict(os.environ, {"GRAPHAI_AUTH_ENABLED": "false"}, clear=False):
            prev_res = self.client.post(
                "/api/invoices/parse-xml",
                files={"file": ("hmrc_test.csv", csv_bytes, "text/csv")},
                data={"mode": "preview"},
            )
            self.assertEqual(prev_res.status_code, 200)
            self.assertEqual(prev_res.json()["dataset_kind"], "hmrc_uk_spend")

            # Offline Neo4j returns 503 cleanly on ingest
            with patch.object(server, "_get_neo4j_driver", return_value=None):
                off_res = self.client.post(
                    "/api/invoices/parse-xml",
                    files={"file": ("hmrc_test.csv", csv_bytes, "text/csv")},
                    data={"mode": "ingest", "max_rows": "10"},
                )
                self.assertEqual(off_res.status_code, 503)

            # Mocked Neo4j succeeds and invalidates subgraph cache
            driver = MagicMock()
            with patch.object(server, "_get_neo4j_driver", return_value=driver):
                ok_res = self.client.post(
                    "/api/invoices/parse-xml",
                    files={"file": ("hmrc_test.csv", csv_bytes, "text/csv")},
                    data={"mode": "ingest", "max_rows": "10"},
                )
            self.assertEqual(ok_res.status_code, 200)
            body = ok_res.json()
            self.assertEqual(body["status"], "SUCCESS")
            self.assertEqual(body["companies_merged"], 2)
            self.assertEqual(body["invoices_merged"], 1)

        # RBAC check: viewer blocked from ingest (403), analyst allowed (200)
        tokens = {
            "viewer-tok-" + "v" * 24: {"role": "viewer", "actor": "v1"},
            "analyst-tok-" + "a" * 24: {"role": "analyst", "actor": "a1"},
        }
        with patch.dict(os.environ, {"GRAPHAI_AUTH_ENABLED": "true", "GRAPHAI_AUTH_TOKENS": json.dumps(tokens)}):
            v_hdr = {"Authorization": f"Bearer {'viewer-tok-' + 'v' * 24}"}
            a_hdr = {"Authorization": f"Bearer {'analyst-tok-' + 'a' * 24}"}
            denied = self.client.post(
                "/api/invoices/parse-xml",
                headers=v_hdr,
                files={"file": ("hmrc_test.csv", csv_bytes, "text/csv")},
                data={"mode": "ingest"},
            )
            self.assertEqual(denied.status_code, 403)
            with patch.object(server, "_get_neo4j_driver", return_value=MagicMock()):
                allowed = self.client.post(
                    "/api/invoices/parse-xml",
                    headers=a_hdr,
                    files={"file": ("hmrc_test.csv", csv_bytes, "text/csv")},
                    data={"mode": "ingest"},
                )
            self.assertEqual(allowed.status_code, 200)

    def test_generic_parquet_and_csv_heuristic_collision_guard(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Generic Parquet must NOT misclassify as rvl_cdip_parquet
            gen_pq = root / "eu_notices.parquet"
            tbl_gen = pa.table({
                "notice_id": ["N-100", "N-101"],
                "seller_name": ["Euro Build GmbH", "Nordic Rail AB"],
                "buyer_name": ["City of Berlin", "Trafikverket"],
                "publication_date": ["2026-09-01", "2026-09-02"],
                "total_amount": [150000.0, 220000.0],
            })
            pq.write_table(tbl_gen, gen_pq)
            gen_prev = preview_dataset(gen_pq, "eu_notices.parquet")
            self.assertEqual(gen_prev.dataset_kind, "custom_parquet")
            self.assertEqual(gen_prev.mapping.invoice_number, "notice_id")
            self.assertEqual(gen_prev.mapping.total_amount, "total_amount")
            gen_batch = normalize_dataset_to_batch(gen_pq, "eu_notices.parquet", max_rows=5)
            self.assertEqual(gen_batch.dataset_kind, "custom_parquet")
            self.assertEqual(len(gen_batch.invoices), 2)

            # 2. RVL-CDIP Parquet still detects cleanly when filename + extracted exist
            rvl_pq = root / "rvl_sample.parquet"
            tbl_rvl = pa.table({
                "filename": ["doc1.tif"],
                "extracted": ['{"vendor": {"name": "ACME"}, "total_amount": 420}'],
            })
            pq.write_table(tbl_rvl, rvl_pq)
            rvl_prev = preview_dataset(rvl_pq, "rvl_sample.parquet")
            self.assertEqual(rvl_prev.dataset_kind, "rvl_cdip_parquet")

            # 3. CSV heuristic guard: nif_seller -> seller_tax_id, company -> seller_name, total -> total_amount (never iva_amount)
            pt_csv = root / "pt_invoices.csv"
            pt_csv.write_text(
                "invoice_no,date,company,nif_seller,nif_buyer,iva_amount,total\n"
                "PT-1,2026-09-01,Lisbon Goods Lda,501112223,509998887,23.0,123.0\n",
                encoding="utf-8",
            )
            pt_prev = preview_dataset(pt_csv, "pt_invoices.csv")
            self.assertEqual(pt_prev.dataset_kind, "custom_csv")
            self.assertEqual(pt_prev.mapping.seller_name, "company")
            self.assertEqual(pt_prev.mapping.seller_tax_id, "nif_seller")
            self.assertEqual(pt_prev.mapping.buyer_tax_id, "nif_buyer")
            self.assertEqual(pt_prev.mapping.total_amount, "total")


if __name__ == "__main__":
    unittest.main()
