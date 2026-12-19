"""Regression tests for FinHRM-GNN + Qwen3-4B dual-model Web & Tier 1 integration.

Covers:
1. Tier 1 [MODE: SCHEMA_MAP] column profiling, Ollama 404 model fallback chain,
   strict header validation, seller!=buyer self-loop prevention, and SSRF guard.
2. Tier 4 FinHRM-GNN integration on POST /api/workflow/investigate (loaded & unavailable),
   preserving exact 18 routes and clear separation of ChiefRiskAgent, FinHRM-GNN, Qwen, and fallback.
3. Tier 4 Grounded Conversational Web Copilot ([MODE: WEB_CHAT], NL2DSL routing,
   empty/offline Neo4j honesty with finding_id=None, chat_history, web_context, zero label leakage).
"""

from __future__ import annotations

import io
import json
import os
import re
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

from fastapi.testclient import TestClient

from Tang_1_Data_Ingestion.real_dataset_adapter import (
    DEFAULT_OLLAMA_MODEL,
    _compute_column_profiles,
    _resolve_ollama_model_candidates,
    normalize_dataset_to_batch,
    preview_dataset,
)
from Tang_2_Graph_Engine.Task_2B.rules.repository import InvoiceRef, TradeEdge
from Tang_3_Multi_Agent.models import EvidenceContext, EvidenceEdge, EvidenceNode
from Tang_4_Dashboard import server
from Tang_4_Dashboard.tickets import TicketStore


class _FakeHttpResp:
    def __init__(self, payload: dict):
        self._buf = io.BytesIO(json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self) -> bytes:
        return self._buf.read()


def _sample_ctx() -> EvidenceContext:
    return EvidenceContext(
        finding_id="F-DUAL-1",
        nodes=[
            EvidenceNode(id="Company:0108889991", labels=["Company"], properties={"tax_id": "0108889991", "name": "Cong Ty Sao Mai"}),
            EvidenceNode(id="Company:0108889992", labels=["Company"], properties={"tax_id": "0108889992", "name": "Cong Ty Binh Minh"}),
            EvidenceNode(id="BankAccount:BA-7788", labels=["BankAccount"], properties={"account_number": "BA-7788"}),
            EvidenceNode(id="Invoice:INV-9001", labels=["Invoice"], properties={"invoice_key": "INV-9001", "total_amount": 250_000_000}),
        ],
        edges=[
            EvidenceEdge(id="e-bank-1", type="USES_BANK", source="Company:0108889991", target="BankAccount:BA-7788"),
            EvidenceEdge(id="e-inv-1", type="ISSUED", source="Company:0108889991", target="Invoice:INV-9001"),
            EvidenceEdge(id="e-inv-2", type="RECEIVED_BY", source="Invoice:INV-9001", target="Company:0108889992"),
        ],
    )


class SchemaMapperAntiHallucinationTests(unittest.TestCase):
    def test_model_resolution_and_column_profiles(self) -> None:
        self.assertEqual(DEFAULT_OLLAMA_MODEL, "graphai-qwen3")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GRAPHAI_OLLAMA_MODEL", None)
            cands = _resolve_ollama_model_candidates()
            self.assertEqual(cands[:3], ["graphai-qwen3", "graphai-qwen2.5", "qwen2.5:3b"])

        rows = [
            {"supplier_col": "Alpha Ltd", "amt_col": "12,500.50", "note_col": ""},
            {"supplier_col": "Beta Ltd", "amt_col": "8000", "note_col": "urgent"},
            {"supplier_col": "Alpha Ltd", "amt_col": "-250.00", "note_col": ""},
        ]
        profiles = _compute_column_profiles(["supplier_col", "amt_col", "note_col"], rows)
        self.assertEqual(profiles["supplier_col"]["distinct_count"], 2)
        self.assertEqual(profiles["supplier_col"]["non_empty_ratio"], 1.0)
        self.assertEqual(profiles["supplier_col"]["numeric_ratio"], 0.0)
        self.assertEqual(profiles["amt_col"]["numeric_ratio"], 1.0)
        self.assertAlmostEqual(profiles["note_col"]["non_empty_ratio"], 0.333, places=2)

    def test_schema_map_404_fallback_and_self_loop_prevention(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "odd_ledger.csv"
            csv_path.write_text(
                "party_tax,party_title,doc_code,gross_val,fraud_label\n"
                "0101234567,Cong Ty Thien Ha,HD-01,95000000,1\n"
                "0107654321,Cong Ty Dai Duong,HD-02,42000000,0\n",
                encoding="utf-8",
            )

            captured_requests: list[dict] = []
            captured_timeouts: list[float] = []

            def fake_urlopen(req, timeout=12.0):
                captured_timeouts.append(timeout)
                payload = json.loads(req.data.decode("utf-8"))
                captured_requests.append(payload)
                if payload["model"] == "graphai-qwen3":
                    raise HTTPError(req.full_url, 404, "model 'graphai-qwen3' not found", hdrs=None, fp=None)
                # Model hallucinates self-loop (same col for seller & buyer) + fake header
                return _FakeHttpResp({
                    "response": json.dumps({
                        "seller_tax_id": "party_tax",
                        "buyer_tax_id": "party_tax",
                        "seller_name": "party_title",
                        "buyer_name": "party_title",
                        "invoice_number": "doc_code",
                        "total_amount": "gross_val",
                        "bank_account": "INVENTED_BANK_COL",
                    })
                })

            with patch.dict(
                os.environ,
                {"GRAPHAI_OLLAMA_URL": "http://127.0.0.1:11434/api/generate", "GRAPHAI_OLLAMA_MODEL": "graphai-qwen3"},
                clear=False,
            ):
                with patch("Tang_1_Data_Ingestion.real_dataset_adapter.urlopen", side_effect=fake_urlopen):
                    prev = preview_dataset(csv_path, "odd_ledger.csv", use_ai_mapper=True)

            self.assertEqual(captured_timeouts, [70.0, 70.0])
            self.assertEqual([r["model"] for r in captured_requests], ["graphai-qwen3", "graphai-qwen2.5"])
            sent_prompt = captured_requests[0]["prompt"]
            self.assertIn("[MODE: SCHEMA_MAP]", sent_prompt)
            self.assertIn("COLUMN_PROFILES", sent_prompt)
            self.assertNotIn("fraud_label", sent_prompt)

            self.assertEqual(prev.mapping_source, "ollama_ai_mapper")
            self.assertIn("graphai-qwen2.5", prev.ai_mapper_note or "")
            # Valid seller fields preserved, self-loop buyer_* cleared to None, hallucinated column dropped
            self.assertEqual(prev.mapping.seller_tax_id, "party_tax")
            self.assertIsNone(prev.mapping.buyer_tax_id)
            self.assertEqual(prev.mapping.seller_name, "party_title")
            self.assertIsNone(prev.mapping.buyer_name)
            self.assertIsNone(prev.mapping.bank_account)

            # Normalization produces distinct seller/buyer entities (no self-invoice)
            batch = normalize_dataset_to_batch(csv_path, "odd_ledger.csv", mapping=prev.mapping, max_rows=10)
            self.assertEqual(len(batch.invoices), 2)
            for inv in batch.invoices:
                self.assertNotEqual(inv.seller_tax_id, inv.buyer_tax_id)


class DualModelWebServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.finding = {
            "finding_id": "F-DUAL-1",
            "rule_id": "R001",
            "risk_type": "CIRCULAR_INVOICING",
            "companies": ["0108889991", "0108889992"],
            "risk_score": 88.0,
            "explanation": "Chu trình hóa đơn khép kín giữa Sao Mai và Bình Minh.",
            "fraud_label": "SECRET_DO_NOT_LEAK",
        }
        findings_file = root / "findings.json"
        findings_file.write_text(json.dumps([self.finding], ensure_ascii=False), encoding="utf-8")
        for attr, val in (
            ("FINDINGS_PATH", findings_file),
            ("LIVE_FINDINGS_PATH", root / "live_findings.json"),
            ("ticket_store", TicketStore(root / "tickets.json")),
        ):
            p = patch.object(server, attr, val)
            p.start()
            self.addCleanup(p.stop)
        env = patch.dict(
            os.environ,
            {"NEO4J_PASSWORD": "", "GRAPHAI_AUTH_ENABLED": "false", "GRAPHAI_AUTH_TOKENS": ""},
            clear=False,
        )
        env.start()
        self.addCleanup(env.stop)
        self.client = TestClient(server.app)
        self.addCleanup(self.client.close)

    def test_exact_18_routes_and_backward_compatible_error_codes(self) -> None:
        self.assertEqual(len(server.app.routes), 18)
        # Empty request (neither finding_id nor question) -> 422
        empty_resp = self.client.post("/api/workflow/investigate", json={})
        self.assertEqual(empty_resp.status_code, 422)
        # Unknown finding without question -> 404
        missing_resp = self.client.post("/api/workflow/investigate", json={"finding_id": "NO-SUCH-ID"})
        self.assertEqual(missing_resp.status_code, 404)
        # Known finding without question while Neo4j disconnected -> 503
        offline_resp = self.client.post("/api/workflow/investigate", json={"finding_id": "F-DUAL-1"})
        self.assertEqual(offline_resp.status_code, 503)

    def test_copilot_works_without_finding_and_with_disconnected_neo4j_without_hallucinating(self) -> None:
        with patch("Tang_4_Dashboard.server.urlopen", side_effect=URLError("offline")):
            resp = self.client.post(
                "/api/workflow/investigate",
                json={
                    "finding_id": None,
                    "question": "Trên trang web hiện có bao nhiêu nút Neo4j và cảnh báo nào?",
                    "web_context": {"active_tab": "tab-ingest", "active_tab_label": "Bước 1 — Hóa đơn & Nạp tệp"},
                    "chat_history": [],
                },
            )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "COPILOT_ANSWERED")
        self.assertEqual(body["answer_source"], "deterministic_fallback")
        self.assertIn("chưa kết nối", body["copilot_answer"].lower())
        self.assertIn("F-DUAL-1", body["copilot_answer"])
        # Must not invent random 10-digit tax IDs when no finding was selected
        self.assertEqual(re.findall(r"\b\d{10}\b", body["copilot_answer"]), [])

    def test_copilot_web_chat_ollama_404_fallback_and_zero_label_leakage(self) -> None:
        captured: list[dict] = []
        captured_timeouts: list[float] = []

        def fake_chat_urlopen(req, timeout=15.0):
            captured_timeouts.append(timeout)
            payload = json.loads(req.data.decode("utf-8"))
            captured.append(payload)
            if payload["model"] == "graphai-qwen3":
                raise HTTPError(req.full_url, 404, "not found", hdrs=None, fp=None)
            return _FakeHttpResp({
                "response": "<think>internal</think>Hiện hệ thống ghi nhận 1 cảnh báo F-DUAL-1 (R001, 88.0 điểm) và Neo4j chưa kết nối."
            })

        with patch.dict(
            os.environ,
            {"GRAPHAI_OLLAMA_URL": "http://127.0.0.1:11434/api/generate", "GRAPHAI_OLLAMA_MODEL": "graphai-qwen3"},
            clear=False,
        ):
            with patch("Tang_4_Dashboard.server.urlopen", side_effect=fake_chat_urlopen):
                resp = self.client.post(
                    "/api/workflow/investigate",
                    json={
                        "finding_id": "F-DUAL-1",
                        "question": "Tóm tắt trạng thái cảnh báo đang mở trên trang web?",
                        "web_context": {
                            "active_tab": "tab-rules",
                            "risk_label": "MUST_BE_STRIPPED",
                            "dataset_preview_summary": {"filename": "hmrc.csv", "headers": ["Entity", "Supplier"]},
                        },
                        "chat_history": [{"role": "user", "content": "Xin chào"}],
                    },
                )

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["answer_source"], "ollama_live")
        self.assertEqual(body["model_used"], "graphai-qwen2.5")
        self.assertNotIn("<think>", body["copilot_answer"])
        self.assertIn("F-DUAL-1", body["copilot_answer"])

        self.assertEqual(captured_timeouts, [70.0, 70.0])
        self.assertEqual([c["model"] for c in captured], ["graphai-qwen3", "graphai-qwen2.5"])
        self.assertIn("[MODE: WEB_CHAT]", captured[0]["system"])
        self.assertIn("LIVE_WEB_STATE", captured[0]["prompt"])
        self.assertIn("graph_inventory", captured[0]["prompt"])
        self.assertNotIn("fraud_label", captured[0]["prompt"])
        self.assertNotIn("SECRET_DO_NOT_LEAK", captured[0]["prompt"])
        self.assertNotIn("risk_label", captured[0]["prompt"])
        self.assertNotIn("MUST_BE_STRIPPED", captured[0]["prompt"])
        self.assertEqual(captured[0]["options"]["temperature"], 0.25)
        self.assertEqual(captured[0]["options"]["top_p"], 0.8)
        self.assertEqual(captured[0]["options"]["presence_penalty"], 0.5)

    def test_copilot_ssrf_guard_blocks_remote_ollama_url(self) -> None:
        with patch.dict(os.environ, {"GRAPHAI_OLLAMA_URL": "http://10.0.0.5:11434/api/generate"}, clear=False):
            with patch("Tang_4_Dashboard.server.urlopen") as mocked_open:
                resp = self.client.post(
                    "/api/workflow/investigate",
                    json={"finding_id": None, "question": "Hướng dẫn cách nạp tệp CSV lên web?"},
                )
                mocked_open.assert_not_called()
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["answer_source"], "deterministic_fallback")
        self.assertIn("CSV", resp.json()["copilot_answer"])

    def test_copilot_routes_entity_queries_to_nl2dsl_when_subgraph_present(self) -> None:
        ctx = _sample_ctx()
        resp = self.client.post(
            "/api/workflow/investigate",
            json={
                "finding_id": "F-DUAL-1",
                "question": "Doanh nghiệp nào vừa dùng tài khoản ngân hàng BA-7788 vừa xuất hóa đơn?",
                "web_context": {"evidence_context": ctx.model_dump(mode="json")},
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["answer_source"], "nl2dsl_symbolic")
        self.assertIn("dsl_result", body)
        self.assertEqual(body["dsl_result"]["matched_node_ids"], ["Company:0108889991"])

    def test_investigate_assessed_attaches_finhrm_gnn_audit_and_separates_roles(self) -> None:
        ctx = _sample_ctx()
        row = {
            "nodes": [n.model_dump(mode="json") for n in ctx.nodes],
            "edges": [e.model_dump(mode="json") for e in ctx.edges],
        }
        driver, tx = MagicMock(), MagicMock()
        tx.run.return_value = [row]
        driver.session.return_value.__enter__.return_value.execute_read.side_effect = lambda fn: fn(tx)

        class _StubRepo:
            def trade_edges(self):
                return [TradeEdge("0108889991", "0108889992", (InvoiceRef("INV-9001", date(2026, 2, 1), 250_000_000.0),)),
                        TradeEdge("0000000001", "0000000002", (InvoiceRef("UNRELATED", date(2026, 2, 1), 1.0),))]

        mocked_gnn = {
            "model_status": "loaded",
            "node_scores": {"Company:0108889991": 91.2, "Invoice:INV-9001": 84.5},
            "company_scores": {"0108889991": 91.2, "0108889992": 76.4},
            "max_gnn_risk": 91.2,
            "top_explanation_path": ["Company:0108889991", "e-inv-1", "Invoice:INV-9001"],
            "hl_pointer_trace": [{"step": 1, "top_relation": "ISSUED", "halt_prob": 0.89}],
            "latency_ms": 3.8,
        }

        self.assertEqual(server.DashboardSmartReasoner().timeout_seconds, 70.0)

        with (
            patch.object(server, "_get_neo4j_driver", return_value=driver),
            patch.object(server, "_repository", return_value=_StubRepo()),
            patch.object(server, "_score_context_with_gnn", return_value=mocked_gnn),
            patch("Tang_4_Dashboard.server.DashboardSmartReasoner.reason", side_effect=RuntimeError("offline")),
        ):
            resp = self.client.post("/api/workflow/investigate", json={"finding_id": "F-DUAL-1"})

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ASSESSED")
        self.assertEqual(body["gnn_audit"]["model_status"], "loaded")
        self.assertAlmostEqual(body["gnn_audit"]["max_gnn_risk"], 91.2)
        self.assertIn("GNN", "\n".join(body["steps"][1]["details"]))
        self.assertEqual(body["steps"][3]["source_mode"], "fallback")
        self.assertNotIn("0000000001", str(body["steps"][1]["details"]))
        self.assertEqual(body["decision_comparison"]["local_ai_reasoner"]["behavioral_motive"],
                         body["ai_draft"]["explanation_vi"])
        self.assertEqual(body["decision_comparison"]["deterministic_rule"]["decision"],
                         body["assessment"]["decision"])
        self.assertIn("deterministic_rule", body["decision_comparison"])
        self.assertIn("local_ai_reasoner", body["decision_comparison"])
        self.assertIn("finhrm_gnn", body["decision_comparison"])
        self.assertEqual(body["decision_comparison"]["finhrm_gnn"]["max_gnn_risk"], "91.2/100")

        # Verify HTML exposes FinHRM-GNN audit card and dual-model controls
        html = self.client.get("/").text
        self.assertIn('id="finhrm-gnn-audit-card"', html)
        self.assertIn('id="gnn-model-status-badge"', html)
        self.assertIn('id="btn-highlight-gnn-path"', html)
        self.assertIn('id="btn-graph-highlight-gnn"', html)
        self.assertIn("graphai-qwen3", html)


if __name__ == "__main__":
    unittest.main()
