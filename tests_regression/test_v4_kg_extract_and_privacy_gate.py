"""Regression tests for GraphAI v4: Tier 1 PII Privacy Gate, [MODE: KG_EXTRACT], HITL API, and v4 checkpoints."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from Tang_1_Data_Ingestion.real_dataset_adapter import (
    _is_leading_zero_code,
    _request_ollama_schema_map,
    mask_sample_rows_for_llm,
)
from Tang_3_Multi_Agent.kg_extractor import extract_kg_from_text, validate_kg_extraction
from Tang_3_Multi_Agent.train_model.build_v4_qwen38_dataset import build_v4_bundle
from Tang_3_Multi_Agent.train_model.fetch_v4_kg_extract_sources import harvest_all_v4_kg_sources
from Tang_4_Dashboard import server

ROOT = Path(__file__).resolve().parents[1]
V4_BUNDLE_DIR = ROOT / "DU LIEU KIEM TRA" / "7-12" / "qwen38_v4_bundle"
V4_RAW_DIR = ROOT / "DU LIEU KIEM TRA" / "7-12" / "kg_extract_raw"


class _FakeUrllibResp:
    def __init__(self, payload: dict):
        self.raw = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return self.raw.read()


class V4PrivacyGateAndKGExtractTests(unittest.TestCase):
    def test_tier1_privacy_gate_masks_pii_preserves_leading_zeros_and_distinct_parties(self) -> None:
        self.assertTrue(_is_leading_zero_code("0101234567"))
        self.assertTrue(_is_leading_zero_code("001234"))
        self.assertFalse(_is_leading_zero_code("123456"))

        headers = ["seller_name", "seller_mst", "buyer_name", "buyer_mst", "bank_stk", "email", "inv_no", "total_vnd"]
        rows = [
            {
                "seller_name": "Công ty TNHH Bình Minh",
                "seller_mst": "0101234567",
                "buyer_name": "Công ty CP Hoàng Hà",
                "buyer_mst": "0309876543",
                "bank_stk": "001100998877",
                "email": "kt@binhminh.vn",
                "inv_no": "HD-2026-001",
                "total_vnd": "150000000",
            }
        ]
        masked_rows, profiles = mask_sample_rows_for_llm(headers, rows)
        row_dump = json.dumps(masked_rows, ensure_ascii=False)
        prof_dump = json.dumps(profiles, ensure_ascii=False)
        for secret in ("0101234567", "0309876543", "001100998877", "kt@binhminh.vn", "Bình Minh", "Hoàng Hà"):
            self.assertNotIn(secret, row_dump)
            self.assertNotIn(secret, prof_dump)

        # Distinct counterparties stay distinguishable via per-request tokens
        self.assertNotEqual(masked_rows[0]["seller_mst"], masked_rows[0]["buyer_mst"])
        self.assertIn("leading_zero_ratio", profiles["seller_mst"])
        self.assertEqual(profiles["seller_mst"]["leading_zero_ratio"], 1.0)
        self.assertNotIn("sample_values", profiles["seller_mst"])

        captured_prompts: list[str] = []

        def fake_urlopen(req, timeout=30):
            body = json.loads(req.data.decode("utf-8"))
            captured_prompts.append(body["prompt"])
            return _FakeUrllibResp({"response": json.dumps({"seller_tax_id": "seller_mst", "buyer_tax_id": "buyer_mst"})})

        with patch.dict(os.environ, {"GRAPHAI_OLLAMA_URL": "http://127.0.0.1:11434/api/generate"}, clear=False):
            with patch("Tang_1_Data_Ingestion.real_dataset_adapter.urlopen", side_effect=fake_urlopen):
                mapping, _ = _request_ollama_schema_map(headers, rows)

        self.assertIsNotNone(mapping)
        self.assertEqual(len(captured_prompts), 1)
        for secret in ("0101234567", "0309876543", "001100998877", "kt@binhminh.vn"):
            self.assertNotIn(secret, captured_prompts[0])

    def test_kg_extractor_validates_exact_span_blocks_hallucination_and_gates_pending(self) -> None:
        source_text = (
            "Công ty Cổ phần Nam Phát (MST: 0101234567) sở hữu 51% vốn tại Công ty TNHH Á Châu. "
            "Ngoài ra, Tập đoàn Hải Dương dự kiến có thể hợp tác với Công ty TNHH Á Châu trong năm sau."
        )
        raw_model_payload = {
            "nodes": [
                {"id": "n1", "type": "Company", "label": "Công ty Cổ phần Nam Phát", "properties": {"tax_id": "0101234567"}},
                {"id": "n2", "type": "Company", "label": "Công ty TNHH Á Châu", "properties": {}},
                {"id": "n3", "type": "Company", "label": "Tập đoàn Hải Dương", "properties": {}},
            ],
            "edges": [
                {
                    "source": "n1",
                    "target": "n2",
                    "type": "OWNS_STAKE",
                    "confidence": 0.94,
                    "review_status": "accepted",
                    "source_doc_id": "doc_test",
                    "evidence_span": "Công ty Cổ phần Nam Phát (MST: 0101234567) sở hữu 51% vốn tại Công ty TNHH Á Châu.",
                },
                {
                    "source": "n3",
                    "target": "n2",
                    "type": "CONTRACTED_WITH",
                    "confidence": 0.95,
                    "review_status": "accepted",  # Should be forced to pending due to tentative modifiers ("dự kiến", "có thể")!
                    "source_doc_id": "doc_test",
                    "evidence_span": "Ngoài ra, Tập đoàn Hải Dương dự kiến có thể hợp tác với Công ty TNHH Á Châu trong năm sau.",
                },
                {
                    "source": "n1",
                    "target": "n3",
                    "type": "PAID_TO",
                    "confidence": 0.99,
                    "review_status": "accepted",
                    "source_doc_id": "doc_test",
                    "evidence_span": "Bằng chứng bịa hoàn toàn không có trong văn bản gốc.",
                },
                {
                    "source": "n1",
                    "target": "n1",  # Self-loop must be dropped
                    "type": "RELATED_PARTY",
                    "confidence": 0.90,
                    "review_status": "accepted",
                    "source_doc_id": "doc_test",
                    "evidence_span": "Công ty Cổ phần Nam Phát (MST: 0101234567)",
                },
            ],
        }
        res = validate_kg_extraction(raw_model_payload, source_text, "doc_test")
        self.assertEqual(len(res.edges), 2)
        self.assertEqual(res.accepted_count, 1)
        self.assertEqual(res.pending_count, 1)
        self.assertEqual(res.rejected_count, 2)
        self.assertEqual(res.edges[0].review_status, "accepted")
        self.assertEqual(res.edges[1].review_status, "pending")
        self.assertIsNotNone(res.edges[0].char_start)

        # Deterministic offline fallback works & enforces remote HTTPS block
        det = extract_kg_from_text(source_text, source_doc_id="det_doc", use_ollama=False)
        self.assertEqual(det.extraction_source, "deterministic_fallback")
        self.assertGreaterEqual(len(det.nodes), 2)
        self.assertTrue(all(e.review_status == "pending" for e in det.edges))

        with patch.dict(os.environ, {"GRAPHAI_ALLOW_REMOTE_OLLAMA": "0"}, clear=False):
            with self.assertRaises(ValueError):
                extract_kg_from_text(source_text, use_ollama=True, ollama_url="https://remote.modal.run/api/generate")

    def test_dashboard_investigate_working_kg_preserves_18_routes_and_hitl_filter(self) -> None:
        self.assertEqual(len(server.app.routes), 18)
        client = TestClient(server.app)
        self.addCleanup(client.close)

        text = "Công ty Cổ phần Nam Phát (MST: 0101234567) sở hữu 60% vốn tại Công ty TNHH Á Châu."
        with patch.dict(os.environ, {"GRAPHAI_AUTH_ENABLED": "false"}, clear=False):
            r_ext = client.post(
                "/api/workflow/investigate",
                json={"action": "extract_kg", "kg_text": text, "use_ollama": False},
            )
            self.assertEqual(r_ext.status_code, 200)
            body_ext = r_ext.json()
            self.assertEqual(body_ext["status"], "KG_EXTRACTED")
            wk = body_ext["working_kg"]
            self.assertGreaterEqual(len(wk["nodes"]), 2)

            # Commit filters out pending edges cleanly and commits ONLY accepted edges
            mock_driver = MagicMock()
            wk_mixed = {
                "nodes": [
                    {"id": "n1", "type": "Company", "label": "Nam Phát", "properties": {"tax_id": "0101234567"}},
                    {"id": "n2", "type": "Company", "label": "Á Châu", "properties": {"tax_id": "0309876543"}},
                ],
                "edges": [
                    {
                        "source": "n1",
                        "target": "n2",
                        "type": "OWNS_STAKE",
                        "confidence": 0.92,
                        "review_status": "accepted",
                        "source_doc_id": "doc1",
                        "evidence_span": text,
                    },
                    {
                        "source": "n1",
                        "target": "n2",
                        "type": "CONTRACTED_WITH",
                        "confidence": 0.65,
                        "review_status": "pending",
                        "source_doc_id": "doc1",
                        "evidence_span": text,
                    },
                ],
            }
            with patch.object(server, "_get_neo4j_driver", return_value=mock_driver):
                r_com = client.post(
                    "/api/workflow/investigate",
                    json={"action": "commit_working_kg", "working_kg": wk_mixed},
                )
            self.assertEqual(r_com.status_code, 200)
            com_json = r_com.json()
            self.assertEqual(com_json["status"], "WORKING_KG_COMMITTED")
            self.assertEqual(com_json["edges_merged"], 1)
            self.assertEqual(com_json["skipped_unapproved"], 1)

        # Viewer role cannot commit working KG when auth enabled
        tok_cfg = json.dumps({"viewer-token-123456789012345678901234": {"role": "viewer", "actor": "v1"}})
        with patch.dict(os.environ, {"GRAPHAI_AUTH_ENABLED": "true", "GRAPHAI_AUTH_TOKENS": tok_cfg}, clear=False):
            r_forbid = client.post(
                "/api/workflow/investigate",
                headers={"Authorization": "Bearer viewer-token-123456789012345678901234"},
                json={"action": "commit_working_kg", "working_kg": {"nodes": [], "edges": []}},
            )
            self.assertEqual(r_forbid.status_code, 403)

    def test_v4_bundle_invariants_and_resumable_checkpoint_skip(self) -> None:
        if not V4_BUNDLE_DIR.exists():
            self.skipTest("Optional local v4 bundle directory not present")

        manifest = json.loads((V4_BUNDLE_DIR / "manifest_v4.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_version"], "graphai-qwen38-real-v4")
        self.assertEqual(manifest["synthetic_records"], 0)
        self.assertEqual(manifest["forbidden_key_leaks"], 0)
        self.assertEqual(manifest["schema_map_raw_pii_leaks"], 0)
        self.assertEqual(manifest["cross_split_group_overlap"], 0)
        self.assertEqual(manifest["duplicate_sft_prompts"], 0)
        self.assertEqual(manifest["kg_extract_span_verified"], manifest["kg_extract_span_total"])
        self.assertEqual(manifest["holdout_mode_counts"], {m: 250 for m in ("AUDIT_JSON", "KG_EXTRACT", "NL2DSL", "SCHEMA_MAP", "WEB_CHAT")})
        self.assertEqual(manifest["holdout_kg_vn_cafef_count"], 100)

        # Re-running with resume=True skips completed harvester & builder checkpoints instantaneously
        res_harv = harvest_all_v4_kg_sources(V4_RAW_DIR, resume=True)
        self.assertEqual(res_harv["sources"]["cafef_vn"]["status"], "done")
        res_b = build_v4_bundle(V4_BUNDLE_DIR, raw_kg_dir=V4_RAW_DIR, resume=True)
        self.assertEqual(res_b["schema_version"], "graphai-qwen38-real-v4")

    def test_kg_table_requires_source_grounding_and_location_requires_an_assertion(self) -> None:
        table = "| Chỉ tiêu | Giá trị |\n|---|---|\n| Doanh thu | 100 |"
        company = {"id": "c", "type": "Company", "label": "Công ty CP Sao Mai"}
        self.assertEqual(validate_kg_extraction({"nodes": [company]}, table, "table").nodes, [])
        named_table = table + "\n| Công ty CP Sao Mai | 200 |"
        self.assertEqual(len(validate_kg_extraction({"nodes": [company]}, named_table, "table").nodes), 1)

        address = {"id": "a", "type": "Address", "label": "Đà Nẵng"}
        unrelated = "Công ty CP Sao Mai tham dự hội thảo tại Đà Nẵng."
        registered = "Công ty CP Sao Mai đặt trụ sở tại Đà Nẵng."
        for span, expected in ((unrelated, 0), (registered, 1)):
            with self.subTest(span=span):
                edge = {"source": "c", "target": "a", "type": "REGISTERED_AT", "evidence_span": span,
                        "confidence": 0.99, "review_status": "accepted"}
                result = validate_kg_extraction({"nodes": [company, address], "edges": [edge]}, span, "location")
                self.assertEqual(len(result.edges), expected)

        facts = "Công ty CP Sao Mai dự họp. Tài khoản Demo Account được công bố trong một vụ kiện khác."
        account = {"id": "b", "type": "BankAccount", "label": "Demo Account"}
        unrelated = {"source": "c", "target": "b", "type": "RELATED_PARTY", "evidence_span": facts}
        self.assertFalse(validate_kg_extraction({"nodes": [company, account], "edges": [unrelated]}, facts, "account").edges)

        union = {"id": "u", "type": "Company", "label": "Example Union"}
        person = {"id": "p", "type": "Person", "label": "Ms Example"}
        facts = "Example Union filed suit and the court was told Ms Example allegedly established an account named Demo Account."
        wrong_bank = {"source": "u", "target": "b", "type": "USES_BANK", "evidence_span": facts,
                      "confidence": 0.99, "review_status": "accepted"}
        correct_bank = {**wrong_bank, "source": "p"}
        bank_result = validate_kg_extraction({"nodes": [union, person, account], "edges": [wrong_bank, correct_bank]},
                                             facts, "bank")
        self.assertEqual([(edge.source, edge.review_status) for edge in bank_result.edges], [("p", "pending")])

        partner = {"id": "p", "type": "Company", "label": "Công ty CP Đại Dương"}
        facts = "Công ty CP Sao Mai nắm giữ 65% vốn tại Công ty CP Đại Dương."
        parent = {"source": "p", "target": "c", "type": "SUBSIDIARY_OF", "evidence_span": facts}
        self.assertFalse(validate_kg_extraction({"nodes": [company, partner], "edges": [parent]}, facts, "ownership").edges)

    def test_long_kg_document_keeps_original_offsets_after_a_failed_window(self) -> None:
        clause = "Công ty CP Sao Mai đặt trụ sở tại Đà Nẵng."
        text = "  " + ("Dữ liệu tổng hợp " + "x" * 700 + ".\r\n") * 10 + clause + "  "
        payload = {
            "nodes": [{"id": "c", "type": "Company", "label": "Công ty CP Sao Mai"},
                      {"id": "a", "type": "Address", "label": "Đà Nẵng"}],
            "edges": [{"source": "c", "target": "a", "type": "REGISTERED_AT", "evidence_span": clause,
                       "confidence": 0.99, "review_status": "accepted"}],
        }
        calls = []

        def model(request, timeout):
            prompt = json.loads(request.data)["prompt"]
            calls.append(prompt)
            if len(calls) == 1:
                raise TimeoutError()
            return _FakeUrllibResp({"response": json.dumps(payload if clause in prompt else {"nodes": [], "edges": []})})

        with patch("Tang_3_Multi_Agent.kg_extractor.urlopen", side_effect=model):
            result = extract_kg_from_text(text, ollama_url="http://127.0.0.1:11434/api/generate")
        self.assertEqual(result.extraction_source, "ollama_kg_extract")
        self.assertTrue(result.warnings)
        self.assertEqual(len(result.edges), 1)
        edge = result.edges[0]
        self.assertEqual(edge.char_start, text.index(clause))
        self.assertEqual(text[edge.char_start:edge.char_end], edge.evidence_span)

        with patch("Tang_3_Multi_Agent.kg_extractor.urlopen", side_effect=TimeoutError):
            fallback = extract_kg_from_text(text, ollama_url="http://127.0.0.1:11434/api/generate")
        self.assertEqual(fallback.extraction_source, "deterministic_fallback")
        self.assertTrue(any(note.startswith("Chưa xử lý được đoạn") for note in fallback.warnings))

    def test_kg_extractor_sentence_window_merges_aliases_and_preserves_multiedges(self) -> None:
        dense_text = (
            "Công ty CP Sao Mai đã ký hợp đồng mua thép với Công ty TNHH Đại Dương trị giá 15 tỷ đồng. "
            "Ngoài ra, ban lãnh đạo Sao Mai dự kiến có thể sẽ góp vốn vào Công ty CP Hải Phong trong quý tới."
        )
        chunk1 = {
            "nodes": [
                {"id": "n1", "type": "Company", "label": "Công ty CP Sao Mai", "properties": {}},
                {"id": "n2", "type": "Company", "label": "Công ty TNHH Đại Dương", "properties": {}},
            ],
            "edges": [
                {
                    "source": "n1",
                    "target": "n2",
                    "type": "CONTRACTED_WITH",
                    "confidence": 0.95,
                    "review_status": "accepted",
                    "source_doc_id": "dense_doc",
                    "evidence_span": "Công ty CP Sao Mai đã ký hợp đồng mua thép với Công ty TNHH Đại Dương trị giá 15 tỷ đồng.",
                }
            ],
        }
        chunk2 = {
            "nodes": [
                {"id": "a1", "type": "Company", "label": "Sao Mai", "properties": {}},
                {"id": "a2", "type": "Company", "label": "Công ty CP Hải Phong", "properties": {}},
            ],
            "edges": [
                {
                    "source": "a1",
                    "target": "a2",
                    "type": "OWNS_STAKE",
                    "confidence": 0.88,
                    "review_status": "pending",
                    "source_doc_id": "dense_doc",
                    "evidence_span": "Ngoài ra, ban lãnh đạo Sao Mai dự kiến có thể sẽ góp vốn vào Công ty CP Hải Phong trong quý tới.",
                }
            ],
        }
        incorrect = {
            "nodes": [chunk1["nodes"][0], {"id": "n2", "type": "Contract", "label": "hợp đồng mua thép"}],
            "edges": chunk1["edges"],
        }
        with patch.dict(os.environ, {"GRAPHAI_OLLAMA_URL": "http://127.0.0.1:11434/api/generate"}, clear=False):
            with patch(
                "Tang_3_Multi_Agent.kg_extractor.urlopen",
                side_effect=[_FakeUrllibResp({"response": json.dumps(chunk)}) for chunk in (incorrect, chunk1, chunk2)],
            ) as mocked_open:
                res = extract_kg_from_text(dense_text, source_doc_id="dense_doc", use_ollama=True)

        self.assertEqual(mocked_open.call_count, 3)
        self.assertEqual(res.extraction_source, "ollama_kg_extract")
        self.assertEqual(len([node for node in res.nodes if node.type == "Company"]), 3)
        self.assertEqual(len(res.edges), 2)
        self.assertEqual([e.type for e in res.edges], ["CONTRACTED_WITH", "OWNS_STAKE"])
        self.assertEqual(res.edges[0].review_status, "accepted")
        self.assertEqual(res.edges[1].review_status, "pending")
        self.assertEqual(res.edges[0].source, res.edges[1].source)
        self.assertEqual(next(n.label for n in res.nodes if n.id == res.edges[0].target), "Công ty TNHH Đại Dương")

        omitted = {"nodes": incorrect["nodes"], "edges": []}
        with patch("Tang_3_Multi_Agent.kg_extractor.urlopen", side_effect=[
            _FakeUrllibResp({"response": json.dumps(chunk)}) for chunk in (omitted, omitted, chunk2)
        ]):
            recovered = extract_kg_from_text(dense_text, ollama_url="http://127.0.0.1:11434/api/generate")
        recovered_edge = next(edge for edge in recovered.edges if edge.type == "CONTRACTED_WITH")
        self.assertEqual(recovered_edge.review_status, "accepted")
        self.assertEqual(next(n.label for n in recovered.nodes if n.id == recovered_edge.target), "Công ty TNHH Đại Dương")
        self.assertEqual(dense_text[recovered_edge.char_start:recovered_edge.char_end], recovered_edge.evidence_span)
        self.assertTrue(any(note.startswith("Khôi phục") for note in recovered_edge.validation_notes))

        english = "This Agreement was announced. The license agreement entered into by North Shore Inc. and Example Capital LP effective on 2026-10-01."
        no_facts = {"response": json.dumps({"nodes": [], "edges": []})}
        with patch("Tang_3_Multi_Agent.kg_extractor.urlopen", side_effect=lambda *a, **k: _FakeUrllibResp(no_facts)):
            result = extract_kg_from_text(english, ollama_url="http://127.0.0.1:11434/api/generate")
        edge = result.edges[0]
        parties = {n.id: n.label for n in result.nodes}
        self.assertEqual((parties[edge.source], edge.type, parties[edge.target]),
                         ("North Shore Inc.", "CONTRACTED_WITH", "Example Capital LP"))
        self.assertEqual(english[edge.char_start:edge.char_end], edge.evidence_span)


if __name__ == "__main__":
    unittest.main()
