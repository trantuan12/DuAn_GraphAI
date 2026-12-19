"""Regression tests for Packages C & D: GNN locked validation threshold, strict masking, KG_EXTRACT fixes, and LocalReasoner R003 guards."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from Tang_3_Multi_Agent.chief_risk import ChiefRiskAgent
from Tang_3_Multi_Agent.evidence_retrieval import EvidenceSubgraphRetriever
from Tang_3_Multi_Agent.gnn_hrm import GraphRiskGNN, featurize_evidence_context
from Tang_3_Multi_Agent.graph_audit import GraphAuditAgent
from Tang_3_Multi_Agent.inspector import UnavailableRegistryProvider
from Tang_3_Multi_Agent.kg_extractor import (
    _merge_kg_payloads,
    extract_kg_from_text,
    validate_kg_extraction,
)
from Tang_3_Multi_Agent.local_reasoner import LocalReasonerError, OllamaLocalReasoner
from Tang_3_Multi_Agent.models import EvidenceContext, EvidenceEdge, EvidenceNode
from Tang_3_Multi_Agent.train_model.train_gnn_hrm import (
    QueryTaskRecord,
    evaluate_model,
    select_optimal_risk_threshold,
)
from Tang_3_Multi_Agent.workflow import InvestigationWorkflow


def _build_dummy_risk_records(labels_per_sub: list[list[float]]) -> list[QueryTaskRecord]:
    records: list[QueryTaskRecord] = []
    for idx, ys in enumerate(labels_per_sub):
        c1 = f"Company:C{idx}A"
        c2 = f"Company:C{idx}B"
        inv = f"Invoice:I{idx}"
        ctx = EvidenceContext(
            finding_id=f"SYN-{idx}",
            nodes=[
                EvidenceNode(id=c1, labels=["Company"], properties={"tax_id": f"C{idx}A", "name": f"Comp {idx}A"}),
                EvidenceNode(id=inv, labels=["Invoice"], properties={"invoice_key": f"I{idx}", "total_amount": 100000.0}),
                EvidenceNode(id=c2, labels=["Company"], properties={"tax_id": f"C{idx}B", "name": f"Comp {idx}B"}),
            ],
            edges=[
                EvidenceEdge(id=f"e1-{idx}", source=c1, target=inv, type="ISSUED"),
                EvidenceEdge(id=f"e2-{idx}", source=inv, target=c2, type="RECEIVED_BY"),
            ],
        )
        sample = featurize_evidence_context(ctx, finding={"rule_id": "R001", "companies": [f"C{idx}A"]})
        records.append(
            QueryTaskRecord(
                record_id=f"SYN-{idx}:1p:0",
                source_dataset="SYNTH_TEST",
                split="test",
                query_type="1p",
                sample=sample,
                gold_answer_indices=[1],
                intermediate_targets={1: [1]},
                node_risk_targets=[ys[0], 0.0, ys[1]],
                node_risk_mask=[True, False, True],
            )
        )
    return records


class PackageCGNNThresholdTests(unittest.TestCase):
    def test_select_optimal_risk_threshold_picks_val_best_and_defaults_to_050(self) -> None:
        self.assertEqual(select_optimal_risk_threshold([], []), 0.50)
        y_true = [1, 1, 0, 0]
        # Only threshold 0.35 separates [0.40, 0.38] vs [0.30, 0.25] perfectly
        y_prob = [0.40, 0.38, 0.30, 0.25]
        th = select_optimal_risk_threshold(y_true, y_prob)
        self.assertEqual(th, 0.35)

    def test_evaluate_model_locks_risk_threshold_independent_of_test_labels(self) -> None:
        model = GraphRiskGNN(d_l=64, t_steps=3, ablation_mode="full")
        recs_a = _build_dummy_risk_records([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        recs_b = _build_dummy_risk_records([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])

        res_a = evaluate_model(
            model,
            recs_a,
            device=torch.device("cpu"),
            batch_size=3,
            compute_faithfulness=False,
            risk_threshold=0.45,
        )
        res_b = evaluate_model(
            model,
            recs_b,
            device=torch.device("cpu"),
            batch_size=3,
            compute_faithfulness=False,
            risk_threshold=0.45,
        )
        self.assertEqual(res_a["risk_threshold_used"], 0.45)
        self.assertEqual(res_b["risk_threshold_used"], 0.45)
        self.assertEqual(res_a["risk_threshold_source"], "locked_validation")
        self.assertIn("legacy_test_best_macro_f1", res_a)

        res_default = evaluate_model(
            model,
            recs_a,
            device=torch.device("cpu"),
            batch_size=3,
            compute_faithfulness=False,
        )
        self.assertEqual(res_default["risk_threshold_used"], 0.50)
        self.assertEqual(res_default["risk_threshold_source"], "default_0.50")


class _FakeUrllibResp:
    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeUrllibResp":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class PackageDKGExtractorAndReasonerTests(unittest.TestCase):
    def test_k01_numeric_table_empty_and_named_table_no_hallucinated_edges(self) -> None:
        numeric_tbl = (
            "| Chỉ tiêu | Mã số | 31/03/2025 | 01/01/2025 |\n"
            "|---|---|---:|---:|\n"
            "| Tiền mặt | 111 | 150.000.000 | 95.000.000 |\n"
            "| Quỹ đầu tư phát triển | 418 | 500.000.000 | 500.000.000 |\n"
        )
        res_num = extract_kg_from_text(numeric_tbl, source_doc_id="K01_NUM", use_ollama=False)
        self.assertEqual(res_num.nodes, [])
        self.assertEqual(res_num.edges, [])

        named_tbl = (
            "| Tổ chức | Giá trị |\n|---|---|\n"
            "| Công ty CP Alpha | 1.200.000.000 |\n"
            "| Công ty TNHH Beta | 850.000.000 |\n"
        )
        payload = {
            "nodes": [
                {"id": "n1", "type": "Company", "label": "Công ty CP Alpha", "properties": {}},
                {"id": "n2", "type": "Company", "label": "Công ty TNHH Beta", "properties": {}},
            ],
            "edges": [
                {
                    "source": "n1",
                    "target": "n2",
                    "type": "CONTRACTED_WITH",
                    "confidence": 0.9,
                    "review_status": "accepted",
                    "source_doc_id": "K01_NAMED",
                    "evidence_span": "| Công ty CP Alpha | 1.200.000.000 |",
                }
            ],
        }
        res_named = validate_kg_extraction(payload, named_tbl, "K01_NAMED", model_name="test")
        self.assertEqual(len(res_named.nodes), 2)
        self.assertEqual(res_named.edges, [])

    def test_k02_contracted_accepted_and_tentative_owns_pending(self) -> None:
        src = (
            "Công ty CP Sao Mai đã ký hợp đồng mua thép với Công ty TNHH Đại Dương trị giá 15 tỷ đồng. "
            "Ngoài ra, ban lãnh đạo Công ty CP Sao Mai dự kiến có thể sẽ góp vốn vào Công ty CP Hải Phong."
        )
        span1 = "Công ty CP Sao Mai đã ký hợp đồng mua thép với Công ty TNHH Đại Dương trị giá 15 tỷ đồng."
        span2 = "Công ty CP Sao Mai dự kiến có thể sẽ góp vốn vào Công ty CP Hải Phong."
        payload = {
            "nodes": [
                {"id": "a", "type": "Company", "label": "Công ty CP Sao Mai", "properties": {}},
                {"id": "b", "type": "Company", "label": "Công ty TNHH Đại Dương", "properties": {}},
                {"id": "c", "type": "Company", "label": "Công ty CP Hải Phong", "properties": {}},
            ],
            "edges": [
                {
                    "source": "a",
                    "target": "b",
                    "type": "CONTRACTED_WITH",
                    "confidence": 0.95,
                    "review_status": "accepted",
                    "source_doc_id": "K02",
                    "evidence_span": span1,
                },
                {
                    "source": "a",
                    "target": "c",
                    "type": "OWNS_STAKE",
                    "confidence": 0.92,
                    "review_status": "accepted",
                    "source_doc_id": "K02",
                    "evidence_span": span2,
                },
            ],
        }
        res = validate_kg_extraction(payload, src, "K02", model_name="test")
        by_type = {e.type: e for e in res.edges}
        self.assertEqual(by_type["CONTRACTED_WITH"].review_status, "accepted")
        self.assertEqual(by_type["CONTRACTED_WITH"].source, "a")
        self.assertEqual(by_type["CONTRACTED_WITH"].target, "b")
        self.assertEqual(by_type["OWNS_STAKE"].review_status, "pending")

    def test_k03_cooccurrence_trap_rejected(self) -> None:
        src = (
            "Công ty TNHH Ánh Dương nộp hồ sơ đấu thầu điện mặt trời. "
            "Công ty CP Phương Nam cũng tham dự hội thảo năng lượng sạch tại Hà Nội."
        )
        payload = {
            "nodes": [
                {"id": "a", "type": "Company", "label": "Công ty TNHH Ánh Dương", "properties": {}},
                {"id": "b", "type": "Company", "label": "Công ty CP Phương Nam", "properties": {}},
            ],
            "edges": [
                {
                    "source": "a",
                    "target": "b",
                    "type": "CONTRACTED_WITH",
                    "confidence": 0.88,
                    "review_status": "accepted",
                    "source_doc_id": "K03",
                    "evidence_span": src,
                }
            ],
        }
        res = validate_kg_extraction(payload, src, "K03", model_name="test")
        self.assertEqual(res.edges, [])

    def test_k04_bank_account_context_vs_account_suffix_guard(self) -> None:
        valid_src = "Công ty CP Bắc Sơn sử dụng tài khoản 190020112233 tại Ngân hàng Vietcombank để thanh toán."
        valid_payload = {
            "nodes": [
                {"id": "c1", "type": "Company", "label": "Công ty CP Bắc Sơn", "properties": {}},
                {"id": "b1", "type": "Other", "label": "tài khoản 190020112233", "properties": {}},
            ],
            "edges": [
                {
                    "source": "c1",
                    "target": "b1",
                    "type": "USES_BANK",
                    "confidence": 0.9,
                    "review_status": "accepted",
                    "source_doc_id": "K04_OK",
                    "evidence_span": valid_src,
                }
            ],
        }
        ok_res = validate_kg_extraction(valid_payload, valid_src, "K04_OK", model_name="test")
        self.assertEqual(len(ok_res.edges), 1)
        node_types = {n.id: n.type for n in ok_res.nodes}
        self.assertEqual(node_types["b1"], "BankAccount")

        # Negative test: merely ending in "Account" without banking context MUST NOT become BankAccount
        trap_src = "Health Services Union transferred funds to National Health Development Account."
        trap_payload = {
            "nodes": [
                {"id": "c1", "type": "Company", "label": "Health Services Union", "properties": {}},
                {"id": "b1", "type": "Company", "label": "National Health Development Account", "properties": {}},
            ],
            "edges": [
                {
                    "source": "c1",
                    "target": "b1",
                    "type": "USES_BANK",
                    "confidence": 0.9,
                    "review_status": "accepted",
                    "source_doc_id": "K04_TRAP",
                    "evidence_span": trap_src,
                }
            ],
        }
        trap_res = validate_kg_extraction(trap_payload, trap_src, "K04_TRAP", model_name="test")
        self.assertEqual(trap_res.edges, [])

    def test_k05_dense_5_edges_preserved(self) -> None:
        src = (
            "Ông Trần Minh Quân là Giám đốc Công ty TNHH Thiên Long, có trụ sở tại Số 10 Láng Hạ Hà Nội, "
            "sử dụng tài khoản 190020112233 tại Ngân hàng ACB. "
            "Ngày 12/11/2026, Công ty TNHH Thiên Long đã xuất hóa đơn INV-9901 cho Công ty CP Bình Minh; "
            "ngoài ra Công ty TNHH Thiên Long nắm giữ 65% cổ phần tại Công ty TNHH Vận Tải Hoàng Hà."
        )
        k05_payload = {
            "nodes": [
                {"id": "p1", "type": "Person", "label": "Trần Minh Quân", "properties": {}},
                {"id": "c1", "type": "Company", "label": "Công ty TNHH Thiên Long", "properties": {}},
                {"id": "a1", "type": "Address", "label": "Số 10 Láng Hạ Hà Nội", "properties": {}},
                {"id": "b1", "type": "BankAccount", "label": "190020112233", "properties": {}},
                {"id": "i1", "type": "Invoice", "label": "INV-9901", "properties": {}},
                {"id": "c2", "type": "Company", "label": "Công ty CP Bình Minh", "properties": {}},
                {"id": "c3", "type": "Company", "label": "Công ty TNHH Vận Tải Hoàng Hà", "properties": {}},
            ],
            "edges": [
                {"source": "p1", "target": "c1", "type": "DIRECTS", "confidence": 0.95, "review_status": "accepted", "source_doc_id": "K05", "evidence_span": "Ông Trần Minh Quân là Giám đốc Công ty TNHH Thiên Long"},
                {"source": "c1", "target": "a1", "type": "REGISTERED_AT", "confidence": 0.94, "review_status": "accepted", "source_doc_id": "K05", "evidence_span": "Công ty TNHH Thiên Long, có trụ sở tại Số 10 Láng Hạ Hà Nội"},
                {"source": "c1", "target": "b1", "type": "USES_BANK", "confidence": 0.94, "review_status": "accepted", "source_doc_id": "K05", "evidence_span": "Công ty TNHH Thiên Long, có trụ sở tại Số 10 Láng Hạ Hà Nội, sử dụng tài khoản 190020112233 tại Ngân hàng ACB."},
                {"source": "c1", "target": "i1", "type": "ISSUED", "confidence": 0.95, "review_status": "accepted", "source_doc_id": "K05", "evidence_span": "Công ty TNHH Thiên Long đã xuất hóa đơn INV-9901 cho Công ty CP Bình Minh"},
                {"source": "i1", "target": "c2", "type": "RECEIVED_BY", "confidence": 0.95, "review_status": "accepted", "source_doc_id": "K05", "evidence_span": "đã xuất hóa đơn INV-9901 cho Công ty CP Bình Minh"},
                {"source": "c1", "target": "c3", "type": "OWNS_STAKE", "confidence": 0.94, "review_status": "accepted", "source_doc_id": "K05", "evidence_span": "Công ty TNHH Thiên Long nắm giữ 65% cổ phần tại Công ty TNHH Vận Tải Hoàng Hà."},
            ],
        }
        with patch("Tang_3_Multi_Agent.kg_extractor.urlopen", return_value=_FakeUrllibResp({"response": json.dumps(k05_payload, ensure_ascii=False)})):
            res = extract_kg_from_text(src, source_doc_id="K05", use_ollama=True)
        rel_types = {e.type for e in res.edges}
        self.assertTrue({"DIRECTS", "REGISTERED_AT", "USES_BANK", "ISSUED", "RECEIVED_BY", "OWNS_STAKE"}.issubset(rel_types))

    def test_long_text_after_sentence_8_and_after_char_6000_exact_offsets(self) -> None:
        filler = "Công ty CP Hòa Bình tiếp tục duy trì hoạt động sản xuất ổn định trong quý báo cáo. "
        sents = [f"Câu số {i + 1}: {filler}" for i in range(12)]
        # Make text > 6200 chars and place an unambiguous relation at sentence 12
        body = " ".join(sents)
        while len(body) < 6200:
            body += " " + filler
        tail = "Ông Nguyễn Văn An là Giám đốc Công ty CP Vạn Xuân tại Hà Nội."
        full_text = f"{body} {tail}"
        self.assertGreater(len(full_text), 6200)

        def fake_urlopen(req, timeout=70):
            prompt_txt = json.loads(req.data.decode("utf-8"))["prompt"]
            if "Nguyễn Văn An" in prompt_txt:
                resp_obj = {
                    "nodes": [
                        {"id": "p1", "type": "Person", "label": "Nguyễn Văn An", "properties": {}},
                        {"id": "c1", "type": "Company", "label": "Công ty CP Vạn Xuân", "properties": {}},
                    ],
                    "edges": [
                        {
                            "source": "p1",
                            "target": "c1",
                            "type": "DIRECTS",
                            "confidence": 0.94,
                            "review_status": "accepted",
                            "source_doc_id": "LONG6K",
                            "evidence_span": tail,
                        }
                    ],
                }
            else:
                resp_obj = {"nodes": [], "edges": []}
            return _FakeUrllibResp({"response": json.dumps(resp_obj, ensure_ascii=False)})

        with patch("Tang_3_Multi_Agent.kg_extractor.urlopen", side_effect=fake_urlopen):
            res = extract_kg_from_text(full_text, source_doc_id="LONG6K", use_ollama=True)

        self.assertEqual(res.extraction_source, "ollama_kg_extract")
        self.assertGreaterEqual(len(res.edges), 1)
        edge = res.edges[-1]
        self.assertGreater(edge.char_start, 6000)
        self.assertEqual(full_text[edge.char_start : edge.char_end], edge.evidence_span)

    def test_partial_timeout_and_full_failure_and_overlap_dedup(self) -> None:
        s1 = "Ông Lê Văn Nam là Giám đốc Công ty TNHH Đông Đô tại TP.HCM."
        s2 = "Công ty TNHH Đông Đô đã ký hợp đồng cung cấp thiết bị với Công ty CP Nam Việt."
        long_text = f"{s1} " + ("Đoạn thuyết minh kế toán định kỳ phục vụ kiểm toán. " * 25) + f" {s2}"

        calls = {"n": 0}

        def partial_fail_urlopen(req, timeout=70):
            calls["n"] += 1
            if calls["n"] == 1:
                return _FakeUrllibResp({
                    "response": json.dumps({
                        "nodes": [
                            {"id": "p", "type": "Person", "label": "Lê Văn Nam", "properties": {}},
                            {"id": "c", "type": "Company", "label": "Công ty TNHH Đông Đô", "properties": {}},
                        ],
                        "edges": [
                            {
                                "source": "p",
                                "target": "c",
                                "type": "DIRECTS",
                                "confidence": 0.92,
                                "review_status": "accepted",
                                "source_doc_id": "PT",
                                "evidence_span": s1,
                            }
                        ],
                    }, ensure_ascii=False)
                })
            raise TimeoutError("simulated timeout on window 2")

        with patch("Tang_3_Multi_Agent.kg_extractor.urlopen", side_effect=partial_fail_urlopen):
            res_partial = extract_kg_from_text(long_text, source_doc_id="PT", use_ollama=True)

        self.assertEqual(res_partial.extraction_source, "ollama_kg_extract")
        self.assertEqual(len(res_partial.edges), 1)
        self.assertTrue(any("Chưa xử lý được đoạn ký tự" in w for w in res_partial.warnings))

        with patch("Tang_3_Multi_Agent.kg_extractor.urlopen", side_effect=TimeoutError("all fail")):
            res_full_fail = extract_kg_from_text(long_text, source_doc_id="FF", use_ollama=True)
        self.assertEqual(res_full_fail.extraction_source, "deterministic_fallback")

        # Overlap dedup check
        merged = _merge_kg_payloads([
            {
                "nodes": [{"id": "a", "type": "Company", "label": "Công ty A"}, {"id": "b", "type": "Company", "label": "Công ty B"}],
                "edges": [{"source": "a", "target": "b", "type": "CONTRACTED_WITH", "confidence": 0.85, "review_status": "pending", "evidence_span": "Công ty A ký với Công ty B.", "char_start": 10}],
            },
            {
                "nodes": [{"id": "x", "type": "Company", "label": "Công ty A"}, {"id": "y", "type": "Company", "label": "Công ty B"}],
                "edges": [{"source": "x", "target": "y", "type": "CONTRACTED_WITH", "confidence": 0.95, "review_status": "accepted", "evidence_span": "Công ty A  ký với Công ty B.", "char_start": 10}],
            },
        ])
        self.assertEqual(len(merged["edges"]), 1)

    def test_document_context_in_prompt_never_grounds_fake_span(self) -> None:
        src = "| - Ông Khúc Chí Tùng | Thành viên Ban kiểm soát | 392 815 162 |"
        seen_prompts: list[str] = []

        def fake_urlopen(req, timeout=70):
            seen_prompts.append(json.loads(req.data.decode("utf-8"))["prompt"])
            # Simulate LLM fabricating evidence_span from document title instead of source_text
            return _FakeUrllibResp({
                "response": json.dumps({
                    "nodes": [
                        {"id": "p", "type": "Person", "label": "Khúc Chí Tùng", "properties": {}},
                        {"id": "c", "type": "Company", "label": "CTCP Bóng đèn Phích nước Rạng Đông", "properties": {}},
                    ],
                    "edges": [
                        {
                            "source": "p",
                            "target": "c",
                            "type": "DIRECTS",
                            "confidence": 0.9,
                            "review_status": "accepted",
                            "source_doc_id": "META",
                            "evidence_span": "CTCP Bóng đèn Phích nước Rạng Đông",
                        }
                    ],
                }, ensure_ascii=False)
            })

        with patch("Tang_3_Multi_Agent.kg_extractor.urlopen", side_effect=fake_urlopen):
            res = extract_kg_from_text(
                src,
                source_doc_id="META",
                use_ollama=True,
                document_context={"document_title": "BCTC Q3 2025", "issuer_company": "CTCP Bóng đèn Phích nước Rạng Đông"},
            )
        self.assertTrue(seen_prompts and "VERIFIED_DOCUMENT_METADATA" in seen_prompts[0])
        self.assertEqual(res.edges, [])

    def test_local_reasoner_r003_retry_exhaustion_and_unknown_citation_rejected(self) -> None:
        ctx = EvidenceContext(
            finding_id="R003-TEST",
            nodes=[
                EvidenceNode(id="Company:0101", labels=["Company"], properties={"tax_id": "0101", "name": "Cty A"}),
                EvidenceNode(id="Invoice:INV-1", labels=["Invoice"], properties={"invoice_key": "INV-1", "total_amount": 1e8}),
            ],
            edges=[
                EvidenceEdge(id="edge-1", source="Company:0101", target="Invoice:INV-1", type="ISSUED"),
            ],
        )
        finding = {"finding_id": "R003-TEST", "rule_id": "R003", "risk_type": "SPLIT_INVOICING", "risk_score": 78.0, "severity": "HIGH"}
        reasoner = OllamaLocalReasoner(model="graphai-qwen38-27b", max_attempts=2)

        bad_payload = {
            "decision": "HOLD",
            "confidence": 0.8,
            "explanation_vi": "Cần kiểm tra chứng từ chia nhỏ hóa đơn.",
            "cited_node_ids": ["Company:NON_EXISTENT"],
            "cited_edge_ids": ["edge-1"],
            "missing_evidence": [],
        }

        with patch("Tang_3_Multi_Agent.local_reasoner.urlopen", return_value=_FakeUrllibResp({"response": json.dumps(bad_payload)})):
            with self.assertRaises(LocalReasonerError):
                reasoner.reason(finding, ctx)

        # Verify InvestigationWorkflow marks fallback honestly when local_reasoner fails on unknown IDs
        class _EmptyRepo:
            def trade_edges(self): return []
            def shared_bank_groups(self): return []
            def b2b_invoices(self): return []
            def company_profiles(self): return []
            def duplicate_invoice_candidates(self): return []
            def blacklist_matches(self): return []
            def three_way_records(self): return []

        class _StaticRetriever:
            def retrieve(self, *args, **kwargs):
                return ctx

        wf = InvestigationWorkflow(
            repository=_EmptyRepo(),
            registry_provider=UnavailableRegistryProvider(),
            evidence_retriever=_StaticRetriever(),  # type: ignore[arg-type]
            local_reasoner=reasoner,
            ai_gate_mode="always",
        )
        with patch("Tang_3_Multi_Agent.local_reasoner.urlopen", return_value=_FakeUrllibResp({"response": json.dumps(bad_payload)})):
            out = wf.run([finding])
        draft = (out.get("ai_drafts") or [{}])[0]
        self.assertEqual(draft.get("status"), "unavailable")
        self.assertEqual(draft.get("error_type"), "LocalReasonerError")


    def test_registered_at_bctc_headers_and_event_venue_rejected(self) -> None:
        src = (
            "Tổng Công ty Khí Việt Nam – CTCP (PV GAS) "
            "Địa chỉ trụ sở chính: PV GAS TOWER, số 673 đường Nguyễn Hữu Thọ, xã Nhà Bè, Tp. Hồ Chí Minh."
        )
        ok_payload = {
            "nodes": [
                {"id": "c1", "type": "Company", "label": "Tổng Công ty Khí Việt Nam – CTCP (PV GAS)", "properties": {}},
                {"id": "a1", "type": "Address", "label": "PV GAS TOWER, số 673 đường Nguyễn Hữu Thọ, xã Nhà Bè, Tp. Hồ Chí Minh", "properties": {}},
            ],
            "edges": [
                {
                    "source": "c1",
                    "target": "a1",
                    "type": "REGISTERED_AT",
                    "confidence": 0.92,
                    "review_status": "accepted",
                    "source_doc_id": "REG_BCTC",
                    "evidence_span": src,
                }
            ],
        }
        res = validate_kg_extraction(ok_payload, src, "REG_BCTC", model_name="test")
        self.assertEqual(len(res.edges), 1)
        self.assertEqual(res.edges[0].type, "REGISTERED_AT")

        src2 = "Công ty CP Hóa phẩm Dầu khí DMC- Miền Nam - Địa chỉ: 24/8 đường Lê Thánh Tông, Vũng Tàu."
        p2 = {
            "nodes": [
                {"id": "c1", "type": "Company", "label": "Công ty CP Hóa phẩm Dầu khí DMC- Miền Nam", "properties": {}},
                {"id": "a1", "type": "Address", "label": "24/8 đường Lê Thánh Tông, Vũng Tàu", "properties": {}},
            ],
            "edges": [
                {
                    "source": "c1",
                    "target": "a1",
                    "type": "REGISTERED_AT",
                    "confidence": 0.90,
                    "review_status": "accepted",
                    "source_doc_id": "REG_SHORT",
                    "evidence_span": src2,
                }
            ],
        }
        self.assertEqual(len(validate_kg_extraction(p2, src2, "REG_SHORT", model_name="test").edges), 1)

        venue_src = "Công ty CP Sao Mai tổ chức hội nghị khách hàng tại Hà Nội."
        venue_payload = {
            "nodes": [
                {"id": "c1", "type": "Company", "label": "Công ty CP Sao Mai", "properties": {}},
                {"id": "a1", "type": "Address", "label": "Hà Nội", "properties": {}},
            ],
            "edges": [
                {
                    "source": "c1",
                    "target": "a1",
                    "type": "REGISTERED_AT",
                    "confidence": 0.9,
                    "review_status": "accepted",
                    "source_doc_id": "VENUE",
                    "evidence_span": venue_src,
                }
            ],
        }
        self.assertEqual(validate_kg_extraction(venue_payload, venue_src, "VENUE", model_name="test").edges, [])

    def test_subject_to_rejects_accounting_boilerplate_and_keeps_real_regulator(self) -> None:
        bp_src = "Công ty CP Minh Tâm lập báo cáo tài chính theo Chuẩn mực Kế toán Việt Nam và Thông tư 200/2014/TT-BTC."
        bp_payload = {
            "nodes": [
                {"id": "c1", "type": "Company", "label": "Công ty CP Minh Tâm", "properties": {}},
                {"id": "r1", "type": "RegulatoryBody", "label": "Chuẩn mực Kế toán Việt Nam", "properties": {}},
                {"id": "r2", "type": "RegulatoryBody", "label": "Thông tư 200/2014/TT-BTC", "properties": {}},
            ],
            "edges": [
                {"source": "c1", "target": "r1", "type": "SUBJECT_TO", "confidence": 0.9, "review_status": "accepted", "source_doc_id": "BP", "evidence_span": bp_src},
                {"source": "c1", "target": "r2", "type": "SUBJECT_TO", "confidence": 0.9, "review_status": "accepted", "source_doc_id": "BP", "evidence_span": bp_src},
            ],
        }
        self.assertEqual(validate_kg_extraction(bp_payload, bp_src, "BP", model_name="test").edges, [])

        real_src = "Công ty CP Minh Tâm chịu sự giám sát của Ủy ban Chứng khoán Nhà nước."
        real_payload = {
            "nodes": [
                {"id": "c1", "type": "Company", "label": "Công ty CP Minh Tâm", "properties": {}},
                {"id": "r1", "type": "RegulatoryBody", "label": "Ủy ban Chứng khoán Nhà nước", "properties": {}},
            ],
            "edges": [
                {"source": "c1", "target": "r1", "type": "SUBJECT_TO", "confidence": 0.9, "review_status": "accepted", "source_doc_id": "REG_REAL", "evidence_span": real_src},
            ],
        }
        self.assertEqual(len(validate_kg_extraction(real_payload, real_src, "REG_REAL", model_name="test").edges), 1)

    def test_generic_pronoun_and_clause_fragment_companies_rejected(self) -> None:
        src = "Công ty và công ty con cùng Ban Tổng Giám đốc lập báo cáo. Công ty Quý I năm 2025 lãi 3.048 tỷ đồng."
        payload = {
            "nodes": [
                {"id": "n1", "type": "Company", "label": "Công ty", "properties": {}},
                {"id": "n2", "type": "Company", "label": "công ty con", "properties": {}},
                {"id": "n3", "type": "Company", "label": "Ban Tổng Giám đốc", "properties": {}},
                {"id": "n4", "type": "Company", "label": "Công ty Quý I năm 2025 lãi 3.048 tỷ đồng", "properties": {}},
            ],
            "edges": [],
        }
        res = validate_kg_extraction(payload, src, "GEN", model_name="test")
        self.assertEqual(res.nodes, [])

    def test_standardized_vn_kg_benchmark_invariants(self) -> None:
        import tempfile
        from pathlib import Path
        from Tang_3_Multi_Agent.train_model.vn_eval_curate import (
            CAFEF_CORPUS_PATH, curate_standardized_vn_kg_benchmark,
        )

        if not CAFEF_CORPUS_PATH.is_file():
            self.skipTest("Local CafeF corpus not installed")


        with tempfile.TemporaryDirectory() as tmp:
            summary = curate_standardized_vn_kg_benchmark(Path(tmp))
        self.assertGreaterEqual(summary["total_passages"], 100)
        self.assertEqual(summary["dev_test_company_overlap"], 0)
        defects = summary["audit_summary"]["new_standardized_defects"]
        for key in (
            "trailing_leak_nodes",
            "generic_or_clause_company_nodes",
            "truncated_address_nodes",
            "self_loop_or_overlapping_edges",
            "so_khdt_tentative_mislabels",
            "unlabeled_positive_or_long_passages",
            "ungrounded_node_labels",
            "ungrounded_evidence_spans",
        ):
            self.assertEqual(defects[key], 0, f"Unexpected defect in {key}: {defects}")


if __name__ == "__main__":
    unittest.main()
