"""Regression tests reproducing acceptance defects BEFORE surgical fixes (run_20261219_nghiem_thu_v1)."""

from __future__ import annotations

import csv
import importlib
import json
import os
import random
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import torch

from Tang_2_Graph_Engine.Task_2B.rules.config import RuleConfig
from Tang_2_Graph_Engine.Task_2B.rules.detectors.blacklist import BlacklistDetector
from Tang_2_Graph_Engine.Task_2B.rules.repository import BlacklistMatch
from Tang_3_Multi_Agent import gnn_hrm, kg_extractor as kg, risk_scorer
from Tang_3_Multi_Agent.gdt_risk_index import GdtTaxRiskIndex
from Tang_3_Multi_Agent.models import EvidenceContext, EvidenceEdge, EvidenceNode
from Tang_3_Multi_Agent.train_model import vn_eval_gnn_rules as vne
from Tang_4_Dashboard import server
from Tang_4_Dashboard.tickets import TicketStore


class AcceptanceP0RegressionTests(unittest.TestCase):
    # --- A02-001: Staging storage path env overrides ---
    def test_a02_001_server_env_storage_overrides(self):
        with tempfile.TemporaryDirectory() as td:
            f_path = Path(td) / "fb_findings.json"
            lf_path = Path(td) / "live_findings.json"
            tk_path = Path(td) / "tickets.json"
            with patch.dict(
                os.environ,
                {
                    "GRAPHAI_FINDINGS_PATH": str(f_path),
                    "GRAPHAI_LIVE_FINDINGS_PATH": str(lf_path),
                    "GRAPHAI_TICKETS_PATH": str(tk_path),
                },
            ):
                resolved_f, resolved_lf, resolved_tk = server._resolve_storage_paths()
            self.assertEqual(resolved_f, f_path)
            self.assertEqual(resolved_lf, lf_path)
            self.assertEqual(resolved_tk, tk_path)

    # --- G05-001: Tie-aware budget metrics & undefined zero-positive cls metrics ---
    def test_g05_001_budget_metrics_order_invariant_and_bounds(self):
        # 5 items: 1 clearly above, 3 tied crossing k=2 (2 pos, 1 neg), 1 below
        base_items = [
            ("high_pos", 1, 0.90),
            ("tie_pos_1", 1, 0.50),
            ("tie_neg_1", 0, 0.50),
            ("tie_pos_2", 1, 0.50),
            ("low_neg", 0, 0.10),
        ]
        # With k=2: slot 1 takes high_pos (1 hit). Remaining r=1 slot inside m=3 tie group with h=2 positives.
        # Expected hits = 1 + 1*(2/3) = 5/3; low = 1 + max(0, 1-(3-2)) = 2? Wait: m=3, h=2 => m-h=1 => max(0, 1-1)=0 => low=1; high=1+min(1,2)=2!
        rng = random.Random(2026)
        results = []
        for _ in range(20):
            perm = list(base_items)
            rng.shuffle(perm)
            yt = [x[1] for x in perm]
            ys = [x[2] for x in perm]
            res = vne._budget_metrics(yt, ys, ks=(2,))
            results.append(res["k_2"])

        first = results[0]
        self.assertIn("tp_low", first)
        self.assertIn("tp_high", first)
        self.assertAlmostEqual(first["tp"], 1.0 + 2.0 / 3.0, places=4)
        self.assertEqual(first["tp_low"], 1)
        self.assertEqual(first["tp_high"], 2)
        for r in results[1:]:
            self.assertAlmostEqual(r["tp"], first["tp"], places=6)
            self.assertEqual(r["tp_low"], first["tp_low"])
            self.assertEqual(r["tp_high"], first["tp_high"])

    def test_g05_001_cls_metrics_zero_positives_undefined(self):
        m = vne._cls_metrics([0, 0, 0], [0.2, 0.6, 0.8], 0.5)
        self.assertIsNone(m["recall"])
        self.assertIsNone(m["f1"])
        self.assertIsNone(m["roc_auc"])
        self.assertIsNone(m["ap"])

    # --- G12-001 & G14-001: Checkpoint threshold persistence & explicit load errors ---
    def test_g12_001_checkpoint_threshold_and_legacy_default(self):
        with tempfile.TemporaryDirectory() as td:
            model = gnn_hrm.GraphRiskGNN(node_feat_dim=gnn_hrm.NODE_FEAT_DIM, d_l=16, t_steps=1)
            ckpt_with_th = Path(td) / "with_th.pt"
            torch.save(
                {"config": model.config_dict(), "state_dict": model.state_dict(), "risk_threshold": 0.37},
                ckpt_with_th,
            )
            ckpt_legacy = Path(td) / "legacy.pt"
            torch.save(
                {"config": model.config_dict(), "state_dict": model.state_dict()},
                ckpt_legacy,
            )
            ctx = EvidenceContext(
                finding_id="TH-TEST",
                nodes=[EvidenceNode(id="Company:0100000001", labels=["Company"], properties={"tax_id": "0100000001"})],
                edges=[],
            )
            res_th = gnn_hrm.score_evidence_context_gnn(ctx, checkpoint_path=ckpt_with_th)
            res_leg = gnn_hrm.score_evidence_context_gnn(ctx, checkpoint_path=ckpt_legacy)
            self.assertEqual(res_th["model_status"], "loaded")
            self.assertAlmostEqual(res_th["risk_threshold"], 0.37, places=4)
            self.assertEqual(res_th["risk_threshold_source"], "checkpoint_validation")
            self.assertTrue(res_th.get("checkpoint_sha256"))

            self.assertEqual(res_leg["model_status"], "loaded")
            self.assertAlmostEqual(res_leg["risk_threshold"], 0.50, places=4)
            self.assertEqual(res_leg["risk_threshold_source"], "default_0.50")

    def test_g14_001_corrupt_missing_incompatible_checkpoint_errors(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "does_not_exist.pt"
            corrupt = Path(td) / "corrupt.pt"
            corrupt.write_bytes(b"NOT_A_VALID_TORCH_CHECKPOINT_BYTES")
            incompat = Path(td) / "incompat.pt"
            bad_model = gnn_hrm.GraphRiskGNN(node_feat_dim=12, d_l=16, t_steps=1)
            torch.save(
                {"config": bad_model.config_dict(), "state_dict": bad_model.state_dict()},
                incompat,
            )
            ctx = EvidenceContext(
                finding_id="ERR-TEST",
                nodes=[EvidenceNode(id="Company:0100000001", labels=["Company"], properties={"tax_id": "0100000001"})],
                edges=[],
            )
            r_miss = gnn_hrm.score_evidence_context_gnn(ctx, checkpoint_path=missing)
            r_corr = gnn_hrm.score_evidence_context_gnn(ctx, checkpoint_path=corrupt)
            r_inc = gnn_hrm.score_evidence_context_gnn(ctx, checkpoint_path=incompat)

            self.assertEqual(r_miss["model_status"], "unavailable")
            self.assertEqual(r_miss["model_error"], "missing_checkpoint")
            self.assertEqual(r_corr["model_status"], "unavailable")
            self.assertEqual(r_corr["model_error"], "corrupt_checkpoint")
            self.assertEqual(r_inc["model_status"], "unavailable")
            self.assertEqual(r_inc["model_error"], "incompatible_checkpoint")
            self.assertEqual(r_corr["max_gnn_risk"], 0.0)

    # --- D06-001: GDT future disclosure leak & no fabricated fallback date ---
    def test_d06_001_gdt_excludes_future_disclosures_and_no_fake_date(self):
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "gdt_sample.csv"
            fields = [
                "province", "tax_id", "enterprise_name", "notice_id", "notice_date",
                "notice_title", "authority", "event_hint", "origin", "business_role",
                "document_format", "document_page_or_sheet", "source_url", "review",
            ]
            with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader()
                w.writerow({
                    "province": "Hà Nội", "tax_id": "0101111111", "enterprise_name": "Cty Past",
                    "notice_id": "N1", "notice_date": "2026-01-10", "notice_title": "10/QĐ-CT",
                    "authority": "Cục Thuế HN", "event_hint": "risk", "origin": "gdt",
                    "business_role": "seller", "document_format": "pdf", "document_page_or_sheet": "1",
                    "source_url": "https://www.gdt.gov.vn/example", "review": "ok",
                })
                w.writerow({
                    "province": "Hà Nội", "tax_id": "0102222222", "enterprise_name": "Cty Future",
                    "notice_id": "N2", "notice_date": "2027-06-01", "notice_title": "99/QĐ-CT",
                    "authority": "Cục Thuế HN", "event_hint": "risk", "origin": "gdt",
                    "business_role": "seller", "document_format": "pdf", "document_page_or_sheet": "1",
                    "source_url": "https://www.gdt.gov.vn/example", "review": "ok",
                })
                w.writerow({
                    "province": "Hà Nội", "tax_id": "0103333333", "enterprise_name": "Cty NoDate",
                    "notice_id": "N3", "notice_date": "", "notice_title": "55/QĐ-CT",
                    "authority": "Cục Thuế HN", "event_hint": "risk", "origin": "gdt",
                    "business_role": "seller", "document_format": "pdf", "document_page_or_sheet": "1",
                    "source_url": "https://www.gdt.gov.vn/example", "review": "ok",
                })
            idx = GdtTaxRiskIndex(csv_path)
            cutoff = date(2026, 6, 1)
            self.assertTrue(idx.lookup("0101111111", as_of_date=cutoff)["matched"])
            self.assertFalse(idx.lookup("0102222222", as_of_date=cutoff)["matched"])
            cands = {c["tax_id"]: c for c in idx.iter_blacklist_candidates(as_of_date=cutoff)}
            self.assertIn("0101111111", cands)
            self.assertNotIn("0102222222", cands)
            # Missing date must NOT fabricate 2026-12-15!
            self.assertEqual(cands["0103333333"]["effective_date"], "")

    def test_d06_001_blacklist_detector_skips_future_effective_date(self):
        class _Repo:
            def blacklist_matches(self):
                return [
                    BlacklistMatch(
                        entry_key="E-PAST", tax_id="0101111111", company_name="Cty Past", status="HIGH_TAX_RISK",
                        source="GDT", effective_date=date(2025, 1, 1), reason="past",
                        related_invoice_keys=("INV-1",),
                    ),
                    BlacklistMatch(
                        entry_key="E-FUTURE", tax_id="0102222222", company_name="Cty Future", status="HIGH_TAX_RISK",
                        source="GDT", effective_date=date.today() + timedelta(days=30), reason="future",
                        related_invoice_keys=("INV-2",),
                    ),
                ]
        # Production/env config enforces point-in-time cutoff by default (today)
        findings_env = BlacklistDetector().detect(_Repo(), RuleConfig.from_env())
        self.assertEqual([f.companies[0] for f in findings_env], ["0101111111"])
        # Explicit as_of_date enforces cutoff regardless of config
        findings_explicit = BlacklistDetector().detect(_Repo(), RuleConfig(), as_of_date=date.today())
        self.assertEqual([f.companies[0] for f in findings_explicit], ["0101111111"])
        # Default RuleConfig() without cutoff preserves synthetic future-dated fixtures
        findings_all = BlacklistDetector().detect(_Repo(), RuleConfig())
        self.assertEqual([f.companies[0] for f in findings_all], ["0101111111", "0102222222"])

    # --- Q04-001: Remaining KG V4 defects (VN-STD-050, 077, 081 + renaming) ---
    def test_q04_001_law_title_rejected_as_company(self):
        self.assertTrue(kg._is_invalid_company_label("Luật Doanh Nghiệp Việt Nam"))
        self.assertTrue(kg._is_invalid_company_label("Nghị định 123/2020/NĐ-CP"))
        self.assertTrue(kg._is_invalid_company_label("Thông tư 78/2021/TT-BTC"))
        self.assertFalse(kg._is_invalid_company_label("Công ty Cổ phần Chứng khoán SSI"))

    def test_q04_001_vn_std_077_multi_sentence_ownership_pending(self):
        text = (
            "CÔNG TY CP ĐẦU TƯ CHÂU Á - THÁI BÌNH DƯƠNG. (iii) Theo Giấy chứng nhận đăng ký doanh nghiệp "
            "thay đổi lần thứ 09 ngày 23 tháng 5 năm 2024, vốn điều lệ của Công ty Cổ phần Thương mại và "
            "Du lịch Kim Bồi là 233.560.000.000 VND tương ứng với 23.356.000 cổ phần. Công ty sở hữu "
            "5.200.000 cổ phần với tỷ lệ sở hữu là 22,26% (số đầu năm 5.200.000 cổ phần với tỷ lệ sở hữu 19,05%). "
            "Công ty Cổ phần Thương mại và Du lịch Kim Bồi từ khoản đầu tư khác trở thành công ty liên kết trong kỳ."
        )
        span = (
            "(iii) Theo Giấy chứng nhận đăng ký doanh nghiệp thay đổi lần thứ 09 ngày 23 tháng 5 năm 2024, "
            "vốn điều lệ của Công ty Cổ phần Thương mại và Du lịch Kim Bồi là 233.560.000.000 VND tương ứng "
            "với 23.356.000 cổ phần. Công ty sở hữu 5.200.000 cổ phần với tỷ lệ sở hữu là 22,26%"
        )
        payload = {
            "nodes": [
                {"id": "c1", "type": "Company", "label": "CÔNG TY CP ĐẦU TƯ CHÂU Á - THÁI BÌNH DƯƠNG"},
                {"id": "c2", "type": "Company", "label": "Công ty Cổ phần Thương mại và Du lịch Kim Bồi"},
            ],
            "edges": [
                {
                    "source": "c1", "target": "c2", "type": "OWNS_STAKE",
                    "confidence": 0.95, "review_status": "accepted", "evidence_span": span,
                }
            ],
        }
        res = kg.validate_kg_extraction(payload, text, "VN-STD-077")
        self.assertEqual(len(res.edges), 1)
        self.assertEqual(res.edges[0].review_status, "pending")
        self.assertEqual(text[res.edges[0].char_start:res.edges[0].char_end], res.edges[0].evidence_span)

    def test_q04_001_vn_std_081_unpaid_capital_kept_pending_not_dropped(self):
        text = (
            "CÔNG TY CỔ PHẦN TẬP ĐOÀN HOA SEN<br> Ký ngày. () Công ty Cổ phần Hoa Sen Sài Gòn được thành lập "
            "theo Giấy Chứng Nhận Đăng Ký Doanh Nghiệp số 0318310211 do Sở Kế Hoạch và Đầu Tư thành phố Hồ Chí Minh "
            "cấp ngày 21 tháng 2 năm 2024, trong đó Công ty nắm giữ 40% quyền sở hữu. Tại ngày 31 tháng 12 năm 2024, "
            "Công ty vẫn chưa góp vốn vào Công ty Cổ phần Hoa Sen Sài Gòn."
        )
        payload = {
            "nodes": [
                {"id": "c1", "type": "Company", "label": "CÔNG TY CỔ PHẦN TẬP ĐOÀN HOA SEN"},
                {"id": "c2", "type": "Company", "label": "Công ty Cổ phần Hoa Sen Sài Gòn"},
            ],
            "edges": [
                {
                    "source": "c1", "target": "c2", "type": "OWNS_STAKE",
                    "confidence": 0.95, "review_status": "accepted", "evidence_span": text,
                }
            ],
        }
        res = kg.validate_kg_extraction(payload, text, "VN-STD-081")
        self.assertEqual(len(res.edges), 1)
        self.assertEqual(res.edges[0].review_status, "pending")
        self.assertTrue(any("chưa góp vốn" in n.lower() for n in res.edges[0].validation_notes))
        self.assertEqual(text[res.edges[0].char_start:res.edges[0].char_end], res.edges[0].evidence_span)

    # --- E03-001: Ticket terminal state lock & concurrent dual approval ---
    def test_e03_001_terminal_ticket_cannot_be_reapproved_or_flipped(self):
        with tempfile.TemporaryDirectory() as td:
            store = TicketStore(Path(td) / "tickets.json")
            t = store.create("F-1", 90.0, "High risk")
            store.transition(t.ticket_id, "INVESTIGATING", "analyst-1", "checking")
            store.transition(t.ticket_id, "APPROVED", "reviewer-1", "approved once")
            with self.assertRaises(ValueError):
                store.transition(t.ticket_id, "APPROVED", "reviewer-2", "double approve")
            with self.assertRaises(ValueError):
                store.transition(t.ticket_id, "REJECTED", "reviewer-2", "flip after approve")

    def test_e03_001_concurrent_dual_approval_exactly_one_wins(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "tickets.json"
            t = TicketStore(path).create("F-CONC", 92.0, "Concurrent")
            barrier = threading.Barrier(2)

            def approve(actor: str):
                barrier.wait(timeout=5)
                try:
                    TicketStore(path).transition(t.ticket_id, "APPROVED", actor, "race")
                    return "OK"
                except ValueError:
                    return "CONFLICT"

            with ThreadPoolExecutor(max_workers=2) as ex:
                outcomes = sorted(ex.map(approve, ["reviewer-A", "reviewer-B"]))
            self.assertEqual(outcomes, ["CONFLICT", "OK"])

    # --- Q02-001: Unhandled chunk timeout in extract_kg_from_text ---
    def test_q02_001_chunk_timeout_does_not_crash_extract_kg(self):
        text = "Ông Trần Văn Bình làm Giám đốc tại Công ty TNHH Ánh Dương."
        with patch.object(kg, "_call_ollama_kg_chunk", side_effect=TimeoutError("simulated timeout")):
            res = kg.extract_kg_from_text(text, source_doc_id="Q02-TIMEOUT")
        self.assertEqual(res.extraction_source, "deterministic_fallback")
        self.assertTrue(any("Chưa xử lý được đoạn" in w for w in res.warnings))

    # --- D02-001: Invalid date/amount/NaN/conflicting duplicate invoice handling ---
    def test_d02_001_rejects_bad_date_bad_amount_and_conflicting_duplicate(self):
        from Tang_1_Data_Ingestion.real_dataset_adapter import normalize_dataset_to_batch

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.csv"
            p.write_text(
                "tax_id_scheme,seller_tax_id,buyer_tax_id,invoice_number,invoice_series,issue_date,total_amount\n"
                "VN,0101248141,0316794479,INV1,1C26T,not-a-date,10000\n"
                "VN,0101248141,0316794479,INV2,1C26T,2026-03-01,-500\n"
                "VN,0101248141,0316794479,INV3,1C26T,2026-03-01,ABC\n"
                "VN,0101248141,0316794479,INV4,1C26T,2026-03-01,NaN\n"
                "VN,0101248141,0316794479,SAME001,1C26T,2026-03-01,1000000\n"
                "VN,0101248141,0316794479,SAME001,1C26T,2026-03-01,9999999\n",
                encoding="utf-8-sig",
            )
            batch = normalize_dataset_to_batch(p, p.name)
            self.assertEqual(len(batch.invoices), 1)
            self.assertEqual(batch.invoices[0].invoice_number, "SAME001")
            self.assertEqual(batch.invoices[0].total_amount, 1000000.0)
            self.assertEqual(batch.skipped_rows, 5)


if __name__ == "__main__":
    unittest.main()
