"""Offline regression tests for Vietnamese Legal RAG (Tier A/B), Citation Verifier, and DPO v3 pipeline."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Tang_3_Multi_Agent.legal_rag import (
    LegalRAGRetriever,
    detect_out_of_range_query_articles,
    format_legal_rag_context,
    should_retrieve_legal,
    verify_legal_citations,
)
from Tang_3_Multi_Agent.local_reasoner import FORBIDDEN_INPUT_KEYS, OllamaLocalReasoner, _ModelOutput
from Tang_3_Multi_Agent.models import EvidenceContext, EvidenceEdge, EvidenceNode
from Tang_3_Multi_Agent.train_model import build_real_qwen3_dataset as bld
from Tang_3_Multi_Agent.train_model.eval_legal_rag_dpo import run_evaluation
from Tang_3_Multi_Agent.train_model.train_dpo import main as train_dpo_main
from Tang_4_Dashboard import server

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_KB_PATH = REPO_ROOT / "Tang_3_Multi_Agent" / "data" / "vn_tax_legal_core.jsonl"


class TestVietnameseLegalRAG(unittest.TestCase):
    def test_tier_a_loading_and_honest_missing_extended_fallback(self) -> None:
        missing_pq = REPO_ROOT / "DU LIEU KIEM TRA" / "__does_not_exist_legal__.parquet"
        retriever = LegalRAGRetriever(
            core_path=CORE_KB_PATH,
            extended_parquet_path=missing_pq,
            include_extended=True,
        )
        status = retriever.corpus_status
        self.assertTrue(status["core_loaded"])
        self.assertGreaterEqual(status["core_count"], 25)
        self.assertFalse(status["extended_loaded"])
        self.assertEqual(0, status["extended_count"])
        self.assertIn("not found", str(status["extended_note"]))

    def test_tier_b_parquet_loads_cleanly_when_present(self) -> None:
        import pandas as pd

        with tempfile.TemporaryDirectory() as tmp:
            pq_path = Path(tmp) / "ext_laws.parquet"
            pd.DataFrame([
                {
                    "corpus_id": "999/test+1",
                    "law_title": "Luật Thuế giá trị gia tăng thử nghiệm",
                    "article_text": "Điều 5 Khấu trừ thuế GTGT đầu vào dựa trên hóa đơn điện tử hợp pháp và chứng từ thanh toán không dùng tiền mặt.",
                }
            ]).to_parquet(pq_path, index=False)

            retriever = LegalRAGRetriever(
                core_path=CORE_KB_PATH,
                extended_parquet_path=pq_path,
                include_extended=True,
            )
            self.assertTrue(retriever.corpus_status["extended_loaded"])
            self.assertEqual(1, retriever.corpus_status["extended_count"])
            hits = retriever.retrieve("khau tru thue GTGT dau vao khong dung tien mat", top_k=3)
            self.assertTrue(any(h["doc_id"] == "ZALO_999/test+1" for h in hits))

    def test_accented_and_unaccented_retrieval_and_out_of_range_detection(self) -> None:
        retriever = LegalRAGRetriever(core_path=CORE_KB_PATH, include_extended=False)

        h_accented = retriever.retrieve("Trong những trường hợp nào doanh nghiệp bị ngừng sử dụng hóa đơn điện tử?", rule_id="R001", top_k=3)
        self.assertEqual("ND123_2020_D16", h_accented[0]["doc_id"])

        h_unaccented = retriever.retrieve("xu ly hoa don sai sot ma so thue", top_k=3)
        top_ids = {h["doc_id"] for h in h_unaccented}
        self.assertTrue({"ND123_2020_D19", "TT78_2021_D07"} & top_ids)

        warns = detect_out_of_range_query_articles("Giải thích Điều 17 Thông tư 78/2021/TT-BTC")
        self.assertEqual(1, len(warns))
        self.assertEqual(12, warns[0]["max_article"])
        ctx = format_legal_rag_context(h_accented, query="Điều 17 Thông tư 78/2021/TT-BTC")
        self.assertIn("chỉ gồm 12 Điều", ctx)

    def test_citation_verifier_catches_invalid_article_and_unverified_decree(self) -> None:
        retriever = LegalRAGRetriever(core_path=CORE_KB_PATH, include_extended=False)
        hits = retriever.retrieve("ngừng sử dụng hóa đơn điện tử", top_k=3)

        bad_art = verify_legal_citations(
            "Theo Điều 17 Thông tư 78/2021/TT-BTC, doanh nghiệp bị xử phạt ngay.",
            hits,
            known_law_codes=retriever.known_law_codes,
        )
        self.assertEqual("warning_invalid_article", bad_art["status"])
        self.assertEqual(17, bad_art["invalid_article_citations"][0]["article_number"])

        bad_dec = verify_legal_citations(
            "Căn cứ Nghị định 130/2023/NĐ-CP về hóa đơn điện tử.",
            hits,
            known_law_codes=retriever.known_law_codes,
        )
        self.assertEqual("warning_unverified", bad_dec["status"])
        self.assertTrue(any("130/2023" in x for x in bad_dec["unverified_citations"]))

        good = verify_legal_citations(
            "Theo Điều 16 Nghị định 123/2020/NĐ-CP, trường hợp rủi ro cao có thể bị ngừng sử dụng hóa đơn.",
            hits,
            known_law_codes=retriever.known_law_codes,
        )
        self.assertEqual("verified", good["status"])

        blhs_good = verify_legal_citations(
            "Theo Điều 200 Bộ luật Hình sự 2015 (sửa đổi 2017), hành vi trốn thuế chỉ do cơ quan tố tụng kết luận.",
            hits,
            known_law_codes=retriever.known_law_codes,
        )
        self.assertEqual("verified", blhs_good["status"])

    def test_should_retrieve_legal_routing(self) -> None:
        self.assertTrue(should_retrieve_legal("Ngừng sử dụng hóa đơn điện tử theo Nghị định 123/2020"))
        self.assertTrue(should_retrieve_legal("Giải thích R001", rule_id="R001"))
        self.assertFalse(should_retrieve_legal("Hướng dẫn cách tải lên tệp CSV ở Bước 1"))
        self.assertFalse(should_retrieve_legal("Hiện trên web đang có bao nhiêu nút và cạnh?"))


class TestWebCopilotAndAuditIntegration(unittest.TestCase):
    def test_copilot_injects_legal_rag_context_and_flags_bad_llm_citation(self) -> None:
        captured: dict[str, object] = {}

        def _fake_ollama(question, live_state, chat_history=None, *, timeout_seconds=None, legal_rag_context=""):
            captured["question"] = question
            captured["legal_rag_context"] = legal_rag_context
            return (
                "Theo Điều 17 Thông tư 78/2021/TT-BTC và Nghị định 130/2023/NĐ-CP, cần ngừng hóa đơn.",
                "graphai-qwen3",
            )

        with patch.object(server, "_call_ollama_web_chat", side_effect=_fake_ollama):
            res = server._handle_copilot_question(
                "Khi nào ngừng sử dụng hóa đơn điện tử theo Nghị định 123/2020?",
                live_web_state={"neo4j_connected": False, "counts": {"nodes": 0, "edges": 0, "monitored_invoices": 0}},
            )

        self.assertIn("ND123_2020_D16", str(captured.get("legal_rag_context") or ""))
        self.assertEqual("retrieved", res["legal_rag_status"])
        self.assertEqual("warning_invalid_article", res["legal_citation_verification"]["status"])
        self.assertIn("[Hậu kiểm trích dẫn pháp lý]", res["copilot_answer"])
        self.assertTrue(any("123/2020" in g for g in res["legal_grounds"]))

    def test_copilot_omits_rag_on_pure_ui_question_and_uses_rag_in_fallback(self) -> None:
        captured: dict[str, object] = {}

        def _fake_ollama(question, live_state, chat_history=None, *, timeout_seconds=None, **kwargs):
            captured["kwargs"] = kwargs
            return ("Tại Bước 1 bạn có thể tải CSV.", "graphai-qwen3")

        with patch.object(server, "_call_ollama_web_chat", side_effect=_fake_ollama):
            ui_res = server._handle_copilot_question(
                "Hướng dẫn cách tải tệp CSV ở Bước 1?",
                live_web_state={"neo4j_connected": False, "counts": {"nodes": 0, "edges": 0}},
            )
        self.assertEqual("not_applicable", ui_res["legal_rag_status"])
        self.assertNotIn("legal_rag_context", captured["kwargs"])

        with patch.object(server, "_call_ollama_web_chat", return_value=None):
            det_res = server._handle_copilot_question(
                "Điều 17 Thông tư 78/2021 quy định những gì?",
                live_web_state={"neo4j_connected": False, "counts": {"nodes": 0, "edges": 0, "monitored_invoices": 0}},
            )
        self.assertEqual("deterministic_fallback", det_res["answer_source"])
        self.assertIn("12 Điều", det_res["copilot_answer"])

    def test_local_reasoner_prompt_adds_bounded_legal_reference_without_schema_change(self) -> None:
        ctx = EvidenceContext(
            finding_id="F-LEGAL-1",
            nodes=[EvidenceNode(id="C1", labels=["Company"], properties={"tax_id": "0101234567"})],
            edges=[EvidenceEdge(id="E1", type="ISSUED", source="C1", target="C1")],
        )
        finding = {
            "finding_id": "F-LEGAL-1",
            "rule_id": "R001",
            "risk_type": "circular_invoice",
            "risk_score": 85.0,
            "severity": "HIGH",
            "explanation": "Cycle detected",
        }
        prompt = OllamaLocalReasoner._prompt(finding, ctx, compact=True)
        self.assertLess(len(prompt), 60_000)
        marker = prompt.find("INPUT=")
        self.assertGreater(marker, 0)
        payload = json.loads(prompt[marker + 6 :])
        self.assertIn("legal_reference", payload)
        self.assertLessEqual(len(payload["legal_reference"]), 2)
        self.assertEqual(
            {"decision", "confidence", "explanation_vi", "cited_node_ids", "cited_edge_ids", "missing_evidence"},
            set(_ModelOutput.model_fields.keys()),
        )


class TestDPOv3DatasetTrainerAndEval(unittest.TestCase):
    def test_four_new_dpo_v3_builders_and_zero_split_overlap(self) -> None:
        vn_dir = REPO_ROOT / "DU LIEU KIEM TRA" / "26-11" / "collected_real_corpora" / "vn_and_finqa"
        local_dir = REPO_ROOT / "DU LIEU KIEM TRA" / "25-11" / "real_datasets"
        if not vn_dir.exists() or not local_dir.exists():
            self.skipTest("Local collected corpora not available for DPO builder test")

        icij = bld._load_icij_subgraph_data(local_dir / "full-oldb.LATEST.zip", max_entities=120, max_rels=300)
        _, hmrc = bld._read_csv_rows_from_file(local_dir / "HMRC_spending_over_25000_for_August_2026.csv", max_rows=30)
        _, _, chicago = bld._read_csv_rows_from_zip(local_dir / "archive (2).zip", "payments.csv", max_rows=30)

        mt_dpo, mt_eval = bld._build_multiturn_refusal_dpo_pairs(vn_dir, icij, hmrc, chicago, scale=0.05, seed=42)
        lr_dpo, lr_eval = bld._build_vn_legal_rag_grounding_dpo_pairs(vn_dir, REPO_ROOT, scale=0.05, seed=42)
        ln_dpo, ln_eval = bld._build_vn_legal_no_context_refusal_dpo_pairs(REPO_ROOT, scale=0.05, seed=42)
        ms_dpo, ms_eval = bld._build_web_missing_state_dpo_pairs(scale=0.05, seed=42)

        self.assertTrue(mt_dpo)
        self.assertTrue(all(len(r["prompt"]) >= 5 for r in mt_dpo))
        self.assertTrue(lr_dpo)
        self.assertTrue(ln_dpo)
        self.assertTrue(ms_dpo)

        split_groups_by_split: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
        for rec in mt_dpo + lr_dpo + ln_dpo + ms_dpo:
            sp = bld._assign_split(rec["split_group"], seed=42)
            split_groups_by_split[sp].add(rec["split_group"])
            self.assertNotEqual(rec["chosen"][0]["content"], rec["rejected"][0]["content"])
            for msg in rec["prompt"]:
                low = msg["content"].lower()
                for bad in FORBIDDEN_INPUT_KEYS:
                    self.assertNotIn(bad, low)

        for ev in mt_eval + lr_eval + ln_eval + ms_eval:
            sp = bld._assign_split(ev["split_group"], seed=42)
            self.assertEqual("test", sp)
            split_groups_by_split["test"].add(ev["split_group"])

        self.assertFalse(split_groups_by_split["train"] & split_groups_by_split["validation"])
        self.assertFalse(split_groups_by_split["train"] & split_groups_by_split["test"])
        self.assertFalse(split_groups_by_split["validation"] & split_groups_by_split["test"])

    def test_train_dpo_dry_run_and_eval_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bundle_dir = tmp_path / "bundle"
            bundle_dir.mkdir(parents=True)
            sample_mt = {
                "id": "DPO-MT-TEST-1",
                "mode": "WEB_CHAT",
                "task": "dpo_multiturn_unanswerable_refusal",
                "split_group": "G1",
                "prompt": [
                    {"role": "system", "content": "SYS"},
                    {"role": "user", "content": "U1"},
                    {"role": "assistant", "content": "A1"},
                    {"role": "user", "content": "U2"},
                    {"role": "assistant", "content": "A2"},
                    {"role": "user", "content": "U3"},
                ],
                "chosen": [{"role": "assistant", "content": "Từ chối trung thực"}],
                "rejected": [{"role": "assistant", "content": "Số bịa 999"}],
            }
            sample_val = {**sample_mt, "id": "DPO-MT-VAL-1", "split_group": "G2", "task": "dpo_vn_legal_rag_citation_grounding"}
            (bundle_dir / "dpo_train.jsonl").write_text(json.dumps(sample_mt, ensure_ascii=False) + "\n", encoding="utf-8")
            (bundle_dir / "dpo_validation.jsonl").write_text(json.dumps(sample_val, ensure_ascii=False) + "\n", encoding="utf-8")
            (bundle_dir / "manifest.json").write_text(json.dumps({"schema_version": "graphai-qwen3-real-v3"}), encoding="utf-8")

            out_dir = tmp_path / "dpo_out"
            rc = train_dpo_main(["--bundle-dir", str(bundle_dir), "--output-dir", str(out_dir), "--dry-run"])
            self.assertEqual(0, rc)
            summary = json.loads((out_dir / "dpo_training_summary.json").read_text(encoding="utf-8"))
            self.assertEqual("validated", summary["status"])
            self.assertEqual(1, summary["bundle_summary"]["train_multiturn_count"])

        dry_eval = run_evaluation(mode="dry-run")
        self.assertEqual(dry_eval["total"], dry_eval["passed"])
        self.assertGreaterEqual(dry_eval["total"], 15)


if __name__ == "__main__":
    unittest.main()
