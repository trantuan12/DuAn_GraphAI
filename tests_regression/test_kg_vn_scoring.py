import unittest
from unittest.mock import patch

from Tang_3_Multi_Agent import kg_extractor as kg
from Tang_3_Multi_Agent.train_model import eval_vn_benchmark as bench


class KGScoringTests(unittest.TestCase):
    def test_one_discordant_pair_is_not_significant(self):
        stats = bench._negative_comparison([1] * 7 + [0] * 5, [1] * 6 + [0] * 6)
        self.assertEqual(stats["improved"], 1)
        self.assertEqual(stats["mcnemar_exact_two_sided"], 1.0)

    def test_no_label_is_not_a_negative(self):
        for relation in ("MULTI_OR_CONTEXT", "DIRECTS", None):
            self.assertIsNone(bench.curated_reference({"expected_relation": relation, "draft_edges": []}))
        self.assertEqual(bench.curated_reference({"expected_relation": "NONE"})["edges"], [])
        self.assertIsNone(bench.curated_reference({"expected_relation": "NONE", "draft_edges": [{}]}))

    def test_mixed_sample_denominator(self):
        rows = []
        for rec in [{"expected_relation": "NONE"}, {"expected_relation": "MULTI_OR_CONTEXT"},
                    {"expected_relation": "DIRECTS", "draft_edges": [
                        {"source_label": "A", "target_label": "B", "type": "DIRECTS"}]}]:
            ref = bench.curated_reference(rec)
            if ref is not None:
                rows.append({"expected_pos_edges": len(ref["edges"]),
                             "score": bench._score_kg_edges_and_entities({}, ref)})
        stats = bench._score_kg_variant_list(rows, "score")
        self.assertEqual((stats["n"], stats["negative_cases"], stats["positive_cases"]), (2, 1, 1))
        self.assertEqual(stats["edge"]["fn"], 1)
        self.assertIsNone(bench._score_kg_variant_list(rows[:1], "score")["edge"]["f1"])

    def test_partial_address_stays_pending(self):
        text = bench.K01_K05_CASES[1]["text"].split(" Ông")[0]
        payload = {"nodes": [{"id": "1", "type": "Company", "label": "Công ty TNHH Sao Mai"},
                             {"id": "2", "type": "Address", "label": "45 Lê Lợi"}],
                   "edges": [{"source": "1", "target": "2", "type": "REGISTERED_AT",
                              "confidence": 0.6, "review_status": "pending", "evidence_span": text}]}
        with patch.object(kg, "_call_ollama_kg_chunk", return_value=(payload, "mock")):
            result = kg.extract_kg_from_text(text)
        self.assertEqual(result.pending_count, 1)
        self.assertEqual([n.label for n in result.nodes if n.type == "Address"], ["45 Lê Lợi, Quận 1, TP. Hồ Chí Minh"])

    def test_missing_facts(self):
        for i, count in [(1, 3), (4, 6)]:
            case = bench.K01_K05_CASES[i]
            with self.subTest(i=i), patch.object(kg, "_call_ollama_kg_chunk", return_value=({"nodes": [], "edges": []}, "mock")):
                result = kg.extract_kg_from_text(case["text"])
                self.assertEqual(len(result.edges), count)
                self.assertEqual(result.pending_count, int(i == 1))
                self.assertTrue(bench.check_kg_case(case, result.model_dump())["passed"])
                d = result.model_dump()
                d["edges"][-1]["review_status"] = "accepted" if i == 1 else "pending"
                self.assertFalse(bench.check_kg_case(case, d)["passed"])

    def test_cooccurrence_cannot_support_a_contract(self):
        text = "North Shore Inc. and Sequoia Tech Corp. both reported Q4 revenue."
        payload = {"nodes": [{"id": str(i), "label": name, "type": "Company"}
                             for i, name in enumerate(["North Shore Inc.", "Sequoia Tech Corp."])],
                   "edges": [{"source": "0", "target": "1", "type": "CONTRACTED_WITH", "evidence_span": text}]}
        self.assertFalse(kg.validate_kg_extraction(payload, text, "doc").edges)

    def test_no_negated_or_conditional_recovery(self):
        text = "Công ty TNHH Minh Nhật chưa ký hợp đồng với Công ty TNHH An Bình."
        with patch.object(kg, "_call_ollama_kg_chunk", return_value=({"nodes": [], "edges": []}, "mock")):
            self.assertFalse(kg.extract_kg_from_text(text).edges)
