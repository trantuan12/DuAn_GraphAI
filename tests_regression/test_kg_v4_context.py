import unittest
from unittest.mock import patch

from Tang_3_Multi_Agent import kg_extractor as kg
from Tang_3_Multi_Agent.kg_extractor import validate_kg_extraction, _kg_windows


class ContextTests(unittest.TestCase):
    def validate(self, text, span, rel, left, right):
        nodes = [{"id": "a", "type": "Person" if rel == "DIRECTS" else "Company", "label": left},
                 {"id": "b", "type": "Address" if rel == "REGISTERED_AT" else "Company", "label": right}]
        edge = dict(source="a", target="b", type=rel, evidence_span=span, confidence=.99, review_status="accepted")
        result = validate_kg_extraction(dict(nodes=nodes, edges=[edge]), text, "test")
        for e in result.edges:
            self.assertEqual(text[e.char_start:e.char_end], e.evidence_span)
            self.assertEqual(e.review_status, "pending")
            self.assertTrue(e.validation_notes)
        return result

    def test_board_heading(self):
        org = "Công ty CP Nam Sơn"
        span = "* Bà Mai Thu Hà Giám đốc"
        text = org + ". ### Ban Giám đốc " + span
        g = self.validate(text, span, "DIRECTS", "Mai Thu Hà Giám", org)
        self.assertEqual(g.pending_count, 1)
        self.assertEqual(g.nodes[0].label, "Mai Thu Hà")
        self.assertEqual(g.edges[0].evidence_span, text)
        dense = text + " * Ông Nam — Phó Giám đốc" * 6
        self.assertEqual(_kg_windows(dense)[0][1], dense)

    def test_ambiguous_or_wrong_role(self):
        org = "Công ty CP Nam Sơn"
        for title, span in [(org + ". Công ty CP Sao Bắc", "* Bà Mai Thu Hà Giám đốc"),
                            (org, "* Bà Mai Thu Hà — Trợ lý * Ông Lê Nam — Giám đốc"),
                            (org, "* Bà Mai Thu Hà không phải Giám đốc")]:
            text = title + ". ### Ban Giám đốc " + span
            self.assertFalse(self.validate(text, span, "DIRECTS", "Mai Thu Hà", org).edges)

    def test_window_keeps_header_and_original_offsets(self):
        name = "Công ty CP Bình An"
        span = "* Ông Lê Ngọc Minh — Tổng Giám đốc"
        source = "  " + name + ". ### Ban Tổng Giám đốc " + span + " * Bà Lan — Phó Giám đốc" * 5
        def mock_chunk(chunk, **kwargs):
            self.assertIn(name, chunk)
            payload = {"nodes": [{"id": "p", "type": "Person", "label": "Lê Ngọc Minh"},
                                 {"id": "c", "type": "Company", "label": name}],
                       "edges": [{"source": "p", "target": "c", "type": "DIRECTS",
                                  "review_status": "accepted", "confidence": 1, "evidence_span": span}]}
            return payload, "mock"
        with patch.object(kg, "_call_ollama_kg_chunk", side_effect=mock_chunk):
            result = kg.extract_kg_from_text(source)
        self.assertEqual((result.accepted_count, result.pending_count), (0, 1))
        edge = result.edges[0]
        self.assertEqual(source[edge.char_start:edge.char_end], name + ". ### Ban Tổng Giám đốc " + span)

    def test_local_ownership(self):
        org, target = "Công ty CP Nam Sơn", "Công ty TNHH Minh Hà"
        span = f"Công ty nắm giữ 45% vốn của {target}."
        self.assertEqual(self.validate(org + ". " + span, span, "OWNS_STAKE", org, target).pending_count, 1)
        for body in [span.replace("nắm", "không nắm"), span.replace("nắm", "chưa nắm"),
                     span.replace("45%", "0%"), "Công ty CP Sao Bắc. " + span,
                     span[:-1] + " và Công ty CP Sao Bắc."]:
            self.assertFalse(self.validate(org + ". " + body, span if body.endswith(span) else body,
                                           "OWNS_STAKE", org, target).edges)

    def test_address_only_contiguous_completion(self):
        org = "Công ty CP Nam Sơn"
        addr = "12 Lý Thường Kiệt, Q. Hoàn Kiếm, Tp. Hà Nội"
        span = org + " Địa chỉ: 12 Lý Thường Kiệt, Q."
        text = org + " Địa chỉ: " + addr + ". Điện thoại: 1234"
        g = self.validate(text, span, "REGISTERED_AT", org, addr)
        self.assertEqual(g.pending_count, 1)
        self.assertTrue(g.edges[0].evidence_span.endswith(addr))
        self.assertFalse(self.validate(span + " Hội nghị tại " + addr, span, "REGISTERED_AT", org, addr).edges)
        self.assertTrue(any(addr in s for _, s in _kg_windows(text + " " + "x" * 100)))
        g = self.validate(text, text.split(" Hà Nội")[0], "REGISTERED_AT", org, addr + ".")
        self.assertEqual(g.pending_count, 1)
