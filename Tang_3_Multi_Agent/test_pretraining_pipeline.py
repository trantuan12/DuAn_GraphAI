from __future__ import annotations

import io
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from Tang_2_Graph_Engine.Task_2B.rules.repository import InvoiceRef, TradeEdge
from Tang_3_Multi_Agent.local_reasoner import LocalReasonerError, OllamaLocalReasoner
from Tang_3_Multi_Agent.models import EvidenceContext, EvidenceEdge, EvidenceNode, LocalReasoningDraft
from Tang_3_Multi_Agent.train_model.prepare_dataset import load_cases, prepare
from Tang_3_Multi_Agent.train_model.balance_dataset import balance
from Tang_3_Multi_Agent.workflow import InvestigationWorkflow


class _Response:
    def __init__(self, payload: dict):
        self.body = io.BytesIO(json.dumps(payload).encode())

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return self.body.read()


def _evidence(case_id: str = "F-1") -> EvidenceContext:
    return EvidenceContext(
        finding_id=case_id,
        nodes=[EvidenceNode(id="N-1", labels=["Company"])],
        edges=[EvidenceEdge(id="E-1", source="N-1", target="N-1", type="DIRECTS")],
    )


def _case(index: int, *, leaked: bool = False) -> dict:
    finding = {"finding_id": f"F-{index}", "rule_id": "R-1"}
    if leaked:
        finding["ground_truth"] = "fraud"
    return {
        "case_id": f"CASE-{index}",
        "split_group": f"GROUP-{index}",
        "event_date": f"2026-01-{index:02d}",
        "input": {"finding": finding, "evidence_context": _evidence(f"F-{index}").model_dump(mode="json")},
        "target": {
            "decision": "REVIEW", "explanation_vi": "Cần chuyên gia kiểm tra.",
            "cited_node_ids": ["N-1"], "cited_edge_ids": ["E-1"], "missing_evidence": [],
        },
        "adjudication": {"reviewer_id": "R-01", "reviewed_at": "2026-02-01T00:00:00Z"},
    }


class LocalReasonerTests(unittest.TestCase):
    def _envelope(self, **updates) -> dict:
        output = {
            "decision": "REVIEW", "confidence": 0.7, "explanation_vi": "Có liên kết cần kiểm tra.",
            "cited_node_ids": ["N-1"], "cited_edge_ids": ["E-1"], "missing_evidence": [],
        }
        output.update(updates)
        return {"response": json.dumps(output)}

    @patch("Tang_3_Multi_Agent.local_reasoner.urlopen")
    def test_valid_json_is_bound_to_evidence(self, mocked):
        mocked.return_value = _Response(self._envelope())
        draft = OllamaLocalReasoner(max_attempts=1).reason({"finding_id": "F-1"}, _evidence())
        self.assertEqual("REVIEW", draft.decision)
        self.assertEqual(["N-1"], draft.cited_node_ids)

    @patch("Tang_3_Multi_Agent.local_reasoner.urlopen")
    def test_requests_constrained_audit_json_with_evidence_ids(self, mocked):
        mocked.return_value = _Response(self._envelope())
        OllamaLocalReasoner(model="graphai-qwen3", max_attempts=1).reason(
            {"finding_id": "F-1", "evidence_paths": ["duplicated witness metadata"]}, _evidence()
        )
        body = json.loads(mocked.call_args.args[0].data)
        self.assertTrue(body["prompt"].startswith("[MODE: AUDIT_JSON]\n"))
        schema = body["format"]
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(set(schema["required"]), set(schema["properties"]))
        self.assertEqual(schema["properties"]["decision"]["enum"], ["REVIEW", "HOLD", "ESCALATE"])
        self.assertEqual(schema["properties"]["cited_node_ids"]["items"]["enum"], ["N-1"])
        self.assertEqual(schema["properties"]["cited_edge_ids"]["items"]["enum"], ["E-1"])
        self.assertTrue(body["prompt"].endswith("\n/no_think"))
        self.assertGreaterEqual(body["options"]["num_predict"], 768)
        payload = json.loads(body["prompt"].split("\nINPUT=", 1)[1].removesuffix("\n/no_think"))
        self.assertNotIn("evidence_paths", payload["finding"])
        self.assertNotIn("query_metadata", payload["evidence_context"])
        self.assertEqual(payload["evidence_context"]["edges"][0]["id"], "E-1")

    @patch("Tang_3_Multi_Agent.local_reasoner.urlopen")
    def test_malformed_json_is_rejected(self, mocked):
        mocked.return_value = _Response({"response": "not-json"})
        with self.assertRaises(LocalReasonerError):
            OllamaLocalReasoner(max_attempts=1).reason({"finding_id": "F-1"}, _evidence())

    @patch("Tang_3_Multi_Agent.local_reasoner.urlopen")
    def test_hallucinated_citation_is_rejected(self, mocked):
        mocked.return_value = _Response(self._envelope(cited_node_ids=["UNKNOWN"]))
        with self.assertRaises(LocalReasonerError):
            OllamaLocalReasoner(max_attempts=1).reason({"finding_id": "F-1"}, _evidence())

    def test_remote_ollama_url_is_rejected(self):
        with self.assertRaises(ValueError):
            OllamaLocalReasoner(url="http://192.168.1.2:11434/api/generate")

    @patch("Tang_3_Multi_Agent.local_reasoner.urlopen")
    def test_prefers_business_entity_ids_over_metadata_nodes_in_schema_enum(self, mocked):
        mocked.return_value = _Response(self._envelope(cited_node_ids=["527"], cited_edge_ids=["e1"]))
        mixed = EvidenceContext(
            finding_id="F-1",
            nodes=[
                EvidenceNode(id="0", labels=["InvoiceType"]),
                EvidenceNode(id="10", labels=["Sector"]),
                EvidenceNode(id="527", labels=["Company"]),
                EvidenceNode(id="528", labels=["Invoice"]),
            ],
            edges=[
                EvidenceEdge(id="e0", source="528", target="0", type="HAS_INVOICE_TYPE"),
                EvidenceEdge(id="e1", source="527", target="528", type="ISSUED"),
            ],
        )
        draft = OllamaLocalReasoner(model="graphai-qwen38-27b", max_attempts=1).reason({"finding_id": "F-1"}, mixed)
        self.assertEqual(draft.cited_node_ids, ["527"])
        schema = json.loads(mocked.call_args.args[0].data)["format"]
        self.assertEqual(schema["properties"]["cited_node_ids"]["items"]["enum"], ["527", "528"])
        self.assertEqual(schema["properties"]["cited_edge_ids"]["items"]["enum"], ["e1"])
        self.assertEqual(schema["properties"]["cited_edge_ids"]["minItems"], 1)

        meta_only = EvidenceContext(
            finding_id="F-1",
            nodes=[EvidenceNode(id="0", labels=["InvoiceType"])],
            edges=[EvidenceEdge(id="e0", source="0", target="0", type="HAS_INVOICE_TYPE")],
        )
        mocked.return_value = _Response(self._envelope(cited_node_ids=["0"], cited_edge_ids=["e0"]))
        OllamaLocalReasoner(max_attempts=1).reason({"finding_id": "F-1"}, meta_only)
        meta_schema = json.loads(mocked.call_args.args[0].data)["format"]
        self.assertEqual(meta_schema["properties"]["cited_node_ids"]["items"]["enum"], ["0"])
        self.assertEqual(meta_schema["properties"]["cited_edge_ids"]["items"]["enum"], ["e0"])

    @patch("Tang_3_Multi_Agent.local_reasoner.urlopen")
    def test_truncated_explanation_retries_then_fails_closed(self, mocked):
        truncated = {**self._envelope(explanation_vi="Cần đối chiếu thêm."), "done_reason": "length"}
        incomplete = self._envelope(explanation_vi="Cần đối chiếu với")
        mocked.side_effect = [_Response(truncated), _Response(incomplete)]
        with self.assertRaises(LocalReasonerError):
            OllamaLocalReasoner(max_attempts=2).reason({"finding_id": "F-1"}, _evidence())
        self.assertIn("trọn câu", json.loads(mocked.call_args.args[0].data)["prompt"])

    @patch("Tang_3_Multi_Agent.local_reasoner.urlopen")
    def test_cjk_leak_triggers_retry_and_final_strip(self, mocked):
        mocked.side_effect = [
            _Response(self._envelope(explanation_vi="Giải trình khớp với鹉")),
            _Response(self._envelope(explanation_vi="Giải trình hoàn toàn bằng tiếng Việt.")),
        ]
        draft = OllamaLocalReasoner(max_attempts=2).reason({"finding_id": "F-1"}, _evidence())
        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(draft.explanation_vi, "Giải trình hoàn toàn bằng tiếng Việt.")
        second_prompt = json.loads(mocked.call_args_list[1].args[0].data)["prompt"]
        self.assertIn("NHẮC SỬA CJK", second_prompt)

        mocked.reset_mock()
        mocked.side_effect = [_Response(self._envelope(explanation_vi="Phát hiện rủi ro.鹉"))]
        draft_stripped = OllamaLocalReasoner(max_attempts=1).reason({"finding_id": "F-1"}, _evidence())
        self.assertEqual(draft_stripped.explanation_vi, "Phát hiện rủi ro.")


class DatasetTests(unittest.TestCase):
    def _write(self, path: Path, records: list[dict]) -> None:
        path.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")

    def test_label_leakage_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "cases.jsonl"
            self._write(source, [_case(1, leaked=True)])
            with self.assertRaisesRegex(ValueError, "label leakage"):
                load_cases(source)

    def test_split_is_deterministic_and_groups_do_not_cross(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "cases.jsonl"
            records = [_case(index) for index in range(1, 11)]
            records.append({**_case(11), "split_group": "GROUP-1"})
            self._write(source, records)
            first = prepare(source, root / "first")
            second = prepare(source, root / "second")
            self.assertEqual(first["files"], second["files"])
            seen: dict[str, str] = {}
            for split in ("train", "validation", "test"):
                for line in (root / "first" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
                    group = json.loads(line)["split_group"]
                    if group in seen:
                        self.assertEqual(split, seen[group])
                    seen[group] = split

    def test_balancing_repeats_only_existing_labels_deterministically(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            records = [_case(index) for index in range(1, 5)]
            records[0]["target"]["decision"] = "HOLD"
            self._write(source / "train.jsonl", records)
            self._write(source / "validation.jsonl", [_case(5)])
            self._write(source / "test.jsonl", [_case(6)])
            first = balance(source, root / "first")
            second = balance(source, root / "second")
            self.assertEqual({"HOLD": 3, "REVIEW": 3}, first["balanced_counts"])
            self.assertEqual(["ESCALATE"], first["absent_classes"])
            self.assertEqual(first, second)
            self.assertEqual(
                (root / "first" / "train.jsonl").read_bytes(),
                (root / "second" / "train.jsonl").read_bytes(),
            )


class WorkflowTests(unittest.TestCase):
    def test_ai_draft_is_advisory_and_chief_risk_stays_deterministic(self):
        class Repository:
            def trade_edges(self):
                return [TradeEdge("A", "B", (InvoiceRef("I1", date(2026, 1, 1), 100),))]

        class Reasoner:
            def reason(self, finding, evidence):
                return LocalReasoningDraft(
                    finding_id=finding["finding_id"], decision="ESCALATE", confidence=0.99,
                    explanation_vi="Bản nháp AI.", cited_node_ids=[], cited_edge_ids=[],
                    missing_evidence=[], model="test", prompt_version="test-v1", latency_ms=1,
                )

        finding = {"finding_id": "F-1", "rule_id": "R-1", "risk_score": 10,
                   "companies": ["A"], "invoices": ["I1"]}
        state = InvestigationWorkflow(Repository(), local_reasoner=Reasoner()).run([finding])
        self.assertEqual("ESCALATE", state["ai_drafts"][0]["decision"])
        self.assertEqual("REVIEW", state["assessments"][0]["decision"])


if __name__ == "__main__":
    unittest.main()
