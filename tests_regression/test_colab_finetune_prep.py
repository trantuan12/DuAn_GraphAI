"""Regression tests for Google Colab Free QLoRA dataset bundle and notebook preparation."""

from __future__ import annotations

import ast
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from Tang_3_Multi_Agent.local_reasoner import _ModelOutput
from Tang_3_Multi_Agent.query_dsl import compile_to_cypher, parse_dsl
from Tang_3_Multi_Agent.train_model.build_colab_dataset import build_colab_bundle
from Tang_3_Multi_Agent.train_model.prepare_dataset import load_cases, prepare


class ColabFineTunePrepTests(unittest.TestCase):
    def test_prepare_dataset_supports_optional_confidence_field(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "cases_v2.jsonl"
            rows = []
            for idx in range(1, 7):
                rows.append({
                    "case_id": f"CASE-CONF-{idx}",
                    "split_group": f"GRP-{idx}",
                    "event_date": f"2026-03-{idx:02d}",
                    "input": {
                        "finding": {"finding_id": f"F-{idx}", "rule_id": "R001"},
                        "evidence_context": {
                            "finding_id": f"F-{idx}",
                            "nodes": [{"id": "Company:0101", "labels": ["Company"], "properties": {}, "source_reference": {}}],
                            "edges": [{"id": "E-1", "source": "Company:0101", "target": "Company:0101", "type": "ISSUED", "properties": {}}],
                            "paths": [],
                            "missing_evidence": [],
                            "query_metadata": {},
                        },
                    },
                    "target": {
                        "decision": "ESCALATE" if idx % 2 == 0 else "REVIEW",
                        "confidence": 0.88,
                        "explanation_vi": "Đã đối chiếu bằng chứng đồ thị.",
                        "cited_node_ids": ["Company:0101"],
                        "cited_edge_ids": ["E-1"],
                        "missing_evidence": [],
                    },
                    "adjudication": {"reviewer_id": "AUDITOR-1", "reviewed_at": "2026-04-01T00:00:00Z"},
                })
            src.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            loaded = load_cases(src)
            self.assertEqual(6, len(loaded))
            self.assertEqual(0.88, loaded[0].target.confidence)
            manifest = prepare(src, root / "out")
            self.assertEqual(6, manifest["total_cases"])

    def test_build_colab_bundle_alignment_and_zero_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "bundle"
            manifest = build_colab_bundle(out_dir, total_clusters=10, seed=7)
            self.assertEqual(0, manifest["group_overlap"])
            self.assertEqual(0, manifest["forbidden_key_leaks"])
            self.assertEqual({"ESCALATE": 32, "HOLD": 32, "REVIEW": 32}, manifest["train_audit_decision_counts"])

            zip_path = out_dir / "graphai_colab_bundle.zip"
            self.assertTrue(zip_path.exists())
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = set(zf.namelist())
            self.assertIn("sft_train.jsonl", names)
            self.assertIn("dpo_train.jsonl", names)
            self.assertIn("eval_nl2dsl_cases.jsonl", names)

            sft_train = [
                json.loads(line)
                for line in (out_dir / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for row in sft_train:
                ans = json.loads(row["messages"][-1]["content"])
                if row["task"] == "audit_reasoning":
                    parsed_out = _ModelOutput.model_validate(ans)
                    self.assertTrue(parsed_out.cited_node_ids or parsed_out.cited_edge_ids)
                else:
                    self.assertNotEqual("4p", row.get("query_type"))
                    q = parse_dsl(ans["dsl"])
                    compiled = compile_to_cypher(q)
                    self.assertIn("MATCH", compiled.cypher)

            eval_dsl = [
                json.loads(line)
                for line in (out_dir / "eval_nl2dsl_cases.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertTrue(any(item["query_type"] == "4p" and item["depth"] == 4 for item in eval_dsl))

            dpo_train = [
                json.loads(line)
                for line in (out_dir / "dpo_train.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertGreater(len(dpo_train), 0)
            for pair in dpo_train:
                self.assertNotEqual(pair["chosen"][0]["content"], pair["rejected"][0]["content"])

    def test_colab_notebook_json_and_python_cells_valid(self) -> None:
        nb_path = Path(__file__).resolve().parents[1] / "Tang_3_Multi_Agent" / "train_model" / "GraphAI_Colab_Free_QLoRA.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(4, nb["nbformat"])
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertEqual(8, len(code_cells))
        for idx, cell in enumerate(code_cells, 1):
            src = "".join(cell["source"])
            ast.parse(src, filename=f"GraphAI_Colab_Free_QLoRA_cell_{idx}.py")


if __name__ == "__main__":
    unittest.main()
