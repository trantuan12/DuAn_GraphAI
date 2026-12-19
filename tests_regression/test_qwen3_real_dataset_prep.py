"""Regression tests for the Production-Grade v2 100% REAL Qwen3-4B dataset pipeline & fine-tuning notebook."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import tempfile
import unittest
import zipfile
from collections import Counter
from pathlib import Path

from Tang_1_Data_Ingestion.real_dataset_adapter import DatasetMapping
from Tang_3_Multi_Agent.local_reasoner import FORBIDDEN_INPUT_KEYS, _ModelOutput
from Tang_3_Multi_Agent.query_dsl import compile_to_cypher, parse_dsl
from Tang_3_Multi_Agent.train_model.build_real_qwen3_dataset import (
    BASE_MODEL_ID,
    OLLAMA_TARGET_MODEL,
    TARGET_MAPPING_FIELDS,
    build_real_qwen3_bundle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = REPO_ROOT / "DU LIEU KIEM TRA" / "26-11" / "qwen3_real_bundle"
NOTEBOOK_PATH = REPO_ROOT / "Tang_3_Multi_Agent" / "train_model" / "GraphAI_Qwen3_4B_Real_FineTune.ipynb"


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise AssertionError(f"{path.name}:{idx} is not a JSON object")
        rows.append(obj)
    return rows


def _extract_audit_input_payload(user_prompt: str) -> dict:
    marker = "INPUT="
    pos = user_prompt.find(marker)
    if pos < 0:
        raise AssertionError("AUDIT_JSON prompt missing INPUT= JSON payload")
    return json.loads(user_prompt[pos + len(marker) :])


def _extract_csv_headers_from_prompt(user_prompt: str) -> list[str]:
    m = re.search(r"CSV_HEADERS\s*=\s*(\[[^\n]+\])", user_prompt)
    if not m:
        raise AssertionError("SCHEMA_MAP prompt missing CSV_HEADERS = [...]")
    return json.loads(m.group(1))


class Qwen3RealDatasetBundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (BUNDLE_DIR / "manifest.json").exists():
            raise unittest.SkipTest(f"Bundle not yet generated at {BUNDLE_DIR}")
        cls.manifest = json.loads((BUNDLE_DIR / "manifest.json").read_text(encoding="utf-8"))
        cls.sft_train = _read_jsonl(BUNDLE_DIR / "sft_train.jsonl")
        cls.sft_val = _read_jsonl(BUNDLE_DIR / "sft_validation.jsonl")
        cls.sft_test = _read_jsonl(BUNDLE_DIR / "sft_test.jsonl")
        cls.dpo_train = _read_jsonl(BUNDLE_DIR / "dpo_train.jsonl")
        cls.dpo_val = _read_jsonl(BUNDLE_DIR / "dpo_validation.jsonl")
        cls.eval_cases = _read_jsonl(BUNDLE_DIR / "eval_cases.jsonl")

    def test_manifest_counts_checksums_and_zip_integrity(self) -> None:
        self.assertEqual("graphai-qwen3-real-v2", self.manifest["schema_version"])
        self.assertEqual(BASE_MODEL_ID, self.manifest["base_model"])
        self.assertEqual(OLLAMA_TARGET_MODEL, self.manifest["ollama_model_name"])
        self.assertEqual(0, self.manifest["synthetic_records"])
        self.assertEqual(0, self.manifest["forbidden_key_leaks"])
        self.assertEqual(0, self.manifest["group_overlap"])
        self.assertEqual(0, self.manifest["duplicate_sft_prompts"])
        self.assertEqual(0, self.manifest["cross_split_prompt_overlap"])

        total_sft = len(self.sft_train) + len(self.sft_val) + len(self.sft_test)
        total_dpo = len(self.dpo_train) + len(self.dpo_val)
        self.assertEqual(total_sft, self.manifest["total_sft_rows"])
        self.assertEqual(total_dpo, self.manifest["total_dpo_pairs"])
        self.assertGreaterEqual(total_sft, 16000)
        self.assertLessEqual(total_sft, 22000)
        self.assertGreaterEqual(total_dpo, 3500)
        self.assertLessEqual(total_dpo, 5000)
        self.assertEqual(600, len(self.eval_cases))
        self.assertEqual(
            {"SCHEMA_MAP": 150, "NL2DSL": 150, "AUDIT_JSON": 150, "WEB_CHAT": 150},
            dict(Counter(c["mode"] for c in self.eval_cases)),
        )

        for key, meta in self.manifest["files"].items():
            fpath = BUNDLE_DIR / meta["file"]
            self.assertTrue(fpath.exists(), f"Missing {fpath}")
            raw = fpath.read_bytes()
            self.assertEqual(meta["sha256"], hashlib.sha256(raw).hexdigest(), f"SHA mismatch on {key}")

        zip_path = BUNDLE_DIR / "graphai_qwen3_real_bundle.zip"
        self.assertTrue(zip_path.exists())
        self.assertEqual(self.manifest["bundle_zip"]["sha256"], hashlib.sha256(zip_path.read_bytes()).hexdigest())
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            self.assertTrue(
                {
                    "sft_train.jsonl",
                    "sft_validation.jsonl",
                    "sft_test.jsonl",
                    "dpo_train.jsonl",
                    "dpo_validation.jsonl",
                    "eval_cases.jsonl",
                    "manifest.json",
                }.issubset(names)
            )
            for key, meta in self.manifest["files"].items():
                z_bytes = zf.read(meta["file"])
                self.assertEqual(meta["sha256"], hashlib.sha256(z_bytes).hexdigest(), f"Zip SHA mismatch on {key}")

    def test_zero_forbidden_keys_zero_synthetic_and_disjoint_groups_and_prompts(self) -> None:
        groups_by_split: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
        prompts_by_split: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
        seen_sft_sigs: set[str] = set()

        for split_name, rows in (
            ("train", self.sft_train),
            ("validation", self.sft_val),
            ("test", self.sft_test),
        ):
            for r in rows:
                groups_by_split[split_name].add(r["split_group"])
                src_ds = r["provenance"]["source_dataset"]
                self.assertIn(r["provenance"]["source_type"], {"local_real", "local_collected_real"})
                self.assertNotIn("DONUT", src_ds.upper())
                self.assertNotIn("SYNTHETIC", src_ds.upper())
                self.assertNotIn("HALUEVAL", src_ds.upper())
                self.assertNotIn("CLUSTER-", r["split_group"].upper())

                sig = "\n<TURN>\n".join(m["content"].strip() for m in r["messages"][:-1] if m["role"] != "system")
                self.assertNotIn(sig, seen_sft_sigs, f"Duplicate SFT prompt in {r['id']}")
                seen_sft_sigs.add(sig)
                prompts_by_split[split_name].add(sig)

                for msg in r["messages"][:-1]:
                    low = msg["content"].lower()
                    for bad in FORBIDDEN_INPUT_KEYS:
                        self.assertNotIn(bad, low, f"Forbidden key {bad} in {r['id']}")
                    self.assertNotIn("cluster-0", low)

        for split_name, rows in (("train", self.dpo_train), ("validation", self.dpo_val)):
            for r in rows:
                groups_by_split[split_name].add(r["split_group"])
                self.assertNotIn("HALUEVAL", r["provenance"]["source_dataset"].upper())
                self.assertNotEqual(r["chosen"][0]["content"], r["rejected"][0]["content"])
                dsig = "\n<TURN>\n".join(m["content"].strip() for m in r["prompt"] if m["role"] != "system")
                prompts_by_split[split_name].add(dsig)
                for msg in r["prompt"]:
                    low = msg["content"].lower()
                    for bad in FORBIDDEN_INPUT_KEYS:
                        self.assertNotIn(bad, low, f"Forbidden key {bad} in {r['id']}")

        for ev in self.eval_cases:
            groups_by_split["test"].add(ev["split_group"])
            prompts_by_split["test"].add(ev["user_prompt"].strip())
            low = ev["user_prompt"].lower()
            for bad in FORBIDDEN_INPUT_KEYS:
                self.assertNotIn(bad, low, f"Forbidden key {bad} in {ev['case_id']}")

        self.assertFalse(groups_by_split["train"] & groups_by_split["validation"])
        self.assertFalse(groups_by_split["train"] & groups_by_split["test"])
        self.assertFalse(groups_by_split["validation"] & groups_by_split["test"])

        self.assertFalse(prompts_by_split["train"] & prompts_by_split["validation"])
        self.assertFalse(prompts_by_split["train"] & prompts_by_split["test"])
        self.assertFalse(prompts_by_split["validation"] & prompts_by_split["test"])

    def test_audit_json_100_percent_schema_citation_and_vn_financial_coverage(self) -> None:
        audit_rows = [r for r in (self.sft_train + self.sft_val + self.sft_test) if r["mode"] == "AUDIT_JSON"]
        self.assertGreaterEqual(len(audit_rows), 4000)
        self.assertLessEqual(len(audit_rows), 5500)

        decisions_counter: Counter[str] = Counter()
        sources_seen: set[str] = set()
        for r in audit_rows:
            sources_seen.add(r["provenance"]["source_dataset"])
            payload = _extract_audit_input_payload(r["messages"][1]["content"])
            ctx = payload["evidence_context"]
            valid_nodes = {n["id"] for n in ctx["nodes"]}
            valid_edges = {e["id"] for e in ctx["edges"]}

            parsed = _ModelOutput.model_validate(json.loads(r["messages"][-1]["content"]))
            self.assertIn(parsed.decision, {"REVIEW", "HOLD", "ESCALATE"})
            decisions_counter[parsed.decision] += 1
            self.assertTrue(set(parsed.cited_node_ids).issubset(valid_nodes), f"Invalid node citation in {r['id']}")
            self.assertTrue(set(parsed.cited_edge_ids).issubset(valid_edges), f"Invalid edge citation in {r['id']}")
            self.assertTrue(parsed.cited_node_ids or parsed.cited_edge_ids, f"Empty citations in {r['id']}")

        for dec in ("REVIEW", "HOLD", "ESCALATE"):
            self.assertGreaterEqual(decisions_counter[dec], 800, f"Imbalanced decision {dec}: {decisions_counter}")
        self.assertIn("phuongkhanh123/Financial_Statement_QA_Dataset", sources_seen)
        self.assertIn("next-tat/TAT-QA", sources_seen)
        self.assertIn("ibm-research/finqa", sources_seen)
        self.assertIn("PatronusAI/financebench", sources_seen)
        self.assertIn("finreflectkg/finreflectkg-multihopqa", sources_seen)

    def test_schema_map_100_plus_distinct_schemas_negative_ratio_and_no_self_loops(self) -> None:
        schema_rows = [r for r in (self.sft_train + self.sft_val + self.sft_test) if r["mode"] == "SCHEMA_MAP"]
        self.assertGreaterEqual(len(schema_rows), 4000)
        self.assertLessEqual(len(schema_rows), 5500)

        distinct_unordered_schemas: set[frozenset[str]] = set()
        negative_or_partial = 0
        all_null_count = 0
        for r in schema_rows:
            hdr_list = _extract_csv_headers_from_prompt(r["messages"][1]["content"])
            headers = set(hdr_list)
            distinct_unordered_schemas.add(frozenset(hdr_list))
            ans = json.loads(r["messages"][-1]["content"])
            self.assertEqual(set(TARGET_MAPPING_FIELDS), set(ans.keys()))
            non_null = {k: v for k, v in ans.items() if v is not None}
            if not non_null:
                all_null_count += 1
                negative_or_partial += 1
            elif ans.get("buyer_name") is None or ans.get("seller_name") is None:
                negative_or_partial += 1
            DatasetMapping.model_validate(non_null)
            for field_name, col_name in non_null.items():
                self.assertIn(col_name, headers, f"{r['id']} mapped {field_name}={col_name!r} outside {headers}")
            if ans.get("seller_name"):
                self.assertNotEqual(ans["seller_name"], ans.get("buyer_name"), f"Self-loop seller==buyer in {r['id']}")
            if ans.get("seller_tax_id"):
                self.assertNotEqual(ans["seller_tax_id"], ans.get("buyer_tax_id"), f"Self-loop tax_id in {r['id']}")

        self.assertGreaterEqual(len(distinct_unordered_schemas), 100)
        self.assertGreaterEqual(all_null_count / len(schema_rows), 0.25)
        self.assertGreaterEqual(negative_or_partial / len(schema_rows), 0.25)

    def test_nl2dsl_and_web_chat_v2_validity(self) -> None:
        dsl_rows = [r for r in (self.sft_train + self.sft_val + self.sft_test) if r["mode"] == "NL2DSL"]
        self.assertGreaterEqual(len(dsl_rows), 4000)
        self.assertLessEqual(len(dsl_rows), 5500)
        multiturn_repairs = 0
        cypher_count = 0
        logical_count = 0

        for r in dsl_rows:
            self.assertNotEqual("4p", r.get("query_type"), "OOD 4p must be held out from SFT")
            if len(r["messages"]) == 5:
                multiturn_repairs += 1
            ans = json.loads(r["messages"][-1]["content"])
            if "dsl" in ans:
                logical_count += 1
                parsed = parse_dsl(ans["dsl"])
                compile_to_cypher(parsed)
            else:
                cypher_count += 1
                cyp = ans["cypher"].upper()
                self.assertIn("MATCH", cyp)
                self.assertIn("RETURN", cyp)
                for bad_kw in ("CREATE ", "MERGE ", "DELETE ", "SET ", "DROP "):
                    self.assertNotIn(bad_kw, cyp)

        self.assertGreaterEqual(logical_count, 2000)
        self.assertGreaterEqual(cypher_count, 2000)
        self.assertGreaterEqual(multiturn_repairs, 150)

        ood_4p_eval = [c for c in self.eval_cases if c["mode"] == "NL2DSL" and c.get("query_type") == "4p"]
        self.assertGreaterEqual(len(ood_4p_eval), 20)

        web_rows = [r for r in (self.sft_train + self.sft_val + self.sft_test) if r["mode"] == "WEB_CHAT"]
        self.assertGreaterEqual(len(web_rows), 4000)
        self.assertLessEqual(len(web_rows), 5500)
        multiturn_web = sum(1 for r in web_rows if len(r["messages"]) >= 5)
        self.assertGreaterEqual(multiturn_web / len(web_rows), 0.30)

        web_sources = {r["provenance"]["source_dataset"] for r in web_rows}
        self.assertIn("taidng/UIT-ViQuAD2.0:is_impossible", web_sources)
        self.assertIn("phuongkhanh123/Financial_Statement_QA_Dataset", web_sources)
        self.assertIn("czyssrs/ConvFinQA", web_sources)
        self.assertIn("GreenNode/zalo-ai-legal-text-retrieval-vn", web_sources)

        dpo_tasks = Counter(r["task"] for r in (self.dpo_train + self.dpo_val))
        self.assertGreaterEqual(dpo_tasks["dpo_vn_viquad2_unanswerable_refusal"], 300)
        self.assertGreaterEqual(dpo_tasks["dpo_table_math_precision"], 200)
        self.assertGreaterEqual(dpo_tasks["dpo_ragtruth_human_span_verified"], 200)

    def test_offline_mini_build_runs_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "mini_bundle"
            summary = build_real_qwen3_bundle(
                out_dir,
                local_data_dir=REPO_ROOT / "DU LIEU KIEM TRA" / "25-11" / "real_datasets",
                collected_corpora_dir=REPO_ROOT / "DU LIEU KIEM TRA" / "26-11" / "collected_real_corpora",
                repo_root=REPO_ROOT,
                seed=42,
                scale=0.05,
                offline_only=True,
            )
            self.assertEqual(0, summary["synthetic_records"])
            self.assertEqual(0, summary["forbidden_key_leaks"])
            self.assertEqual(0, summary["group_overlap"])
            self.assertEqual(0, summary["duplicate_sft_prompts"])
            self.assertTrue((out_dir / "graphai_qwen3_real_bundle.zip").exists())


class Qwen3NotebookStructureTests(unittest.TestCase):
    def test_notebook_valid_json_ast_multiturn_masking_and_qwen3_specs(self) -> None:
        self.assertTrue(NOTEBOOK_PATH.exists(), f"Missing notebook {NOTEBOOK_PATH}")
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(4, nb.get("nbformat"))
        cells = nb.get("cells", [])
        self.assertGreaterEqual(len(cells), 8)

        code_sources: list[str] = []
        step1_src = ""
        step5_src = ""
        step6_src = ""
        for idx, cell in enumerate(cells):
            src = "".join(cell.get("source", []))
            if cell.get("cell_type") == "code":
                ast.parse(src, filename=f"{NOTEBOOK_PATH.name}#cell_{idx}")
                code_sources.append(src)
                if "vram_gb >= 22.0" in src:
                    step1_src = src
                if "def tokenize_completion_only" in src:
                    step5_src = src
                if "DPOTrainer" in src:
                    step6_src = src

        full_code = "\n\n".join(code_sources)
        self.assertIn("unsloth/Qwen3-4B-Instruct-2507", full_code)
        self.assertIn("<think>", full_code)
        self.assertIn("vram_gb >= 22.0", full_code)
        self.assertIn("torch.bfloat16", full_code)
        self.assertIn("torch.float16", full_code)
        self.assertNotIn("torch.cuda.is_bf16_supported", full_code)
        self.assertIn("is_bfloat16_supported", step5_src)
        self.assertIn("is_bfloat16_supported", step6_src)
        self.assertIn("USE_BF16 = bool(is_bfloat16_supported())", step5_src)
        self.assertIn("USE_FP16 = not USE_BF16", step5_src)
        self.assertIn("USE_BF16 = bool(is_bfloat16_supported())", step6_src)
        self.assertIn("USE_FP16 = not USE_BF16", step6_src)
        self.assertIn("SFT_EPOCHS = 2", full_code)
        self.assertIn("MAX_SFT_STEPS", full_code)
        self.assertIn("GRAPHAI_T4_MAX_SFT_STEPS", full_code)
        self.assertIn("GRAPHAI_T4_MAX_DPO_STEPS", full_code)
        self.assertIn("GRAPHAI_T4_EVAL_PER_MODE", full_code)
        self.assertIn("GRAPHAI_GGUF_QUANT", full_code)
        self.assertIn("adamw_torch_fused", full_code)
        self.assertIn("adamw_8bit", full_code)
        self.assertIn("MAX_SEQ_LENGTH = 4096", full_code)
        self.assertIn("MAX_SEQ_LENGTH = 2048", full_code)
        self.assertIn("LORA_RANK = 64", full_code)
        self.assertIn("LORA_ALPHA = 64", full_code)
        self.assertIn("LORA_RANK = 32", full_code)
        self.assertIn("LORA_ALPHA = 32", full_code)
        self.assertIn("group_by_length=True", step5_src)
        self.assertIn("use_rslora=True", full_code)
        self.assertIn("learning_rate=1e-4", full_code)
        self.assertIn("warmup_ratio=0.05", full_code)
        self.assertIn("DPOTrainer", full_code)
        self.assertIn("learning_rate=5e-6", full_code)
        self.assertIn("beta=0.1", full_code)
        self.assertIn("DPO_MAX_PROMPT_LENGTH = 3072", full_code)
        self.assertIn("DPO_MAX_PROMPT_LENGTH = 1536", full_code)
        self.assertIn("max_prompt_length=DPO_MAX_PROMPT_LENGTH", step6_src)
        self.assertIn("graphai-qwen3-4b-q8_0.gguf", full_code)
        self.assertIn("q5_k_m", full_code)
        self.assertIn("PARAMETER num_ctx 8192", full_code)
        self.assertIn("ollama create graphai-qwen3 -f Modelfile", full_code)

        # Verify Kaggle single-GPU pin happens BEFORE `import torch`, plus /kaggle/input & /tmp checkpointing
        self.assertIn("IS_KAGGLE", step1_src)
        self.assertIn("os.environ['CUDA_VISIBLE_DEVICES'] = '0'", step1_src)
        self.assertLess(
            step1_src.index("os.environ['CUDA_VISIBLE_DEVICES'] = '0'"),
            step1_src.index("import torch"),
        )
        self.assertIn("assert gpu_major >= 7", step1_src)
        self.assertIn("Path('/tmp/graphai_qwen3_ckpts')", step1_src)
        self.assertIn("discover_bundle_source", full_code)
        self.assertIn("/kaggle/input", full_code)

        # Execute Step 1 hardware-branch AST on simulated Colab T4, Kaggle T4 x2, L4, and pre-Ampere 24GB
        self.assertTrue(step1_src, "Could not locate Step 1 hardware detection cell")
        step1_tree = ast.parse(step1_src)
        hw_if_node = next(
            n for n in step1_tree.body
            if isinstance(n, ast.If) and "vram_gb" in ast.unparse(n.test)
        )
        hw_mod = ast.Module(body=[hw_if_node], type_ignores=[])

        def _run_hw_branch(vram: float, major: int, *, is_kaggle: bool = False) -> dict:
            class _FakeCuda:
                @staticmethod
                def get_device_capability(_idx: int) -> tuple[int, int]:
                    return (major, 0)

            class _FakeTorch:
                bfloat16 = "bfloat16"
                float16 = "float16"
                cuda = _FakeCuda()

            env_ns = {
                "vram_gb": vram,
                "IS_KAGGLE": is_kaggle,
                "torch": _FakeTorch(),
                "os": type("_Os", (), {"environ": {}})(),
            }
            exec(compile(hw_mod, filename="nb_step1_hw", mode="exec"), env_ns)
            return env_ns

        t4_cfg = _run_hw_branch(14.75, 7, is_kaggle=False)
        self.assertEqual("T4_NF4_4BIT", t4_cfg["HW_TIER"])
        self.assertTrue(t4_cfg["LOAD_IN_4BIT"])
        self.assertIsNone(t4_cfg["MODEL_DTYPE"])
        self.assertEqual(2048, t4_cfg["MAX_SEQ_LENGTH"])
        self.assertEqual(32, t4_cfg["LORA_RANK"])
        self.assertEqual(32, t4_cfg["LORA_ALPHA"])
        self.assertEqual(1, t4_cfg["SFT_EPOCHS"])
        self.assertEqual(300, t4_cfg["MAX_SFT_STEPS"])
        self.assertEqual(100, t4_cfg["EVAL_SAVE_STEPS"])
        self.assertEqual(256, t4_cfg["SFT_VAL_CAP"])
        self.assertEqual("adamw_8bit", t4_cfg["OPTIM_NAME"])
        self.assertEqual(2048, t4_cfg["DPO_MAX_LENGTH"])
        self.assertEqual(1536, t4_cfg["DPO_MAX_PROMPT_LENGTH"])
        self.assertEqual(150, t4_cfg["MAX_DPO_STEPS"])
        self.assertEqual(50, t4_cfg["EVAL_CASES_PER_MODE"])

        kaggle_t4_cfg = _run_hw_branch(14.75, 7, is_kaggle=True)
        self.assertEqual("T4_NF4_4BIT", kaggle_t4_cfg["HW_TIER"])
        self.assertEqual(-1, kaggle_t4_cfg["MAX_SFT_STEPS"])
        self.assertEqual(-1, kaggle_t4_cfg["MAX_DPO_STEPS"])
        self.assertEqual(75, kaggle_t4_cfg["EVAL_CASES_PER_MODE"])

        l4_cfg = _run_hw_branch(22.5, 8)
        self.assertEqual("HIGH_VRAM_BF16_16BIT", l4_cfg["HW_TIER"])
        self.assertFalse(l4_cfg["LOAD_IN_4BIT"])
        self.assertEqual("bfloat16", l4_cfg["MODEL_DTYPE"])
        self.assertEqual(4096, l4_cfg["MAX_SEQ_LENGTH"])
        self.assertEqual(64, l4_cfg["LORA_RANK"])
        self.assertEqual(64, l4_cfg["LORA_ALPHA"])
        self.assertEqual(2, l4_cfg["SFT_EPOCHS"])
        self.assertEqual(-1, l4_cfg["MAX_SFT_STEPS"])
        self.assertIsNone(l4_cfg["SFT_VAL_CAP"])
        self.assertEqual(4096, l4_cfg["DPO_MAX_LENGTH"])
        self.assertEqual(3072, l4_cfg["DPO_MAX_PROMPT_LENGTH"])
        self.assertEqual(-1, l4_cfg["MAX_DPO_STEPS"])
        self.assertEqual(150, l4_cfg["EVAL_CASES_PER_MODE"])

        titan_rtx_cfg = _run_hw_branch(24.0, 7)
        self.assertEqual("float16", titan_rtx_cfg["MODEL_DTYPE"])

        # Extract and unit-test `tokenize_completion_only` on multi-turn WEB_CHAT and NL2DSL repair
        self.assertTrue(step5_src, "Could not locate tokenize_completion_only in notebook")
        tree = ast.parse(step5_src)
        fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "tokenize_completion_only")
        fn_mod = ast.Module(body=[fn_node], type_ignores=[])

        class _DummyTok:
            eos_token = "<|im_end|>"
            pad_token_id = 0

            def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
                _ = add_special_tokens
                return {"input_ids": [ord(ch) for ch in text]}

        ns = {"tokenizer": _DummyTok(), "eos_tok": "<|im_end|>", "MAX_SEQ_LENGTH": 4096}
        exec(compile(fn_mod, filename="nb_step5", mode="exec"), ns)
        tok_fn = ns["tokenize_completion_only"]

        mt_chat = {
            "task": "web_chat_convfinqa_multiturn",
            "messages": [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "U1"},
                {"role": "assistant", "content": "A1_GOLD"},
                {"role": "user", "content": "U2"},
                {"role": "assistant", "content": "A2_GOLD"},
            ],
        }
        out_chat = tok_fn(mt_chat)
        self.assertEqual(len(out_chat["input_ids"]), len(out_chat["labels"]))
        self.assertEqual(len(out_chat["input_ids"]), out_chat["length"])
        supervised_chat = "".join(chr(x) for x in out_chat["labels"] if x != -100)
        self.assertEqual("A1_GOLD<|im_end|>A2_GOLD<|im_end|>", supervised_chat)

        mt_repair = {
            "task": "nl2dsl_multiturn_repair",
            "messages": [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "U1"},
                {"role": "assistant", "content": "BAD_DSL"},
                {"role": "user", "content": "ERR_FEEDBACK"},
                {"role": "assistant", "content": "FIXED_DSL"},
            ],
        }
        out_rep = tok_fn(mt_repair)
        supervised_rep = "".join(chr(x) for x in out_rep["labels"] if x != -100)
        self.assertEqual("FIXED_DSL<|im_end|>", supervised_rep)

    def test_t4_2048_tokenization_and_stratification_across_all_18632_real_rows(self) -> None:
        if not (BUNDLE_DIR / "manifest.json").exists():
            raise unittest.SkipTest(f"Bundle not yet generated at {BUNDLE_DIR}")

        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        step3_src = ""
        step5_src = ""
        step7_src = ""
        for cell in nb.get("cells", []):
            if cell.get("cell_type") == "code":
                src = "".join(cell.get("source", []))
                if "def interleave_by_key" in src:
                    step3_src = src
                if "def tokenize_completion_only" in src:
                    step5_src = src
                if "def select_stratified_eval_cases" in src:
                    step7_src = src

        # Extract notebook functions directly from AST
        interleave_fn_node = next(
            n for n in ast.parse(step3_src).body if isinstance(n, ast.FunctionDef) and n.name == "interleave_by_key"
        )
        tok_fn_node = next(
            n for n in ast.parse(step5_src).body if isinstance(n, ast.FunctionDef) and n.name == "tokenize_completion_only"
        )
        eval_sel_node = next(
            n
            for n in ast.parse(step7_src).body
            if isinstance(n, ast.FunctionDef) and n.name == "select_stratified_eval_cases"
        )

        import random as _random

        helper_ns: dict = {"random": _random}
        exec(compile(ast.Module(body=[interleave_fn_node], type_ignores=[]), "nb_step3", "exec"), helper_ns)
        exec(compile(ast.Module(body=[eval_sel_node], type_ignores=[]), "nb_step7", "exec"), helper_ns)
        interleave_by_key = helper_ns["interleave_by_key"]
        select_stratified_eval_cases = helper_ns["select_stratified_eval_cases"]

        local_qwen_tok_path = (
            REPO_ROOT / "Tang_3_Multi_Agent" / "train_model" / "result" / "qwen2.5-1.5b-graphai-balanced-v3" / "tokenizer.json"
        )
        if local_qwen_tok_path.exists():
            from tokenizers import Tokenizer

            raw_tok = Tokenizer.from_file(str(local_qwen_tok_path))
            raw_tok.no_truncation()
            raw_tok.no_padding()
            cache: dict[str, list[int]] = {}

            class _RealBpeTok:
                eos_token = "<|im_end|>"
                pad_token_id = 151643

                def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
                    _ = add_special_tokens
                    if len(text) <= 600 and text in cache:
                        return {"input_ids": cache[text]}
                    ids = raw_tok.encode(text, add_special_tokens=False).ids
                    if len(text) <= 600 and len(cache) < 4096:
                        cache[text] = ids
                    return {"input_ids": ids}

            tok_obj = _RealBpeTok()
        else:
            token_re = re.compile(r"<\|im_(?:start|end)\|>|\w+|[^\w\s]|\s+")

            class _FallbackSubwordTok:
                eos_token = "<|im_end|>"
                pad_token_id = 0

                def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
                    _ = add_special_tokens
                    return {"input_ids": [999999 if t == "<|im_end|>" else (hash(t) % 90000 + 1) for t in token_re.findall(text)]}

            tok_obj = _FallbackSubwordTok()

        eos_ids = tok_obj("<|im_end|>", add_special_tokens=False)["input_ids"]
        tok_ns = {"tokenizer": tok_obj, "eos_tok": "<|im_end|>", "MAX_SEQ_LENGTH": 2048}
        exec(compile(ast.Module(body=[tok_fn_node], type_ignores=[]), "nb_step5_t4", "exec"), tok_ns)
        tokenize_t4 = tok_ns["tokenize_completion_only"]

        sft_train = _read_jsonl(BUNDLE_DIR / "sft_train.jsonl")
        sft_val = _read_jsonl(BUNDLE_DIR / "sft_validation.jsonl")
        sft_test = _read_jsonl(BUNDLE_DIR / "sft_test.jsonl")
        eval_cases = _read_jsonl(BUNDLE_DIR / "eval_cases.jsonl")
        all_sft = sft_train + sft_val + sft_test
        self.assertEqual(18632, len(all_sft))

        over_2048 = 0
        all_neg100 = 0
        clipped_eos = 0
        for row in all_sft:
            out = tokenize_t4(row)
            ids = out["input_ids"]
            lbs = out["labels"]
            if len(ids) > 2048 or out["length"] != len(ids) or len(ids) != len(lbs):
                over_2048 += 1
            if all(x == -100 for x in lbs):
                all_neg100 += 1
            if ids[-len(eos_ids) :] != eos_ids or lbs[-len(eos_ids) :] != eos_ids:
                clipped_eos += 1

        self.assertEqual(0, over_2048, "Found SFT row exceeding MAX_SEQ_LENGTH=2048 on T4")
        self.assertEqual(0, all_neg100, "Found SFT row with all -100 labels at MAX_SEQ_LENGTH=2048")
        self.assertEqual(0, clipped_eos, "Found SFT row with clipped EOS token at MAX_SEQ_LENGTH=2048")

        # Verify 1:1:1:1 stratified interleaving on 300-step SFT slice (9,600 rows), 256-row val slice, and 200-case T4 eval
        interleaved_train = interleave_by_key(sft_train, lambda r: r["mode"], seed=42)
        self.assertEqual(len(sft_train), len(interleaved_train))
        self.assertEqual(
            {"AUDIT_JSON": 2400, "NL2DSL": 2400, "SCHEMA_MAP": 2400, "WEB_CHAT": 2400},
            dict(Counter(r["mode"] for r in interleaved_train[:9600])),
        )

        val_t4 = interleave_by_key(sft_val, lambda r: r["mode"], seed=42)[:256]
        self.assertEqual(
            {"AUDIT_JSON": 64, "NL2DSL": 64, "SCHEMA_MAP": 64, "WEB_CHAT": 64},
            dict(Counter(r["mode"] for r in val_t4)),
        )

        for mode in ("SCHEMA_MAP", "AUDIT_JSON", "NL2DSL", "WEB_CHAT"):
            t4_slice = select_stratified_eval_cases(eval_cases, mode, 50)
            l4_slice = select_stratified_eval_cases(eval_cases, mode, 150)
            self.assertEqual(50, len(t4_slice))
            self.assertEqual(150, len(l4_slice))
            if mode == "NL2DSL":
                ood_4p = [c for c in t4_slice if c.get("query_type") == "4p"]
                self.assertGreaterEqual(len(ood_4p), 15)


if __name__ == "__main__":
    unittest.main()
