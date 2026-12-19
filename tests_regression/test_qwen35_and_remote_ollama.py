"""Regression tests for Qwen3.5-9B Kaggle notebooks & opt-in authenticated remote HTTPS Ollama support."""

from __future__ import annotations

import ast
import io
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from Tang_1_Data_Ingestion import real_dataset_adapter
from Tang_3_Multi_Agent import local_reasoner, nl2dsl
from Tang_3_Multi_Agent.models import EvidenceContext, EvidenceEdge, EvidenceNode
from Tang_4_Dashboard import server

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_NB_PATH = REPO_ROOT / "Tang_3_Multi_Agent" / "train_model" / "GraphAI_Qwen3_5_9B_Kaggle_FineTune.ipynb"
TRAIN_27B_NB_PATH = REPO_ROOT / "Tang_3_Multi_Agent" / "train_model" / "GraphAI_Qwen3_8_27B_ColabPro_A100_FineTune.ipynb"
SERVE_NB_PATH = REPO_ROOT / "Tang_3_Multi_Agent" / "train_model" / "GraphAI_Kaggle_Ollama_API_Server.ipynb"
MODAL_SERVER_PATH = REPO_ROOT / "Tang_3_Multi_Agent" / "train_model" / "modal_ollama_server.py"


class _DummyHTTPResp:
    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_DummyHTTPResp":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestOptInRemoteHttpsOllama(unittest.TestCase):
    def test_loopback_enforced_by_default_across_all_four_modules(self) -> None:
        clean_env = {k: v for k, v in os.environ.items() if k not in {"GRAPHAI_ALLOW_REMOTE_OLLAMA", "GRAPHAI_OLLAMA_API_KEY"}}
        with patch.dict(os.environ, clean_env, clear=True):
            for bad_url in (
                "http://192.168.1.2:11434/api/generate",
                "https://demo.trycloudflare.com/api/generate",
            ):
                with self.assertRaises(ValueError):
                    local_reasoner.OllamaLocalReasoner(url=bad_url)
                with self.assertRaises(ValueError):
                    nl2dsl._assert_loopback_url(bad_url)
                with self.assertRaises(ValueError):
                    server._assert_loopback_ollama_url(bad_url)
                with self.assertRaises(ValueError):
                    real_dataset_adapter._assert_ollama_url_allowed(bad_url)

            # Loopback still works with http and https
            local_reasoner.assert_ollama_url_allowed("http://127.0.0.1:11434/api/generate")
            nl2dsl._assert_loopback_url("http://localhost:11434/api/generate")
            server._assert_loopback_ollama_url("http://127.0.0.1:11434/api/generate")
            real_dataset_adapter._assert_ollama_url_allowed("http://127.0.0.1:11434/api/generate")

    def test_remote_opt_in_requires_https_and_sends_bearer_headers(self) -> None:
        secret = "test-kaggle-secret-token-xyz-987654"
        with patch.dict(
            os.environ,
            {
                "GRAPHAI_ALLOW_REMOTE_OLLAMA": "1",
                "GRAPHAI_OLLAMA_API_KEY": secret,
                "GRAPHAI_OLLAMA_URL": "https://graphai-kaggle.trycloudflare.com/api/generate",
                "GRAPHAI_OLLAMA_MODEL": "graphai-qwen35-9b",
            },
            clear=False,
        ):
            # Plaintext remote HTTP MUST still be rejected
            for http_remote in ("http://192.168.1.2:11434/api/generate", "http://graphai-kaggle.trycloudflare.com/api/generate"):
                with self.assertRaises(ValueError):
                    local_reasoner.OllamaLocalReasoner(url=http_remote)
                with self.assertRaises(ValueError):
                    nl2dsl._assert_loopback_url(http_remote)
                with self.assertRaises(ValueError):
                    server._assert_loopback_ollama_url(http_remote)
                with self.assertRaises(ValueError):
                    real_dataset_adapter._assert_ollama_url_allowed(http_remote)

            # Remote HTTPS succeeds across all 4 tiers
            https_url = "https://graphai-kaggle.trycloudflare.com/api/generate"
            reasoner = local_reasoner.OllamaLocalReasoner(url=https_url, model="graphai-qwen35-9b")
            nl2dsl._assert_loopback_url(https_url)
            server._assert_loopback_ollama_url(https_url)
            real_dataset_adapter._assert_ollama_url_allowed(https_url)

            # Verify outbound Request headers include Bearer token in both LocalReasoner and Web Copilot
            captured_headers: list[dict[str, str]] = []

            def _fake_urlopen(req, timeout=None):
                _ = timeout
                captured_headers.append({k.lower(): v for k, v in req.header_items()})
                if getattr(req, "full_url", "") == https_url and '"decision"' in req.data.decode("utf-8"):
                    return _DummyHTTPResp({
                        "response": json.dumps({
                            "decision": "HOLD",
                            "confidence": 0.9,
                            "explanation_vi": "Cần rà soát thêm chứng từ gốc.",
                            "cited_node_ids": ["C1"],
                            "cited_edge_ids": ["E1"],
                            "missing_evidence": [],
                        })
                    })
                return _DummyHTTPResp({"response": "Trả lời từ Kaggle Qwen3.5-9B API."})

            ctx = EvidenceContext(
                finding_id="F-REM-1",
                nodes=[EvidenceNode(id="C1", labels=["Company"], properties={"tax_id": "0101234567"})],
                edges=[EvidenceEdge(id="E1", type="ISSUED", source="C1", target="C1")],
            )
            finding = {"finding_id": "F-REM-1", "rule_id": "R001", "risk_score": 82.0}
            with patch.object(local_reasoner, "urlopen", side_effect=_fake_urlopen):
                draft = reasoner.reason(finding, ctx)
            self.assertEqual("HOLD", draft.decision)
            self.assertEqual(f"Bearer {secret}", captured_headers[0].get("authorization"))

            with patch.object(server, "urlopen", side_effect=_fake_urlopen):
                chat_res = server._call_ollama_web_chat("Tóm tắt trạng thái?", {"neo4j_connected": False})
            self.assertIsNotNone(chat_res)
            self.assertEqual(f"Bearer {secret}", captured_headers[1].get("authorization"))

            # Verify /api/status exposes only non-secret remote indicators and NEVER leaks the secret
            client = TestClient(server.app)
            st = client.get("/api/status")
            self.assertEqual(200, st.status_code)
            raw_json = st.text
            self.assertNotIn(secret, raw_json)
            rt = st.json()["config"]
            self.assertTrue(rt["ollama_remote_enabled"])
            self.assertTrue(rt["ollama_api_key_configured"])
            self.assertEqual("graphai-kaggle.trycloudflare.com", rt["ollama_endpoint_host"])


class TestQwen35KaggleNotebooks(unittest.TestCase):
    def test_qwen35_9b_training_notebook_structure_and_ast(self) -> None:
        self.assertTrue(TRAIN_NB_PATH.exists(), f"Missing {TRAIN_NB_PATH}")
        nb = json.loads(TRAIN_NB_PATH.read_text(encoding="utf-8"))
        self.assertEqual(4, nb.get("nbformat"))
        code_cells = ["".join(c["source"]) for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 8)
        for idx, src in enumerate(code_cells):
            ast.parse(src, filename=f"{TRAIN_NB_PATH.name}#code_{idx}")

        full_code = "\n".join(code_cells)
        self.assertIn("os.environ['CUDA_VISIBLE_DEVICES'] = '0'", code_cells[0])
        self.assertLess(code_cells[0].index("os.environ['CUDA_VISIBLE_DEVICES']"), code_cells[0].index("\nimport torch"))
        self.assertIn("unsloth/Qwen3.5-9B", full_code)
        self.assertIn("MODEL_DTYPE = torch.float16", full_code)
        self.assertIn("PRECOMPUTE_REF_LOG_PROBS = True", full_code)
        self.assertIn("SFT_ONLY", full_code)
        self.assertIn("DPO_ONLY_FROM_ADAPTER", full_code)
        self.assertIn("graphai-qwen35-9b-", full_code)
        self.assertIn("q8_0", full_code)
        self.assertIn("PARAMETER num_ctx 16384", full_code)
        self.assertIn("DPOTrainer", full_code)

    def test_kaggle_ollama_api_serving_notebook_structure_and_ast(self) -> None:
        self.assertTrue(SERVE_NB_PATH.exists(), f"Missing {SERVE_NB_PATH}")
        nb = json.loads(SERVE_NB_PATH.read_text(encoding="utf-8"))
        self.assertEqual(4, nb.get("nbformat"))
        code_cells = ["".join(c["source"]) for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 5)
        for idx, src in enumerate(code_cells):
            ast.parse(src, filename=f"{SERVE_NB_PATH.name}#code_{idx}")

        full_code = "\n".join(code_cells)
        self.assertNotIn("CUDA_VISIBLE_DEVICES", full_code)  # Keep all 2x T4 GPUs visible to Ollama
        self.assertIn("ollama", full_code)
        self.assertIn("cloudflared", full_code)
        self.assertIn("hmac.compare_digest", full_code)
        self.assertIn("/api/generate", full_code)
        self.assertIn("GRAPHAI_ALLOW_REMOTE_OLLAMA", full_code)
        self.assertIn("GRAPHAI_OLLAMA_API_KEY", full_code)
        self.assertIn("GRAPHAI_HF_REPO_ID", full_code)
        self.assertIn("OLLAMA_KV_CACHE_TYPE", full_code)

    def test_qwen38_27b_colab_a100_notebook_structure_and_ast(self) -> None:
        self.assertTrue(TRAIN_27B_NB_PATH.exists(), f"Missing {TRAIN_27B_NB_PATH}")
        nb = json.loads(TRAIN_27B_NB_PATH.read_text(encoding="utf-8"))
        self.assertEqual(4, nb.get("nbformat"))
        code_cells = ["".join(c["source"]) for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 10)
        for idx, src in enumerate(code_cells):
            ast.parse(src, filename=f"{TRAIN_27B_NB_PATH.name}#code_{idx}")

        full_code = "\n".join(code_cells)
        self.assertIn("Qwen3.8-27B", full_code)
        self.assertIn("A100_80GB", full_code)
        self.assertIn("A100_40GB", full_code)
        self.assertIn("causal-conv1d", full_code)
        self.assertIn("flash-linear-attention", full_code)
        self.assertIn("pipeline_state.json", full_code)
        self.assertIn("sft_checkpoints", full_code)
        self.assertIn("mined_outputs.jsonl", full_code)
        self.assertIn("dpo_checkpoints", full_code)
        self.assertIn("eval_results", full_code)
        self.assertIn("best_release_manifest.json", full_code)
        self.assertIn("hf_upload_receipt.json", full_code)
        self.assertIn("lora_r: int = LORA_R", full_code)
        self.assertIn("GRAPHAI_LORA_R', '32'", full_code)
        self.assertIn("GRAPHAI_MODELFILE_NUM_CTX', '8192'", full_code)
        self.assertIn("q5_k_m", full_code)
        self.assertIn("graphai-qwen38-27b", full_code)
        self.assertIn("HfApi", full_code)
        self.assertIn("private=True", full_code)
        self.assertIn("DPOTrainer", full_code)

    def test_modal_ollama_server_structure_and_auth_contract(self) -> None:
        self.assertTrue(MODAL_SERVER_PATH.exists(), f"Missing {MODAL_SERVER_PATH}")
        src = MODAL_SERVER_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(MODAL_SERVER_PATH))
        fn_names = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        self.assertIn("import_gguf_from_hf", fn_names)
        self.assertIn("OllamaAPIService", fn_names)
        self.assertIn("scaledown_window=SCALEDOWN_SECONDS", src)
        self.assertIn("modal.Volume.from_name", src)
        self.assertIn("hmac.compare_digest", src)
        self.assertIn("OLLAMA_KV_CACHE_TYPE", src)
        self.assertIn('GRAPHAI_MODELFILE_NUM_CTX', src)
        self.assertIn('"8192"', src)
        self.assertIn('"/api/generate"', src)
        self.assertIn("Server auth secret not configured", src)
        self.assertNotIn("from __future__ import annotations", src)


if __name__ == "__main__":
    unittest.main()
