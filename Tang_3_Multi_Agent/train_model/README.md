# Train model

- Code and QLoRA configs live directly in this directory.
- `data/`: source JSONL, train/validation/test splits and manifest.
- `result/`: LoRA adapters, checkpoints, evaluations and training reports.

Use the repository's shared `.venv` for the web application, training and evaluation. From the repository root, install the Windows/NVIDIA CUDA 13.0 training dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r Tang_3_Multi_Agent/train_model/requirements.txt
```

Prepare the dataset:

```powershell
.\.venv\Scripts\python.exe -m Tang_3_Multi_Agent.train_model.prepare_dataset `
  Tang_3_Multi_Agent/train_model/data/adjudicated_cases.jsonl `
  Tang_3_Multi_Agent/train_model/data/qlora_ready
```

Balance existing decision classes without inventing new labels:

```powershell
.\.venv\Scripts\python.exe -m Tang_3_Multi_Agent.train_model.balance_dataset `
  Tang_3_Multi_Agent/train_model/data/qlora_ready `
  Tang_3_Multi_Agent/train_model/data/qlora_balanced
```

Train:

```powershell
.\.venv\Scripts\python.exe -B Tang_3_Multi_Agent\train_model\train_qlora.py `
  --data-dir Tang_3_Multi_Agent/train_model/data/qlora_ready `
  --config Tang_3_Multi_Agent/train_model/qlora_config.bootstrap.json `
  --output-dir Tang_3_Multi_Agent/train_model/result/qwen2.5-1.5b-graphai-bootstrap-v2
```

## Qwen3-4B v3 (Legal RAG + Multi-Turn DPO Refusal + Missing-State Guard)

1. Build the v3 dataset bundle locally (git-ignored under `DU LIEU KIEM TRA/`):

```powershell
.\.venv\Scripts\python.exe Tang_3_Multi_Agent/train_model/build_real_qwen3_dataset.py `
  --output-dir "DU LIEU KIEM TRA/6-12/qwen3_real_bundle_v3"
```

2. Validate DPO v3 data (dry-run) or launch DPO training (requires `trl` + CUDA GPU; on Colab/Kaggle use `GraphAI_Qwen3_4B_Real_FineTune.ipynb` with `GRAPHAI_RUN_MODE=DPO_ONLY_FROM_ADAPTER` and optional `GRAPHAI_GGUF_QUANT=q5_k_m` for 6 GB local GPUs):

```powershell
.\.venv\Scripts\python.exe Tang_3_Multi_Agent/train_model/train_dpo.py `
  --bundle-dir "DU LIEU KIEM TRA/6-12/qwen3_real_bundle_v3" `
  --output-dir "DU LIEU KIEM TRA/6-12/dpo_dry_run" `
  --dry-run
```

3. Run the Legal RAG & DPO regression evaluation harness:

```powershell
.\.venv\Scripts\python.exe Tang_3_Multi_Agent/train_model/eval_legal_rag_dpo.py `
  --mode copilot-inprocess `
  --output-json "DU LIEU KIEM TRA/6-12/eval_legal_rag_live.json"
```

## Qwen3.5-9B Full Train & Self-Hosted Kaggle API (`2x T4 30GB VRAM`)

1. Upload the v3 bundle (`DU LIEU KIEM TRA/6-12/qwen3_real_bundle_v3/graphai_qwen3_real_bundle.zip`) as a Kaggle Dataset and run `Tang_3_Multi_Agent/train_model/GraphAI_Qwen3_5_9B_Kaggle_FineTune.ipynb` with `Accelerator = GPU T4 x2` + `Internet On` (`Save Version -> Save & Run All (Commit)`). This produces `ollama_export/graphai-qwen35-9b-q8_0.gguf` and `Modelfile`.
2. Attach that Output in a fresh interactive Kaggle session (`GPU T4 x2` + `Internet On`) running `Tang_3_Multi_Agent/train_model/GraphAI_Kaggle_Ollama_API_Server.ipynb`, which exposes a Bearer-authenticated Cloudflare HTTPS tunnel.
3. Point the local GraphAI dashboard to the Kaggle HTTPS endpoint without exposing your secret key:

```powershell
$env:GRAPHAI_ALLOW_REMOTE_OLLAMA = "1"
$env:GRAPHAI_OLLAMA_URL = "https://<subdomain>.trycloudflare.com/api/generate"
$env:GRAPHAI_OLLAMA_API_KEY = "<token-from-kaggle-cell-5>"
$env:GRAPHAI_OLLAMA_MODEL = "graphai-qwen35-9b"
$env:GRAPHAI_OLLAMA_TIMEOUT = "120"
.\.venv\Scripts\python.exe run_dashboard.py 8000
```

## Qwen3.8-27B (`Q5_K_M`, GraphAI v4 — 5 Modes) on Colab Pro A100 + Modal Scale-to-Zero API

1. Harvest & build the 100% real 5-mode **GraphAI v4** bundle (resumable checkpoints under `DU LIEU KIEM TRA/7-12/`):

```powershell
.\.venv\Scripts\python.exe -B Tang_3_Multi_Agent/train_model/fetch_v4_kg_extract_sources.py
.\.venv\Scripts\python.exe -B Tang_3_Multi_Agent/train_model/build_v4_qwen38_dataset.py
```

2. On Google Colab Pro (`Runtime -> Change runtime type -> A100 GPU`, 200 CU budget), upload `DU LIEU KIEM TRA/7-12/qwen38_v4_bundle/graphai_qwen38_v4_bundle.zip` to Google Drive and run `Tang_3_Multi_Agent/train_model/GraphAI_Qwen3_8_27B_ColabPro_A100_FineTune.ipynb`. The notebook includes **7 crash-safe Drive checkpoints** (`pipeline_state.json`, Pilot Gate, Main SFT `save_steps=100`, On-Policy Error Mining flushing every 25 prompts, Grounded DPO `save_steps=50` with frozen SFT reference, 1,250-case Holdout Eval, and `/content` SSD `Q5_K_M` GGUF + `Modelfile num_ctx 8192` upload to Hugging Face Private Repo via Colab Secrets `HF_TOKEN` + `GRAPHAI_HF_REPO_ID`).
3. Deploy serverless Scale-to-Zero API on Modal (`L4 24GB`, `num_ctx 8192`, auto-sleeps to `$0` when idle, or hard-stop with `modal app stop graphai-ollama-api`):

```powershell
pip install modal
modal setup
modal secret create graphai-ollama-secret GRAPHAI_OLLAMA_API_KEY="<strong-token>" HF_TOKEN="<hf-read-token>"
modal run Tang_3_Multi_Agent/train_model/modal_ollama_server.py::import_gguf_from_hf --hf-repo-id "<user>/graphai-qwen38-27b-gguf" --model-name "graphai-qwen38-27b"
modal deploy Tang_3_Multi_Agent/train_model/modal_ollama_server.py
```

4. Point GraphAI Windows client to your persistent Modal HTTPS URL:

```powershell
$env:GRAPHAI_ALLOW_REMOTE_OLLAMA = "1"
$env:GRAPHAI_OLLAMA_URL = "https://<modal-workspace>--graphai-ollama-api-ollamaapiservice-web-app.modal.run/api/generate"
$env:GRAPHAI_OLLAMA_API_KEY = "<strong-token>"
$env:GRAPHAI_OLLAMA_MODEL = "graphai-qwen38-27b"
$env:GRAPHAI_OLLAMA_TIMEOUT = "120"
.\.venv\Scripts\python.exe run_dashboard.py 8000
```
