"""Serverless Scale-to-Zero Ollama API Server on Modal (`GPU L4 24GB` / `A10G` / `A100`).

Designed for GraphAI `Qwen3.8-27B` (`Q5_K_M`, ~19.5 GB) with automatic Scale-to-Zero
after idle (`scaledown_window=180s` -> $0/hr when idle) and manual hard-stop control.

Quick Deploy (run from repo root or with `modal` installed locally):
  1. pip install modal && modal setup
  2. Create a Modal Secret named `graphai-ollama-secret` containing:
       GRAPHAI_OLLAMA_API_KEY=<your-strong-random-bearer-token>
       HF_TOKEN=<your-huggingface-read-token-for-private-repo>
  3. One-time CPU import (~$0.05) from your Hugging Face Private Repo into Modal Volume:
       modal run Tang_3_Multi_Agent/train_model/modal_ollama_server.py::import_gguf_from_hf ^
         --hf-repo-id "<hf_user>/graphai-qwen38-27b-gguf" --model-name "graphai-qwen38-27b"
  4. Deploy persistent Scale-to-Zero HTTPS API:
       modal deploy Tang_3_Multi_Agent/train_model/modal_ollama_server.py
  5. Hard-stop or restart anytime:
       modal app stop graphai-ollama-api
       modal deploy Tang_3_Multi_Agent/train_model/modal_ollama_server.py
"""

import hmac
import os
import shutil
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = os.getenv("GRAPHAI_MODAL_APP_NAME", "graphai-ollama-api")
GPU_TYPE = os.getenv("GRAPHAI_MODAL_GPU", "L40S")
SCALEDOWN_SECONDS = int(os.getenv("GRAPHAI_SCALEDOWN_SECONDS", "180"))
DEFAULT_MODEL_NAME = os.getenv("GRAPHAI_OLLAMA_MODEL", "graphai-qwen38-27b")
ALLOWED_PATHS = {"/api/generate", "/api/chat", "/api/tags"}

ollama_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-runtime-ubuntu22.04", add_python="3.12")
    .apt_install("curl", "zstd", "ca-certificates")
    .run_commands("curl -fsSL https://ollama.com/install.sh | sh")
    .pip_install("fastapi[standard]", "httpx", "huggingface_hub")
)

volume = modal.Volume.from_name("graphai-ollama-models", create_if_missing=True)
app = modal.App(name=APP_NAME)
ollama_secret = modal.Secret.from_name("graphai-ollama-secret")


def _build_ollama_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update({
        "OLLAMA_HOST": "127.0.0.1:11434",
        "OLLAMA_MODELS": "/root/.ollama/models",
        "OLLAMA_KEEP_ALIVE": "10m",
        "OLLAMA_FLASH_ATTENTION": "1",
        "OLLAMA_KV_CACHE_TYPE": "q8_0",
        "OLLAMA_NUM_PARALLEL": os.getenv("OLLAMA_NUM_PARALLEL", "1"),
        "OLLAMA_MAX_LOADED_MODELS": "1",
    })
    return env


def _wait_for_ollama_ready(timeout_seconds: int = 60) -> None:
    import httpx

    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        try:
            r = httpx.get("http://127.0.0.1:11434/api/tags", timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"Ollama daemon did not become ready within {timeout_seconds}s")


@app.function(
    image=ollama_image,
    cpu=4.0,
    memory=8192,
    timeout=3600,
    volumes={"/root/.ollama": volume},
    secrets=[ollama_secret],
)
def import_gguf_from_hf(hf_repo_id: str, model_name: str = DEFAULT_MODEL_NAME) -> str:
    """One-time CPU-only import of `.gguf` + `Modelfile` from Hugging Face Private Repo into Modal Volume."""
    from huggingface_hub import snapshot_download

    hf_token = os.getenv("HF_TOKEN", "").strip() or None
    staging_dir = Path(f"/root/.ollama/custom/{model_name}")
    staging_dir.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=hf_repo_id,
        token=hf_token,
        local_dir=str(staging_dir),
        allow_patterns=["*.gguf", "Modelfile"],
    )

    gguf_files = sorted(staging_dir.rglob("*.gguf"), key=lambda p: -p.stat().st_size)
    if not gguf_files:
        raise FileNotFoundError(f"No .gguf file found in Hugging Face repo: {hf_repo_id}")
    gguf_path = gguf_files[0]

    src_modelfile = gguf_path.parent / "Modelfile"
    runtime_mf = staging_dir / "Modelfile.runtime"
    if src_modelfile.exists():
        lines = src_modelfile.read_text(encoding="utf-8").splitlines()
        rewritten = [f"FROM {gguf_path}" if ln.strip().upper().startswith("FROM ") else ln for ln in lines]
        runtime_mf.write_text("\n".join(rewritten) + "\n", encoding="utf-8")
    else:
        num_ctx = int(os.getenv("GRAPHAI_MODELFILE_NUM_CTX", "8192"))
        runtime_mf.write_text(
            f'FROM {gguf_path}\nPARAMETER num_ctx {num_ctx}\nPARAMETER temperature 0.1\nPARAMETER top_p 0.8\n',
            encoding="utf-8",
        )

    env = _build_ollama_env()
    proc = subprocess.Popen(["ollama", "serve"], env=env)
    try:
        _wait_for_ollama_ready(timeout_seconds=60)
        subprocess.run(["ollama", "create", model_name, "-f", str(runtime_mf)], env=env, check=True)
    finally:
        proc.terminate()
        proc.wait(timeout=15)

    # Remove duplicate raw GGUF after Ollama stores its blob so Volume disk usage stays minimal.
    shutil.rmtree(staging_dir, ignore_errors=True)
    volume.commit()
    return f"Imported model '{model_name}' from '{hf_repo_id}' into Modal Volume cleanly."


@app.cls(
    image=ollama_image,
    gpu=GPU_TYPE,
    volumes={"/root/.ollama": volume},
    secrets=[ollama_secret],
    scaledown_window=SCALEDOWN_SECONDS,
    timeout=600,
)
class OllamaAPIService:
    """Scale-to-Zero authenticated Ollama API proxy on GPU L4/A10G/A100."""

    @modal.enter()
    def start_ollama(self) -> None:
        self.env = _build_ollama_env()
        self.proc = subprocess.Popen(["ollama", "serve"], env=self.env)
        _wait_for_ollama_ready(timeout_seconds=60)

    @modal.exit()
    def stop_ollama(self) -> None:
        if hasattr(self, "proc") and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=15)

    @modal.asgi_app()
    def web_app(self):
        import httpx
        from fastapi import FastAPI, HTTPException, Request
        from fastapi.responses import Response

        fast = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
        client = httpx.AsyncClient(timeout=httpx.Timeout(240.0, connect=10.0))

        def _require_bearer_auth(request: Request) -> None:
            expected_key = os.getenv("GRAPHAI_OLLAMA_API_KEY", "").strip()
            if not expected_key:
                raise HTTPException(status_code=503, detail="Server auth secret not configured")
            auth = request.headers.get("authorization", "")
            x_key = request.headers.get("x-graphai-api-key", "")
            token = auth[7:].strip() if auth.lower().startswith("bearer ") else x_key.strip()
            if not token or not hmac.compare_digest(token, expected_key):
                raise HTTPException(status_code=401, detail="Unauthorized")

        @fast.get("/health")
        async def health() -> dict[str, str]:
            return {"status": "ok", "service": "graphai-modal-ollama", "gpu": GPU_TYPE}

        @fast.api_route("/{full_path:path}", methods=["GET", "POST"])
        async def proxy(full_path: str, request: Request) -> Response:
            path = "/" + full_path.lstrip("/")
            if path not in ALLOWED_PATHS:
                raise HTTPException(status_code=403, detail="Endpoint not allowed")
            _require_bearer_auth(request)
            body = await request.body()
            upstream_resp = await client.request(
                method=request.method,
                url=f"http://127.0.0.1:11434{path}",
                content=body,
                headers={"Content-Type": request.headers.get("content-type", "application/json")},
            )
            return Response(
                content=upstream_resp.content,
                status_code=upstream_resp.status_code,
                media_type=upstream_resp.headers.get("content-type", "application/json"),
            )

        return fast
