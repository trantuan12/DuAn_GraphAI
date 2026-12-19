"""
Entrypoint to run the GraphAI Tier 4 Web Application.
Launches the FastAPI backend and serves the HTML5/CSS3/JavaScript Frontend.
"""

import sys
import os
from pathlib import Path
import uvicorn

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _load_env_files() -> None:
    """Populate unset Neo4j/dashboard env vars from local .env files for CLI launch."""
    root = Path(__file__).resolve().parent
    for env_path in (root / ".env", root / "Tang_2_Graph_Engine" / "Task_2A" / ".env"):
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and not os.environ.get(key):
                os.environ[key] = value


if __name__ == "__main__":
    _load_env_files()
    os.environ.setdefault("GRAPHAI_OLLAMA_MODEL", "graphai-qwen3")
    raw_port = os.getenv("GRAPHAI_PORT", "8000").strip()
    port = int(raw_port) if raw_port.isdigit() else 8000
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        port = int(sys.argv[1])
    log_level = os.getenv("GRAPHAI_LOG_LEVEL", "info").strip().lower() or "info"
    print("=" * 66)
    print("GraphAI Enterprise - Giao Dien Kiem Soat Tang 4 (HTML/JS/CSS)")
    print(f"Truy cap ung dung tai: http://localhost:{port}")
    print("=" * 66)
    uvicorn.run(
        "Tang_4_Dashboard.server:app",
        host=os.getenv("GRAPHAI_HOST", "127.0.0.1"),
        port=port,
        log_level=log_level,
    )
