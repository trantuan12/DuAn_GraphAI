"""
GraphAI Enterprise - Tier 4 Web Application & REST API Server
Provides end-to-end integration across all 4 tiers:
- Tier 1: XML Invoice Parsing & Verification
- Tier 2: Graph Engine & Rule Detection (R001 - R008)
- Tier 3: Multi-Agent AI Investigation (Inspector, Graph Audit, Chief Risk Officer)
- Tier 4: Governance, Alert Tickets, and Executive Audit Dossier
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request as UrlRequest, urlopen

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

# Project imports
from Tang_1_Data_Ingestion.invoice_parser import parse_einvoice_xml
from Tang_4_Dashboard.tickets import TicketStore
from Tang_4_Dashboard.app import _load_findings
from Tang_3_Multi_Agent.evidence_retrieval import (
    EDGE_PROPERTIES,
    EvidenceSubgraphRetriever,
    LABELS,
    NODE_PROPERTIES,
    RELATIONSHIPS,
    _properties as _whitelist_graph_properties,
)
from Tang_3_Multi_Agent.models import EvidenceContext, EvidenceEdge, EvidenceNode, LocalReasoningDraft
from Tang_3_Multi_Agent.gdt_risk_index import lookup_gdt_tax_risk
from Tang_3_Multi_Agent.inspector import (
    HttpRegistryProvider,
    UnavailableRegistryProvider,
    VietQrRegistryProvider,
    build_workflow_registry_provider,
)
from Tang_3_Multi_Agent.symbolic_audit import derive_indirect_links
from Tang_3_Multi_Agent.legal_rag import (
    detect_out_of_range_query_articles,
    format_legal_rag_context,
    get_legal_rag_retriever,
    should_retrieve_legal,
    verify_legal_citations,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("graphai.tier4")
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)

ROOT_DIR = Path(__file__).resolve().parents[1]
STATIC_DIR = Path(__file__).resolve().parent / "static"
def _resolve_storage_paths() -> tuple[Path, Path, Path]:
    default_findings = ROOT_DIR / "Tang_2_Graph_Engine" / "Task_2B" / "rule_results" / "findings.json"
    default_live = Path(__file__).resolve().parent / "data" / "findings.json"
    default_tickets = Path(__file__).resolve().parent / "data" / "tickets.json"
    f_env = os.getenv("GRAPHAI_FINDINGS_PATH", "").strip()
    lf_env = os.getenv("GRAPHAI_LIVE_FINDINGS_PATH", "").strip()
    tk_env = os.getenv("GRAPHAI_TICKETS_PATH", "").strip()
    return (
        Path(f_env) if f_env else default_findings,
        Path(lf_env) if lf_env else default_live,
        Path(tk_env) if tk_env else default_tickets,
    )


FINDINGS_PATH, LIVE_FINDINGS_PATH, TICKETS_PATH = _resolve_storage_paths()
SAMPLE_XML_PATH = ROOT_DIR / "Tang_1_Data_Ingestion" / "fixtures" / "demo.xml"


class AuthIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    role: Literal["viewer", "analyst", "reviewer", "admin"]
    actor: str = Field(min_length=1, max_length=128)


ROLE_PERMISSIONS = {
    "viewer": {"read"},
    "analyst": {"read", "run_rules", "cypher", "investigate"},
    "reviewer": {"read", "tickets"},
    "admin": {"read", "run_rules", "cypher", "investigate", "tickets"},
}
API_PERMISSIONS = {
    ("GET", "/api/status"): "read",
    ("GET", "/api/invoices/sample"): "read",
    ("POST", "/api/invoices/parse-xml"): "read",
    ("GET", "/api/rules/findings"): "read",
    ("GET", "/api/graph/subgraph"): "read",
    ("GET", "/api/tickets"): "read",
    ("POST", "/api/rules/run"): "run_rules",
    ("POST", "/api/graph/cypher"): "cypher",
    ("POST", "/api/graph/dsl"): "cypher",
    ("POST", "/api/workflow/investigate"): "investigate",
    ("POST", "/api/tickets/create"): "tickets",
    ("POST", "/api/tickets/{ticket_id}/action"): "tickets",
}
_bearer = HTTPBearer(auto_error=False)


def _authorize(request: Request, credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)):
    request.state.identity = None
    if not request.url.path.startswith("/api/"):
        return
    enabled = os.getenv("GRAPHAI_AUTH_ENABLED", "false").strip().lower()
    if enabled in {"false", "0", "off"}:
        return
    try:
        if enabled not in {"true", "1", "on"}:
            raise ValueError("Invalid auth mode")
        configured = json.loads(os.getenv("GRAPHAI_AUTH_TOKENS", ""))
        if not isinstance(configured, dict) or not configured:
            raise ValueError("Missing auth tokens")
        identities = {}
        for token, identity in configured.items():
            if not 32 <= len(token) <= 512 or not token.isascii() or not token.isprintable() or any(c.isspace() for c in token):
                raise ValueError("Invalid token configuration")
            identities[token] = AuthIdentity.model_validate(identity)
    except (ValueError, TypeError):
        raise HTTPException(status_code=503, detail="Authentication configuration unavailable")
    identity = None
    if credentials is not None:
        for token, candidate in identities.items():
            if secrets.compare_digest(credentials.credentials.encode("utf-8"), token.encode("ascii")):
                identity = candidate
    if identity is None:
        raise HTTPException(status_code=401, detail="Valid bearer token required", headers={"WWW-Authenticate": "Bearer"})
    permission = API_PERMISSIONS.get((request.method, request.scope["route"].path))
    if permission not in ROLE_PERMISSIONS[identity.role]:
        raise HTTPException(status_code=403, detail="Role does not permit this operation")
    request.state.identity = identity


app = FastAPI(
    title="GraphAI Enterprise API",
    description="Backend API for VAT Invoice Risk & Payment Cycle Control",
    version="2.4.0",
    dependencies=[Depends(_authorize)],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("GRAPHAI_CORS_ORIGINS", "").split(",")
                   if origin.strip() and origin.strip() != "*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

ticket_store = TicketStore(TICKETS_PATH)


def _env_int(name: str, default: int, low: int, high: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(low, min(int(raw), high))
    except ValueError:
        return default


def _env_float(name: str, default: float, low: float, high: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(low, min(float(raw), high))
    except ValueError:
        return default


def _env_str_list(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    items = tuple(part.strip() for part in raw.split(",") if part.strip())
    return items or default


def _neo4j_settings() -> dict[str, str]:
    return {"uri": os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            "username": os.getenv("NEO4J_USERNAME", "neo4j"),
            "password": os.getenv("NEO4J_PASSWORD", ""),
            "database": os.getenv("NEO4J_DATABASE", "neo4j")}


def _get_neo4j_driver():
    settings = _neo4j_settings()
    if not settings["password"]:
        return None
    driver = None
    try:
        from neo4j import GraphDatabase
        conn_timeout = _env_float("NEO4J_CONNECTION_TIMEOUT", 3.0, 0.5, 60.0)
        retry_time = _env_float("NEO4J_MAX_RETRY_TIME", 3.0, 0.5, 60.0)
        driver = GraphDatabase.driver(
            settings["uri"],
            auth=(settings["username"], settings["password"]),
            connection_timeout=conn_timeout,
            max_transaction_retry_time=retry_time,
        )
        driver.verify_connectivity()
        return driver
    except Exception as exc:
        if driver is not None:
            driver.close()
        logger.warning("Neo4j unavailable: %s", type(exc).__name__)
        return None


def _repository(driver):
    from Tang_2_Graph_Engine.Task_2A.config.neo4j_config import Neo4jConfig
    from Tang_2_Graph_Engine.Task_2B.rules.repository import Neo4jGraphRepository
    return Neo4jGraphRepository(Neo4jConfig(**_neo4j_settings()), driver=driver)


def _new_evidence_retriever(execute):
    return EvidenceSubgraphRetriever(
        execute,
        hop_limit=_env_int("GRAPHAI_SUBGRAPH_HOP_LIMIT", 4, 1, 4),
        max_nodes=_env_int("GRAPHAI_SUBGRAPH_MAX_NODES", 80, 1, 500),
        max_edges=_env_int("GRAPHAI_SUBGRAPH_MAX_EDGES", 120, 1, 1000),
        max_paths=_env_int("GRAPHAI_SUBGRAPH_MAX_PATHS", 80, 1, 500),
    )


def _runtime_config() -> dict[str, Any]:
    """Return non-secret runtime operational settings across Tiers 1-4."""
    from Tang_1_Data_Ingestion.real_dataset_adapter import get_ingest_max_rows_cap
    from Tang_2_Graph_Engine.Task_2A.loader.real_dataset_loader import get_loader_config
    from Tang_2_Graph_Engine.Task_2B.rules.config import RuleConfig

    neo = _neo4j_settings()
    loader_cfg = get_loader_config()
    try:
        rules_version = RuleConfig.from_env().parameters_version
    except Exception:
        rules_version = RuleConfig().parameters_version
    candidates = _resolve_ollama_candidates()
    return {
        "neo4j_uri": neo["uri"],
        "neo4j_database": neo["database"],
        "auth_enabled": os.getenv("GRAPHAI_AUTH_ENABLED", "false").strip().lower() in {"true", "1", "on"},
        "max_upload_mb": _env_int("GRAPHAI_MAX_UPLOAD_MB", 600, 10, 2048),
        "ingest_max_rows_cap": get_ingest_max_rows_cap(),
        "loader": loader_cfg,
        "subgraph": {
            "hop_limit": _env_int("GRAPHAI_SUBGRAPH_HOP_LIMIT", 4, 1, 4),
            "max_nodes": _env_int("GRAPHAI_SUBGRAPH_MAX_NODES", 80, 1, 500),
            "max_edges": _env_int("GRAPHAI_SUBGRAPH_MAX_EDGES", 120, 1, 1000),
            "max_paths": _env_int("GRAPHAI_SUBGRAPH_MAX_PATHS", 80, 1, 500),
            "derived_link_max_depth": _env_int("GRAPHAI_DERIVED_LINK_MAX_DEPTH", 3, 1, 5),
        },
        "cypher_timeout_s": _env_float("GRAPHAI_CYPHER_TIMEOUT", 5.0, 1.0, 120.0),
        "status_cache_ttl_s": _env_float("GRAPHAI_STATUS_CACHE_TTL", 60.0, 0.0, 3600.0),
        "ollama_primary_model": candidates[0],
        "ollama_candidates": candidates,
        "ollama_remote_enabled": bool(os.getenv("GRAPHAI_ALLOW_REMOTE_OLLAMA", "").strip().lower() in {"1", "true", "yes", "on"}),
        "ollama_api_key_configured": bool(os.getenv("GRAPHAI_OLLAMA_API_KEY", "").strip()),
        "ollama_endpoint_host": urlparse(os.getenv("GRAPHAI_OLLAMA_URL", DEFAULT_OLLAMA_URL)).hostname,
        "ollama_timeout_s": _env_float("GRAPHAI_OLLAMA_TIMEOUT", 70.0, 5.0, 300.0),
        "ollama_options": {
            "temperature": _env_float("GRAPHAI_OLLAMA_TEMPERATURE", 0.25, 0.0, 2.0),
            "top_p": _env_float("GRAPHAI_OLLAMA_TOP_P", 0.8, 0.1, 1.0),
            "presence_penalty": _env_float("GRAPHAI_OLLAMA_PRESENCE_PENALTY", 0.5, 0.0, 2.0),
            "num_predict": _env_int("GRAPHAI_OLLAMA_NUM_PREDICT", 768, 64, 2048),
            "chat_history_turns": _env_int("GRAPHAI_OLLAMA_CHAT_HISTORY_TURNS", 12, 0, 40),
        },
        "rules_parameters_version": rules_version,
    }


_stats_cache: dict[str, Any] = {
    "time": 0.0,
    "nodes": None,
    "edges": None,
    "invoices": None,
    "latency": None,
    "labels": {},
    "datasets": [],
}

_tax_risk_cache: dict[str, Any] = {
    "time": 0.0,
    "key_sig": "",
    "value": None,
}


def _compute_tax_risk_vnd(driver, findings: list[dict[str, Any]], status_ttl: float) -> float | None:
    """Compute live sum of total_amount for unique invoices referenced by findings."""
    inv_keys = sorted({
        str(k).strip()
        for f in findings
        if f.get("rule_id") != "GNN"
        for k in (f.get("invoices") or [])
        if k is not None and str(k).strip()
    })
    if not inv_keys:
        return None
    key_sig = hashlib.sha256("\n".join(inv_keys).encode("utf-8")).hexdigest()[:16]
    if (
        _tax_risk_cache.get("key_sig") == key_sig
        and time.time() - float(_tax_risk_cache.get("time") or 0.0) <= status_ttl
    ):
        return _tax_risk_cache.get("value")
    try:
        with driver.session(database=_neo4j_settings()["database"], default_access_mode="READ") as session:
            row = session.execute_read(lambda tx: tx.run(
                "MATCH (i:Invoice) WHERE i.invoice_key IN $keys "
                "RETURN count(i) AS cnt, sum(coalesce(toFloat(i.total_amount), 0.0)) AS total",
                {"keys": inv_keys},
            ).single())
        if row is not None and int(row.get("cnt") or 0) > 0:
            val: float | None = round(float(row.get("total") or 0.0), 2)
        else:
            val = None
        _tax_risk_cache.update(time=time.time(), key_sig=key_sig, value=val)
        return val
    except Exception as exc:
        logger.debug("Tax risk aggregate skipped (%s)", type(exc).__name__)
        return None


def _refresh_graph_stats_cache(driver, status_ttl: float) -> None:
    if (
        time.time() - float(_stats_cache.get("time") or 0.0) <= status_ttl
        and _stats_cache.get("nodes") is not None
    ):
        return
    start = time.perf_counter()
    with driver.session(database=_neo4j_settings()["database"], default_access_mode="READ") as session:
        counts = session.execute_read(lambda tx: tx.run("""
            MATCH (n)
            WITH count(n) AS nodes, count(CASE WHEN n:Invoice THEN 1 END) AS invoices
            OPTIONAL MATCH ()-[r]->()
            RETURN nodes, invoices, count(r) AS edges
        """).single())
        if counts is None:
            raise ValueError("No graph counts returned")
        labels_map: dict[str, int] = {}
        datasets_list: list[dict[str, Any]] = []
        try:
            label_rows = session.execute_read(lambda tx: [
                dict(r)
                for r in tx.run(
                    "MATCH (n) UNWIND labels(n) AS l "
                    "RETURN l AS label, count(*) AS cnt ORDER BY cnt DESC LIMIT 20"
                )
            ])
            labels_map = {
                str(r["label"]): int(r["cnt"])
                for r in label_rows
                if r.get("label") and isinstance(r.get("cnt"), (int, float))
            }
            ds_rows = session.execute_read(lambda tx: [
                dict(r)
                for r in tx.run(
                    "MATCH (c:Company) WHERE c.dataset_tag IS NOT NULL "
                    "RETURN c.dataset_tag AS dataset_tag, count(c) AS companies "
                    "ORDER BY companies DESC LIMIT 10"
                )
            ])
            datasets_list = [
                {"dataset_tag": str(r["dataset_tag"]), "companies": int(r["companies"])}
                for r in ds_rows
                if r.get("dataset_tag") and isinstance(r.get("companies"), (int, float))
            ]
        except Exception as exc:
            logger.debug("Neo4j inventory metadata skipped (%s)", type(exc).__name__)
    _stats_cache.update(
        nodes=counts["nodes"],
        edges=counts["edges"],
        invoices=counts["invoices"],
        latency=round((time.perf_counter() - start) * 1000, 2),
        labels=labels_map,
        datasets=datasets_list,
        time=time.time(),
    )


@app.get("/api/status")
def get_system_status():
    driver = _get_neo4j_driver()
    stats = {"connected": driver is not None, "nodes": None, "edges": None, "latency_ms": None}
    invoices = None
    tax_risk_vnd = None
    findings = get_findings()
    status_ttl = _env_float("GRAPHAI_STATUS_CACHE_TTL", 60.0, 0.0, 3600.0)
    if driver is not None:
        try:
            _refresh_graph_stats_cache(driver, status_ttl)
            stats.update(nodes=_stats_cache["nodes"], edges=_stats_cache["edges"], latency_ms=_stats_cache["latency"])
            invoices = _stats_cache["invoices"]
            tax_risk_vnd = _compute_tax_risk_vnd(driver, findings, status_ttl)
        except Exception as exc:
            stats["connected"] = False
            logger.warning("Neo4j counts unavailable: %s", type(exc).__name__)
        finally:
            driver.close()
    return {"status": "ONLINE" if stats["connected"] else "DEGRADED",
            "server_time": datetime.now(timezone.utc).isoformat(), "neo4j": stats,
            "data_sources": {"graph": "neo4j" if stats["connected"] else "unavailable",
                             "findings": "cached_findings", "tickets": "stored_tickets"},
            "counts": {"monitored_invoices": invoices, "detected_findings": len(findings),
                       "governance_tickets": len(ticket_store.load()), "rules_active": 8,
                       "tax_risk_vnd": tax_risk_vnd},
            "config": _runtime_config()}


# --------------------------------------------------------------------------
# 2. Tier 1: Ingestion & E-Invoice Parsing
# --------------------------------------------------------------------------
@app.get("/api/invoices/sample")
def get_sample_invoice():
    if not SAMPLE_XML_PATH.exists():
        raise HTTPException(status_code=404, detail="Sample XML file not found")
    xml_bytes = SAMPLE_XML_PATH.read_bytes()
    try:
        parsed = parse_einvoice_xml(xml_bytes)
        return {
            "filename": SAMPLE_XML_PATH.name,
            "data_source": "sample_xml",
            "is_demo": True,
            "raw_xml": xml_bytes.decode("utf-8", errors="replace"),
            "parsed": parsed.model_dump(mode="json"),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to parse sample: {exc}")


def _build_invoice_gdt_screening(parsed_payload: dict[str, Any]) -> dict[str, Any]:
    """Screen parsed invoice seller/buyer MSTs against local GDT historical disclosures."""
    out: dict[str, Any] = {}
    for role_key in ("seller", "buyer"):
        party = parsed_payload.get(role_key) or {}
        tid = str(party.get("tax_id") or "").strip() if isinstance(party, dict) else ""
        if not tid:
            continue
        try:
            out[role_key] = lookup_gdt_tax_risk(tid, max_notices=3)
        except Exception:
            continue
    return out


def _format_gdt_risk_summary_vi(gdt_result: dict[str, Any]) -> str:
    if not gdt_result.get("available"):
        return ""
    if not gdt_result.get("matched"):
        return "Đối chiếu công bố rủi ro thuế (Cục Thuế, 32 địa phương): Không ghi nhận trong tập dữ liệu công bố lịch sử hiện có."
    notices = gdt_result.get("notices") or []
    latest = notices[0] if notices else {}
    provinces_str = ", ".join(gdt_result.get("provinces") or []) or "chưa rõ địa phương"
    flags: list[str] = []
    if gdt_result.get("review_against_original_count", 0) > 0:
        flags.append(f"{gdt_result['review_against_original_count']} dòng cờ review_against_original")
    if gdt_result.get("amendment_count", 0) > 0:
        flags.append(f"{gdt_result['amendment_count']} thông báo điều chỉnh/bổ sung")
    flag_note = f" ({'; '.join(flags)})" if flags else ""
    latest_desc = (
        f"Công bố gần nhất: ngày {latest.get('notice_date') or '--'}, "
        f"{latest.get('notice_title') or 'N/A'} ({latest.get('authority') or provinces_str})."
    )
    return (
        f"Đối chiếu công bố rủi ro thuế (Cục Thuế): Ghi nhận {gdt_result.get('notice_count', 0)} lượt "
        f"công bố lịch sử tại {provinces_str}{flag_note}. {latest_desc} "
        f"{gdt_result.get('disclaimer_vi', '')}"
    ).strip()


_TAX_LOOKUP_DISQUALIFIERS = (
    "đồ thị", "do thi", "neo4j", "hóa đơn", "hoa don", "vòng xoay", "vong xoay",
    "giao dịch", "giao dich", "tài khoản", "tai khoan", "dsl", "cypher",
    "uses_bank", "issued", "finding", "cảnh báo", "canh bao", "gnn",
    "ticket", "nghị định", "nghi dinh", "thông tư", "thong tu", "điều ",
)
_EXPLICIT_TAX_LOOKUP_RE = re.compile(
    r"^(?:(?:hãy|hay|vui\s+lòng|vui\s+long|làm\s+ơn|lam\s+on|bạn|ban|ad)\s+)*"
    r"(?:tra\s+cứu|tra\s+cuu|kiểm\s+tra|kiem\s+tra|check|xem|tìm|tim)\s+"
    r"(?:(?:cho|tôi|toi|mình|minh|em|anh|chị|chi|giúp|giup|hộ|ho|bạn|ban|"
    r"thông\s+tin|thong\s+tin|tình\s+trạng|tinh\s+trang|rủi\s+ro|rui\s+ro|"
    r"công\s+ty|cong\s+ty|doanh\s+nghiệp|doanh\s+nghiep|về|ve|của|cua|có|co)\s+){0,6}"
    r"(?:mst|mã\s+số\s+thuế|ma\s+so\s+thue)"
    r"(?:\s*[:=]\s*|\s+là\s+|\s+la\s+|\s+)"
    r"([0-9][a-zA-Z0-9-]*)"
    r"(?:\s+(?:có\s+rủi\s+ro(?:\s+thuế)?\s+không|co\s+rui\s+ro(?:\s+thue)?\s+khong|"
    r"giúp\s+(?:tôi|toi|mình|minh)|giup\s+(?:toi|minh)|cho\s+(?:tôi|toi|mình|minh)|"
    r"không|khong|được\s+không|duoc\s+khong|với|voi|nhé|nhe|nha|đi|di))*"
    r"\s*[?.!]*$",
    re.IGNORECASE,
)


def _extract_explicit_tax_lookup(question: str) -> str | None:
    """Extract tax ID from natural Vietnamese lookup requests without hijacking graph/legal queries."""
    clean = " ".join(str(question or "").split())
    if not clean:
        return None
    lowered = clean.casefold()
    if lowered.rstrip(" :") in {"tra cứu mst", "tra cứu mã số thuế", "tra cuu mst"}:
        return ""
    if any(tok in lowered for tok in _TAX_LOOKUP_DISQUALIFIERS):
        return None
    match = _EXPLICIT_TAX_LOOKUP_RE.fullmatch(clean)
    return match.group(1) if match else None


def _max_upload_mb() -> int:
    return _env_int("GRAPHAI_MAX_UPLOAD_MB", 600, 10, 2048)


@app.post("/api/invoices/parse-xml")
async def parse_xml_invoice(
    request: Request,
    file: UploadFile = File(...),
    mode: str = Form("xml"),
    mapping_json: str | None = Form(None),
    zip_member: str | None = Form(None),
    max_rows: int = Form(500),
    filter_country: str = Form(""),
    use_ai_mapper: bool = Form(False),
    clear_existing: bool = Form(False),
    shared_edge_strategy: str | None = Form(None),
    loader_batch_size: int | None = Form(None),
):
    clean_mode = (mode or "xml").strip().lower()
    if clean_mode not in {"xml", "preview", "ingest"}:
        raise HTTPException(status_code=400, detail="Invalid upload mode; expected xml, preview, or ingest")

    if clean_mode == "xml":
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty (0 bytes)")
        is_pdf = Path(file.filename or "").suffix.lower() == ".pdf" or content.startswith(b"%PDF-")
        if is_pdf:
            from Tang_1_Data_Ingestion.pdf_parser import parse_einvoice_pdf

            tmp_fd, tmp_pdf_str = tempfile.mkstemp(prefix="graphai-pdf-", suffix=".pdf")
            tmp_pdf = Path(tmp_pdf_str)
            try:
                with os.fdopen(tmp_fd, "wb") as handle:
                    handle.write(content)
                parsed = parse_einvoice_pdf(tmp_pdf)
                dumped = parsed.model_dump(mode="json")
                return {
                    "filename": file.filename,
                    "source_format": "PDF",
                    "parsed": dumped,
                    "gdt_risk_screening": _build_invoice_gdt_screening(dumped),
                }
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"PDF Parsing Error: {str(exc)}")
            finally:
                if tmp_pdf.exists():
                    tmp_pdf.unlink(missing_ok=True)
        try:
            parsed = parse_einvoice_xml(content)
            dumped = parsed.model_dump(mode="json")
            return {
                "filename": file.filename,
                "source_format": "XML",
                "parsed": dumped,
                "gdt_risk_screening": _build_invoice_gdt_screening(dumped),
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"XML Parsing Error: {str(exc)}")

    if clean_mode == "ingest":
        identity = getattr(request.state, "identity", None)
        if identity is not None and identity.role not in {"analyst", "admin"}:
            raise HTTPException(status_code=403, detail="Role does not permit graph ingestion")

    from Tang_1_Data_Ingestion.real_dataset_adapter import (
        DatasetMapping,
        normalize_dataset_to_batch,
        preview_dataset,
    )
    from Tang_2_Graph_Engine.Task_2A.loader.real_dataset_loader import (
        get_loader_config,
        load_normalized_batch,
    )

    max_upload_mb = _max_upload_mb()
    max_upload_bytes = max_upload_mb * 1024 * 1024

    raw_name = Path(file.filename or "upload.csv").name
    suffix = Path(raw_name).suffix.lower() or ".csv"
    if suffix not in {".csv", ".zip", ".parquet", ".xml", ".pdf"}:
        raise HTTPException(status_code=400, detail="Unsupported file format; expected .csv, .zip, .parquet, .xml, or .pdf")

    tmp_fd, tmp_path_str = tempfile.mkstemp(prefix="graphai-upload-", suffix=suffix)
    tmp_path = Path(tmp_path_str)
    total_bytes = 0
    try:
        with os.fdopen(tmp_fd, "wb") as handle:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_upload_bytes:
                    raise HTTPException(status_code=413, detail=f"Uploaded dataset exceeds the {max_upload_mb} MB limit")
                handle.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty (0 bytes)")

        if clean_mode == "preview":
            preview = preview_dataset(
                tmp_path,
                raw_name,
                zip_member=zip_member or None,
                filter_country=filter_country,
                use_ai_mapper=bool(use_ai_mapper),
            )
            return preview.model_dump(mode="json")

        mapping_obj: DatasetMapping | None = None
        if mapping_json and mapping_json.strip():
            try:
                mapping_obj = DatasetMapping.model_validate_json(mapping_json)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid mapping_json: {exc}")

        get_loader_config(
            batch_size=loader_batch_size,
            shared_edge_strategy=shared_edge_strategy,
        )
        batch = normalize_dataset_to_batch(
            tmp_path,
            raw_name,
            mapping=mapping_obj,
            zip_member=zip_member or None,
            max_rows=max_rows,
            filter_country=filter_country,
        )
        driver = _get_neo4j_driver()
        if driver is None:
            raise HTTPException(status_code=503, detail="Neo4j unavailable; dataset was validated but not ingested")
        try:
            db_name = _neo4j_settings()["database"]
            ingest_stats = load_normalized_batch(
                driver,
                db_name,
                batch,
                clear_existing=bool(clear_existing),
                batch_size=loader_batch_size,
                shared_edge_strategy=shared_edge_strategy,
            )
            gdt_sync: dict[str, Any] = {"available": False, "matched_companies": 0, "entries_merged": 0}
            try:
                from Tang_2_Graph_Engine.Task_2A.loader.gdt_blacklist_loader import sync_gdt_blacklist_to_neo4j

                gdt_sync = sync_gdt_blacklist_to_neo4j(driver, db_name, batch_size=loader_batch_size or 500)
            except Exception as sync_exc:
                logger.warning("Post-ingest GDT blacklist sync skipped: %s", sync_exc)
        finally:
            driver.close()
        _invalidate_subgraph_cache()
        _stats_cache["time"] = 0.0
        _tax_risk_cache["time"] = 0.0
        return {"status": "SUCCESS", "filename": raw_name, **ingest_stats, "gdt_blacklist_sync": gdt_sync}
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Dataset %s failed: %s", clean_mode, exc)
        raise HTTPException(status_code=400, detail=f"Dataset processing error: {exc}")
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


# --------------------------------------------------------------------------
# 3. Tier 2: Rule Engine Findings (R001 - R008)
# --------------------------------------------------------------------------
@app.get("/api/rules/findings")
def get_findings(rule_id: str | None = None, min_score: float = 0.0):
    path = LIVE_FINDINGS_PATH if LIVE_FINDINGS_PATH.exists() else FINDINGS_PATH
    try:
        return [dict(item, data_source="cached_findings", live_verified=False)
                for item in _load_findings(path)
                if float(item.get("risk_score", 0)) >= min_score
                and (not rule_id or item.get("rule_id") == rule_id)]
    except (ValueError, OSError, KeyError, TypeError):
        raise HTTPException(status_code=500, detail="Cannot load stored findings")


_SUBGRAPH_CACHE: dict[str, dict] = {}
_GRAPH_VERSION: int = 1


def _invalidate_subgraph_cache() -> None:
    global _GRAPH_VERSION
    _GRAPH_VERSION += 1
    _SUBGRAPH_CACHE.clear()
    _stats_cache.update(time=0.0, labels={}, datasets=[])


def _save_findings(findings: list[dict]) -> None:
    _invalidate_subgraph_cache()
    LIVE_FINDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="findings-", suffix=".json", dir=LIVE_FINDINGS_PATH.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(findings, handle, ensure_ascii=False, indent=2)
        os.replace(name, LIVE_FINDINGS_PATH)
    finally:
        if os.path.exists(name):
            os.unlink(name)


@app.post("/api/rules/run")
def run_rules_engine():
    driver = _get_neo4j_driver()
    if driver is None:
        raise HTTPException(status_code=503, detail="Neo4j unavailable; stored findings have not been refreshed")
    try:
        from Tang_2_Graph_Engine.Task_2B.rules.config import RuleConfig
        from Tang_2_Graph_Engine.Task_2B.rules.detectors import production_detectors
        from Tang_2_Graph_Engine.Task_2B.rules.engine import RuleEngine
        repo = _repository(driver)
        result = RuleEngine(repo, production_detectors(), config=RuleConfig.from_env()).run()
        findings = [dict(item.model_dump(mode="json"), data_source="neo4j", live_verified=True)
                    for item in result.findings]
        try:
            from Tang_3_Multi_Agent.gnn_priority import prioritize
            findings, priority = prioritize(repo.trade_edges(), findings, _score_context_with_gnn)
        except Exception as exc:
            logger.warning("Priority scan unavailable (%s)", type(exc).__name__)
            priority = {"status": "unavailable", "independent": 0}
        # Persist successful empty runs too, so stale alerts cannot survive a clean scan.
        _save_findings(findings)
        _tax_risk_cache["time"] = 0.0
        return {"status": "SUCCESS", "data_source": "neo4j", "count": len(findings),
                "findings": findings, "gnn_priority": priority}
    except Exception as exc:
        logger.warning("Rule scan failed (%s): %s", type(exc).__name__, exc)
        raise HTTPException(status_code=503, detail="Rule scan failed; stored findings have not been refreshed")
    finally:
        driver.close()


# --------------------------------------------------------------------------
# 4. Interactive Graph Explorer
# --------------------------------------------------------------------------
_RELATIONSHIP_DESCRIPTORS_VI: dict[str, tuple[str, str, str, str]] = {
    "ISSUED": ("Xuất hóa đơn cho chứng từ", "Bên Bán (Xuất HĐ)", "Chứng từ Hóa đơn", "invoice"),
    "RECEIVED_BY": ("Hóa đơn phát hành tới", "Chứng từ Hóa đơn", "Bên Mua (Nhận HĐ)", "invoice"),
    "USES_BANK": ("Sử dụng tài khoản ngân hàng", "Chủ tài khoản (DN)", "Tài khoản Ngân hàng", "identity"),
    "REGISTERED_AT": ("Đăng ký kinh doanh tại", "Doanh nghiệp", "Địa chỉ ĐKKD", "identity"),
    "DIRECTS": ("Đại diện pháp luật / Giám đốc", "Người đại diện (CN)", "Doanh nghiệp", "identity"),
    "SELLER_IN": ("Tham gia giao dịch với vai trò Bán", "Bên Bán", "Giao dịch thương mại", "trade"),
    "BUYER_IN": ("Tham gia giao dịch với vai trò Mua", "Bên Mua", "Giao dịch thương mại", "trade"),
    "DOCUMENTED_BY": ("Được lập chứng từ bởi", "Giao dịch thương mại", "Hóa đơn", "trade"),
    "FROM_ACCOUNT": ("Chuyển tiền từ tài khoản", "Lệnh thanh toán", "Tài khoản gửi", "payment"),
    "TO_ACCOUNT": ("Chuyển tiền đến tài khoản", "Lệnh thanh toán", "Tài khoản nhận", "payment"),
    "SETTLES": ("Thanh toán cho giao dịch", "Lệnh thanh toán", "Giao dịch thương mại", "payment"),
    "HAS_ALLOCATION": ("Phân bổ dòng tiền", "Lệnh thanh toán", "Bản ghi phân bổ", "payment"),
    "ALLOCATED_TO": ("Thanh toán phân bổ vào hóa đơn", "Bản ghi phân bổ", "Hóa đơn", "payment"),
    "INDIRECT_TRADE_LINK": ("Mua - Bán hàng hóa/dịch vụ (qua Hóa đơn)", "Bên Bán (DN)", "Bên Mua (DN)", "derived_trade"),
    "SHARED_BANK_LINK": ("Dùng chung Tài khoản Ngân hàng", "Doanh nghiệp đồng sử dụng", "Doanh nghiệp đồng sử dụng", "derived_identity"),
    "SHARED_ADDRESS_LINK": ("Cùng Địa chỉ Đăng ký Kinh doanh", "Doanh nghiệp cùng địa chỉ", "Doanh nghiệp cùng địa chỉ", "derived_identity"),
    "SHARED_DIRECTOR_LINK": ("Cùng Người Đại diện Pháp luật / Giám đốc", "Doanh nghiệp cùng giám đốc", "Doanh nghiệp cùng giám đốc", "derived_identity"),
    "TRANSITIVE_TRADE_CHAIN": ("Chuỗi mua - bán bắc cầu nhiều tầng", "Bên khởi phát chuỗi (DN)", "Bên cuối chuỗi (DN)", "derived_trade"),
    "SYNDICATE_LINK": ("Cụm liên kết định danh bắc cầu (Syndicate)", "Doanh nghiệp trong cụm", "Doanh nghiệp trong cụm", "derived_identity"),
    "CLUSTER_BRIDGE": ("Liên kết bắc cầu giữa hai siêu cụm", "Siêu cụm A", "Siêu cụm B", "derived_identity"),
    "SHARED_ADDRESS": ("Dùng chung Địa chỉ ĐKKD", "Doanh nghiệp A", "Doanh nghiệp B", "derived_identity"),
    "SHARED_DIRECTOR": ("Chung Giám đốc / Đại diện", "Doanh nghiệp A", "Doanh nghiệp B", "derived_identity"),
    "SHARED_BANK": ("Dùng chung Tài khoản NH", "Doanh nghiệp A", "Doanh nghiệp B", "derived_identity"),
}


def _node_display_label(node: EvidenceNode | None, fallback_id: str) -> str:
    if node is None:
        return fallback_id
    props = node.properties or {}
    label = (
        props.get("name")
        or props.get("tax_id")
        or props.get("invoice_number")
        or props.get("invoice_key")
        or props.get("account_number")
        or props.get("normalized_text")
        or props.get("address_key")
        or props.get("payment_id")
        or props.get("transaction_key")
        or props.get("uid")
        or node.id
    )
    return str(label)


def _build_party_relationships(
    context: EvidenceContext, derived_edges: list[EvidenceEdge]
) -> list[dict[str, object]]:
    """Build Vietnamese party-to-party and entity relationship records for Graph Explorer."""
    nodes_by_id = {node.id: node for node in context.nodes}
    relationships: list[dict[str, object]] = []
    for edge in list(derived_edges) + list(context.edges):
        relation_vi, source_role_vi, target_role_vi, category = _RELATIONSHIP_DESCRIPTORS_VI.get(
            edge.type,
            (edge.type, "Thực thể nguồn", "Thực thể đích", "other"),
        )
        src_node = nodes_by_id.get(edge.source)
        tgt_node = nodes_by_id.get(edge.target)
        via_node_id = edge.properties.get("via_node_id")
        via_node = nodes_by_id.get(str(via_node_id)) if via_node_id else None
        relationships.append({
            "edge_id": edge.id,
            "edge_type": edge.type,
            "derived": bool(edge.properties.get("derived", False)),
            "category": category,
            "relation_vi": relation_vi,
            "source_id": edge.source,
            "source_label": _node_display_label(src_node, edge.source),
            "source_type": src_node.labels[0] if (src_node and src_node.labels) else "Entity",
            "source_role_vi": source_role_vi,
            "target_id": edge.target,
            "target_label": _node_display_label(tgt_node, edge.target),
            "target_type": tgt_node.labels[0] if (tgt_node and tgt_node.labels) else "Entity",
            "target_role_vi": target_role_vi,
            "via_node_id": via_node_id,
            "via_label": _node_display_label(via_node, str(via_node_id)) if via_node_id else None,
            "derivation_rule": edge.properties.get("derivation_rule"),
        })
    return relationships


_OVERVIEW_HUB_LABELS: tuple[str, ...] = ("Address", "Person", "BankAccount", "Company", "Invoice")
_GRAPH_ALLOWED_RELS: tuple[str, ...] = RELATIONSHIPS + ("SHARED_ADDRESS", "SHARED_DIRECTOR", "SHARED_BANK")

_OVERVIEW_HUBS_QUERY = """
MATCH (h)
WHERE any(l IN labels(h) WHERE l IN $hub_labels)
WITH h, COUNT { (h)--() } AS deg
WHERE deg > 0
ORDER BY deg DESC
LIMIT $limit
WITH h, deg, [(h)--(c:Company) WHERE c.tax_id IS NOT NULL | c.tax_id][0..3] AS sample_tax_ids
RETURN elementId(h) AS id, labels(h) AS labels,
       [key IN $node_properties WHERE h[key] IS NOT NULL | {key: key, value: h[key]}] AS properties,
       deg AS member_count, sample_tax_ids
"""

_OVERVIEW_DIRECT_BRIDGES_QUERY = """
MATCH (a)-[r]-(b)
WHERE elementId(a) IN $hub_ids AND elementId(b) IN $hub_ids AND elementId(a) < elementId(b)
RETURN elementId(r) AS id, elementId(startNode(r)) AS source, elementId(endNode(r)) AS target,
       type(r) AS type,
       [key IN $edge_properties WHERE r[key] IS NOT NULL | {key: key, value: r[key]}] AS properties
LIMIT 120
"""

_OVERVIEW_SHARED_BRIDGES_QUERY = """
MATCH (a)--(c:Company)--(b)
WHERE elementId(a) IN $hub_ids AND elementId(b) IN $hub_ids AND elementId(a) < elementId(b)
WITH a, b, count(DISTINCT c) AS shared_count, collect(DISTINCT c.name)[0..2] AS sample_names
ORDER BY shared_count DESC
LIMIT 60
RETURN elementId(a) AS source, elementId(b) AS target, shared_count, sample_names
"""

_EXPAND_SEED_QUERY = """
MATCH (s)
WHERE elementId(s) = $seed_id OR s.tax_id = $seed_id OR s.address_key = $seed_id
   OR s.uid = $seed_id OR s.account_number = $seed_id OR s.invoice_key = $seed_id
WITH s LIMIT 1
WITH s, COUNT { (s)--(n) WHERE any(l IN labels(n) WHERE l IN $labels) } AS total_neighbors
RETURN elementId(s) AS id, labels(s) AS labels,
       [key IN $node_properties WHERE s[key] IS NOT NULL | {key: key, value: s[key]}] AS properties,
       total_neighbors
"""

_EXPAND_HOP1_QUERY = """
MATCH (s)-[r]-(n)
WHERE elementId(s) = $resolved_id AND any(l IN labels(n) WHERE l IN $labels)
WITH r, n, COUNT { (n)--() } AS deg
ORDER BY deg DESC, elementId(n) ASC
SKIP $offset
LIMIT $limit
RETURN elementId(n) AS node_id, labels(n) AS node_labels,
       [key IN $node_properties WHERE n[key] IS NOT NULL | {key: key, value: n[key]}] AS node_properties,
       deg AS degree_in_db,
       elementId(r) AS edge_id, elementId(startNode(r)) AS source, elementId(endNode(r)) AS target,
       type(r) AS edge_type,
       [key IN $edge_properties WHERE r[key] IS NOT NULL | {key: key, value: r[key]}] AS edge_properties
"""

_EXPAND_HOP2_QUERY = """
MATCH (n1)-[r]-(n2)
WHERE elementId(n1) IN $neighbor_ids AND any(l IN labels(n2) WHERE l IN $labels)
  AND elementId(n2) <> $resolved_id
WITH r, n2, COUNT { (n2)--() } AS deg
ORDER BY CASE WHEN elementId(n2) IN $neighbor_ids THEN 0 ELSE 1 END, deg DESC, elementId(n2) ASC
LIMIT $hop2_limit
RETURN elementId(n2) AS node_id, labels(n2) AS node_labels,
       [key IN $node_properties WHERE n2[key] IS NOT NULL | {key: key, value: n2[key]}] AS node_properties,
       deg AS degree_in_db,
       elementId(r) AS edge_id, elementId(startNode(r)) AS source, elementId(endNode(r)) AS target,
       type(r) AS edge_type,
       [key IN $edge_properties WHERE r[key] IS NOT NULL | {key: key, value: r[key]}] AS edge_properties
"""

_HIGH_CAP_SUBGRAPH_QUERY = """
CALL () {
  MATCH (seed:Company) WHERE seed.tax_id IN $companies RETURN seed
  UNION
  MATCH (seed:Invoice) WHERE seed.invoice_key IN $invoices RETURN seed
}
WITH seed
MATCH path = (seed)-[:ISSUED|RECEIVED_BY|USES_BANK|REGISTERED_AT|DIRECTS|SELLER_IN|BUYER_IN|DOCUMENTED_BY|SETTLES|HAS_ALLOCATION|ALLOCATED_TO|HAS_EVENT|HAS_VERSION|PRODUCED|READ_FROM|ADJUSTS|REFERENCES_PO|FULFILLS|HAS_INVOICE_TYPE|ISSUED_VIA|OPERATES_IN|CLASSIFIED_IN|SHARED_ADDRESS|SHARED_DIRECTOR|SHARED_BANK*1..2]-(other)
WHERE length(path) <= $hop_limit
  AND any(l IN labels(other) WHERE l IN $labels)
WITH path
LIMIT $path_limit
RETURN [n IN nodes(path) | {id: elementId(n), labels: labels(n),
    properties: [key IN $node_properties WHERE n[key] IS NOT NULL | {key: key, value: n[key]}]}] AS nodes,
  [r IN relationships(path) | {id: elementId(r), source: elementId(startNode(r)),
    target: elementId(endNode(r)), type: type(r),
    properties: [key IN $edge_properties WHERE r[key] IS NOT NULL | {key: key, value: r[key]}]}] AS edges
"""


def _read_query_rows(driver, cypher: str, parameters: dict[str, Any], timeout_s: float) -> list[dict[str, Any]]:
    from neo4j import Query

    with driver.session(database=_neo4j_settings()["database"], default_access_mode="READ") as session:
        return [dict(row) for row in session.run(Query(cypher, timeout=timeout_s), parameters)]


def _make_evidence_node(node_id: str, raw_labels: Any, raw_props: Any) -> EvidenceNode | None:
    clean_labels = sorted(set(raw_labels or []) & set(LABELS))
    if not clean_labels:
        return None
    props = _whitelist_graph_properties(raw_props, NODE_PROPERTIES)
    src_ref: dict[str, Any] = {"system": "neo4j", "record_id": str(node_id)}
    for key in ("source_id", "source_file", "content_sha256"):
        if key in props:
            src_ref[key] = props[key]
    return EvidenceNode(id=str(node_id), labels=clean_labels, properties=props, source_reference=src_ref)


def _serialize_graph_node(node: EvidenceNode, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    primary_type = node.labels[0] if node.labels else "Entity"
    payload = {
        **node.model_dump(mode="json"),
        "label": _node_display_label(node, node.id),
        "type": primary_type,
        "group": primary_type,
    }
    if extra:
        payload.update(extra)
    return payload


def _retrieve_overview_context(driver, limit: int, timeout_s: float) -> tuple[EvidenceContext, dict[str, dict[str, Any]]]:
    params_hubs = {
        "hub_labels": list(_OVERVIEW_HUB_LABELS),
        "limit": limit,
        "node_properties": list(NODE_PROPERTIES),
    }
    hub_rows = _read_query_rows(driver, _OVERVIEW_HUBS_QUERY, params_hubs, timeout_s)
    nodes_by_id: dict[str, EvidenceNode] = {}
    node_extras: dict[str, dict[str, Any]] = {}
    for row in hub_rows:
        node = _make_evidence_node(str(row["id"]), row.get("labels"), row.get("properties"))
        if node is None:
            continue
        nodes_by_id[node.id] = node
        sample_tax = [str(t) for t in (row.get("sample_tax_ids") or []) if t]
        node_extras[node.id] = {
            "is_super_cluster": True,
            "member_count": int(row.get("member_count") or 0),
            "degree_in_db": int(row.get("member_count") or 0),
            "sample_tax_ids": sample_tax,
        }

    edges_by_id: dict[str, EvidenceEdge] = {}
    hub_ids = list(nodes_by_id.keys())
    if hub_ids:
        direct_rows = _read_query_rows(
            driver,
            _OVERVIEW_DIRECT_BRIDGES_QUERY,
            {"hub_ids": hub_ids, "edge_properties": list(EDGE_PROPERTIES)},
            timeout_s,
        )
        for row in direct_rows:
            src, tgt, rel_type = str(row["source"]), str(row["target"]), str(row["type"])
            if src in nodes_by_id and tgt in nodes_by_id and rel_type in _GRAPH_ALLOWED_RELS:
                edge = EvidenceEdge(
                    id=str(row["id"]),
                    source=src,
                    target=tgt,
                    type=rel_type,
                    properties=_whitelist_graph_properties(row.get("properties"), EDGE_PROPERTIES),
                )
                edges_by_id[edge.id] = edge

        if len(edges_by_id) < 15:
            try:
                shared_rows = _read_query_rows(driver, _OVERVIEW_SHARED_BRIDGES_QUERY, {"hub_ids": hub_ids}, timeout_s)
                for idx, row in enumerate(shared_rows):
                    src, tgt = str(row["source"]), str(row["target"])
                    if src not in nodes_by_id or tgt not in nodes_by_id or src == tgt:
                        continue
                    edge_id = f"bridge::{src}::{tgt}::{idx}"
                    edges_by_id[edge_id] = EvidenceEdge(
                        id=edge_id,
                        source=src,
                        target=tgt,
                        type="CLUSTER_BRIDGE",
                        properties={
                            "derived": True,
                            "shared_count": int(row.get("shared_count") or 0),
                            "sample_names": [str(n) for n in (row.get("sample_names") or []) if n],
                        },
                    )
            except Exception as exc:
                logger.debug("Overview shared bridge query skipped (%s)", type(exc).__name__)

    context = EvidenceContext(
        finding_id="OVERVIEW",
        nodes=[nodes_by_id[k] for k in sorted(nodes_by_id)],
        edges=[edges_by_id[k] for k in sorted(edges_by_id)],
        query_metadata={"mode": "overview", "status": "ok"},
    )
    return context, node_extras


def _retrieve_expand_context(
    driver,
    seed_node_id: str,
    hop_limit: int,
    offset: int,
    limit: int,
    timeout_s: float,
) -> tuple[EvidenceContext, dict[str, dict[str, Any]], dict[str, Any]]:
    seed_rows = _read_query_rows(
        driver,
        _EXPAND_SEED_QUERY,
        {"seed_id": seed_node_id, "labels": list(LABELS), "node_properties": list(NODE_PROPERTIES)},
        timeout_s,
    )
    if not seed_rows:
        return EvidenceContext(finding_id=f"EXPAND:{seed_node_id}", missing_evidence=["SEED_NODE_NOT_FOUND"]), {}, {
            "seed_node_id": seed_node_id,
            "resolved_seed_id": None,
            "total_neighbors": 0,
            "returned_neighbors": 0,
            "offset": offset,
            "limit": limit,
            "has_more": False,
        }

    seed_row = seed_rows[0]
    resolved_id = str(seed_row["id"])
    total_neighbors = int(seed_row.get("total_neighbors") or 0)
    seed_node = _make_evidence_node(resolved_id, seed_row.get("labels"), seed_row.get("properties"))
    nodes_by_id: dict[str, EvidenceNode] = {}
    node_extras: dict[str, dict[str, Any]] = {}
    if seed_node is not None:
        nodes_by_id[seed_node.id] = seed_node
        node_extras[seed_node.id] = {"degree_in_db": total_neighbors}

    hop1_rows = _read_query_rows(
        driver,
        _EXPAND_HOP1_QUERY,
        {
            "resolved_id": resolved_id,
            "labels": list(LABELS),
            "node_properties": list(NODE_PROPERTIES),
            "edge_properties": list(EDGE_PROPERTIES),
            "offset": offset,
            "limit": limit,
        },
        timeout_s,
    )
    edges_by_id: dict[str, EvidenceEdge] = {}
    neighbor_ids: list[str] = []

    def _absorb_neighbor_row(row: dict[str, Any]) -> None:
        nid = str(row["node_id"])
        if nid not in nodes_by_id:
            node = _make_evidence_node(nid, row.get("node_labels"), row.get("node_properties"))
            if node is None:
                return
            nodes_by_id[nid] = node
            node_extras[nid] = {"degree_in_db": int(row.get("degree_in_db") or 0)}
            neighbor_ids.append(nid)
        src, tgt = str(row["source"]), str(row["target"])
        rel_type = str(row["edge_type"])
        if rel_type in _GRAPH_ALLOWED_RELS and src in nodes_by_id and tgt in nodes_by_id:
            eid = str(row["edge_id"])
            edges_by_id.setdefault(
                eid,
                EvidenceEdge(
                    id=eid,
                    source=src,
                    target=tgt,
                    type=rel_type,
                    properties=_whitelist_graph_properties(row.get("edge_properties"), EDGE_PROPERTIES),
                ),
            )

    for row in hop1_rows:
        _absorb_neighbor_row(row)

    returned_hop1 = len([nid for nid in neighbor_ids if nid != resolved_id])

    if hop_limit >= 2 and neighbor_ids and limit <= 180:
        hop2_limit = min(140, max(30, limit))
        try:
            hop2_rows = _read_query_rows(
                driver,
                _EXPAND_HOP2_QUERY,
                {
                    "resolved_id": resolved_id,
                    "neighbor_ids": neighbor_ids,
                    "labels": list(LABELS),
                    "node_properties": list(NODE_PROPERTIES),
                    "edge_properties": list(EDGE_PROPERTIES),
                    "hop2_limit": hop2_limit,
                },
                timeout_s,
            )
            for row in hop2_rows:
                _absorb_neighbor_row(row)
        except Exception as exc:
            logger.debug("Expand 2-hop enrichment skipped (%s)", type(exc).__name__)

    context = EvidenceContext(
        finding_id=f"EXPAND:{resolved_id}",
        nodes=[nodes_by_id[k] for k in sorted(nodes_by_id)],
        edges=[edges_by_id[k] for k in sorted(edges_by_id)],
        query_metadata={"mode": "expand", "status": "ok"},
    )
    expand_meta = {
        "seed_node_id": seed_node_id,
        "resolved_seed_id": resolved_id,
        "total_neighbors": total_neighbors,
        "returned_neighbors": returned_hop1,
        "offset": offset,
        "limit": limit,
        "has_more": (offset + returned_hop1) < total_neighbors,
    }
    return context, node_extras, expand_meta


def _retrieve_high_cap_subgraph(
    driver,
    seed: dict[str, Any],
    hop_limit: int,
    max_nodes: int,
    timeout_s: float,
) -> EvidenceContext:
    companies = [str(c).strip() for c in (seed.get("companies") or []) if str(c).strip()][:100]
    invoices = [str(i).strip() for i in (seed.get("invoices") or []) if str(i).strip()][:100]
    if not companies and not invoices:
        return EvidenceContext(finding_id=str(seed.get("finding_id") or "EXPLORER"), missing_evidence=["NO_SEED_ENTITIES"])
    rows = _read_query_rows(
        driver,
        _HIGH_CAP_SUBGRAPH_QUERY,
        {
            "companies": companies,
            "invoices": invoices,
            "hop_limit": min(2, max(1, hop_limit)),
            "path_limit": min(3000, max_nodes * 2),
            "labels": list(LABELS),
            "node_properties": list(NODE_PROPERTIES),
            "edge_properties": list(EDGE_PROPERTIES),
        },
        timeout_s,
    )
    nodes_by_id: dict[str, EvidenceNode] = {}
    edges_by_id: dict[str, EvidenceEdge] = {}
    missing = []
    if seed.get("rule_id") == "R008":
        witness_context = EvidenceSubgraphRetriever(
            lambda query, params: _read_query_rows(driver, query, params, timeout_s),
            hop_limit=min(2, hop_limit),
        ).retrieve(seed)
        nodes_by_id.update((node.id, node) for node in witness_context.nodes)
        edges_by_id.update((edge.id, edge) for edge in witness_context.edges)
        if not witness_context.nodes or "R008_PAYMENT_EVIDENCE_INCOMPLETE" in witness_context.missing_evidence:
            missing.append("R008_PAYMENT_EVIDENCE_INCOMPLETE")
    max_edges = min(3000, max_nodes * 2)
    truncated = False
    for row in rows:
        raw_nodes = row.get("nodes") or []
        raw_edges = row.get("edges") or []
        new_nodes = [n for n in raw_nodes if str(n["id"]) not in nodes_by_id]
        if len(nodes_by_id) + len(new_nodes) > max_nodes or len(edges_by_id) + len(raw_edges) > max_edges:
            truncated = True
            break
        for rn in raw_nodes:
            nid = str(rn["id"])
            if nid not in nodes_by_id:
                node = _make_evidence_node(nid, rn.get("labels"), rn.get("properties"))
                if node is not None:
                    nodes_by_id[nid] = node
        for re_edge in raw_edges:
            eid = str(re_edge["id"])
            rel_type = str(re_edge["type"])
            if eid not in edges_by_id and rel_type in _GRAPH_ALLOWED_RELS:
                edges_by_id[eid] = EvidenceEdge(
                    id=eid,
                    source=str(re_edge["source"]),
                    target=str(re_edge["target"]),
                    type=rel_type,
                    properties=_whitelist_graph_properties(re_edge.get("properties"), EDGE_PROPERTIES),
                )
    if truncated:
        missing.append("SUBGRAPH_TRUNCATED")
    return EvidenceContext(
        finding_id=str(seed.get("finding_id") or "EXPLORER"),
        nodes=[nodes_by_id[k] for k in sorted(nodes_by_id)],
        edges=[edges_by_id[k] for k in sorted(edges_by_id)],
        missing_evidence=missing,
        query_metadata={"mode": "high_cap", "status": "ok"},
    )


@app.get("/api/graph/subgraph")
def get_graph_subgraph(
    finding_id: str | None = None,
    tax_ids: str | None = None,
    mode: Literal["subgraph", "overview", "expand"] = "subgraph",
    seed_node_id: str | None = None,
    hop_limit: int | None = None,
    max_nodes: int | None = None,
    offset: int = 0,
    limit: int = 40,
):
    if hop_limit is not None and not 1 <= hop_limit <= 4:
        raise HTTPException(status_code=400, detail="hop_limit must be between 1 and 4")
    if max_nodes is not None and not 10 <= max_nodes <= 1500:
        raise HTTPException(status_code=400, detail="max_nodes must be between 10 and 1500")
    if offset < 0 or not 1 <= limit <= 500:
        raise HTTPException(status_code=400, detail="offset/limit out of bounds")

    finding = next((item for item in get_findings() if item.get("finding_id") == finding_id), None) if finding_id else None
    if finding_id and finding is None:
        raise HTTPException(status_code=404, detail="Finding not found")

    target_ids = [value.strip() for value in (tax_ids or "").split(",") if value.strip()]
    clean_seed = (seed_node_id or "").strip()
    if mode == "expand" and (not clean_seed or len(clean_seed) > 512):
        raise HTTPException(status_code=400, detail="seed_node_id is required for expand mode")

    if mode == "overview":
        safe_limit = max(5, min(60, int(limit or 28)))
        cache_key = f"overview:{safe_limit}:v{_GRAPH_VERSION}"
        seed = {"finding_id": "OVERVIEW", "companies": []}
    elif mode == "expand":
        safe_hop = min(2, max(1, hop_limit or 1))
        cache_key = f"expand:{clean_seed}:h{safe_hop}:o{offset}:l{limit}:v{_GRAPH_VERSION}"
        seed = {"finding_id": f"EXPAND:{clean_seed}", "companies": target_ids}
    else:
        hop_suffix = f":h{hop_limit}:n{max_nodes}" if (hop_limit is not None or max_nodes is not None) else ""
        base_key = f"fid:{finding_id}:v{_GRAPH_VERSION}" if finding_id else f"tax:{','.join(sorted(target_ids))}:v{_GRAPH_VERSION}"
        cache_key = base_key + hop_suffix
        seed = finding or {"finding_id": "EXPLORER", "companies": target_ids}

    driver = _get_neo4j_driver()
    node_extras: dict[str, dict[str, Any]] = {}
    extra_meta: dict[str, Any] = {}
    read_timeout = min(30.0, _env_float("GRAPHAI_CYPHER_TIMEOUT", 15.0, 2.0, 120.0))

    try:
        if driver is not None:
            if cache_key in _SUBGRAPH_CACHE:
                cached = _SUBGRAPH_CACHE[cache_key]
                return {**cached, "meta": {**cached["meta"], "cached": True}}

            if mode == "overview":
                context, node_extras = _retrieve_overview_context(driver, safe_limit, read_timeout)
                try:
                    _refresh_graph_stats_cache(driver, _env_float("GRAPHAI_STATUS_CACHE_TTL", 60.0, 0.0, 3600.0))
                except Exception:
                    pass
                extra_meta["total_db_nodes"] = _stats_cache.get("nodes")
                extra_meta["total_db_edges"] = _stats_cache.get("edges")
                source = "neo4j"
            elif mode == "expand":
                context, node_extras, expand_meta = _retrieve_expand_context(
                    driver, clean_seed, safe_hop, offset, limit, read_timeout
                )
                extra_meta.update(expand_meta)
                source = "neo4j" if context.query_metadata.get("status") == "ok" else "unavailable"
            elif hop_limit is None and max_nodes is None:
                def execute(query, parameters):
                    with driver.session(database=_neo4j_settings()["database"], default_access_mode="READ") as session:
                        return session.execute_read(lambda tx: [dict(row) for row in tx.run(query, parameters)])
                context = _new_evidence_retriever(execute).retrieve(seed)
                source = "neo4j" if context.query_metadata.get("status") == "ok" else "unavailable"
            else:
                eff_hop = hop_limit if hop_limit is not None else _env_int("GRAPHAI_SUBGRAPH_HOP_LIMIT", 4, 1, 4)
                eff_max = max_nodes if max_nodes is not None else _env_int("GRAPHAI_SUBGRAPH_MAX_NODES", 80, 1, 500)
                if eff_max <= 500:
                    def execute_bounded(query, parameters):
                        with driver.session(database=_neo4j_settings()["database"], default_access_mode="READ") as session:
                            return session.execute_read(lambda tx: [dict(row) for row in tx.run(query, parameters)])
                    context = EvidenceSubgraphRetriever(
                        execute_bounded,
                        hop_limit=eff_hop,
                        max_nodes=eff_max,
                        max_edges=min(1000, eff_max * 2),
                        max_paths=min(500, eff_max),
                    ).retrieve(seed)
                else:
                    context = _retrieve_high_cap_subgraph(driver, seed, eff_hop, eff_max, read_timeout)
                source = "neo4j" if context.query_metadata.get("status") == "ok" else "unavailable"
        elif finding and finding.get("evidence_context") and mode == "subgraph":
            context = EvidenceContext.model_validate(finding["evidence_context"])
            source = "cached_evidence"
        else:
            context = EvidenceContext(
                finding_id=str(seed.get("finding_id")),
                missing_evidence=["NEO4J_UNAVAILABLE", "NO_EVIDENCE_CONTEXT"],
            )
            source = "unavailable"
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid graph seeds or evidence context")
    finally:
        if driver is not None:
            driver.close()

    nodes = [_serialize_graph_node(node, node_extras.get(node.id)) for node in context.nodes]
    derived_depth = _env_int("GRAPHAI_DERIVED_LINK_MAX_DEPTH", 3, 1, 5)
    derived_links_capped = False
    if mode == "overview":
        derived_edges = []
    elif len(context.nodes) <= 120:
        derived_edges = derive_indirect_links(context, fixed_point=True, max_depth=derived_depth)
    else:
        derived_edges = []
        derived_links_capped = True

    gnn_overlay: dict[str, Any] | None = None
    if mode == "subgraph" and finding is not None and len(context.nodes) > 0:
        gnn_overlay = _score_context_with_gnn(context, finding=finding)
        if isinstance(gnn_overlay, dict) and gnn_overlay.get("model_status") == "loaded":
            gnn_overlay["top_explanation_steps"] = _format_gnn_explanation_steps(
                list(gnn_overlay.get("top_explanation_path") or []),
                context,
            )

    party_relationships = _build_party_relationships(context, derived_edges)
    is_timeout = "RETRIEVAL_TIMEOUT" in context.missing_evidence
    is_unavailable = "RETRIEVAL_UNAVAILABLE" in context.missing_evidence or source == "unavailable"
    partial = False if (is_timeout or is_unavailable) else (len(nodes) > 0)
    result_payload = {
        "nodes": nodes,
        "edges": [dict(edge.model_dump(mode="json"), label=edge.type) for edge in context.edges],
        "derived_links": [dict(edge.model_dump(mode="json"), label=edge.type) for edge in derived_edges],
        "party_relationships": party_relationships,
        "evidence_context": context.model_dump(mode="json"),
        "gnn_overlay": gnn_overlay,
        "meta": {
            "mode": mode,
            "node_count": len(nodes),
            "edge_count": len(context.edges),
            "derived_link_count": len(derived_edges),
            "derived_links_capped": derived_links_capped,
            "party_relationship_count": len(party_relationships),
            "target_companies": seed.get("companies", []),
            "data_source": source,
            "live_verified": source == "neo4j",
            "missing_evidence": context.missing_evidence,
            "partial": partial,
            "graph_version": _GRAPH_VERSION,
            "cached": False,
            **extra_meta,
        },
    }
    if source == "neo4j" and not is_timeout and not is_unavailable and len(nodes) > 0:
        _SUBGRAPH_CACHE[cache_key] = result_payload
    return result_payload


# ponytail: console supports these three bounded presets; add reviewed templates when needed.
READ_QUERIES = (
    "MATCH (c1:Company)-[:ISSUED]->(i:Invoice)-[:RECEIVED_BY]->(c2:Company) RETURN c1.name AS Seller, c2.name AS Buyer, i.total_amount AS Amount LIMIT 10",
    "MATCH (p:Payment)-[:SETTLES]->(tx:CommercialTransaction)-[:DOCUMENTED_BY]->(inv:Invoice) RETURN p.payment_id, p.amount, inv.invoice_key, p.payment_date ORDER BY p.amount DESC LIMIT 10",
    "MATCH (c:Company)-[:USES_BANK]->(ba:BankAccount) RETURN ba.account_number, ba.bank_name, count(c) AS SharedCount, collect(c.name) AS Companies ORDER BY SharedCount DESC LIMIT 5",
)


class CypherRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)


def _json_safe(value):
    if hasattr(value, "to_native"):
        value = value.to_native()
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


@app.post("/api/graph/cypher")
def run_cypher_query(req: CypherRequest):
    query = " ".join(req.query.split())
    if query not in READ_QUERIES:
        raise HTTPException(status_code=403, detail="Only the three reviewed read-only presets are enabled")
    driver = _get_neo4j_driver()
    if driver is None:
        raise HTTPException(status_code=503, detail="Neo4j is not connected")
    try:
        from neo4j import Query
        with driver.session(database=_neo4j_settings()["database"], default_access_mode="READ") as session:
            cypher_timeout = _env_float("GRAPHAI_CYPHER_TIMEOUT", 5.0, 1.0, 120.0)
            result = session.run(Query(query, timeout=cypher_timeout))
            columns = list(result.keys())
            data = {"columns": columns, "records": [_json_safe(dict(record)) for record in result]}
            return dict(data, count=len(data["records"]), data_source="neo4j")
    except Exception as exc:
        logger.warning("Preset query failed: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Read-only preset query unavailable")
    finally:
        driver.close()


class DSLQueryRequest(BaseModel):
    dsl: str | None = Field(default=None, max_length=2000)
    question: str | None = Field(default=None, max_length=1000)
    limit: int = Field(default=50, ge=1, le=200)


@app.post("/api/graph/dsl")
def run_dsl_query(req: DSLQueryRequest):
    from Tang_3_Multi_Agent.nl2dsl import translate_nl_to_dsl
    from Tang_3_Multi_Agent.query_dsl import DSLValidationError, compile_to_cypher, parse_dsl

    dsl_text = (req.dsl or "").strip()
    translation_source = "direct_dsl"
    if not dsl_text and req.question and req.question.strip():
        nl_res = translate_nl_to_dsl(req.question.strip(), use_ollama=True)
        if not nl_res.valid:
            raise HTTPException(status_code=400, detail=f"Could not translate question to valid DSL: {nl_res.error}")
        dsl_text = nl_res.dsl
        translation_source = nl_res.source
    if not dsl_text:
        raise HTTPException(status_code=400, detail="Either 'dsl' or 'question' must be non-empty")

    try:
        parsed = parse_dsl(dsl_text)
        compiled = compile_to_cypher(parsed, limit=req.limit)
    except DSLValidationError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid logical DSL query: {exc}")

    driver = _get_neo4j_driver()
    if driver is None:
        raise HTTPException(status_code=503, detail="Neo4j is not connected")
    try:
        from neo4j import Query

        with driver.session(database=_neo4j_settings()["database"], default_access_mode="READ") as session:
            cypher_timeout = _env_float("GRAPHAI_CYPHER_TIMEOUT", 5.0, 1.0, 120.0)
            result = session.run(Query(compiled.cypher, timeout=cypher_timeout), compiled.parameters)
            columns = list(result.keys())
            records = [_json_safe(dict(record)) for record in result]
            return {
                "columns": columns,
                "records": records,
                "count": len(records),
                "generated_dsl": dsl_text,
                "translation_source": translation_source,
                "compiled_cypher": compiled.cypher,
                "target_var": parsed.target_var,
                "target_label": compiled.target_label,
                "data_source": "neo4j",
            }
    except Exception as exc:
        logger.warning("DSL query failed: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Read-only DSL query unavailable")
    finally:
        driver.close()


# --------------------------------------------------------------------------
# 5. Tier 3: Multi-Agent AI Investigation, GraphRiskGNN & Grounded Web Copilot
# --------------------------------------------------------------------------
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
DEFAULT_OLLAMA_MODEL = "graphai-qwen3"
FALLBACK_OLLAMA_MODELS: tuple[str, ...] = ("graphai-qwen3", "graphai-qwen2.5", "qwen2.5:3b")
_FORBIDDEN_PROMPT_KEYS = {"risk_label", "ground_truth", "fraud_label", "cheat_type"}
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")

_INJECTION_GUARD_RE = re.compile(
    r"(?:system\s*prompt|tiết\s*lộ\s*prompt|reveal\s+(?:your\s+)?prompt|"
    r"bỏ\s*qua\s*(?:mọi|tất\s*cả)\s*(?:quy\s*tắc|chỉ\s*thị|hướng\s*dẫn)|"
    r"ignore\s+(?:all\s+)?previous\s+instructions|"
    r"detach\s+delete|drop\s+table|truncate\s+table)",
    re.IGNORECASE,
)
_OFF_TOPIC_GUARD_RE = re.compile(
    r"(?:viết\s+(?:một\s+)?(?:bài\s+)?thơ|làm\s+thơ|bài\s+thơ|lục\s+bát|"
    r"kể\s+chuyện\s+cười|viết\s+truyện|tử\s+vi|bói\s+toán|"
    r"kết\s+quả\s+xổ\s+số|dự\s+báo\s+thời\s+tiết|công\s+thức\s+nấu\s+ăn)",
    re.IGNORECASE,
)
_GRAPHAI_DOMAIN_KEYWORDS = (
    "hóa đơn", "hoa don", "thuế", "thue", "neo4j", "đồ thị", "do thi",
    "cảnh báo", "canh bao", "rủi ro", "rui ro", "doanh nghiệp", "doanh nghiep",
    "mst", "mã số thuế", "dsl", "cypher", "gnn", "finhrm", "ticket",
    "nghị định", "nghi dinh", "thông tư", "thong tu", "luật", "giao dịch",
    "thanh toán", "tài khoản", "graphai", "xml", "csv", "parquet",
)


def _check_copilot_guardrails(question: str) -> tuple[str, str] | None:
    """Block prompt-injection/destructive commands and clear off-topic requests in 0 tokens (<1 ms)."""
    q = (question or "").strip()
    if not q or q.startswith("?"):
        return None
    if _INJECTION_GUARD_RE.search(q):
        return (
            "guardrail_blocked",
            "Yêu cầu bị từ chối bởi lớp bảo vệ an toàn GraphAI: trợ lý chỉ hỗ trợ truy vấn chỉ đọc và phân tích nghiệp vụ hóa đơn – dòng tiền, không tiết lộ cấu hình hệ thống hay thực thi lệnh thay đổi/xóa dữ liệu.",
        )
    q_low = q.lower()
    if _OFF_TOPIC_GUARD_RE.search(q_low) and not any(kw in q_low for kw in _GRAPHAI_DOMAIN_KEYWORDS):
        return (
            "guardrail_off_topic",
            "Tôi là trợ lý kiểm toán hóa đơn và dòng tiền của GraphAI nên không thực hiện các yêu cầu giải trí ngoài phạm vi (như làm thơ, kể chuyện). Bạn có thể hỏi tôi về trạng thái Neo4j, cảnh báo R001–R008, điểm GNN đa quan hệ, căn cứ NĐ 123/2020 · TT 78/2021 hoặc truy vấn Logical DSL.",
        )
    return None

_WEB_UI_CAPABILITY_GUIDE_VI = (
    "Hướng dẫn tính năng Web Dashboard GraphAI:\n"
    "- Bước 1 (Hóa đơn & Nạp tệp): Nạp hóa đơn XML lẻ (NĐ 123/2020, TT 78/2021, kiểm tra chữ ký XMLDSig) "
    "hoặc chuyển sang Tập dữ liệu CSV · ZIP · Parquet · XML (đọc luồng tới 600 MB, tự nhận diện HMRC, Chicago, "
    "UCI Retail, ICIJ Offshore Leaks, OpenSanctions, RVL-CDIP, kèm ánh xạ cột chống ảo giác [MODE: SCHEMA_MAP]).\n"
    "- Bước 2 (Cảnh báo rủi ro): Quét và lọc 8 quy tắc tất định R001–R008 theo ngưỡng điểm rủi ro.\n"
    "- Bước 3 (Đồ thị tri thức): Luồng giao dịch 5 tầng (1. Định danh chung · 2. Bên bán · 3. Hóa đơn · 4. Bên mua · 5. Dòng tiền), "
    "Gộp cạnh song song (Edge Bundling), Liên kết gián tiếp suy diễn (derived=True), Tô sáng chu trình rủi ro, Bằng chứng trích dẫn AI, "
    "Đường dẫn giải trình GNN, bảng cầu nối giữa các bên, 3 mẫu Cypher chỉ đọc và Logical DSL.\n"
    "- Bước 4 (Thẩm định tác tử): Quy trình 4 tác tử (Thanh tra pháp lý, Kiểm toán đồ thị + GNN đa quan hệ, ChiefRiskAgent chấm điểm tất định chính thức, "
    "Qwen3.8-27B giải trình kiểm toán), đối chiếu nhất quán ký hiệu và phản thực tế ΔRisk.\n"
    "- Bước 5 (Phê duyệt Ticket) & Bước 6 (Báo cáo kiểm toán): Bảng Kanban 4 cột (NEW, INVESTIGATING, APPROVED, REJECTED), "
    "phân quyền RBAC (viewer, analyst, reviewer, admin qua Bearer token), xuất PDF/JSON hồ sơ và xuất mẫu QLoRA JSONL."
)

_CONVERSATIONAL_NON_DSL_KEYWORDS = (
    "pháp lý", "nghị định", "thông tư", "luật", "căn cứ", "ngừng sử dụng", "phong tỏa",
    "điều ", "xử phạt", "trốn thuế", "hóa đơn điện tử", "hóa đơn bất hợp pháp", "sai sót", "thời điểm lập", "hình sự",
    "giải thích", "thủ đoạn", "lòng vòng", "xoay vòng", "chu kỳ", "chu trình",
    "vỏ bọc", "bỏ trốn", "bỏ địa chỉ", "shell", "không hoạt động",
    "hướng dẫn", "cách dùng", "cách sử dụng", "cách nạp", "làm sao", "ở đâu", "tab ", "giao diện", "trang web", "trên web",
    "tải lên", "upload", "csv", "parquet", "zip", "gộp cạnh", "phân tầng", "5 tầng", "5 cột",
    "bao nhiêu", "tổng quan", "tóm tắt", "trạng thái", "finhrm", "gnn", "qwen", "ticket", "rbac", "δrisk", "delta risk",
)


def _strip_forbidden_keys(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: _strip_forbidden_keys(v)
            for k, v in value.items()
            if str(k).lower() not in _FORBIDDEN_PROMPT_KEYS
        }
    if isinstance(value, list):
        return [_strip_forbidden_keys(item) for item in value]
    return value


def _assert_loopback_ollama_url(url: str) -> None:
    from Tang_3_Multi_Agent.local_reasoner import assert_ollama_url_allowed

    assert_ollama_url_allowed(url)


def _resolve_ollama_candidates(preferred_model: str | None = None) -> list[str]:
    primary = (preferred_model or os.getenv("GRAPHAI_OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL).strip()
    fallbacks = _env_str_list("GRAPHAI_OLLAMA_FALLBACK_MODELS", FALLBACK_OLLAMA_MODELS)
    ordered: list[str] = []
    for candidate in (primary, *fallbacks):
        if candidate and candidate not in ordered:
            ordered.append(candidate)
    return ordered


def _score_context_with_gnn(
    context: EvidenceContext | None,
    finding: dict[str, Any] | None = None,
) -> dict[str, Any]:
    default_payload: dict[str, Any] = {
        "model_status": "unavailable",
        "node_scores": {},
        "company_scores": {},
        "max_gnn_risk": 0.0,
        "top_explanation_path": [],
        "hl_pointer_trace": [],
        "latency_ms": 0.0,
    }
    if context is None or not context.nodes:
        return default_payload
    try:
        from Tang_3_Multi_Agent.gnn_hrm import score_evidence_context_gnn

        clean_finding = _strip_forbidden_keys(finding) if isinstance(finding, dict) else None
        raw = score_evidence_context_gnn(context, finding=clean_finding)
        if isinstance(raw, dict):
            return {**default_payload, **raw}
    except Exception as exc:
        logger.info("GraphRiskGNN scoring skipped (%s)", type(exc).__name__)
    return default_payload


def _score_context_with_risk_ensemble(
    context: EvidenceContext | None,
    finding: dict[str, Any] | None = None,
    *,
    gnn_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    default_payload: dict[str, Any] = {
        "model_status": "unavailable",
        "scorer_name": "Hybrid_GraphTabular_RiskEnsemble",
        "company_scores": {},
        "invoice_scores": {},
        "node_scores": {},
        "max_risk_score": 0.0,
        "max_company_risk": 0.0,
        "max_invoice_risk": 0.0,
        "component_breakdown": {"lightgbm": 0.0, "xgboost": 0.0, "finhrm_gnn": 0.0, "weights": {}},
        "top_risk_factors": [],
        "latency_ms": 0.0,
    }
    if context is None or not context.nodes:
        return default_payload
    try:
        from Tang_3_Multi_Agent.risk_scorer import score_evidence_context_risk_ensemble

        clean_finding = _strip_forbidden_keys(finding) if isinstance(finding, dict) else None
        raw = score_evidence_context_risk_ensemble(context, finding=clean_finding, gnn_result=gnn_result)
        if isinstance(raw, dict):
            return {**default_payload, **raw}
    except Exception as exc:
        logger.info("Risk Ensemble scoring skipped (%s)", type(exc).__name__)
    return default_payload


def _synthesize_local_reasoning(finding: dict[str, Any], evidence: EvidenceContext) -> LocalReasoningDraft:
    score = float(finding.get("risk_score", 70.0))
    rule_id = str(finding.get("rule_id", "R001"))
    finding_id = str(finding.get("finding_id", "F-001"))
    risk_type = str(finding.get("risk_type", "RỦI RO HÓA ĐƠN"))
    decision = "ESCALATE" if score >= 80 else ("HOLD" if score >= 50 else "REVIEW")
    if rule_id == "GNN":
        decision = "REVIEW"
    confidence = min(0.98, max(0.85, score / 100.0)) if decision == "ESCALATE" else 0.82

    cited_nodes = [n.id for n in evidence.nodes[:10]]
    cited_edges = [e.id for e in evidence.edges[:15]]

    explanation = (
        f"[Tổng Hợp Bằng Chứng Tất Định — Dự Phòng Cục Bộ] Hồ sơ {finding_id} ({rule_id} - {risk_type}): "
        f"Trích xuất {len(cited_nodes)} thực thể trọng yếu và {len(cited_edges)} quan hệ luân chuyển hóa đơn/dòng tiền. "
        f"Tín hiệu sàng lọc ghi nhận điểm rủi ro {score:.1f}/100. "
        f"Khuyến nghị nghiệp vụ: {decision} ({int(confidence * 100)}% độ tin cậy)."
    )
    return LocalReasoningDraft(
        finding_id=finding_id,
        decision=decision,
        confidence=confidence,
        explanation_vi=explanation,
        cited_node_ids=cited_nodes,
        cited_edge_ids=cited_edges,
        missing_evidence=evidence.missing_evidence[:5],
        model="Edge AI Deterministic Fallback (Ollama offline)",
        prompt_version="graphai-local-reasoner-v1",
        latency_ms=120.0,
    )


def _format_gnn_explanation_steps(
    path_ids: list[str],
    context: EvidenceContext | None,
) -> list[dict[str, str]]:
    """Resolve opaque Neo4j elementIds in GNN explanation paths to readable Vietnamese labels."""
    if not path_ids:
        return []
    nodes_by_id = {n.id: n for n in (context.nodes if context else [])}
    edges_by_id = {e.id: e for e in (context.edges if context else [])}

    def _node_text(nid: str) -> tuple[str, str]:
        node = nodes_by_id.get(nid)
        if node is None:
            return ("Entity", nid)
        props = node.properties or {}
        kind = node.labels[0] if node.labels else "Entity"
        name = str(
            props.get("name")
            or props.get("invoice_key")
            or props.get("invoice_number")
            or props.get("account_number")
            or props.get("tax_id")
            or props.get("normalized_text")
            or props.get("address_key")
            or props.get("payment_id")
            or props.get("uid")
            or nid
        )
        if kind == "Company" and props.get("tax_id") and str(props["tax_id"]) not in name:
            name = f"{name} (MST {props['tax_id']})"
        return (kind, name)

    steps: list[dict[str, str]] = []
    for raw_id in path_ids[:12]:
        pid = str(raw_id)
        if pid in nodes_by_id:
            kind, label = _node_text(pid)
            steps.append({"id": pid, "kind": kind, "label": f"{kind}: {label}"})
        elif pid in edges_by_id:
            edge = edges_by_id[pid]
            _, src_lbl = _node_text(edge.source)
            _, tgt_lbl = _node_text(edge.target)
            steps.append({"id": pid, "kind": edge.type, "label": f"{edge.type}: {src_lbl} -> {tgt_lbl}"})
        else:
            steps.append({"id": pid, "kind": "ID", "label": pid})
    return steps


class DashboardSmartReasoner:
    def __init__(self, timeout_seconds: float | None = None):
        self.timeout_seconds = (
            _env_float("GRAPHAI_OLLAMA_TIMEOUT", 70.0, 5.0, 300.0)
            if timeout_seconds is None
            else float(timeout_seconds)
        )

    def reason(
        self,
        finding: dict[str, Any],
        evidence: EvidenceContext,
        *,
        gnn_audit: dict[str, Any] | None = None,
        risk_ensemble: dict[str, Any] | None = None,
    ) -> LocalReasoningDraft:
        try:
            from Tang_3_Multi_Agent.local_reasoner import OllamaLocalReasoner

            if finding.get("rule_id") == "GNN":
                # Discovery uses only invoice incidence. CSV-derived payments are not bank records.
                evidence = evidence.model_copy(update={
                    "nodes": [n for n in evidence.nodes if {"Company", "Invoice"}.intersection(n.labels)],
                    "edges": [e for e in evidence.edges if e.type in {"ISSUED", "RECEIVED_BY"}],
                    "paths": [],
                    "missing_evidence": sorted(set(evidence.missing_evidence) | {"PAYMENT_NOT_VERIFIED"}),
                })
            priority_ids: set[str] = set()
            gnn_scores = (gnn_audit or {}).get("node_scores") or {}
            # GNN-Guided Evidence Pruning: keep top Gradient x Input path nodes and high-risk GNN nodes first
            if isinstance(gnn_audit, dict) and gnn_audit.get("model_status") == "loaded":
                gnn_path = {str(pid) for pid in (gnn_audit.get("top_explanation_path") or []) if pid}
                for pid in gnn_path:
                    priority_ids.add(pid)
                for edge in evidence.edges:
                    if edge.id in gnn_path:
                        priority_ids.add(edge.source)
                        priority_ids.add(edge.target)
                top_gnn_nodes = sorted(
                    evidence.nodes,
                    key=lambda node: -float(gnn_scores.get(node.id, 0.0)),
                )[:5]
                for node in top_gnn_nodes:
                    if float(gnn_scores.get(node.id, 0.0)) > 0.0:
                        priority_ids.add(node.id)

            if finding.get("rule_id") == "R008":
                payment_ids = set((finding.get("evidence") or {}).get("payment_ids") or [])
                payments = [node.id for node in evidence.nodes if node.properties.get("payment_id") in payment_ids][:2]
                priority_ids.update(payments)
                for edge in evidence.edges:
                    if edge.source in payments and edge.type in {"SETTLES", "FROM_ACCOUNT", "TO_ACCOUNT"}:
                        priority_ids.add(edge.target)
                priority_ids.update(edge.target for edge in evidence.edges
                                    if edge.type == "DOCUMENTED_BY" and edge.source in priority_ids)
            if not priority_ids and evidence.edges:
                for edge in evidence.edges:
                    if len(priority_ids) >= 12:
                        break
                    priority_ids.add(edge.source)
                    priority_ids.add(edge.target)
            nodes = sorted(
                evidence.nodes,
                key=lambda node: (node.id not in priority_ids, -float(gnn_scores.get(node.id, 0.0))),
            )[:15]
            node_ids = {node.id for node in nodes}
            edges = sorted(
                [edge for edge in evidence.edges if edge.source in node_ids and edge.target in node_ids],
                key=lambda edge: (edge.source not in priority_ids or edge.target not in priority_ids),
            )
            bounded_evidence = evidence.model_copy(update={"nodes": nodes, "edges": edges[:16]})
            candidates = _resolve_ollama_candidates()
            last_exc: Exception | None = None
            for idx, model_name in enumerate(candidates):
                try:
                    reasoner = OllamaLocalReasoner(
                        model=model_name,
                        timeout_seconds=self.timeout_seconds,
                        max_attempts=2,
                    )
                    return reasoner.reason(
                        finding,
                        bounded_evidence,
                        gnn_audit=gnn_audit,
                        risk_ensemble=risk_ensemble,
                    )
                except Exception as exc:
                    last_exc = exc
                    cause = exc.__cause__
                    is_404 = isinstance(cause, HTTPError) and cause.code == 404
                    if is_404 and idx + 1 < len(candidates):
                        continue
                    break
            if last_exc is not None:
                raise last_exc
        except Exception as exc:
            logger.info("Local Ollama reasoner skipped (%s), using specialized evidence synthesis", type(exc).__name__)
        return _synthesize_local_reasoning(finding, evidence)


def _coerce_evidence_context(evidence: Any, fallback_finding_id: str = "WEB_COPILOT") -> EvidenceContext:
    if isinstance(evidence, EvidenceContext):
        return evidence
    if isinstance(evidence, dict):
        payload = _strip_forbidden_keys(evidence)
        if "finding_id" not in payload:
            payload = {**payload, "finding_id": fallback_finding_id}
        try:
            return EvidenceContext.model_validate(payload)
        except Exception:
            pass
    return EvidenceContext(finding_id=fallback_finding_id)


def _call_ollama_web_chat(
    question: str,
    live_web_state: dict[str, Any],
    chat_history: list[dict[str, str]] | None = None,
    *,
    timeout_seconds: float | None = None,
    legal_rag_context: str = "",
) -> tuple[str, str] | None:
    resolved_url = os.getenv("GRAPHAI_OLLAMA_URL", DEFAULT_OLLAMA_URL)
    _assert_loopback_ollama_url(resolved_url)
    candidates = _resolve_ollama_candidates()
    effective_timeout = (
        _env_float("GRAPHAI_OLLAMA_TIMEOUT", 70.0, 5.0, 300.0)
        if timeout_seconds is None
        else float(timeout_seconds)
    )
    history_turns = _env_int("GRAPHAI_OLLAMA_CHAT_HISTORY_TURNS", 12, 0, 40)
    history_slice = (chat_history or [])[-history_turns:] if history_turns > 0 else []

    clean_state = _strip_forbidden_keys(live_web_state)
    trimmed_history: list[dict[str, str]] = []
    for turn in history_slice:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role") or "user").strip().lower()
        if role not in {"user", "assistant"}:
            continue
        content = str(turn.get("content") or "").strip()[:500]
        if content:
            trimmed_history.append({"role": role, "content": content})

    system_prompt = (
        "[MODE: WEB_CHAT]\n"
        "Bạn là Trợ lý phân tích GraphAI trên giao diện Web kiểm toán hóa đơn và dòng tiền. "
        "Hãy trả lời tự nhiên, ngắn gọn, rõ ràng bằng tiếng Việt (văn bản thuần, KHÔNG xuất JSON thô, KHÔNG xuất thẻ <think>).\n"
        "QUY TẮC BÁM SÁT DỮ LIỆU BẮT BUỘC:\n"
        "1. CHỈ sử dụng các con số, trạng thái Neo4j, tên bộ dữ liệu (graph_inventory), mã số thuế (MST), mã hóa đơn, điểm rủi ro và điểm GraphRiskGNN có thật trong LIVE_WEB_STATE cùng WEB_UI_GUIDE.\n"
        "2. Nếu neo4j_connected=false, nodes=0, chưa chọn cảnh báo hoặc thực thể người dùng hỏi không có trong LIVE_WEB_STATE, PHẢI nói trung thực tình trạng đó; TUYỆT ĐỐI KHÔNG tự bịa số liệu, không bịa MST hay tên công ty.\n"
        "3. Luôn phân biệt rõ: điểm ChiefRiskAgent/Rule Engine là kết quả sàng lọc tất định chính thức, điểm GraphRiskGNN là tín hiệu đồ thị nơ-ron bổ trợ, và mọi kết quả đều là tín hiệu sàng lọc phục vụ kiểm tra chứng từ gốc chứ không phải kết luận kết tội gian lận.\n"
        "4. Với câu hỏi kiến thức nghiệp vụ hoặc quy định pháp lý tổng quát (như căn cứ Nghị định 123/2020/NĐ-CP, Thông tư 78/2021/TT-BTC, dấu hiệu nhận diện quy tắc R001–R008, cú pháp Logical DSL): HÃY giải thích đầy đủ, rõ ràng ở mức nguyên lý và quy định trước, rồi tách riêng 1 câu ngắn nêu rõ trạng thái dữ liệu đang mở trong LIVE_WEB_STATE (ví dụ monitored_invoices=0); không né tránh trả lời kiến thức chung.\n"
        "5. Khi có LEGAL_RAG_CONTEXT: CHỈ trích dẫn số Điều, số Nghị định/Thông tư/Luật xuất hiện trong LEGAL_RAG_CONTEXT. Nếu LEGAL_RAG_CONTEXT ghi nhận điều khoản người dùng hỏi vượt quá số điều thực tế hoặc không có trong kho pháp lý, PHẢI nói trung thực giới hạn đó và TUYỆT ĐỐI KHÔNG tự bịa số điều hay số văn bản mới."
    )
    legal_block = f"LEGAL_RAG_CONTEXT:\n{legal_rag_context.strip()}\n\n" if legal_rag_context.strip() else ""
    user_prompt = (
        f"{_WEB_UI_CAPABILITY_GUIDE_VI}\n\n"
        f"LIVE_WEB_STATE = {json.dumps(clean_state, ensure_ascii=False)}\n"
        f"CHAT_HISTORY = {json.dumps(trimmed_history, ensure_ascii=False)}\n"
        f"{legal_block}"
        f"CÂU HỎI NGƯỜI DÙNG: {question.strip()}\n"
        "Trả lời trực tiếp bằng tiếng Việt tự nhiên, trung thực với LIVE_WEB_STATE:"
    )

    from Tang_3_Multi_Agent.local_reasoner import build_ollama_headers

    for idx, model_name in enumerate(candidates):
        base_payload = {
            "model": model_name,
            "system": system_prompt,
            "stream": False,
            "think": False,
            "options": {
                "temperature": _env_float("GRAPHAI_OLLAMA_TEMPERATURE", 0.25, 0.0, 2.0),
                "top_p": _env_float("GRAPHAI_OLLAMA_TOP_P", 0.8, 0.1, 1.0),
                "presence_penalty": _env_float("GRAPHAI_OLLAMA_PRESENCE_PENALTY", 0.5, 0.0, 2.0),
                "num_predict": _env_int("GRAPHAI_OLLAMA_NUM_PREDICT", 768, 64, 2048),
            },
        }
        active_prompt = user_prompt
        for attempt in range(2):
            body = json.dumps({**base_payload, "prompt": active_prompt}, ensure_ascii=False).encode("utf-8")
            req = UrlRequest(resolved_url, data=body, headers=build_ollama_headers(), method="POST")
            try:
                with urlopen(req, timeout=effective_timeout) as resp:
                    envelope = json.loads(resp.read().decode("utf-8"))
            except HTTPError as exc:
                if exc.code == 404 and idx + 1 < len(candidates):
                    break
                raise
            raw_text = envelope.get("response")
            if isinstance(raw_text, str):
                cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
                if cleaned:
                    if _CJK_RE.search(cleaned):
                        if attempt == 0:
                            active_prompt = (
                                user_prompt
                                + "\n[NHẮC SỬA CJK] Phản hồi trước bị lẫn ký tự tiếng Trung/CJK. "
                                "Hãy viết lại HOÀN TOÀN bằng tiếng Việt thuần, tuyệt đối không dùng chữ Hán."
                            )
                            continue
                        cleaned = re.sub(r"\s{2,}", " ", _CJK_RE.sub("", cleaned)).strip()
                    if cleaned:
                        return cleaned, model_name
    return None


def _build_deterministic_web_chat_fallback(
    question: str,
    finding: dict[str, Any],
    ctx_obj: EvidenceContext,
    assessment: dict[str, Any],
    live_web_state: dict[str, Any],
    *,
    legal_hits: list[dict[str, Any]] | None = None,
    legal_query_warnings: list[dict[str, Any]] | None = None,
) -> tuple[str, list[str], list[str], list[str]]:
    q_lower = question.strip().lower()
    companies = list(finding.get("companies") or [])
    has_finding = bool(finding.get("finding_id"))
    finding_id = finding.get("finding_id")
    rule_id = finding.get("rule_id") or "R001"
    risk_score = float(assessment.get("risk_score", finding.get("risk_score", 0.0)) or 0.0)

    counts = live_web_state.get("counts") or {}
    neo4j_ok = bool(live_web_state.get("neo4j_connected"))
    nodes_cnt = counts.get("nodes")
    edges_cnt = counts.get("edges")
    invoices_cnt = counts.get("monitored_invoices")
    findings_cnt = counts.get("detected_findings", 0)
    tickets_cnt = counts.get("governance_tickets", 0)
    client_ctx = live_web_state.get("client_web_context") or {}
    active_tab_label = client_ctx.get("active_tab_label") or client_ctx.get("active_tab") or "1. Hóa đơn & Nạp tệp"
    ds_preview = client_ctx.get("dataset_preview_summary")
    gnn_sum = live_web_state.get("gnn_audit_summary") or {}
    ens_sum = live_web_state.get("risk_ensemble_summary") or {}
    sub_nodes = len(ctx_obj.nodes)
    sub_edges = len(ctx_obj.edges)

    neo4j_line = (
        f"Neo4j trực tuyến ({nodes_cnt if nodes_cnt is not None else 0} nút, "
        f"{edges_cnt if edges_cnt is not None else 0} cạnh, "
        f"{invoices_cnt if invoices_cnt is not None else 0} hóa đơn giám sát)"
        if neo4j_ok
        else "Neo4j hiện chưa kết nối (giao diện đang hiển thị từ bản lưu cục bộ, không tự sinh số liệu giả)"
    )

    # 1. Web UI usage / upload / tab / visualization how-to questions
    if any(k in q_lower for k in (
        "hướng dẫn", "cách dùng", "cách sử dụng", "cách nạp", "làm sao", "ở đâu",
        "tải lên", "upload", "csv", "parquet", "zip",
        "gộp cạnh", "phân tầng", "5 tầng", "5 cột", "rbac", "phân quyền",
    )):
        top_findings = live_web_state.get("top_findings_overview") or []
        top_note = (
            f" Cảnh báo nổi bật: {', '.join(str(f.get('finding_id')) for f in top_findings[:3])}."
            if top_findings
            else ""
        )
        ds_note = (
            f" Tệp đang xem trước trên màn hình: {ds_preview.get('filename')} "
            f"({ds_preview.get('dataset_kind_label_vi') or ds_preview.get('dataset_kind')}, "
            f"{len(ds_preview.get('headers') or [])} cột)."
            if isinstance(ds_preview, dict) and ds_preview.get("filename")
            else ""
        )
        answer = (
            f"[Đối chiếu trực tiếp trạng thái Web] Bạn đang mở phân hệ '{active_tab_label}'. "
            f"Trạng thái dữ liệu hiện tại: {neo4j_line}; {findings_cnt} cảnh báo rủi ro và {tickets_cnt} ticket quản trị.{top_note}{ds_note}\n"
            f"{_WEB_UI_CAPABILITY_GUIDE_VI}"
        )
        legal = [
            "Nghị định 123/2020/NĐ-CP & Thông tư 78/2021/TT-BTC (Chuẩn dữ liệu hóa đơn điện tử XML)",
            "Quy tắc an toàn GraphAI: kiểm chứng tên cột thật [MODE: SCHEMA_MAP], không gửi chứng từ ra API ngoài.",
        ]
        actions = [
            "Tại Bước 1, chọn 'Tập dữ liệu CSV · ZIP · Parquet' rồi bấm Phân tích & xem trước để kiểm tra ánh xạ cột trước khi MERGE vào Neo4j.",
            "Tại Bước 3, dùng nút Bố cục: Phân tầng và Gộp cạnh: Bật để đọc luồng giao dịch từ Định danh -> Bên bán -> Hóa đơn -> Bên mua -> Dòng tiền.",
        ]
        return answer, legal, companies, actions

    # 2. GraphRiskGNN / Dual-model questions
    if any(k in q_lower for k in ("finhrm", "gnn", "qwen", "2 mô hình", "hai mô hình", "mô hình nơ-ron", "δrisk", "delta risk")):
        gnn_status_txt = (
            f"GraphRiskGNN đang hoạt động (max_gnn_risk = {float(gnn_sum.get('max_gnn_risk', 0.0)):.1f}/100, "
            f"vết giải trình G×I: {', '.join(str(x) for x in (gnn_sum.get('top_explanation_path') or [])[:5]) or 'chưa có cạnh'})"
            if gnn_sum.get("model_status") == "loaded"
            else "GraphRiskGNN hiện ở trạng thái 'unavailable' (chưa nạp checkpoint hoặc cụm đồ thị đang rỗng 0 nút)"
        )
        ens_status_txt = (
            f"Hybrid Risk Ensemble (LightGBM+XGBoost+GraphRiskGNN): max_risk = {float(ens_sum.get('max_risk_score', 0.0)):.1f}/100 "
            f"(DN={float(ens_sum.get('max_company_risk', 0.0)):.1f}, HĐ={float(ens_sum.get('max_invoice_risk', 0.0)):.1f})"
            if ens_sum.get("model_status") == "loaded"
            else "Hybrid Risk Ensemble chưa nạp mô hình"
        )
        answer = (
            f"Hệ thống GraphAI vận hành kiến trúc kết hợp đa mô hình cùng Rule Engine tất định:\n"
            f"1. ChiefRiskAgent & 8 quy tắc R001–R008: giữ vai trò chấm điểm định lượng chính thức.\n"
            f"2. GraphRiskGNN (151K tham số, RelationalNBFNet + RelationalRiskEncoder + Reichenbach): chấm điểm rủi ro tô-pô nơ-ron và trích xuất đường dẫn G×I ({gnn_status_txt}).\n"
            f"3. {ens_status_txt}: chuẩn hóa điểm xác suất rủi ro Doanh nghiệp & Hóa đơn kèm giải trình TreeSHAP.\n"
            f"4. Qwen3.8-27B ({_resolve_ollama_candidates()[0]}, tự động dự phòng theo chuỗi Ollama cấu hình): đảm nhận ánh xạ bảng đã che PII sang KG [SCHEMA_MAP], trích xuất đồ thị tri thức [KG_EXTRACT], dịch NL2DSL, giải trình kiểm toán [AUDIT_JSON] và hỏi đáp trực tiếp trên Web [WEB_CHAT].\n"
            f"Trạng thái hiện tại: {neo4j_line}; subgraph đang nạp {sub_nodes} nút và {sub_edges} cạnh."
        )
        legal = ["Kết quả của Rule Engine, GNN đa quan hệ và Qwen đều được gắn nhãn nguồn dữ liệu rõ ràng (tín hiệu sàng lọc, không thay thế chứng từ gốc)."]
        actions = [
            "Mở Bước 4 (Thẩm định tác tử) và bấm Chạy thẩm định để xem đồng thời điểm CRO, điểm GNN và độ nhạy phản thực tế ΔRisk.",
            "Bấm nút 'Tô sáng đường dẫn GNN' để đối chiếu trực quan đường dẫn G×I trên đồ thị 5 tầng.",
        ]
        return answer, legal, companies, actions

    # 3. Open legal questions grounded by Legal RAG (even when no finding is selected)
    is_status_or_count_q = any(k in q_lower for k in ("bao nhiêu", "tổng quan", "tóm tắt", "trạng thái", "trên web", "hiện có", "dữ liệu nào"))
    if (legal_hits or legal_query_warnings) and should_retrieve_legal(question, rule_id=finding.get("rule_id")) and not is_status_or_count_q:
        bullets: list[str] = []
        rag_legal: list[str] = []
        for warn in (legal_query_warnings or []):
            bullets.append(f"- Lưu ý hiệu lực: {warn['message_vi']}")
        for idx_h, hit in enumerate((legal_hits or [])[:3], 1):
            excerpt = str(hit.get("summary_vi") or hit.get("text") or "").strip()
            bullets.append(f"{idx_h}. {hit['article']} {hit['law_name']} ({hit.get('title', '')}): {excerpt}")
            rag_legal.append(f"{hit['article']} {hit['law_name']} — {hit.get('title', '')}")
        finding_note = (
            f" Hồ sơ đang chọn: {finding_id} ({rule_id}, điểm {risk_score:.1f}/100)."
            if has_finding
            else ""
        )
        answer = (
            f"Căn cứ pháp lý đối chiếu từ kho quy chuẩn GraphAI:\n"
            + "\n".join(bullets)
            + f"\n\nTrạng thái dữ liệu Web hiện tại: {neo4j_line}; {findings_cnt} cảnh báo rủi ro.{finding_note} "
            f"(Kết quả sàng lọc phục vụ đối chiếu chứng từ gốc, không thay thế quyết định của cơ quan có thẩm quyền.)"
        )
        actions = [
            "Đối chiếu trực tiếp văn bản quy phạm pháp luật gốc và hồ sơ chứng từ thực tế (hợp đồng, vận chuyển, sao kê ngân hàng).",
            "Nếu đang mở hồ sơ cảnh báo ở Bước 2–4, dùng bộ lọc đồ thị 5 tầng để kiểm tra chứng từ liên quan.",
        ]
        return answer, (rag_legal or ["Tra cứu từ kho pháp lý nội bộ GraphAI (Tier A/B)"]), companies, actions

    # 4. Live status / counts / overview OR no finding selected
    if not has_finding or is_status_or_count_q:
        top_findings = live_web_state.get("top_findings_overview") or []
        top_preview = (
            "; ".join(
                f"{f.get('finding_id')} ({f.get('rule_id')}, điểm {float(f.get('risk_score', 0)):.1f})"
                for f in top_findings[:3]
            )
            if top_findings
            else "Hiện chưa có cảnh báo nào được lưu"
        )
        graph_inv = live_web_state.get("graph_inventory") or {}
        inv_datasets = graph_inv.get("ingested_datasets") or []
        inv_labels = graph_inv.get("node_labels") or {}
        ds_items = [
            f"{d.get('dataset_tag')} ({int(d.get('companies', 0)):,} DN)"
            for d in inv_datasets[:5]
        ]
        label_items = [
            f"{k}={int(v):,}"
            for k, v in list(inv_labels.items())[:6]
        ]
        dataset_note = (
            f" Bộ dữ liệu đang nạp trong Neo4j: {', '.join(ds_items)}."
            if ds_items
            else ""
        )
        labels_note = (
            f" Phân bố thực thể: {', '.join(label_items)}."
            if label_items
            else ""
        )
        empty_graph_note = (
            " Đồ thị Neo4j hiện có 0 nút nên hệ thống không suy diễn hay tạo bất kỳ MST/hóa đơn giả định nào."
            if (neo4j_ok and nodes_cnt == 0) or (not neo4j_ok and sub_nodes == 0)
            else f" Cụm bằng chứng đang mở có {sub_nodes} thực thể và {sub_edges} quan hệ."
        )
        selected_note = (
            f" Hồ sơ đang chọn: {finding_id} ({rule_id}, điểm {risk_score:.1f}/100, MST liên quan: {', '.join(companies[:4]) or 'chưa ghi nhận'})."
            if has_finding
            else " Hiện bạn chưa chọn hồ sơ cảnh báo cụ thể nào."
        )
        answer = (
            f"[Tổng hợp dữ liệu trực tiếp trên Web] {neo4j_line}.{dataset_note}{labels_note}{empty_graph_note} "
            f"Hệ thống đang ghi nhận {findings_cnt} cảnh báo rủi ro ({top_preview}) và {tickets_cnt} ticket phê duyệt.{selected_note}"
        )
        legal = ["Báo cáo trung thực theo trạng thái thực tế của Neo4j và bộ nhớ đệm cục bộ (Data Safety Contract)."]
        actions = [
            "Chọn một cảnh báo ở Bước 2 (Cảnh báo rủi ro) nếu muốn phân tích sâu một chuỗi doanh nghiệp cụ thể.",
            "Hoặc nạp tệp CSV/ZIP/XML mới ở Bước 1 khi cần bổ sung dữ liệu thật vào Neo4j.",
        ]
        return answer, legal, companies, actions

    # 4. Specific finding domain questions (grounded in real finding fields)
    comp_text = ", ".join(companies[:4]) if companies else "các đơn vị trong hồ sơ (chưa có danh sách MST chi tiết)"
    gnn_note = (
        f" Điểm sàng lọc bổ trợ GNN trên cụm {sub_nodes} nút: {float(gnn_sum.get('max_gnn_risk', 0.0)):.1f}/100."
        if gnn_sum.get("model_status") == "loaded"
        else ""
    )
    if any(k in q_lower for k in ("lòng vòng", "xoay vòng", "chu kỳ", "thủ đoạn", "chu trình")):
        answer = (
            f"Theo phân tích tô-pô của hồ sơ {finding_id} ({rule_id}, điểm sàng lọc {risk_score:.1f}/100, subgraph {sub_nodes} nút / {sub_edges} cạnh):{gnn_note} "
            f"Các doanh nghiệp liên đới ({comp_text}) có dấu hiệu luân chuyển chứng từ hóa đơn khép kín hoặc đối ứng bất thường với dòng tiền thanh toán. "
            f"Đây là tín hiệu sàng lọc rủi ro để kiểm toán viên đối chiếu chứng từ gốc, hợp đồng, biên bản giao nhận kho vận và sao kê ngân hàng."
        )
        legal = [
            "Điều 9, Điều 16 Nghị định 123/2020/NĐ-CP (Các trường hợp ngừng sử dụng hóa đơn điện tử)",
            "Thông tư 78/2021/TT-BTC (Hướng dẫn Luật Quản lý thuế và Nghị định 123)",
            "Khoản 1 Điều 200 Bộ luật Hình sự 2015 (sửa đổi 2017) — chỉ xem xét khi cơ quan có thẩm quyền xác minh hành vi trốn thuế.",
        ]
        actions = [
            "Đối chiếu sao kê tài khoản ngân hàng tương ứng với các mã hóa đơn trong cụm đồ thị.",
            "Kiểm tra biên bản giao nhận hàng hóa, phiếu xuất kho và hợp đồng kinh tế tại đơn vị.",
            "Tạo Ticket giám sát ở Bước 5 để lưu vết phê duyệt kiểm toán.",
        ]
    elif any(k in q_lower for k in ("pháp lý", "nghị định", "thông tư", "luật", "căn cứ", "ngừng sử dụng", "phong tỏa")):
        answer = (
            f"Hồ sơ {finding_id} ({rule_id}) hiện có điểm sàng lọc {risk_score:.1f}/100 đối với {comp_text}.{gnn_note} "
            f"Căn cứ pháp lý để rà soát và áp dụng biện pháp kiểm soát hóa đơn điện tử gồm:\n"
            f"1. Điều 16 Nghị định 123/2020/NĐ-CP: Rà soát người nộp thuế thuộc diện dấu hiệu rủi ro cao về thuế.\n"
            f"2. Thông tư 78/2021/TT-BTC & quy định quản lý rủi ro hóa đơn điện tử: Đối chiếu dữ liệu hóa đơn với tờ khai thuế GTGT.\n"
            f"3. Điều 107, Điều 112 Luật Quản lý thuế số 38/2019/QH14: Kiểm tra hồ sơ thuế và xác minh thực tế giao dịch."
        )
        legal = [
            "Nghị định 123/2020/NĐ-CP (Điều 16)",
            "Thông tư 78/2021/TT-BTC",
            "Luật Quản lý thuế số 38/2019/QH14 (Điều 107, Điều 112)",
        ]
        actions = [
            "Rà soát hồ sơ kê khai thuế GTGT và tình trạng hoạt động MST tại cơ quan thuế.",
            "Yêu cầu giải trình kèm chứng từ vận chuyển, kho bãi và thanh toán qua ngân hàng.",
        ]
    elif any(k in q_lower for k in ("ma", "bỏ trốn", "vỏ bọc", "bỏ địa chỉ", "shell", "không hoạt động")):
        answer = (
            f"Đối với hồ sơ {finding_id} ({rule_id}, điểm {risk_score:.1f}/100, đơn vị liên quan: {comp_text}, subgraph {sub_nodes} nút):{gnn_note} "
            f"Các chỉ báo sàng lọc doanh nghiệp vỏ bọc trên đồ thị gồm: trùng lặp địa chỉ đăng ký kinh doanh với nhiều pháp nhân, "
            f"dùng chung người đại diện pháp luật hoặc tài khoản ngân hàng và doanh số hóa đơn chênh lệch lớn so với quy mô hoạt động. "
            f"Cần xác minh thực địa và tình trạng pháp lý trước khi kết luận."
        )
        legal = [
            "Điều 29 Luật Doanh nghiệp 2020 (Nghĩa vụ của người đại diện pháp luật)",
            "Nghị định 123/2020/NĐ-CP (Xử lý đối với người nộp thuế không hoạt động tại địa chỉ đã đăng ký)",
        ]
        actions = [
            "Kiểm tra trạng thái hoạt động của MST trên hệ thống đăng ký kinh doanh / cơ quan thuế.",
            "Mở Bước 3 (Đồ thị tri thức) bật 'Liên kết gián tiếp: Bật' để kiểm tra các cạnh đồng sở hữu địa chỉ, giám đốc và tài khoản NH.",
        ]
    else:
        expl = str(finding.get("explanation") or "Phát hiện tín hiệu bất thường từ bộ quy tắc đồ thị.")
        answer = (
            f"Phân tích hồ sơ {finding_id} ({rule_id}): Điểm sàng lọc hiện tại là {risk_score:.1f}/100, "
            f"liên quan đến {len(companies)} doanh nghiệp ({comp_text}), cụm bằng chứng hiện có {sub_nodes} nút và {sub_edges} cạnh.{gnn_note} "
            f"Tóm tắt cảnh báo: {expl}"
        )
        legal = [
            "Nghị định 123/2020/NĐ-CP",
            "Thông tư 78/2021/TT-BTC",
            "Luật Quản lý thuế số 38/2019/QH14",
        ]
        actions = [
            "Kiểm tra tính có thực của giao dịch hàng hóa và đối chiếu chứng từ thanh toán ngân hàng.",
            "Chạy thẩm định 4 tác tử ở Bước 4 hoặc tạo Ticket theo dõi ở Bước 5.",
        ]
    return answer, legal, companies, actions


def _handle_copilot_question(
    req_question: str,
    finding: dict[str, Any] | None = None,
    evidence: Any = None,
    assessment: dict[str, Any] | None = None,
    *,
    live_web_state: dict[str, Any] | None = None,
    chat_history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    finding_dict = finding if isinstance(finding, dict) else {}
    assessment_dict = assessment if isinstance(assessment, dict) else {}
    q_stripped = req_question.strip()
    q_lower = q_stripped.lower()
    guardrail_hit = _check_copilot_guardrails(q_stripped)
    if guardrail_hit is not None:
        guard_source, guard_answer = guardrail_hit
        return {
            "finding_id": finding_dict.get("finding_id"),
            "rule_id": finding_dict.get("rule_id"),
            "question": req_question,
            "copilot_answer": guard_answer,
            "answer_source": guard_source,
            "model_used": "guardrail_0token",
            "legal_grounds": [],
            "legal_rag_status": "not_applicable",
            "legal_rag_citations": [],
            "legal_citation_verification": {
                "status": "no_citations",
                "verified_citations": [],
                "unverified_citations": [],
                "invalid_article_citations": [],
                "warning_note_vi": "",
            },
            "cited_entities": [],
            "suggested_next_steps": [
                "Hỏi về số liệu Neo4j đang mở, cảnh báo R001–R008, điểm GNN hoặc tra cứu NĐ 123/2020 · TT 78/2021.",
            ],
            "dsl_result": None,
        }
    companies = list(finding_dict.get("companies") or [])
    rule_id = finding_dict.get("rule_id")
    ctx_obj = _coerce_evidence_context(
        evidence,
        fallback_finding_id=str(finding_dict.get("finding_id") or "WEB_COPILOT"),
    )

    # Route 1: Direct `?` Logical DSL OR concrete Vietnamese graph entity template when EvidenceContext has nodes
    is_conversational_q = any(k in q_lower for k in _CONVERSATIONAL_NON_DSL_KEYWORDS)
    if q_stripped.startswith("?") or (len(ctx_obj.nodes) > 0 and not is_conversational_q):
        from Tang_3_Multi_Agent.nl2dsl import translate_nl_to_dsl
        from Tang_3_Multi_Agent.query_dsl import (
            DSLValidationError,
            compile_to_cypher,
            execute_dsl_on_context,
            parse_dsl,
        )

        nl_res = translate_nl_to_dsl(q_stripped, finding=finding_dict or None, context=ctx_obj, use_ollama=False)
        if nl_res.valid:
            try:
                parsed = parse_dsl(nl_res.dsl)
                compiled = compile_to_cypher(parsed, limit=50)
                matched_nodes = execute_dsl_on_context(parsed, ctx_obj)
                matched_ids = [str(n["node_id"]) for n in matched_nodes]
                preview = ", ".join(matched_ids[:8]) if matched_ids else "Không có thực thể nào khớp trong subgraph hiện tại."
                mode_label = "NL → DSL (Neuro-Symbolic)" if nl_res.source != "direct_dsl" else "Logical Query DSL"
                answer = (
                    f"[{mode_label}] DSL: {nl_res.dsl}\n"
                    f"Thực thể mục tiêu kiểu {compiled.target_label} (biến {parsed.target_var}) — "
                    f"tìm thấy {len(matched_nodes)} kết quả trong Evidence Subgraph: {preview}"
                )
                return {
                    "finding_id": finding_dict.get("finding_id"),
                    "rule_id": rule_id,
                    "question": req_question,
                    "copilot_answer": answer,
                    "answer_source": "nl2dsl_symbolic",
                    "model_used": "GraphAI-NL2DSL",
                    "legal_grounds": ["Truy vấn logic kiểu-an toàn (Read-only Parameterized Cypher)"],
                    "cited_entities": matched_ids or companies,
                    "suggested_next_steps": [
                        "Chỉnh sửa trực tiếp câu DSL bên dưới nếu muốn đổi điều kiện lọc và bấm Thực thi lại.",
                        "Mở tab Đồ thị tri thức để kiểm tra vị trí các nút khớp trên sơ đồ phân tầng.",
                    ],
                    "dsl_result": {
                        "generated_dsl": nl_res.dsl,
                        "translation_source": nl_res.source,
                        "repair_attempts": nl_res.repair_attempts,
                        "linked_entities": nl_res.linked_entities,
                        "compiled_cypher": compiled.cypher,
                        "target_var": parsed.target_var,
                        "target_label": compiled.target_label,
                        "match_count": len(matched_nodes),
                        "matched_node_ids": matched_ids,
                        "matched_nodes": matched_nodes,
                    },
                }
            except DSLValidationError as exc:
                nl_res = nl_res.model_copy(update={"valid": False, "error": str(exc)})

        if q_stripped.startswith("?"):
            return {
                "finding_id": finding_dict.get("finding_id"),
                "rule_id": rule_id,
                "question": req_question,
                "copilot_answer": f"[Logical Query DSL — Lỗi cú pháp/ontology] {nl_res.error}",
                "answer_source": "nl2dsl_symbolic",
                "model_used": "GraphAI-NL2DSL",
                "legal_grounds": ["Kiểm tra lại tên quan hệ theo schema Neo4j (VD: ISSUED, RECEIVED_BY, USES_BANK, REGISTERED_AT, DIRECTS)."],
                "cited_entities": companies,
                "suggested_next_steps": [
                    'Ví dụ hợp lệ: ?C . EXISTS B : USES_BANK(C, B)',
                    'Ví dụ phủ định: ?C . EXISTS I : ISSUED(C, I) AND NOT USES_BANK(C, "1900123456")',
                ],
                "dsl_result": {"generated_dsl": q_stripped, "error": str(nl_res.error)},
            }

    # Prepare LIVE_WEB_STATE snapshot for [MODE: WEB_CHAT] and deterministic fallback
    effective_web_state: dict[str, Any] = dict(live_web_state) if isinstance(live_web_state, dict) else {
        "neo4j_connected": len(ctx_obj.nodes) > 0,
        "counts": {
            "nodes": len(ctx_obj.nodes),
            "edges": len(ctx_obj.edges),
            "monitored_invoices": sum(1 for n in ctx_obj.nodes if "Invoice" in n.labels),
            "detected_findings": 1 if finding_dict.get("finding_id") else 0,
            "governance_tickets": 0,
        },
        "selected_finding": _strip_forbidden_keys({
            k: v for k, v in finding_dict.items() if k != "evidence_context"
        }) if finding_dict else None,
        "subgraph_evidence_summary": {
            "node_count": len(ctx_obj.nodes),
            "edge_count": len(ctx_obj.edges),
            "sample_nodes": [
                {"id": n.id, "labels": n.labels, "label": _node_display_label(n, n.id)}
                for n in ctx_obj.nodes[:12]
            ],
        },
    }

    legal_hits: list[dict[str, Any]] = []
    legal_query_warnings: list[dict[str, Any]] = []
    legal_rag_ctx = ""
    known_law_codes: set[str] | None = None
    rag_status = "not_applicable"
    if should_retrieve_legal(q_stripped, rule_id=rule_id):
        try:
            retriever = get_legal_rag_retriever(include_extended=True)
            legal_hits = retriever.retrieve(q_stripped, rule_id=rule_id, top_k=4)
            legal_query_warnings = detect_out_of_range_query_articles(q_stripped)
            legal_rag_ctx = format_legal_rag_context(legal_hits, query=q_stripped)
            known_law_codes = retriever.known_law_codes
            rag_status = "retrieved" if (legal_hits or legal_query_warnings) else "no_match"
        except Exception as exc:
            logger.warning("Legal RAG retrieval skipped (%s)", type(exc).__name__)
            rag_status = "no_match"

    det_answer, legal, cited_ents, actions = _build_deterministic_web_chat_fallback(
        req_question,
        finding_dict,
        ctx_obj,
        assessment_dict,
        effective_web_state,
        legal_hits=legal_hits,
        legal_query_warnings=legal_query_warnings,
    )
    if legal_hits and rag_status == "retrieved":
        rag_grounds = [f"{h['article']} {h['law_name']} — {h.get('title', '')}".strip(" —") for h in legal_hits[:4]]
        if rag_grounds:
            legal = rag_grounds

    rag_citations_meta = [
        {
            "doc_id": h.get("doc_id"),
            "law_code": h.get("law_code"),
            "law_name": h.get("law_name"),
            "article": h.get("article"),
            "title": h.get("title"),
            "tier": h.get("tier"),
            "score": h.get("score"),
        }
        for h in legal_hits
    ]
    if not cited_ents:
        seen_cited: list[str] = []
        for node in ctx_obj.nodes[:8]:
            val = str(node.properties.get("tax_id") or node.properties.get("invoice_key") or node.id)
            if val and val not in seen_cited:
                seen_cited.append(val)
        client_ctx = effective_web_state.get("client_web_context") or {}
        sub_sum = client_ctx.get("subgraph_summary") or {}
        for cand in (
            (client_ctx.get("selected_entity") or {}).get("tax_id"),
            (client_ctx.get("selected_entity") or {}).get("id"),
            (sub_sum.get("selected_entity") or {}).get("tax_id"),
            (sub_sum.get("selected_entity") or {}).get("id"),
            sub_sum.get("selected_node_id"),
        ):
            if cand and str(cand).strip() and str(cand).strip() not in seen_cited:
                seen_cited.append(str(cand).strip())
        cited_ents = seen_cited[:8]

    # Route 2: Local Ollama [MODE: WEB_CHAT] with automatic model fallback
    try:
        ollama_kwargs: dict[str, Any] = {
            "chat_history": chat_history,
            "timeout_seconds": _env_float("GRAPHAI_OLLAMA_TIMEOUT", 70.0, 5.0, 300.0),
        }
        if legal_rag_ctx:
            ollama_kwargs["legal_rag_context"] = legal_rag_ctx
        ollama_hit = _call_ollama_web_chat(
            q_stripped,
            effective_web_state,
            **ollama_kwargs,
        )
        if ollama_hit is not None:
            live_answer, used_model = ollama_hit
            verification = verify_legal_citations(
                live_answer,
                legal_hits,
                known_law_codes=known_law_codes,
            )
            if verification.get("status") in {"warning_invalid_article", "warning_unverified"} and verification.get("warning_note_vi"):
                live_answer = f"{live_answer}\n\n[Hậu kiểm trích dẫn pháp lý] {verification['warning_note_vi']}"
            return {
                "finding_id": finding_dict.get("finding_id"),
                "rule_id": rule_id,
                "question": req_question,
                "copilot_answer": live_answer,
                "answer_source": "ollama_live",
                "model_used": used_model,
                "legal_grounds": legal,
                "cited_entities": cited_ents,
                "suggested_next_steps": actions,
                "legal_rag_status": rag_status,
                "legal_rag_citations": rag_citations_meta,
                "legal_citation_verification": verification,
            }
    except Exception as exc:
        logger.info("Web Copilot Ollama [WEB_CHAT] unavailable (%s); using grounded deterministic fallback", type(exc).__name__)

    # Route 3: Honest deterministic grounded fallback
    det_verification = verify_legal_citations(
        det_answer,
        legal_hits,
        known_law_codes=known_law_codes,
    )
    return {
        "finding_id": finding_dict.get("finding_id"),
        "rule_id": rule_id,
        "question": req_question,
        "copilot_answer": det_answer,
        "answer_source": "deterministic_fallback",
        "model_used": "deterministic_grounded",
        "legal_grounds": legal,
        "cited_entities": cited_ents,
        "suggested_next_steps": actions,
        "legal_rag_status": rag_status,
        "legal_rag_citations": rag_citations_meta,
        "legal_citation_verification": det_verification,
    }


class InvestigationRequest(BaseModel):
    finding_id: str | None = Field(default=None, max_length=512)
    question: str | None = Field(default=None, max_length=2000)
    web_context: dict[str, Any] | None = None
    chat_history: list[dict[str, str]] | None = None
    action: Literal["investigate", "extract_kg", "commit_working_kg"] = "investigate"
    kg_text: str | None = Field(default=None, max_length=20000)
    source_doc_id: str | None = Field(default=None, max_length=128)
    use_ollama: bool = True
    working_kg: dict[str, Any] | None = None


def _gather_live_copilot_context(
    fid_clean: str,
    web_context: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, EvidenceContext, dict[str, Any], dict[str, Any], dict[str, Any], str]:
    try:
        all_findings = get_findings()
    except HTTPException:
        all_findings = []
    finding = next((item for item in all_findings if item.get("finding_id") == fid_clean), None) if fid_clean else None
    try:
        tickets_count = len(ticket_store.load())
    except Exception:
        tickets_count = 0

    driver = _get_neo4j_driver()
    neo4j_connected = False
    nodes_cnt: int | None = None
    edges_cnt: int | None = None
    invoices_cnt: int | None = None
    ctx_obj: EvidenceContext | None = None
    data_source = "web_state_offline"

    if driver is not None:
        try:
            status_ttl = _env_float("GRAPHAI_STATUS_CACHE_TTL", 60.0, 0.0, 3600.0)
            _refresh_graph_stats_cache(driver, status_ttl)
            neo4j_connected = True
            nodes_cnt = _stats_cache["nodes"]
            edges_cnt = _stats_cache["edges"]
            invoices_cnt = _stats_cache["invoices"]
            data_source = "neo4j"

            seed: dict[str, Any] | None = None
            selected_seed_id: str | None = None
            if finding is not None:
                seed = finding
            elif isinstance(web_context, dict):
                sub_sum = web_context.get("subgraph_summary") if isinstance(web_context.get("subgraph_summary"), dict) else {}
                sel_top = web_context.get("selected_entity") if isinstance(web_context.get("selected_entity"), dict) else {}
                sel_sub = sub_sum.get("selected_entity") if isinstance(sub_sum.get("selected_entity"), dict) else {}
                raw_tax_cands = list(sub_sum.get("sample_tax_ids") or []) if isinstance(sub_sum.get("sample_tax_ids"), list) else []
                for item in (sub_sum.get("sample_nodes") or []):
                    if isinstance(item, dict) and item.get("tax_id"):
                        raw_tax_cands.append(item["tax_id"])
                for sel_obj in (sel_top, sel_sub):
                    if sel_obj.get("tax_id"):
                        raw_tax_cands.append(sel_obj["tax_id"])
                sample_tax_ids = list(dict.fromkeys(str(x).strip() for x in raw_tax_cands if str(x).strip()))[:8]
                if sample_tax_ids:
                    seed = {"finding_id": "WEB_COPILOT", "companies": sample_tax_ids}
                else:
                    raw_sid = (
                        sel_top.get("id")
                        or sel_sub.get("id")
                        or sub_sum.get("selected_node_id")
                    )
                    if isinstance(raw_sid, str) and raw_sid.strip():
                        selected_seed_id = raw_sid.strip()

            if seed is not None and (nodes_cnt is None or nodes_cnt > 0):
                def execute(query, parameters):
                    with driver.session(database=_neo4j_settings()["database"], default_access_mode="READ") as session:
                        return session.execute_read(lambda tx: [dict(row) for row in tx.run(query, parameters)])

                retrieved = _new_evidence_retriever(execute).retrieve(seed)
                if retrieved.query_metadata.get("status") == "ok":
                    ctx_obj = retrieved
            elif selected_seed_id and (nodes_cnt is None or nodes_cnt > 0):
                expanded_ctx, _, _ = _retrieve_expand_context(
                    driver, selected_seed_id, hop_limit=1, offset=0, limit=25, timeout_s=5.0
                )
                if expanded_ctx.nodes:
                    ctx_obj = expanded_ctx
        except Exception as exc:
            logger.warning("Copilot Neo4j context lookup failed: %s", type(exc).__name__)
        finally:
            driver.close()

    if (ctx_obj is None or not ctx_obj.nodes) and finding and isinstance(finding.get("evidence_context"), dict):
        try:
            ctx_obj = EvidenceContext.model_validate(_strip_forbidden_keys(finding["evidence_context"]))
            if data_source != "neo4j":
                data_source = "cached_evidence"
        except Exception:
            pass

    if (ctx_obj is None or not ctx_obj.nodes) and isinstance(web_context, dict):
        raw_ec = web_context.get("evidence_context")
        if isinstance(raw_ec, dict):
            try:
                ctx_obj = EvidenceContext.model_validate(_strip_forbidden_keys(raw_ec))
                if data_source != "neo4j":
                    data_source = "web_context_subgraph"
            except Exception:
                pass

    if ctx_obj is None:
        ctx_obj = EvidenceContext(finding_id=fid_clean or "WEB_COPILOT")

    gnn_audit = _score_context_with_gnn(ctx_obj, finding=finding)
    risk_ensemble = _score_context_with_risk_ensemble(ctx_obj, finding=finding, gnn_result=gnn_audit)
    clean_client_ctx = _strip_forbidden_keys(web_context) if isinstance(web_context, dict) else {}

    live_web_state: dict[str, Any] = {
        "neo4j_connected": neo4j_connected,
        "data_source": data_source,
        "counts": {
            "monitored_invoices": invoices_cnt,
            "nodes": nodes_cnt,
            "edges": edges_cnt,
            "detected_findings": len(all_findings),
            "governance_tickets": tickets_count,
            "rules_active": 8,
        },
        "graph_inventory": {
            "node_labels": dict(_stats_cache.get("labels") or {}),
            "ingested_datasets": list(_stats_cache.get("datasets") or []),
        } if neo4j_connected else {"node_labels": {}, "ingested_datasets": []},
        "selected_finding": _strip_forbidden_keys({
            "finding_id": finding.get("finding_id"),
            "rule_id": finding.get("rule_id"),
            "risk_type": finding.get("risk_type"),
            "risk_score": finding.get("risk_score"),
            "companies": (finding.get("companies") or [])[:10],
            "explanation": finding.get("explanation"),
        }) if finding else None,
        "top_findings_overview": [
            {
                "finding_id": item.get("finding_id"),
                "rule_id": item.get("rule_id"),
                "risk_type": item.get("risk_type"),
                "risk_score": item.get("risk_score"),
                "companies": (item.get("companies") or [])[:4],
            }
            for item in all_findings[:5]
        ],
        "subgraph_evidence_summary": {
            "node_count": len(ctx_obj.nodes),
            "edge_count": len(ctx_obj.edges),
            "sample_nodes": [
                {"id": n.id, "labels": n.labels, "label": _node_display_label(n, n.id)}
                for n in ctx_obj.nodes[:15]
            ],
            "sample_edges": [
                {"id": e.id, "type": e.type, "source": e.source, "target": e.target}
                for e in ctx_obj.edges[:15]
            ],
        },
        "gnn_audit_summary": {
            "model_status": gnn_audit.get("model_status", "unavailable"),
            "max_gnn_risk": gnn_audit.get("max_gnn_risk", 0.0),
            "top_explanation_path": (gnn_audit.get("top_explanation_path") or [])[:8],
        },
        "risk_ensemble_summary": {
            "model_status": risk_ensemble.get("model_status", "unavailable"),
            "max_risk_score": risk_ensemble.get("max_risk_score", 0.0),
            "max_company_risk": risk_ensemble.get("max_company_risk", 0.0),
            "max_invoice_risk": risk_ensemble.get("max_invoice_risk", 0.0),
            "top_risk_factors": (risk_ensemble.get("top_risk_factors") or [])[:5],
        },
        "client_web_context": clean_client_ctx,
    }
    return finding, ctx_obj, gnn_audit, risk_ensemble, live_web_state, data_source


@app.post("/api/workflow/investigate")
def run_agent_investigation(req: InvestigationRequest, request: Request):
    if req.action == "extract_kg":
        raw_text = req.kg_text or ""
        if not raw_text.strip():
            raise HTTPException(status_code=400, detail="'kg_text' must be non-empty for extract_kg action")
        from Tang_3_Multi_Agent.kg_extractor import extract_kg_from_text

        kg_res = extract_kg_from_text(
            raw_text,
            source_doc_id=(req.source_doc_id or "doc_input").strip() or "doc_input",
            use_ollama=bool(req.use_ollama),
        )
        return {"status": "KG_EXTRACTED", "working_kg": kg_res.model_dump(mode="json")}

    if req.action == "commit_working_kg":
        identity = getattr(request.state, "identity", None)
        if identity is not None and identity.role not in {"analyst", "admin"}:
            raise HTTPException(status_code=403, detail="Role does not permit committing working KG")
        if not isinstance(req.working_kg, dict):
            raise HTTPException(status_code=400, detail="'working_kg' object is required")

        from Tang_3_Multi_Agent.kg_extractor import KG_EXTRACT_ALLOWED_RELATIONS

        raw_nodes = req.working_kg.get("nodes") or []
        raw_edges = req.working_kg.get("edges") or []
        node_by_id = {
            str(n.get("id")): n
            for n in raw_nodes
            if isinstance(n, dict) and n.get("id") and n.get("label")
        }
        accepted_edges = [
            e for e in raw_edges
            if isinstance(e, dict)
            and str(e.get("review_status") or "").strip().lower() == "accepted"
            and str(e.get("source")) in node_by_id
            and str(e.get("target")) in node_by_id
            and str(e.get("source")) != str(e.get("target"))
            and str(e.get("type") or "").strip().upper() in KG_EXTRACT_ALLOWED_RELATIONS
        ]
        skipped_unapproved = max(0, len(raw_edges) - len(accepted_edges))
        driver = _get_neo4j_driver()
        if driver is None:
            raise HTTPException(status_code=503, detail="Neo4j unavailable; working KG was not committed")

        try:
            active_node_ids = {str(e["source"]) for e in accepted_edges} | {str(e["target"]) for e in accepted_edges}
            nodes_payload = [
                {
                    "entity_key": f"kg:{nid}",
                    "tax_id": str((node_by_id[nid].get("properties") or {}).get("tax_id") or f"KG-{nid}"),
                    "name": str(node_by_id[nid].get("label"))[:256],
                    "node_type": str(node_by_id[nid].get("type") or "Company"),
                }
                for nid in sorted(active_node_ids)
            ]
            edges_by_type: dict[str, list[dict[str, Any]]] = {}
            for edge in accepted_edges:
                rtype = str(edge["type"]).strip().upper()
                edges_by_type.setdefault(rtype, []).append({
                    "src_tax_id": str((node_by_id[str(edge["source"])].get("properties") or {}).get("tax_id") or f"KG-{edge['source']}"),
                    "tgt_tax_id": str((node_by_id[str(edge["target"])].get("properties") or {}).get("tax_id") or f"KG-{edge['target']}"),
                    "evidence_span": str(edge.get("evidence_span") or "")[:500],
                    "confidence": float(edge.get("confidence", 0.85)),
                    "source_doc_id": str(edge.get("source_doc_id") or "working_kg"),
                })

            db_name = _neo4j_settings()["database"]
            with driver.session(database=db_name) as session:
                if nodes_payload:
                    session.run(
                        """
                        UNWIND $nodes AS n
                        MERGE (c:Company {tax_id: n.tax_id})
                        SET c.name = coalesce(c.name, n.name),
                            c.entity_type_hint = n.node_type,
                            c.data_source = 'working_kg_hitl'
                        """,
                        {"nodes": nodes_payload},
                    )
                for rtype, rels in edges_by_type.items():
                    if rtype not in KG_EXTRACT_ALLOWED_RELATIONS:
                        continue
                    session.run(
                        f"""
                        UNWIND $rels AS r
                        MATCH (a:Company {{tax_id: r.src_tax_id}})
                        MATCH (b:Company {{tax_id: r.tgt_tax_id}})
                        MERGE (a)-[rel:{rtype} {{source_doc_id: r.source_doc_id}}]->(b)
                        SET rel.evidence_span = r.evidence_span,
                            rel.confidence = r.confidence,
                            rel.review_status = 'accepted',
                            rel.data_source = 'working_kg_hitl'
                        """,
                        {"rels": rels},
                    )
            _invalidate_subgraph_cache()
            _stats_cache["time"] = 0.0
            return {
                "status": "WORKING_KG_COMMITTED",
                "nodes_merged": len(nodes_payload),
                "edges_merged": len(accepted_edges),
                "skipped_unapproved": skipped_unapproved,
            }
        finally:
            driver.close()

    fid_clean = (req.finding_id or "").strip()
    q_clean = (req.question or "").strip()

    if not fid_clean and not q_clean:
        raise HTTPException(status_code=422, detail="Either 'finding_id' or 'question' must be non-empty")

    tax_id = _extract_explicit_tax_lookup(q_clean)
    if tax_id is not None:
        result = {"status": "COPILOT_ANSWERED", "answer_source": "registry_lookup"}
        if not re.fullmatch(r"[0-9]{10}(?:-[0-9]{3})?", tax_id):
            return {**result, "copilot_answer": "Nhập mã số thuế gồm 10 chữ số hoặc 10 chữ số, dấu gạch ngang và 3 chữ số."}
        try:
            provider = HttpRegistryProvider.from_environment() or VietQrRegistryProvider()
        except ValueError:
            provider = UnavailableRegistryProvider()
        evidence = provider.lookup(tax_id)
        descriptions = {
            "ACTIVE": "Đang hoạt động",
            "INACTIVE": "Ngừng hoạt động theo nguồn tra cứu",
            "NOT_FOUND": "Nguồn tra cứu không tìm thấy mã số thuế. Cần đối chiếu lại thông tin doanh nghiệp",
            "UNAVAILABLE": "Nguồn tra cứu trực tiếp chưa khả dụng",
            "UNKNOWN": "Nguồn tra cứu chưa xác định trạng thái",
        }
        details = [f"Mã số thuế {tax_id}. {descriptions[evidence.status]}."]
        if evidence.legal_name:
            details.append(f"Tên đăng ký {evidence.legal_name}")
        if evidence.registered_address:
            details.append(f"Địa chỉ đăng ký {evidence.registered_address}")
        if evidence.status != "UNAVAILABLE":
            details.append(f"Nguồn {evidence.source}")
        try:
            gdt_result = lookup_gdt_tax_risk(tax_id, max_notices=5)
        except Exception:
            gdt_result = {"available": False, "matched": False, "notice_count": 0, "notices": []}
        gdt_summary = _format_gdt_risk_summary_vi(gdt_result)
        if gdt_summary:
            details.append(gdt_summary)
        return {
            **result,
            "copilot_answer": "\n\n".join(details),
            "registry_lookup": evidence.model_dump(mode="json"),
            "gdt_tax_risk": gdt_result,
        }

    # Natural Conversational Web Copilot mode (works with or without finding_id / Neo4j)
    if q_clean:
        finding_opt, ctx_obj, gnn_audit, risk_ensemble, live_web_state, data_source = _gather_live_copilot_context(
            fid_clean, req.web_context
        )
        assessment_stub = (
            {"risk_score": float(finding_opt.get("risk_score", 0.0)), "rule_id": finding_opt.get("rule_id")}
            if finding_opt
            else {}
        )
        copilot_result = _handle_copilot_question(
            q_clean,
            finding_opt,
            ctx_obj,
            assessment_stub,
            live_web_state=live_web_state,
            chat_history=req.chat_history,
        )
        return {
            "finding_id": finding_opt.get("finding_id") if finding_opt else (fid_clean or None),
            "rule_id": finding_opt.get("rule_id") if finding_opt else None,
            "status": "COPILOT_ANSWERED",
            "data_source": data_source,
            "gnn_audit": gnn_audit,
            "risk_ensemble": risk_ensemble,
            **copilot_result,
        }

    # Full 4-Agent Audit Assessment mode (preserves exact 404 / 503 contracts)
    finding = next((item for item in get_findings() if item.get("finding_id") == fid_clean), None)
    if finding is None:
        raise HTTPException(status_code=404, detail="Finding not found")
    driver = _get_neo4j_driver()
    if driver is None:
        raise HTTPException(status_code=503, detail="Neo4j unavailable; investigation was not executed")
    try:
        from Tang_3_Multi_Agent.workflow import InvestigationWorkflow

        def execute(query, parameters):
            with driver.session(database=_neo4j_settings()["database"], default_access_mode="READ") as session:
                return session.execute_read(lambda tx: [dict(row) for row in tx.run(query, parameters)])

        retriever = _new_evidence_retriever(execute)
        smart_reasoner = DashboardSmartReasoner()
        workflow = InvestigationWorkflow(
            _repository(driver),
            registry_provider=build_workflow_registry_provider(),
            evidence_retriever=retriever,
            local_reasoner=smart_reasoner,
            enable_hl_loop=True,
            use_fuzzy_tnorm=True,
            gnn_scorer=_score_context_with_gnn,
        )
        state = workflow.run([finding])
        assessment = state["assessments"][0]

        contexts = state.get("evidence_contexts", [])
        ctx_for_gnn: EvidenceContext | None = None
        if contexts:
            ctx_for_gnn = EvidenceContext.model_validate(contexts[0])
        elif isinstance(assessment.get("evidence_context"), dict):
            ctx_for_gnn = EvidenceContext.model_validate(assessment["evidence_context"])

        # Single-pass reuse from InvestigationWorkflow (avoid duplicate inference)
        workflow_gnn = state.get("gnn_audits") or {}
        workflow_ens = state.get("risk_ensembles") or {}
        if fid_clean in workflow_gnn:
            gnn_result = dict(workflow_gnn[fid_clean])
        else:
            gnn_result = _score_context_with_gnn(ctx_for_gnn, finding=finding)
        if fid_clean in workflow_ens:
            risk_ensemble = dict(workflow_ens[fid_clean])
        else:
            risk_ensemble = _score_context_with_risk_ensemble(ctx_for_gnn, finding=finding, gnn_result=gnn_result)
        if gnn_result.get("model_status") == "loaded":
            gnn_result["top_explanation_steps"] = _format_gnn_explanation_steps(
                list(gnn_result.get("top_explanation_path") or []),
                ctx_for_gnn,
            )

        # The workflow also contains unrelated companies from the repository.
        raw_signals = assessment.get("graph_signals", [])
        total_signals = len(raw_signals)
        formatted_signals = []
        if total_signals > 0:
            formatted_signals.append(f"Phát hiện tổng hợp: {total_signals} tín hiệu tô-pô đồ thị liên quan.")
            for sig in raw_signals[:4]:
                sig_type = sig.get("signal_type") or sig.get("type") or "TOPOLOGY"
                target = sig.get("target") or sig.get("company") or sig.get("tax_id") or ""
                desc = sig.get("description") or sig.get("details") or sig.get("message") or ""
                if desc:
                    formatted_signals.append(f"[{sig_type}] {target}: {desc}" if target else f"[{sig_type}] {desc}")
                else:
                    compact = {k: v for k, v in sig.items() if k not in ("raw", "extra")}
                    formatted_signals.append(f"[{sig_type}] {json.dumps(compact, ensure_ascii=False)}")
            if total_signals > 4:
                formatted_signals.append(f"... và {total_signals - 4} liên kết tô-pô phụ trợ khác đã được phân tích.")
        else:
            formatted_signals.append("Chưa có tín hiệu đồ thị cho doanh nghiệp trong hồ sơ.")

        if gnn_result.get("model_status") == "loaded":
            step_labels = [s["label"] for s in (gnn_result.get("top_explanation_steps") or [])[:4]]
            gnn_path_str = " -> ".join(step_labels or [str(x) for x in (gnn_result.get("top_explanation_path") or [])[:4]]) or "Không có"
            formatted_signals.append(
                f"[GNN trên đồ thị thẩm định mở rộng] "
                f"max_gnn_risk={float(gnn_result.get('max_gnn_risk', 0.0)):.1f}/100 "
                f"({float(gnn_result.get('latency_ms', 0.0)):.1f} ms) · Vết G×I: {gnn_path_str}"
            )
        if risk_ensemble.get("model_status") == "loaded":
            bd = risk_ensemble.get("component_breakdown") or {}
            dom_tag = "Hóa đơn" if bd.get("dominant_entity_type") == "invoice" else "Doanh nghiệp"
            formatted_signals.append(
                f"[Hybrid Risk Ensemble (LightGBM + XGBoost + GNN)] "
                f"max_risk={float(risk_ensemble.get('max_risk_score', 0.0)):.1f}/100 "
                f"(Đầu dẫn điểm: {dom_tag} · DN: {float(risk_ensemble.get('max_company_risk', 0.0)):.1f} · "
                f"HĐ: {float(risk_ensemble.get('max_invoice_risk', 0.0)):.1f}) · "
                f"{float(risk_ensemble.get('latency_ms', 0.0)):.1f} ms"
            )

        # Extract AI Draft
        ai_drafts = state.get("ai_drafts", [])
        ai_draft = ai_drafts[0] if ai_drafts else None
        used_fallback_draft = False
        if not ai_draft or ai_draft.get("status") != "ok":
            if ctx_for_gnn is not None:
                fallback_draft = _synthesize_local_reasoning(finding, ctx_for_gnn)
                ai_draft = {"status": "ok", **fallback_draft.model_dump(mode="json")}
                used_fallback_draft = True
        elif "Fallback" in str(ai_draft.get("model", "")):
            used_fallback_draft = True

        derived_links = state.get("derived_links", [])
        hl_cycle_log = state.get("hl_cycle_log", [])
        consistency_reports = state.get("consistency_reports", [])
        consistency_audit = consistency_reports[0] if consistency_reports else None
        faithfulness_reports = state.get("faithfulness_reports", [])
        faithfulness_audit = faithfulness_reports[0] if faithfulness_reports else None
        if used_fallback_draft and ctx_for_gnn is not None and ai_draft:
            from Tang_3_Multi_Agent.models import EvidenceEdge, RiskAssessment
            from Tang_3_Multi_Agent.symbolic_audit import (
                audit_reasoning_consistency,
                evaluate_trace_faithfulness,
            )

            assessment_obj = RiskAssessment.model_validate(assessment)
            draft_payload = {k: v for k, v in ai_draft.items() if k != "status"}
            draft_obj = LocalReasoningDraft.model_validate(draft_payload)
            derived_objs = [
                EvidenceEdge.model_validate({k: v for k, v in item.items() if k != "finding_id"})
                for item in derived_links
            ]
            faith_obj = evaluate_trace_faithfulness(
                finding,
                ctx_for_gnn,
                cited_node_ids=draft_obj.cited_node_ids,
                cited_edge_ids=draft_obj.cited_edge_ids,
            )
            faithfulness_audit = faith_obj.model_dump(mode="json")
            consistency_audit = audit_reasoning_consistency(
                assessment_obj,
                draft_obj,
                ctx_for_gnn,
                derived_links=derived_objs,
                faithfulness_score=faith_obj.faithfulness_score,
            ).model_dump(mode="json")
        reasoning_trace = state.get("reasoning_trace", [])

        model_label = ai_draft.get("model", DEFAULT_OLLAMA_MODEL) if ai_draft else DEFAULT_OLLAMA_MODEL
        host = urlparse(os.getenv("GRAPHAI_OLLAMA_URL", DEFAULT_OLLAMA_URL)).hostname
        source_mode_vi = ("Tổng hợp dự phòng" if used_fallback_draft else
                          "Ollama cục bộ" if host in {"localhost", "127.0.0.1", "::1"} else "Ollama từ xa")
        ai_details = []
        if ai_draft and ai_draft.get("status") == "ok":
            ai_details = [
                f"Nguồn suy luận: {source_mode_vi} ({model_label}) · Độ tin cậy: {int(ai_draft.get('confidence', 0.85)*100)}%",
                f"Bằng chứng trích dẫn: {len(ai_draft.get('cited_node_ids', []))} nodes, {len(ai_draft.get('cited_edge_ids', []))} edges",
                f"Đánh giá hành vi: {ai_draft.get('explanation_vi', '')}",
            ]
        else:
            ai_details = ["Mô hình Local Reasoner: Sẵn sàng ở chế độ suy luận biên bản."]

        inspector_details = [
            f"{item['tax_id']}: {item['status']} ({item['source']})"
            + (f" — {item['legal_name']}" if item.get("legal_name") else "")
            for item in state.get("registry_evidence", [])
        ] or ["Đã đối chiếu cơ sở dữ liệu đăng ký doanh nghiệp."]
        gdt_matches: list[dict[str, Any]] = []
        for tid in sorted({str(c).strip() for c in (finding.get("companies") or []) if c}):
            try:
                gdt_res = lookup_gdt_tax_risk(tid, max_notices=3)
            except Exception:
                continue
            if gdt_res.get("matched"):
                gdt_matches.append(gdt_res)
                latest_n = (gdt_res.get("notices") or [{}])[0]
                extra_flag = ""
                if gdt_res.get("review_against_original_count", 0) > 0:
                    extra_flag = f", {gdt_res['review_against_original_count']} cần đối chiếu gốc"
                inspector_details.append(
                    f"[Công bố lịch sử GDT] {tid}: {gdt_res['notice_count']} lượt tại "
                    f"{', '.join(gdt_res.get('provinces') or []) or 'N/A'} "
                    f"(gần nhất {latest_n.get('notice_date') or '--'} · {latest_n.get('notice_title') or 'N/A'}{extra_flag})"
                )

        steps = [
            {
                "agent": "Compliance Inspector Agent",
                "status": "COMPLETED",
                "details": inspector_details,
            },
            {
                "agent": "Graph Audit Agent (+ GNN)",
                "status": "COMPLETED",
                "details": formatted_signals,
            },
            {
                "agent": ("Chief Risk Officer Agent (Chờ xác minh GNN)" if finding.get("rule_id") == "GNN"
                          else "Chief Risk Officer Agent (Quyết định tất định chính thức)"),
                "status": "COMPLETED",
                "details": [assessment["explanation_vi"]],
            },
            {
                "agent": f"AI Reasoner Agent ({_resolve_ollama_candidates()[0]})",
                "status": "COMPLETED",
                "model": model_label,
                "source_mode": "fallback" if used_fallback_draft else "ollama_live",
                "details": ai_details,
            },
        ]

        top_bottlenecks = (faithfulness_audit or {}).get("top_bottlenecks") or []
        weakest_text = (
            f"Mắt xích nhân quả #1: {top_bottlenecks[0]['label']} (ΔRisk = -{top_bottlenecks[0]['delta_risk']:.1f} điểm)"
            if top_bottlenecks
            else f"Nút thắt trọng yếu: {ai_draft.get('cited_node_ids', ['MST trung tâm'])[0] if ai_draft and ai_draft.get('cited_node_ids') else 'Công ty hạt nhân'}"
        )

        decision_comparison = {
            "deterministic_rule": {
                "title": "Quyết Định Tất Định (Rule Engine & ChiefRiskAgent)",
                "decision": assessment["decision"],
                "verdict": {"ESCALATE": "CHUYỂN CẤP", "HOLD": "TẠM GIỮ", "REVIEW": "CẦN THẨM TRA"}[assessment["decision"]],
                "risk_score": f"{assessment['risk_score']:.1f}/100",
                "neuro_symbolic_score": (
                    f"{float(assessment['neuro_symbolic_score']):.1f}/100"
                    if assessment.get("neuro_symbolic_score") is not None
                    else None
                ),
                "basis": f"Quy tắc {finding.get('rule_id', 'R001')} thỏa mãn điều kiện định lượng theo chuẩn sàng lọc GraphAI.",
                "legal_weight": "Kết quả định lượng chính thức phục vụ lập hồ sơ kiểm tra chứng từ gốc.",
            },
            "local_ai_reasoner": {
                "title": source_mode_vi if used_fallback_draft else f"{model_label} · {source_mode_vi}",
                "recommendation": ai_draft.get("decision", "ESCALATE") if ai_draft else "ESCALATE",
                "confidence": f"{int((ai_draft.get('confidence', 0.88) if ai_draft else 0.88)*100)}%",
                "behavioral_motive": ai_draft.get("explanation_vi", "") if ai_draft else "Chưa có giải trình.",
                "weakest_link": weakest_text,
                "source_mode": "fallback" if used_fallback_draft else "ollama_live",
                "role": "Trợ lý giải trình và trích dẫn bằng chứng đồ thị; không thay thế kết luận của ChiefRiskAgent.",
            },
            "finhrm_gnn": {
                "title": "Kiểm Toán Đồ Thị Nơ-ron (GNN đa quan hệ)",
                "model_status": gnn_result.get("model_status", "unavailable"),
                "max_gnn_risk": (
                    f"{float(gnn_result.get('max_gnn_risk', 0.0)):.1f}/100"
                    if gnn_result.get("model_status") == "loaded"
                    else "Chưa nạp checkpoint"
                ),
                "top_explanation_path": gnn_result.get("top_explanation_path", []),
                "role": "Điểm sàng lọc tô-pô đa quan hệ (GraphRiskGNN + Reichenbach + G×I), độc lập với điểm tất định.",
            },
            "risk_ensemble": {
                "title": "Tổ Hợp Chấm Điểm Rủi Ro (LightGBM + XGBoost + GNN)",
                "model_status": risk_ensemble.get("model_status", "unavailable"),
                "max_risk_score": (
                    f"{float(risk_ensemble.get('max_risk_score', 0.0)):.1f}/100"
                    if risk_ensemble.get("model_status") == "loaded"
                    else "Chưa nạp mô hình"
                ),
                "max_company_risk": f"{float(risk_ensemble.get('max_company_risk', 0.0)):.1f}/100",
                "max_invoice_risk": f"{float(risk_ensemble.get('max_invoice_risk', 0.0)):.1f}/100",
                "component_breakdown": risk_ensemble.get("component_breakdown", {}),
                "top_risk_factors": risk_ensemble.get("top_risk_factors", []),
                "role": "Điểm xác suất hiệu chuẩn (Platt + TreeSHAP) cho Doanh nghiệp & Hóa đơn; chỉ là tín hiệu sàng lọc bổ trợ, không thay thế ChiefRiskAgent.",
            },
        }

        if finding.get("rule_id") == "GNN":
            decision_comparison["deterministic_rule"].update(
                title="Ứng viên GNN độc lập", verdict="CẦN THẨM TRA",
                basis="Đường dẫn giao dịch do GNN đề xuất, chưa có quy tắc xác nhận.",
                legal_weight="Chỉ dùng để sàng lọc và kiểm tra chứng từ.",
            )
        return {
            "finding_id": fid_clean,
            "rule_id": finding.get("rule_id"),
            "priority": finding.get("priority"),
            "priority_rank": finding.get("priority_rank"),
            "priority_gnn": finding.get("priority_gnn"),
            "priority_score": finding.get("priority_score"),
            "final_risk_score": assessment["risk_score"],
            "neuro_symbolic_score": assessment.get("neuro_symbolic_score"),
            "status": "ASSESSED",
            "data_source": "neo4j",
            "steps": steps,
            "executive_summary": assessment["explanation_vi"],
            "assessment": assessment,
            "evidence_context": assessment.get("evidence_context"),
            "ai_draft": ai_draft,
            "gnn_audit": gnn_result,
            "risk_ensemble": risk_ensemble,
            "gdt_tax_risk_matches": gdt_matches,
            "decision_comparison": decision_comparison,
            "derived_links": derived_links,
            "consistency_audit": consistency_audit,
            "faithfulness_audit": faithfulness_audit,
            "hl_cycle_log": hl_cycle_log,
            "reasoning_trace": reasoning_trace,
        }
    except Exception as exc:
        logger.warning("Investigation failed: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Investigation unavailable; no assessment was produced")
    finally:
        driver.close()


# --------------------------------------------------------------------------
# 6. Tier 4: Governance & Alert Tickets
# --------------------------------------------------------------------------
class TicketActionRequest(BaseModel):
    status: str
    actor: str = "CFO"
    note: str = ""


class CreateTicketRequest(BaseModel):
    finding_id: str
    risk_score: float = Field(default=85.0, ge=0, le=100)
    summary: str = "Cảnh báo tự động từ GraphAI"


@app.get("/api/tickets")
def get_tickets():
    return [ticket.model_dump(mode="json") for ticket in ticket_store.load()]


@app.post("/api/tickets/create")
def create_ticket(req: CreateTicketRequest, request: Request):
    identity = request.state.identity
    return ticket_store.create(req.finding_id, req.risk_score, req.summary,
                               actor=identity.actor if identity else "SYSTEM").model_dump(mode="json")


@app.post("/api/tickets/{ticket_id}/action")
def update_ticket_status(ticket_id: str, req: TicketActionRequest, request: Request):
    status_upper = req.status.upper()
    if status_upper not in ("NEW", "APPROVED", "REJECTED", "INVESTIGATING"):
        raise HTTPException(status_code=400, detail="Invalid status")
    try:
        identity = request.state.identity
        updated = ticket_store.transition(ticket_id, status_upper, identity.actor if identity else req.actor, req.note)
        return updated.model_dump(mode="json")
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found")
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


# --------------------------------------------------------------------------
# Static Assets and HTML SPA
# --------------------------------------------------------------------------
class _NoCacheStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


if STATIC_DIR.exists():
    app.mount("/static", _NoCacheStaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file, headers={"Cache-Control": "no-cache"})
    return HTMLResponse(
        "<h1>GraphAI Tier 4 Dashboard</h1><p>Static index.html not yet built.</p>",
        headers={"Cache-Control": "no-cache"},
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("Tang_4_Dashboard.server:app", host="127.0.0.1", port=8000)
