"""Evidence-bound local inference through Ollama's loopback API."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .evidence_retrieval import edge_priority_key, node_priority_key
from .legal_rag import get_legal_rag_retriever
from .models import EvidenceContext, LocalReasoningDraft


PROMPT_VERSION = "graphai-local-reasoner-v2"
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_EXPLANATION_LIMIT = 750
_SENTENCE_END_RE = re.compile(r"[.!?][\s\"”’')\]]*$")
FORBIDDEN_INPUT_KEYS = {"risk_label", "ground_truth", "fraud_label", "cheat_type"}
LOW_SIGNAL_NODE_LABELS = frozenset({
    "InvoiceType", "IssuanceMode", "Sector", "DataSource", "IngestionRun", "InvoiceVersion",
})
LOW_SIGNAL_EDGE_TYPES = frozenset({
    "HAS_INVOICE_TYPE", "ISSUED_VIA", "OPERATES_IN", "CLASSIFIED_IN", "HAS_VERSION", "PRODUCED", "READ_FROM",
})


class LocalReasonerError(RuntimeError):
    pass


class _ModelOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    decision: Literal["REVIEW", "HOLD", "ESCALATE"]
    confidence: float = Field(ge=0, le=1)
    explanation_vi: str = Field(min_length=1, max_length=4000)
    cited_node_ids: list[str] = Field(max_length=80)
    cited_edge_ids: list[str] = Field(max_length=120)
    missing_evidence: list[str] = Field(max_length=50)


def _without_labels(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _without_labels(item)
            for key, item in value.items()
            if key.lower() not in FORBIDDEN_INPUT_KEYS
        }
    if isinstance(value, list):
        return [_without_labels(item) for item in value]
    return value


def _env_float(name: str, default: float, low: float, high: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(low, min(float(raw), high))
    except ValueError:
        return default


def _env_int(name: str, default: int, low: int, high: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(low, min(int(raw), high))
    except ValueError:
        return default


_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def remote_ollama_allowed() -> bool:
    """Return True only when remote HTTPS Ollama inference is explicitly enabled by env."""
    return os.getenv("GRAPHAI_ALLOW_REMOTE_OLLAMA", "").strip().lower() in {"1", "true", "yes", "on"}


def assert_ollama_url_allowed(url: str) -> None:
    """Validate Ollama URL: loopback http/https by default; HTTPS-only remote when explicitly opted in."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").strip().lower()
    if host in _LOOPBACK_HOSTS and parsed.scheme in {"http", "https"}:
        return
    if remote_ollama_allowed():
        if parsed.scheme == "https" and host:
            return
        raise ValueError("Remote Ollama URL must use HTTPS when GRAPHAI_ALLOW_REMOTE_OLLAMA=1")
    raise ValueError("Ollama URL must use a loopback host")


def build_ollama_headers() -> dict[str, str]:
    """Build Ollama HTTP headers with optional Bearer/API-key auth (never logged)."""
    headers = {"Content-Type": "application/json"}
    api_key = os.getenv("GRAPHAI_OLLAMA_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["X-GraphAI-API-Key"] = api_key
    return headers


def _build_neural_signals(
    evidence: EvidenceContext,
    gnn_audit: dict[str, Any] | None,
    risk_ensemble: dict[str, Any] | None,
) -> dict[str, Any]:
    signals: dict[str, Any] = {}
    valid_ids = {n.id for n in evidence.nodes} | {e.id for e in evidence.edges}
    if isinstance(gnn_audit, dict) and gnn_audit.get("model_status") == "loaded":
        path_ids = [
            str(pid)
            for pid in (gnn_audit.get("top_explanation_path") or [])
            if str(pid) in valid_ids
        ][:4]
        signals["max_gnn_risk"] = round(float(gnn_audit.get("max_gnn_risk", 0.0)), 1)
        if path_ids:
            signals["gnn_path_ids"] = path_ids
    if isinstance(risk_ensemble, dict) and risk_ensemble.get("model_status") == "loaded":
        bd = risk_ensemble.get("component_breakdown") or {}
        signals["ensemble_company_risk"] = round(float(risk_ensemble.get("max_company_risk", 0.0)), 1)
        signals["ensemble_invoice_risk"] = round(float(risk_ensemble.get("max_invoice_risk", 0.0)), 1)
        if bd.get("dominant_entity_type"):
            signals["dominant_entity_type"] = str(bd["dominant_entity_type"])
        factors: list[str] = []
        for fac in (risk_ensemble.get("top_risk_factors") or [])[:3]:
            lbl = str(fac.get("label_vi") or fac.get("feature") or "").strip()[:45]
            if not lbl:
                continue
            val = float(fac.get("shap_contribution", 0.0))
            sign = "+" if val >= 0 else ""
            factors.append(f"{lbl} ({sign}{val:.2f})")
        if factors:
            signals["top_shap_factors"] = factors
    return signals


class OllamaLocalReasoner:
    def __init__(self, *, url: str | None = None, model: str | None = None,
                 timeout_seconds: float | None = None, max_attempts: int | None = None):
        self.url = url or os.getenv("GRAPHAI_OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
        self.model = model or os.getenv("GRAPHAI_OLLAMA_MODEL", "qwen2.5:3b")
        self.timeout_seconds = (
            _env_float("GRAPHAI_REASONER_TIMEOUT", 120.0, 5.0, 300.0)
            if timeout_seconds is None
            else float(timeout_seconds)
        )
        self.max_attempts = (
            _env_int("GRAPHAI_REASONER_MAX_ATTEMPTS", 2, 1, 2)
            if max_attempts is None
            else int(max_attempts)
        )
        assert_ollama_url_allowed(self.url)
        if not self.model.strip() or not 1 <= self.max_attempts <= 2:
            raise ValueError("A model is required and max_attempts must be 1 or 2")

    def reason(
        self,
        finding: dict[str, Any],
        evidence: EvidenceContext,
        *,
        gnn_audit: dict[str, Any] | None = None,
        risk_ensemble: dict[str, Any] | None = None,
    ) -> LocalReasoningDraft:
        finding_id = str(finding.get("finding_id") or evidence.finding_id)
        if finding_id != evidence.finding_id:
            raise LocalReasonerError("Finding and evidence IDs do not match")

        gnn_path_ids = {
            str(pid)
            for pid in ((gnn_audit or {}).get("top_explanation_path") or [])
            if pid
        }
        gnn_node_scores = (gnn_audit or {}).get("node_scores") or {}
        path_endpoints: set[str] = set(gnn_path_ids)
        for edge in evidence.edges:
            if edge.id in gnn_path_ids:
                path_endpoints.add(edge.source)
                path_endpoints.add(edge.target)

        sorted_nodes = sorted(
            evidence.nodes,
            key=lambda n: (
                0 if n.id in path_endpoints else 1,
                -float(gnn_node_scores.get(n.id, 0.0)),
                node_priority_key(n),
            ),
        )
        sorted_edges = sorted(
            evidence.edges,
            key=lambda e: (
                0 if (e.id in gnn_path_ids or (e.source in path_endpoints and e.target in path_endpoints)) else 1,
                edge_priority_key(e),
            ),
        )
        bounded = evidence.model_copy(update={
            "nodes": sorted_nodes[:80],
            "edges": sorted_edges[:120],
            "paths": evidence.paths[:80],
        })
        prompt = self._prompt(
            _without_labels(finding),
            bounded,
            compact=True,
            gnn_audit=gnn_audit,
            risk_ensemble=risk_ensemble,
        )
        if len(prompt) > 60_000:
            raise LocalReasonerError("Evidence prompt exceeds the 60000-character limit")

        last_error: Exception | None = None
        started = time.perf_counter()
        active_prompt = prompt
        for attempt in range(self.max_attempts):
            try:
                output = self._request(active_prompt, bounded)
                if _CJK_RE.search(output.explanation_vi):
                    if attempt + 1 < self.max_attempts:
                        active_prompt = (
                            prompt
                            + "\n[NHẮC SỬA CJK] Bản nháp trước bị lẫn ký tự tiếng Trung/CJK. "
                            "Hãy viết lại HOÀN TOÀN bằng tiếng Việt thuần, tuyệt đối không chứa bất kỳ chữ Hán nào."
                        )
                        last_error = LocalReasonerError("Output contained stray CJK characters")
                        continue
                    cleaned_vi = re.sub(r"\s{2,}", " ", _CJK_RE.sub("", output.explanation_vi)).strip()
                    if not cleaned_vi:
                        raise LocalReasonerError("Output contained only stray CJK characters")
                    output = output.model_copy(update={"explanation_vi": cleaned_vi})
                if len(output.explanation_vi) > _EXPLANATION_LIMIT or not _SENTENCE_END_RE.search(output.explanation_vi):
                    raise LocalReasonerError("Incomplete explanation")
                draft = LocalReasoningDraft(
                    finding_id=finding_id,
                    **output.model_dump(),
                    model=self.model,
                    prompt_version=PROMPT_VERSION,
                    latency_ms=round((time.perf_counter() - started) * 1000, 3),
                )
                self._validate_citations(draft, bounded)
                return draft
            except (LocalReasonerError, ValidationError, json.JSONDecodeError) as exc:
                last_error = exc
                active_prompt = prompt + "\nViết giải trình ngắn hơn, tối đa 500 ký tự, và kết thúc trọn câu."
        raise LocalReasonerError(f"Local model returned no valid evidence-bound draft: {type(last_error).__name__}") from last_error

    def _request(self, prompt: str, evidence: EvidenceContext) -> _ModelOutput:
        schema = _ModelOutput.model_json_schema()
        properties = schema["properties"]
        properties["explanation_vi"]["maxLength"] = _EXPLANATION_LIMIT
        properties["missing_evidence"]["maxItems"] = 3
        preferred_nodes = [
            node for node in evidence.nodes
            if not set(node.labels).issubset(LOW_SIGNAL_NODE_LABELS)
        ] or list(evidence.nodes)
        preferred_edges = [
            edge for edge in evidence.edges
            if edge.type not in LOW_SIGNAL_EDGE_TYPES
        ] or list(evidence.edges)
        for field, entities in (("cited_node_ids", preferred_nodes), ("cited_edge_ids", preferred_edges)):
            if entities:
                properties[field]["items"]["enum"] = list(dict.fromkeys(entity.id for entity in entities))
                properties[field]["maxItems"] = 3
            else:
                properties[field]["maxItems"] = 0
        if preferred_nodes:
            properties["cited_node_ids"]["minItems"] = 1
        if preferred_edges:
            properties["cited_edge_ids"]["minItems"] = 1
        if "qwen3" in self.model.lower():
            prompt += "\n/no_think"
        body = json.dumps({
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": schema,
            "think": False,
            "options": {"temperature": 0.2, "seed": 42, "num_predict": 896},
        }, ensure_ascii=False).encode("utf-8")
        request = Request(self.url, data=body, headers=build_ollama_headers(), method="POST")
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                envelope = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            raise LocalReasonerError(f"Ollama unavailable: {type(exc).__name__}") from exc
        if envelope.get("done_reason") == "length":
            raise LocalReasonerError("Ollama reached the generation limit")
        raw = envelope.get("response")
        if not isinstance(raw, str):
            raise LocalReasonerError("Ollama response is missing the JSON text")
        return _ModelOutput.model_validate(json.loads(raw))

    @staticmethod
    def _validate_citations(draft: LocalReasoningDraft, evidence: EvidenceContext) -> None:
        node_ids = {node.id for node in evidence.nodes}
        edge_ids = {edge.id for edge in evidence.edges}
        unknown_nodes = set(draft.cited_node_ids) - node_ids
        unknown_edges = set(draft.cited_edge_ids) - edge_ids
        if unknown_nodes or unknown_edges:
            raise LocalReasonerError(
                f"Model cited unknown evidence IDs: nodes={sorted(unknown_nodes)}, edges={sorted(unknown_edges)}"
            )

    @staticmethod
    def _prompt(
        finding: dict[str, Any],
        evidence: EvidenceContext,
        *,
        compact: bool = False,
        gnn_audit: dict[str, Any] | None = None,
        risk_ensemble: dict[str, Any] | None = None,
    ) -> str:
        prefix = ""
        citation_instruction = ""
        excluded: dict[str, Any] = {}
        if compact:
            audit_facts = finding.get("evidence") or {}
            finding = {key: finding[key] for key in (
                "finding_id", "rule_id", "risk_type", "risk_score", "severity", "explanation"
            ) if key in finding}
            if finding.get("rule_id") == "R008":
                finding["evidence"] = {key: audit_facts[key] for key in (
                    "cycle_length", "total_settled_amount", "payment_flow_confirmed", "account_ownership_verified"
                ) if key in audit_facts}
            excluded = {"paths": True, "query_metadata": True,
                        "nodes": {"__all__": {"source_reference"}}, "edges": {"__all__": {"properties"}}}
            prefix = "[MODE: AUDIT_JSON]\n"
            citation_instruction = (
                "Giải thích trong 2–4 câu; viết hoàn toàn bằng tiếng Việt, không dùng chữ Hán; ưu tiên trích dẫn ID thực thể nghiệp vụ "
                "(Company, Invoice, BankAccount, Person, Address, Payment) và cạnh liên kết trực tiếp "
                "trong evidence_context (không trích dẫn nút danh mục như InvoiceType, Sector). "
            )
        payload_dict: dict[str, Any] = {
            "finding": finding,
            "evidence_context": evidence.model_dump(mode="json", exclude=excluded),
        }
        neural_note = ""
        neural_signals = _build_neural_signals(evidence, gnn_audit, risk_ensemble)
        if neural_signals:
            payload_dict["neural_signals"] = neural_signals
            neural_note = (
                "neural_signals là tín hiệu bổ trợ từ GraphRiskGNN/Ensemble; có thể tham chiếu để làm rõ nguyên nhân "
                "nhưng chỉ trích dẫn ID tồn tại trong evidence_context. "
            )
        rule_id = str(finding.get("rule_id") or "").strip().upper()
        legal_note = ""
        if rule_id == "GNN":
            legal_note = (
                "Ứng viên do GNN sàng lọc từ hóa đơn. Chưa có quy tắc xác nhận. "
                "Chỉ mô tả quan hệ xuất và nhận hóa đơn. Không kết luận đã thanh toán, "
                "dòng tiền khép kín hoặc vi phạm. Đề xuất đối chiếu chứng từ gốc. "
            )
        elif rule_id:
            try:
                risk_type = str(finding.get("risk_type") or "").strip()
                hits = get_legal_rag_retriever(include_extended=False).retrieve(
                    f"{rule_id} {risk_type}".strip(),
                    rule_id=rule_id,
                    top_k=2,
                )
                refs: list[dict[str, str]] = []
                total_len = 0
                for h in hits:
                    item = {
                        "citation": f"{h['article']} {h['law_name']}",
                        "summary": str(h.get("summary_vi") or "")[:160],
                    }
                    item_len = len(item["citation"]) + len(item["summary"])
                    if total_len + item_len > 450 and refs:
                        break
                    refs.append(item)
                    total_len += item_len
                if refs:
                    payload_dict["legal_reference"] = refs
                    legal_note = "Nếu nêu căn cứ pháp lý trong explanation_vi, chỉ dùng điều luật trong legal_reference và không tự bịa số điều. "
            except Exception:
                pass
        payload = json.dumps(payload_dict, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return (
            prefix + "Bạn là trợ lý phân tích rủi ro hóa đơn. Chỉ dùng dữ liệu JSON được cung cấp. "
            "Không tạo Cypher, không suy diễn ID, không trích dẫn ID ngoài evidence_context. "
            "Trả đúng một JSON object gồm decision (REVIEW|HOLD|ESCALATE), confidence (0..1), "
            "explanation_vi, cited_node_ids, cited_edge_ids, missing_evidence. "
            "Viết explanation_vi trong 2–3 câu ngắn, kết thúc trọn câu. "
            + citation_instruction
            + neural_note
            + legal_note +
            "Nếu thiếu bằng chứng, ghi rõ trong missing_evidence.\nINPUT=" + payload
        )
