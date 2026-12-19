"""Tier 1 streaming parser & normalizer for real public datasets (CSV, ZIP, Parquet, XML).

No Neo4j imports: produces strictly validated Pydantic models ready for Tier 2A loader.
Supports UK HMRC Spending, Chicago Payments, UCI Online Retail II, ICIJ Offshore Leaks,
OpenSanctions targets.simple.csv, RVL-CDIP Parquet, Vietnamese e-Invoice XML, and custom CSVs
with optional local Ollama AI column-mapping suggestion.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, Field

from Tang_1_Data_Ingestion.invoice_parser import InvoiceRecord, parse_einvoice_xml
from Tang_1_Data_Ingestion.pdf_parser import parse_einvoice_pdf

FORBIDDEN_LABEL_KEYS = {"risk_label", "ground_truth", "fraud_label", "cheat_type"}
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
DEFAULT_OLLAMA_MODEL = "graphai-qwen3"
FALLBACK_OLLAMA_MODELS: tuple[str, ...] = ("graphai-qwen3", "graphai-qwen2.5", "qwen2.5:3b")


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


def get_ingest_max_rows_cap() -> int:
    """Return configured upper bound on rows normalized per dataset upload."""
    return _env_int("GRAPHAI_INGEST_MAX_ROWS_CAP", 50000, 100, 200000)


def _resolve_ollama_timeout() -> float:
    return _env_float("GRAPHAI_OLLAMA_TIMEOUT", 70.0, 5.0, 300.0)

DatasetKind = Literal[
    "hmrc_uk_spend",
    "chicago_payments",
    "uci_online_retail",
    "icij_offshore_leaks",
    "opensanctions_blacklist",
    "rvl_cdip_parquet",
    "custom_parquet",
    "einvoice_xml",
    "einvoice_pdf",
    "custom_csv",
]


class DatasetMapping(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    seller_name: str | None = None
    seller_tax_id: str | None = None
    seller_address: str | None = None
    buyer_name: str | None = None
    buyer_tax_id: str | None = None
    invoice_number: str | None = None
    issue_date: str | None = None
    total_amount: str | None = None
    currency: str | None = None
    item_description: str | None = None
    quantity: str | None = None
    unit_price: str | None = None
    contract_number: str | None = None
    director_name: str | None = None
    bank_account: str | None = None
    country: str | None = None


class NormalizedCompany(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tax_id: str
    name: str
    address: str | None = None
    director_name: str | None = None
    country: str | None = None
    dataset_tag: str = "real_dataset"


class NormalizedPerson(BaseModel):
    model_config = ConfigDict(extra="forbid")

    uid: str
    name: str
    country: str | None = None


class NormalizedAddress(BaseModel):
    model_config = ConfigDict(extra="forbid")

    address_key: str
    raw_text: str
    normalized_text: str
    tax_id: str
    director_uid: str | None = None
    director_name: str | None = None


class NormalizedDirectsRel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    uid: str
    name: str
    tax_id: str


class NormalizedBankAccount(BaseModel):
    model_config = ConfigDict(extra="forbid")

    account_number: str
    bank_name: str = "EXTERNAL_BANK"
    tax_id: str


class NormalizedInvoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    invoice_key: str
    seller_tax_id: str
    buyer_tax_id: str
    invoice_series: str = "REAL"
    invoice_number: str
    invoice_name: str = "Hóa đơn / Chứng từ giao dịch thực tế"
    issue_date: str = "2026-01-01"
    total_before_tax: float = 0.0
    total_tax: float = 0.0
    total_amount: float = 0.0
    payment_method: str = "TM/CK"
    currency: str = "USD"
    lifecycle_status: str = "VALID"
    transaction_type: str = "REAL_DATASET_RECORD"
    dataset_tag: str = "real_dataset"


class NormalizedInvoiceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    invoice_key: str
    item_key: str
    line_number: int = 1
    item_name: str
    item_code: str | None = None
    unit: str = "UNIT"
    quantity: float = 1.0
    unit_price: float = 0.0
    total_amount: float = 0.0
    tax_rate: str = "0%"


class NormalizedPurchaseOrder(BaseModel):
    model_config = ConfigDict(extra="forbid")

    po_number: str
    seller_tax_id: str
    buyer_tax_id: str
    invoice_key: str
    order_date: str = "2026-01-01"
    currency: str = "USD"
    total_amount: float = 0.0


class NormalizedTransaction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_key: str
    transaction_type: str = "B2B_SETTLEMENT"
    transaction_date: str = "2026-01-01"
    currency: str = "USD"
    total_amount: float = 0.0
    seller_tax_id: str
    buyer_tax_id: str
    invoice_keys: list[str] = Field(default_factory=list)


class NormalizedPayment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_key: str
    payment_id: str
    allocation_id: str
    payment_date: str = "2026-01-01"
    amount: float = 0.0
    allocated_amount: float = 0.0
    currency: str = "USD"
    method: str = "BANK_TRANSFER"
    reference: str | None = None
    from_account_number: str | None = None
    to_account_number: str | None = None


class NormalizedBlacklist(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tax_id: str
    entry_key: str
    status: str = "WATCHLIST"
    source: str = "OpenSanctions"
    effective_date: str = "2026-01-01"
    reason: str = "Listed in external sanctions / PEP dataset"


class NormalizedGraphBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_kind: DatasetKind
    dataset_tag: str
    source_filename: str
    companies: list[NormalizedCompany] = Field(default_factory=list)
    persons: list[NormalizedPerson] = Field(default_factory=list)
    addresses: list[NormalizedAddress] = Field(default_factory=list)
    directs_rels: list[NormalizedDirectsRel] = Field(default_factory=list)
    bank_accounts: list[NormalizedBankAccount] = Field(default_factory=list)
    invoices: list[NormalizedInvoice] = Field(default_factory=list)
    invoice_items: list[NormalizedInvoiceItem] = Field(default_factory=list)
    purchase_orders: list[NormalizedPurchaseOrder] = Field(default_factory=list)
    transactions: list[NormalizedTransaction] = Field(default_factory=list)
    payments: list[NormalizedPayment] = Field(default_factory=list)
    blacklist_entries: list[NormalizedBlacklist] = Field(default_factory=list)
    skipped_rows: int = 0
    warnings: list[str] = Field(default_factory=list)


def _tax_issue(row: dict[str, str], mapping: DatasetMapping) -> tuple[str, str, str] | None:
    if row.get("tax_id_scheme") != "VN":
        return None
    for field, column in (("seller", mapping.seller_tax_id), ("buyer", mapping.buyer_tax_id)):
        value = (row.get(column or "") or "").strip()
        if not value:
            return "missing", field, ""
        if value == "0000000000":
            return "verify", field, value
        if row.get("data_origin") == "SIMULATED" and re.fullmatch(r"VNDEMO-[A-Z0-9]+", value):
            continue
        if not re.fullmatch(r"[0-9]{10}(?:-[0-9]{3})?", value):
            return "invalid", field, value
    return None


def _preview_tax_review(path: Path, mapping: DatasetMapping, keyword: str) -> dict[str, Any] | None:
    counts = dict.fromkeys(("valid", "missing", "invalid", "verify"), 0)
    issues = []
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        for index, raw in enumerate(csv.DictReader(stream), 1):
            row = _sanitize_row(raw)
            if row.get("tax_id_scheme") != "VN":
                continue
            if keyword and keyword not in json.dumps(row, ensure_ascii=False).lower():
                continue
            issue = _tax_issue(row, mapping)
            if issue is None:
                counts["valid"] += 1
                continue
            reason, side, value = issue
            counts[reason] += 1
            if len(issues) < 500:
                issues.append({"row": index, "invoice": row.get(mapping.invoice_number or "", "")[:80],
                               "reason": reason, "side": side, "tax_id": value[:40]})
    return {"counts": counts, "rows": issues} if any(counts.values()) else None


class DatasetPreviewResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str
    dataset_kind: DatasetKind
    dataset_kind_label_vi: str
    headers: list[str] = Field(default_factory=list)
    sample_rows: list[dict[str, str]] = Field(default_factory=list)
    zip_members: list[str] = Field(default_factory=list)
    selected_zip_member: str | None = None
    mapping: DatasetMapping
    mapping_source: Literal["preset_detector", "ollama_ai_mapper", "heuristic_alias", "native_xml", "native_pdf"]
    ai_mapper_note: str | None = None
    tax_review: dict[str, Any] | None = None


_KIND_LABELS_VI: dict[DatasetKind, str] = {
    "hmrc_uk_spend": "UK HMRC Spending Over £25k (Chính phủ Anh)",
    "chicago_payments": "City of Chicago Vendor Payments (Mỹ)",
    "uci_online_retail": "UCI Online Retail II (Hóa đơn bán buôn & điều chỉnh)",
    "icij_offshore_leaks": "ICIJ Offshore Leaks (Công ty vỏ bọc, Giám đốc & Địa chỉ)",
    "opensanctions_blacklist": "OpenSanctions Targets (Danh sách đen / Rủi ro)",
    "rvl_cdip_parquet": "RVL-CDIP Invoice Extracted (Parquet OCR + JSON)",
    "custom_parquet": "Tập dữ liệu Parquet Tùy Chỉnh (Ánh xạ AI / Thủ công)",
    "einvoice_xml": "Hóa đơn Điện tử XML Việt Nam (Thông tư 78 / NĐ 123)",
    "einvoice_pdf": "Hóa đơn Điện tử PDF Việt Nam (Trích xuất văn bản)",
    "custom_csv": "Tệp Bảng CSV Tùy Chỉnh (Ánh xạ AI / Thủ công)",
}


def _short_hash(text: str, length: int = 10) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:length].upper()


def _sanitize_row(row: dict[str, Any]) -> dict[str, str]:
    clean: dict[str, str] = {}
    for k, v in row.items():
        if k is None:
            continue
        ks = str(k).strip()
        if ks.lower() in FORBIDDEN_LABEL_KEYS:
            continue
        clean[ks] = "" if v is None else str(v).strip()
    return clean


def _parse_amount(raw: Any, default: float = 0.0) -> float:
    if raw is None:
        return default
    text = re.sub(r"[^\d.\-]", "", str(raw).replace(",", ""))
    if not text or text in {"-", ".", "-."}:
        return default
    try:
        return round(float(text), 2)
    except ValueError:
        return default


def _parse_date(raw: Any, default: str = "2026-01-01") -> str:
    if raw is None:
        return default
    text = str(raw).strip()
    if not text:
        return default
    text_prefix = text[:19]
    for fmt in (
        "%Y-%m-%d",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%d/%m/%Y",
        "%m/%d/%Y",
        "%d-%b-%Y",
        "%d-%m-%Y",
        "%Y/%m/%d",
    ):
        try:
            return datetime.strptime(text_prefix[: len(datetime.now().strftime(fmt))], fmt).date().isoformat()
        except ValueError:
            pass
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", text)
    if m:
        return m.group(0)
    m_dmy = re.match(r"^(\d{2})/(\d{2})/(\d{4})$", text[:10])
    if m_dmy:
        d, mo, y = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        if mo <= 12 and d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
        if d <= 12 and mo <= 31:
            return f"{y:04d}-{d:02d}-{mo:02d}"
    return default


_LOOPBACK_OLLAMA_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _assert_ollama_url_allowed(url: str) -> None:
    parsed = urlparse(url)
    host = (parsed.hostname or "").strip().lower()
    if host in _LOOPBACK_OLLAMA_HOSTS and parsed.scheme in {"http", "https"}:
        return
    if os.getenv("GRAPHAI_ALLOW_REMOTE_OLLAMA", "").strip().lower() in {"1", "true", "yes", "on"}:
        if parsed.scheme == "https" and host:
            return
        raise ValueError("Remote Ollama URL must use HTTPS when GRAPHAI_ALLOW_REMOTE_OLLAMA=1")
    raise ValueError("Ollama URL must use a loopback host")


def _build_ollama_headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    api_key = os.getenv("GRAPHAI_OLLAMA_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["X-GraphAI-API-Key"] = api_key
    return headers


def _resolve_ollama_model_candidates(preferred_model: str | None = None) -> list[str]:
    primary = (preferred_model or os.getenv("GRAPHAI_OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL).strip()
    raw_fallbacks = os.getenv("GRAPHAI_OLLAMA_FALLBACK_MODELS", "").strip()
    fallbacks = (
        tuple(m.strip() for m in raw_fallbacks.split(",") if m.strip())
        if raw_fallbacks
        else FALLBACK_OLLAMA_MODELS
    )
    ordered: list[str] = []
    for candidate in (primary, *fallbacks):
        if candidate and candidate not in ordered:
            ordered.append(candidate)
    return ordered


_NUMERIC_CELL_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_LEADING_ZERO_CODE_RE = re.compile(r"^0\d{2,}$")
_EMAIL_MASK_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_MASK_RE = re.compile(
    r"(?<![\d.])(?:\+\d{1,3}[\s\-])(?:\(?\d{1,4}\)?[\s\-]?)?\d{3,5}[\s\-]?\d{3,4}(?![\d.])"
    r"|(?<![\d.+])0\d{2,3}[\s\-]?\d{3}[\s\-]?\d{3,4}(?![\d.])"
)
_ISO_TS_MASK_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")
_ISO_DATE_MASK_RE = re.compile(r"^(?:\d{4}[-/]\d{2}[-/]\d{2}|\d{2}[-/]\d{2}[-/]\d{4})$")
_VN_CCCD_MASK_RE = re.compile(r"^\d{12}$")
_VN_TAX_ID_MASK_RE = re.compile(r"^\d{10}(?:-\d{3})?$")
_CARD_DIGITS_CAND_RE = re.compile(r"(?<!\d)(?:\d[ \-]?){12,18}\d(?!\d)")
_TAX_COL_HINT_RE = re.compile(r"(tax|mst|vat|tin|ein|abn|siren|registration)", re.IGNORECASE)
_CCCD_COL_HINT_RE = re.compile(r"(cccd|cmnd|citizen|identity|passport|ssn|national_id)", re.IGNORECASE)
_BANK_COL_HINT_RE = re.compile(r"(bank|account|acct|iban|stk|tai_khoan|so_tk)", re.IGNORECASE)
_PARTY_NAME_COL_HINT_RE = re.compile(
    r"(seller|buyer|vendor|supplier|customer|client|company|firm|entity|party|director|officer|person|ben_ban|ben_mua|cong_ty|ten_dn|name|nm\b)",
    re.IGNORECASE,
)


def _is_numeric_cell(raw: str) -> bool:
    cleaned = re.sub(r"[,$£€₫%\s]", "", raw.strip())
    return bool(cleaned and _NUMERIC_CELL_RE.fullmatch(cleaned))


def _is_leading_zero_code(raw: str) -> bool:
    """Detect zero-padded business codes (e.g. VN tax_id '0101234567' or bank accounts) kept as TEXT."""
    cleaned = re.sub(r"[\s\-]", "", str(raw or "").strip())
    return bool(cleaned and _LEADING_ZERO_CODE_RE.fullmatch(cleaned))


def _is_luhn_valid(raw: str) -> bool:
    digits = re.sub(r"[\s\-]", "", str(raw or ""))
    if not digits.isdigit() or not (13 <= len(digits) <= 19) or len(set(digits)) <= 1:
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def _alloc_local_token(registry: dict[str, str], prefix: str, raw_key: str) -> str:
    norm = f"{prefix}:{raw_key.strip().lower()}"
    if norm not in registry:
        next_idx = sum(1 for k in registry if k.startswith(f"{prefix}:")) + 1
        registry[norm] = f"{prefix}_{next_idx:02d}"
    return registry[norm]


def mask_value_for_schema_map(col_name: str, value: Any, entity_registry: dict[str, str]) -> str:
    """Mask raw cell values into safe structural patterns for [MODE: SCHEMA_MAP] Privacy Gate."""
    if value is None:
        return "[NULL]"
    text = str(value).strip()
    if not text:
        return "[EMPTY]"
    if _EMAIL_MASK_RE.search(text):
        return "[EMAIL_PATTERN]"
    if _CARD_DIGITS_CAND_RE.fullmatch(text) and _is_luhn_valid(text):
        return "[CARD_PATTERN]"
    if _CCCD_COL_HINT_RE.search(col_name) and _VN_CCCD_MASK_RE.fullmatch(re.sub(r"[\s\-]", "", text)):
        return "[VN_CCCD_PATTERN]"

    compact = re.sub(r"\s+", "", text)
    if _TAX_COL_HINT_RE.search(col_name) and (_VN_TAX_ID_MASK_RE.fullmatch(compact) or len(compact) >= 6):
        tok = _alloc_local_token(entity_registry, "ENT", compact)
        prefix = "[VN_TAX_ID_PATTERN" if _VN_TAX_ID_MASK_RE.fullmatch(compact) else "[TAX_ID_PATTERN"
        return f"{prefix}:{tok}]"
    if _BANK_COL_HINT_RE.search(col_name) and len(compact) >= 4:
        tok = _alloc_local_token(entity_registry, "ACC", compact)
        return f"[BANK_ACC_PATTERN:{tok}]"
    if _PHONE_MASK_RE.fullmatch(text):
        return "[PHONE_PATTERN]"
    if _VN_TAX_ID_MASK_RE.fullmatch(compact):
        tok = _alloc_local_token(entity_registry, "ENT", compact)
        return f"[VN_TAX_ID_PATTERN:{tok}]"
    if _ISO_TS_MASK_RE.match(text):
        return "[TIMESTAMP_PATTERN]"
    if _ISO_DATE_MASK_RE.match(text):
        return "[DATE_PATTERN]"
    if _is_leading_zero_code(text):
        tok = _alloc_local_token(entity_registry, "CODE", compact)
        return f"[ZERO_PADDED_CODE:{tok}]"
    if _is_numeric_cell(text):
        return "[DECIMAL_VALUE]" if "." in text else "[NUMERIC_VALUE]"
    if _PARTY_NAME_COL_HINT_RE.search(col_name):
        tok = _alloc_local_token(entity_registry, "ENT", text)
        return f"[ENTITY_NAME:{tok}]"
    if len(text) <= 24 and re.fullmatch(r"[A-Za-z]{2,4}[-_]\d{2,10}", text):
        return "[DOC_CODE_PATTERN]"
    return "[TEXT_PATTERN]"


def mask_sample_rows_for_llm(
    headers: list[str],
    sample_rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], dict[str, dict[str, Any]]]:
    """Return PII-masked sample rows and pattern-only column profiles without leaking raw values."""
    entity_registry: dict[str, str] = {}
    masked_rows: list[dict[str, str]] = []
    for row in sample_rows[:5]:
        masked_row: dict[str, str] = {}
        for col in headers:
            raw_val = row.get(col, "")
            masked_row[col] = mask_value_for_schema_map(col, raw_val, entity_registry)
        masked_rows.append(masked_row)

    total_rows = len(sample_rows)
    profiles: dict[str, dict[str, Any]] = {}
    for col in headers:
        raw_vals = [str(row.get(col, "") or "").strip() for row in sample_rows]
        non_empty = [v for v in raw_vals if v != ""]
        numeric_hits = sum(1 for v in non_empty if _is_numeric_cell(v) and not _is_leading_zero_code(v))
        leading_zero_hits = sum(1 for v in non_empty if _is_leading_zero_code(v))
        pattern_vals: list[str] = []
        for mrow in masked_rows:
            pv = mrow.get(col, "")
            if pv and pv not in pattern_vals:
                pattern_vals.append(pv)
        profiles[col] = {
            "distinct_count": len(set(non_empty)),
            "non_empty_ratio": round(len(non_empty) / total_rows, 3) if total_rows > 0 else 0.0,
            "numeric_ratio": round(numeric_hits / len(non_empty), 3) if non_empty else 0.0,
            "leading_zero_ratio": round(leading_zero_hits / len(non_empty), 3) if non_empty else 0.0,
            "pattern_samples": pattern_vals[:3],
        }
    return masked_rows, profiles


def _compute_column_profiles(
    headers: list[str],
    sample_rows: list[dict[str, str]],
) -> dict[str, dict[str, Any]]:
    _, profiles = mask_sample_rows_for_llm(headers, sample_rows)
    return profiles


def _prevent_self_loop_mapping(mapping_dict: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(mapping_dict)
    if cleaned.get("seller_tax_id") and cleaned.get("buyer_tax_id") == cleaned.get("seller_tax_id"):
        cleaned["buyer_tax_id"] = None
    if cleaned.get("seller_name") and cleaned.get("buyer_name") == cleaned.get("seller_name"):
        cleaned["buyer_name"] = None
    return cleaned


def _sanitize_proposed_mapping(proposed: dict[str, Any], valid_headers: set[str]) -> dict[str, str]:
    sanitized: dict[str, str] = {}
    for key, val in proposed.items():
        if key not in DatasetMapping.model_fields or not isinstance(val, str):
            continue
        col_name = val.strip()
        if col_name in valid_headers:
            sanitized[key] = col_name
    cleaned = _prevent_self_loop_mapping(sanitized)
    return {k: v for k, v in cleaned.items() if isinstance(v, str) and v in valid_headers}


def _request_ollama_schema_map(
    headers: list[str],
    sample_rows: list[dict[str, str]],
    *,
    timeout_seconds: float | None = None,
) -> tuple[DatasetMapping | None, str]:
    effective_timeout = _resolve_ollama_timeout() if timeout_seconds is None else float(timeout_seconds)
    resolved_url = os.getenv("GRAPHAI_OLLAMA_URL", DEFAULT_OLLAMA_URL)
    candidates = _resolve_ollama_model_candidates()
    _assert_ollama_url_allowed(resolved_url)

    clean_headers = [h for h in headers if h.strip().lower() not in FORBIDDEN_LABEL_KEYS]
    valid_headers = set(clean_headers)
    sanitized_samples = [_sanitize_row(r) for r in sample_rows[:5]]
    masked_samples, column_profiles = mask_sample_rows_for_llm(clean_headers, sanitized_samples)
    target_fields = list(DatasetMapping.model_fields.keys())
    prompt = (
        "[MODE: SCHEMA_MAP]\n"
        "Bạn là chuyên gia ánh xạ lược đồ bảng dữ liệu thực tế sang đồ thị tri thức Neo4j GraphAI. "
        "Dữ liệu đầu vào đã qua cổng che PII sang khuôn mẫu ([VN_TAX_ID_PATTERN:ENT_01], [BANK_ACC_PATTERN:ACC_01], ...). "
        "Chỉ được chọn đúng TÊN CỘT có thật trong CSV_HEADERS dựa trên thống kê COLUMN_PROFILES và SAMPLE_ROWS. "
        "Mọi trường không chắc chắn hoặc không có cột tương ứng phải đặt là null; tuyệt đối không bịa tên cột, "
        "không suy đoán giá trị PII thật và không gán cùng một cột cho cả bên bán lẫn bên mua (seller != buyer).\n"
        f"CSV_HEADERS = {json.dumps(clean_headers, ensure_ascii=False)}\n"
        f"COLUMN_PROFILES = {json.dumps(column_profiles, ensure_ascii=False)}\n"
        f"SAMPLE_ROWS = {json.dumps(masked_samples[:3], ensure_ascii=False)}\n"
        f"TARGET_FIELDS = {json.dumps(target_fields)}\n"
        "Chỉ trả về một JSON object chỉ chứa các key trong TARGET_FIELDS, giá trị là tên cột chính xác trong CSV_HEADERS hoặc null."
    )

    envelope: dict[str, Any] | None = None
    used_model = candidates[0]
    last_http_err: HTTPError | None = None
    for idx, model_name in enumerate(candidates):
        used_model = model_name
        body = json.dumps({
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "format": "json",
            "options": {"temperature": 0, "seed": 42},
        }, ensure_ascii=False).encode("utf-8")
        req = Request(resolved_url, data=body, headers=_build_ollama_headers(), method="POST")
        try:
            with urlopen(req, timeout=effective_timeout) as resp:
                envelope = json.loads(resp.read().decode("utf-8"))
            last_http_err = None
            break
        except HTTPError as exc:
            last_http_err = exc
            if exc.code == 404 and idx + 1 < len(candidates):
                continue
            raise

    if last_http_err is not None or envelope is None:
        return None, used_model

    raw = envelope.get("response")
    if not isinstance(raw, str):
        return None, used_model
    proposed = json.loads(raw)
    if not isinstance(proposed, dict):
        return None, used_model
    sanitized = _sanitize_proposed_mapping(proposed, valid_headers)
    if not sanitized:
        return None, used_model
    return DatasetMapping.model_validate(sanitized), used_model


def _suggest_mapping_with_ollama(
    headers: list[str],
    sample_rows: list[dict[str, str]],
    *,
    timeout_seconds: float | None = None,
) -> DatasetMapping | None:
    mapping, _ = _request_ollama_schema_map(headers, sample_rows, timeout_seconds=timeout_seconds)
    return mapping


def _detect_preset_kind_and_mapping(
    headers: list[str],
    zip_members: list[str] | None = None,
    suffix: str = ".csv",
) -> tuple[DatasetKind, DatasetMapping, Literal["preset_detector", "heuristic_alias", "native_xml", "native_pdf"]]:
    hset = {h.lower().strip(): h for h in headers}

    if suffix == ".xml":
        return "einvoice_xml", DatasetMapping(), "native_xml"
    if suffix == ".pdf":
        return "einvoice_pdf", DatasetMapping(), "native_pdf"
    if suffix == ".parquet" and {"filename", "extracted"}.issubset(hset):
        return (
            "rvl_cdip_parquet",
            DatasetMapping(seller_name="vendor", invoice_number="filename", total_amount="total_amount", currency="currency"),
            "preset_detector",
        )
    if zip_members and any("nodes-entities.csv" in m.lower() for m in zip_members) and any("relationships.csv" in m.lower() for m in zip_members):
        return (
            "icij_offshore_leaks",
            DatasetMapping(
                seller_name="name",
                seller_tax_id="node_id",
                seller_address="address",
                country="jurisdiction_description",
            ),
            "preset_detector",
        )
    if {"supplier", "transaction number", "amount", "entity"}.issubset(hset):
        return (
            "hmrc_uk_spend",
            DatasetMapping(
                seller_name=hset["supplier"],
                seller_address=hset.get("supplier postcode"),
                buyer_name=hset["entity"],
                invoice_number=hset["transaction number"],
                issue_date=hset.get("date"),
                total_amount=hset["amount"],
                item_description=hset.get("description") or hset.get("expense type"),
            ),
            "preset_detector",
        )
    if {"voucher number", "amount", "vendor name", "department name"}.issubset(hset):
        return (
            "chicago_payments",
            DatasetMapping(
                seller_name=hset["vendor name"],
                buyer_name=hset["department name"],
                invoice_number=hset["voucher number"],
                issue_date=hset.get("check date"),
                total_amount=hset["amount"],
                contract_number=hset.get("contract number"),
            ),
            "preset_detector",
        )
    if {"invoice", "stockcode", "quantity", "price"}.issubset(hset):
        return (
            "uci_online_retail",
            DatasetMapping(
                buyer_tax_id=hset.get("customer id"),
                buyer_name=hset.get("customer id"),
                invoice_number=hset["invoice"],
                issue_date=hset.get("invoicedate"),
                item_description=hset.get("description") or hset["stockcode"],
                quantity=hset["quantity"],
                unit_price=hset["price"],
                country=hset.get("country"),
            ),
            "preset_detector",
        )
    if {"id", "schema", "name", "sanctions", "program_ids"}.issubset(hset):
        return (
            "opensanctions_blacklist",
            DatasetMapping(
                seller_tax_id=hset.get("identifiers") or hset["id"],
                seller_name=hset["name"],
                seller_address=hset.get("addresses"),
                country=hset.get("countries"),
            ),
            "preset_detector",
        )

    # Heuristic fallback: exact column match first, then substring with collision exclusions
    def pick(*candidates: str, exclude: tuple[str, ...] = ()) -> str | None:
        def _excluded(col_low: str) -> bool:
            return any(tok in col_low for tok in exclude)

        for cand in candidates:
            if cand in hset and not _excluded(cand):
                return hset[cand]
        for cand in candidates:
            for low, orig in hset.items():
                if cand in low and not _excluded(low):
                    return orig
        return None

    heuristic_raw = _prevent_self_loop_mapping({
        "seller_name": pick(
            "seller_name", "vendor_name", "supplier_name", "company_name", "company",
            "seller", "vendor", "supplier", "ben_ban", "nha_cung_cap",
            exclude=("tax", "mst", "nif", "vat", "tin", "id", "code", "address", "addr", "bank", "iban", "email", "phone"),
        ),
        "seller_tax_id": pick(
            "seller_tax_id", "seller_tax", "nif_seller", "seller_nif", "mst_ban", "tax_id", "nif", "mst", "vendor_id",
            exclude=("buyer", "customer", "mua"),
        ),
        "seller_address": pick("address", "dia_chi", "postcode"),
        "buyer_name": pick(
            "buyer_name", "customer_name", "client_name", "department_name",
            "buyer", "customer", "department", "entity", "ben_mua",
            exclude=("tax", "mst", "nif", "vat", "tin", "id", "code", "address", "addr", "bank", "iban", "email", "phone"),
        ),
        "buyer_tax_id": pick(
            "buyer_tax_id", "buyer_tax", "nif_buyer", "buyer_nif", "mst_mua", "customer_id",
            exclude=("seller", "vendor", "supplier", "ban"),
        ),
        "invoice_number": pick("invoice_no", "invoice_number", "invoice", "so_hd", "voucher", "notice_id", "transaction"),
        "issue_date": pick("issue_date", "invoice_date", "publication_date", "date", "ngay"),
        "total_amount": pick(
            "total_amount", "grand_total", "invoice_total", "total", "thanh_tien", "tong_tien", "amount", "value",
            exclude=("tax", "vat", "iva", "gst", "discount", "fee", "subtotal", "net", "unit", "qty", "quantity"),
        ),
        "currency": pick("currency", "tien_te"),
        "item_description": pick("description", "item_name", "ten_hang", "product"),
        "quantity": pick("quantity", "qty", "so_luong"),
        "unit_price": pick("unit_price", "price", "don_gia"),
        "contract_number": pick("contract", "po_number", "hop_dong"),
        "director_name": pick("director", "giam_doc", "officer"),
        "bank_account": pick("bank_account", "account_number", "tai_khoan"),
        "country": pick("country", "quoc_gia", "jurisdiction"),
    })
    return (
        "custom_parquet" if suffix == ".parquet" else "custom_csv",
        DatasetMapping.model_validate(heuristic_raw),
        "heuristic_alias",
    )


def _open_csv_headers_and_sample(
    path: Path, *, zip_member: str | None = None, max_rows: int = 5
) -> tuple[list[str], list[dict[str, str]], list[str], str | None]:
    suffix = path.suffix.lower()
    zip_members: list[str] = []
    selected: str | None = None

    def read_stream(text_stream: io.TextIOBase) -> tuple[list[str], list[dict[str, str]]]:
        reader = csv.DictReader(text_stream)
        headers = [
            str(h).strip()
            for h in (reader.fieldnames or [])
            if h is not None and str(h).strip().lower() not in FORBIDDEN_LABEL_KEYS
        ]
        rows: list[dict[str, str]] = []
        for row in reader:
            rows.append(_sanitize_row(row))
            if len(rows) >= max_rows:
                break
        return headers, rows

    if suffix == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            zip_members = [m for m in zf.namelist() if m.lower().endswith((".csv", ".xlsx")) and not m.startswith("__MACOSX")]
            if not zip_members:
                raise ValueError("ZIP file does not contain any CSV data files")
            csv_members = [m for m in zip_members if m.lower().endswith(".csv")]
            if not csv_members:
                raise ValueError("ZIP contains XLSX without CSV; please upload the CSV archive or extract CSV first")
            if zip_member and zip_member in csv_members:
                selected = zip_member
            else:
                selected = next((m for m in csv_members if "nodes-entities" in m.lower()), csv_members[0])
            with zf.open(selected, "r") as raw_stream:
                text_stream = io.TextIOWrapper(raw_stream, encoding="utf-8-sig", errors="replace", newline="")
                headers, rows = read_stream(text_stream)
        return headers, rows, zip_members, selected

    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as text_stream:
        headers, rows = read_stream(text_stream)
    return headers, rows, zip_members, selected


def preview_dataset(
    file_path: Path,
    filename: str,
    *,
    zip_member: str | None = None,
    filter_country: str = "",
    use_ai_mapper: bool = False,
    max_preview_rows: int = 5,
) -> DatasetPreviewResult:
    """Inspect uploaded CSV, ZIP, Parquet, XML, or PDF without loading full multi-hundred-MB files."""
    suffix = Path(filename).suffix.lower() or file_path.suffix.lower()
    if suffix not in {".csv", ".zip", ".parquet", ".xml", ".pdf"}:
        raise ValueError("Unsupported file extension; allowed: .csv, .zip, .parquet, .xml, .pdf")

    if suffix in {".xml", ".pdf"}:
        parsed = parse_einvoice_pdf(file_path) if suffix == ".pdf" else parse_einvoice_xml(file_path.read_bytes())
        kind: DatasetKind = "einvoice_pdf" if suffix == ".pdf" else "einvoice_xml"
        msource: Literal["native_xml", "native_pdf"] = "native_pdf" if suffix == ".pdf" else "native_xml"
        sample = [{
            "invoice_number": parsed.invoice_number,
            "issue_date": parsed.issue_date.isoformat(),
            "seller": parsed.seller.display_name,
            "seller_tax_id": parsed.seller.tax_id or "",
            "buyer": parsed.buyer.display_name,
            "buyer_tax_id": parsed.buyer.tax_id or "",
            "total_amount": str(parsed.total_amount),
            "currency": parsed.currency,
        }]
        return DatasetPreviewResult(
            filename=filename,
            dataset_kind=kind,
            dataset_kind_label_vi=_KIND_LABELS_VI[kind],
            headers=list(sample[0].keys()),
            sample_rows=sample,
            mapping=DatasetMapping(),
            mapping_source=msource,
        )

    zip_members: list[str] = []
    selected: str | None = None
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ValueError("Parquet inspection requires pyarrow inside runtime environment") from exc
        pf = pq.ParquetFile(file_path)
        cols = [c for c in pf.schema.names if c.lower() not in FORBIDDEN_LABEL_KEYS]
        if not cols:
            raise ValueError("Uploaded Parquet contains no readable columns")
        is_rvl = {"filename", "extracted"}.issubset({c.lower() for c in cols})
        headers = (
            [c for c in ("filename", "label_name", "extracted", "extraction_confidence") if c in cols]
            if is_rvl else cols[:25]
        )
        rows = []
        if pf.num_row_groups > 0 and headers:
            table = pf.read_row_group(0, columns=headers).slice(0, max_preview_rows)
            rows = [_sanitize_row(r) for r in table.to_pylist()]
        kind, mapping, msource = _detect_preset_kind_and_mapping(cols, suffix=".parquet")
    else:
        headers, rows, zip_members, selected = _open_csv_headers_and_sample(
            file_path, zip_member=zip_member, max_rows=max_preview_rows
        )
        if not headers:
            raise ValueError("Uploaded CSV contains no header columns or data rows")
        kind, mapping, msource = _detect_preset_kind_and_mapping(headers, zip_members=zip_members, suffix=suffix)

    ai_note: str | None = None
    if use_ai_mapper and headers and kind in {"custom_csv", "custom_parquet", "hmrc_uk_spend", "chicago_payments"}:
        try:
            ai_map, used_model = _request_ollama_schema_map(headers, rows)
            if ai_map is not None:
                valid_hset = set(headers)
                merged = {
                    k: (v if isinstance(v, str) and v in valid_hset else None)
                    for k, v in mapping.model_dump().items()
                }
                for k, v in ai_map.model_dump(exclude_none=True).items():
                    if v in valid_hset:
                        merged[k] = v
                merged = _prevent_self_loop_mapping(merged)
                mapping = DatasetMapping.model_validate(merged)
                msource = "ollama_ai_mapper"
                ai_note = f"AI ({used_model}) đã kiểm tra lược đồ [SCHEMA_MAP] và gợi ý ánh xạ {len(ai_map.model_dump(exclude_none=True))} trường."
            else:
                ai_note = "AI không trả ánh xạ bổ sung; giữ nguyên cấu hình tự nhận diện."
        except Exception as exc:
            ai_note = f"AI mapper ngoại tuyến ({type(exc).__name__}); dùng nhận diện tự động an toàn."

    return DatasetPreviewResult(
        filename=filename,
        dataset_kind=kind,
        dataset_kind_label_vi=_KIND_LABELS_VI[kind],
        headers=headers,
        sample_rows=rows,
        zip_members=zip_members,
        selected_zip_member=selected,
        mapping=mapping,
        mapping_source=msource,
        ai_mapper_note=ai_note,
        tax_review=(
            _preview_tax_review(file_path, mapping, filter_country.strip().lower())
            if suffix == ".csv" and kind == "custom_csv" and "tax_id_scheme" in headers else None
        ),
    )


def _normalize_invoice_record(
    parsed: InvoiceRecord, filename: str, tag: str, dataset_kind: Literal["einvoice_xml", "einvoice_pdf"]
) -> NormalizedGraphBatch:
    prefix = "PDF" if dataset_kind == "einvoice_pdf" else "XML"
    seller_tax = (parsed.seller.tax_id or "").strip() or f"REAL-COMP-{_short_hash(parsed.seller.display_name)}"
    buyer_tax = (parsed.buyer.tax_id or "").strip() or f"REAL-COMP-{_short_hash(parsed.buyer.display_name)}"
    inv_key = f"{prefix}|{seller_tax}|{parsed.invoice_series}|{parsed.invoice_number}"
    issue_date = parsed.issue_date.isoformat()

    companies = [
        NormalizedCompany(tax_id=seller_tax, name=parsed.seller.display_name, address=parsed.seller.address, dataset_tag=tag),
        NormalizedCompany(tax_id=buyer_tax, name=parsed.buyer.display_name, address=parsed.buyer.address, dataset_tag=tag),
    ]
    addresses: list[NormalizedAddress] = []
    for tax, addr in ((seller_tax, parsed.seller.address), (buyer_tax, parsed.buyer.address)):
        if addr:
            addresses.append(NormalizedAddress(
                address_key=f"REAL-ADDR-{_short_hash(addr)}",
                raw_text=addr,
                normalized_text=addr.upper(),
                tax_id=tax,
            ))
    banks: list[NormalizedBankAccount] = []
    if parsed.seller.bank_account:
        banks.append(NormalizedBankAccount(
            account_number=parsed.seller.bank_account,
            bank_name=parsed.seller.bank_name or "VN_BANK",
            tax_id=seller_tax,
        ))
    if parsed.buyer.bank_account:
        banks.append(NormalizedBankAccount(
            account_number=parsed.buyer.bank_account,
            bank_name=parsed.buyer.bank_name or "VN_BANK",
            tax_id=buyer_tax,
        ))
    items = [
        NormalizedInvoiceItem(
            invoice_key=inv_key,
            item_key=f"{inv_key}#L{it.line_number}",
            line_number=it.line_number,
            item_name=it.item_name,
            item_code=it.item_code,
            unit=it.unit or "UNIT",
            quantity=float(it.quantity or 1.0),
            unit_price=float(it.unit_price or it.total_amount),
            total_amount=float(it.total_amount),
            tax_rate=it.tax_rate or "0%",
        )
        for it in parsed.items
    ]
    tx_key = f"REAL-TX-{_short_hash(inv_key)}"
    return NormalizedGraphBatch(
        dataset_kind=dataset_kind,
        dataset_tag=tag,
        source_filename=filename,
        companies=companies,
        addresses=addresses,
        bank_accounts=banks,
        invoices=[NormalizedInvoice(
            invoice_key=inv_key,
            seller_tax_id=seller_tax,
            buyer_tax_id=buyer_tax,
            invoice_series=parsed.invoice_series,
            invoice_number=parsed.invoice_number,
            invoice_name=parsed.invoice_name,
            issue_date=issue_date,
            total_before_tax=float(parsed.total_before_tax),
            total_tax=float(parsed.total_tax),
            total_amount=float(parsed.total_amount),
            payment_method=parsed.payment_method,
            currency=parsed.currency,
            lifecycle_status=parsed.lifecycle_status,
            dataset_tag=tag,
        )],
        invoice_items=items,
        transactions=[NormalizedTransaction(
            transaction_key=tx_key,
            transaction_date=issue_date,
            currency=parsed.currency,
            total_amount=float(parsed.total_amount),
            seller_tax_id=seller_tax,
            buyer_tax_id=buyer_tax,
            invoice_keys=[inv_key],
        )],
    )


def _normalize_icij_zip(
    file_path: Path, filename: str, tag: str, *, max_rows: int, filter_country: str
) -> NormalizedGraphBatch:
    fc = filter_country.strip().lower()
    companies_by_node: dict[str, NormalizedCompany] = {}
    persons_by_id: dict[str, NormalizedPerson] = {}
    addr_raw_by_id: dict[str, str] = {}
    directs: list[NormalizedDirectsRel] = []
    addresses: list[NormalizedAddress] = []
    scanned_rel = 0

    with zipfile.ZipFile(file_path, "r") as zf:
        names_low = {n.lower(): n for n in zf.namelist()}
        ent_member = names_low.get("nodes-entities.csv")
        rel_member = names_low.get("relationships.csv")
        off_member = names_low.get("nodes-officers.csv")
        addr_member = names_low.get("nodes-addresses.csv")
        if not ent_member or not rel_member:
            raise ValueError("ICIJ ZIP missing nodes-entities.csv or relationships.csv")

        with zf.open(ent_member, "r") as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline=""))
            for row in reader:
                clean = _sanitize_row(row)
                nid = clean.get("node_id", "")
                name = clean.get("name", "") or clean.get("original_name", "")
                if not nid or not name:
                    continue
                hay = " ".join((
                    clean.get("jurisdiction", ""),
                    clean.get("jurisdiction_description", ""),
                    clean.get("address", ""),
                    name,
                )).lower()
                if fc and fc not in hay:
                    continue
                tax_id = f"ICIJ-{nid}"
                companies_by_node[nid] = NormalizedCompany(
                    tax_id=tax_id,
                    name=name[:180],
                    address=(clean.get("address") or "")[:240] or None,
                    country=clean.get("jurisdiction_description") or clean.get("jurisdiction") or None,
                    dataset_tag=tag,
                )
                if len(companies_by_node) >= max_rows:
                    break

        needed_officers: dict[str, list[str]] = {}
        needed_addrs: dict[str, list[str]] = {}
        edge_limit = max_rows * 4
        with zf.open(rel_member, "r") as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline=""))
            for row in reader:
                scanned_rel += 1
                s_id = str(row.get("node_id_start") or "").strip()
                e_id = str(row.get("node_id_end") or "").strip()
                rel_t = str(row.get("rel_type") or "").strip().lower()
                if e_id in companies_by_node and ("officer" in rel_t or "director" in rel_t or "shareholder" in rel_t):
                    needed_officers.setdefault(s_id, []).append(e_id)
                elif s_id in companies_by_node and "address" in rel_t:
                    needed_addrs.setdefault(e_id, []).append(s_id)
                if (len(needed_officers) + len(needed_addrs)) >= edge_limit and scanned_rel >= 120_000:
                    break
                if scanned_rel >= 2_500_000:
                    break

        if off_member and needed_officers:
            with zf.open(off_member, "r") as raw:
                reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline=""))
                remaining = set(needed_officers)
                for row in reader:
                    nid = str(row.get("node_id") or "").strip()
                    if nid in remaining:
                        oname = str(row.get("name") or f"Officer {nid}").strip()[:150]
                        uid = f"ICIJ-PER-{nid}"
                        persons_by_id[uid] = NormalizedPerson(
                            uid=uid, name=oname, country=str(row.get("countries") or "").strip() or None
                        )
                        for comp_nid in needed_officers[nid]:
                            comp = companies_by_node[comp_nid]
                            directs.append(NormalizedDirectsRel(uid=uid, name=oname, tax_id=comp.tax_id))
                            if not comp.director_name:
                                comp.director_name = oname
                        remaining.discard(nid)
                        if not remaining:
                            break

        if addr_member and needed_addrs:
            with zf.open(addr_member, "r") as raw:
                reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline=""))
                remaining = set(needed_addrs)
                for row in reader:
                    nid = str(row.get("node_id") or "").strip()
                    if nid in remaining:
                        atext = str(row.get("address") or row.get("name") or "").strip()[:240]
                        if atext:
                            addr_raw_by_id[nid] = atext
                            for comp_nid in needed_addrs[nid]:
                                comp = companies_by_node[comp_nid]
                                if not comp.address:
                                    comp.address = atext
                                addresses.append(NormalizedAddress(
                                    address_key=f"ICIJ-ADDR-{nid}",
                                    raw_text=atext,
                                    normalized_text=atext.upper(),
                                    tax_id=comp.tax_id,
                                ))
                        remaining.discard(nid)
                        if not remaining:
                            break

    # Attach inline addresses from nodes-entities.csv when not already attached via relationship
    attached_taxes = {a.tax_id for a in addresses}
    for comp in companies_by_node.values():
        if comp.address and comp.tax_id not in attached_taxes:
            addresses.append(NormalizedAddress(
                address_key=f"REAL-ADDR-{_short_hash(comp.address)}",
                raw_text=comp.address,
                normalized_text=comp.address.upper(),
                tax_id=comp.tax_id,
            ))

    return NormalizedGraphBatch(
        dataset_kind="icij_offshore_leaks",
        dataset_tag=tag,
        source_filename=filename,
        companies=list(companies_by_node.values()),
        persons=list(persons_by_id.values()),
        addresses=addresses,
        directs_rels=directs,
    )


def _normalize_tabular_rows(
    kind: DatasetKind,
    rows_iter: Any,
    mapping: DatasetMapping,
    filename: str,
    tag: str,
    *,
    max_rows: int,
    filter_country: str,
) -> NormalizedGraphBatch:
    fc = filter_country.strip().lower()
    companies: dict[str, NormalizedCompany] = {}
    persons: dict[str, NormalizedPerson] = {}
    addresses: dict[tuple[str, str], NormalizedAddress] = {}
    directs: list[NormalizedDirectsRel] = []
    banks: dict[tuple[str, str], NormalizedBankAccount] = {}
    invoices: dict[str, NormalizedInvoice] = {}
    items: list[NormalizedInvoiceItem] = []
    pos: dict[str, NormalizedPurchaseOrder] = {}
    txs: dict[str, NormalizedTransaction] = {}
    payments: dict[str, NormalizedPayment] = {}
    blacklist: dict[str, NormalizedBlacklist] = {}
    skipped = 0

    if kind == "opensanctions_blacklist":
        for idx, raw_row in enumerate(rows_iter, 1):
            clean = _sanitize_row(raw_row)
            country_val = clean.get(mapping.country or "countries", "")
            addr_val = clean.get(mapping.seller_address or "addresses", "")
            name_val = clean.get(mapping.seller_name or "name", "")
            if fc and fc not in f"{country_val} {addr_val} {name_val}".lower():
                continue
            if not name_val:
                skipped += 1
                continue
            raw_id = clean.get("id") or f"OS-{idx}"
            ident = clean.get(mapping.seller_tax_id or "identifiers", "") or raw_id
            tax_id = f"OS-{_short_hash(ident)}"
            schema_t = clean.get("schema", "Company")
            companies.setdefault(tax_id, NormalizedCompany(
                tax_id=tax_id,
                name=name_val[:180],
                address=addr_val[:240] or None,
                country=country_val[:80] or None,
                dataset_tag=tag,
            ))
            if schema_t.lower() == "person":
                uid = f"OS-PER-{_short_hash(raw_id)}"
                persons.setdefault(uid, NormalizedPerson(uid=uid, name=name_val[:150], country=country_val[:80] or None))
                directs.append(NormalizedDirectsRel(uid=uid, name=name_val[:150], tax_id=tax_id))
            if addr_val:
                akey = f"REAL-ADDR-{_short_hash(addr_val)}"
                addresses[(tax_id, akey)] = NormalizedAddress(
                    address_key=akey, raw_text=addr_val[:240], normalized_text=addr_val[:240].upper(), tax_id=tax_id
                )
            reason = clean.get("sanctions") or clean.get("program_ids") or clean.get("dataset") or "OpenSanctions listing"
            blacklist[raw_id] = NormalizedBlacklist(
                tax_id=tax_id,
                entry_key=f"OS-BL-{_short_hash(raw_id)}",
                source=clean.get("dataset") or "OpenSanctions",
                effective_date=_parse_date(clean.get("first_seen"), "2026-01-01"),
                reason=str(reason)[:240],
            )
            if len(blacklist) >= max_rows:
                break
        return NormalizedGraphBatch(
            dataset_kind=kind,
            dataset_tag=tag,
            source_filename=filename,
            companies=list(companies.values()),
            persons=list(persons.values()),
            addresses=list(addresses.values()),
            directs_rels=directs,
            blacklist_entries=list(blacklist.values()),
            skipped_rows=skipped,
        )

    # Transactional tabular datasets (HMRC, Chicago, UCI Retail, RVL-CDIP, Custom CSV)
    seen_records = 0
    row_scan_cap = max_rows * 12 if kind == "uci_online_retail" else max_rows * 4
    for idx, raw_row in enumerate(rows_iter, 1):
        if idx > row_scan_cap:
            break
        clean = _sanitize_row(raw_row)
        country_val = clean.get(mapping.country or "", "") if mapping.country else ""
        if fc and fc not in f"{country_val} {json.dumps(clean, ensure_ascii=False)}".lower():
            continue

        if kind == "custom_csv" and _tax_issue(clean, mapping):
            skipped += 1
            continue
        if kind == "uci_online_retail":
            inv_num = clean.get(mapping.invoice_number or "Invoice", "")
            if not inv_num:
                skipped += 1
                continue
            seller_name = "UCI UK Online Wholesaler"
            seller_tax = f"REAL-COMP-{_short_hash(seller_name)}"
            cust = clean.get(mapping.buyer_tax_id or "Customer ID", "").replace(".0", "")
            buyer_tax = f"UCI-CUST-{cust}" if cust else f"UCI-GUEST-{country_val or 'UK'}"
            buyer_name = f"Customer {cust}" if cust else f"Retail Guest ({country_val or 'UK'})"
            currency = "GBP"
        else:
            seller_name = (clean.get(mapping.seller_name or "", "") if mapping.seller_name else "") or "External Vendor"
            raw_seller_tax = clean.get(mapping.seller_tax_id or "", "") if mapping.seller_tax_id else ""
            seller_tax = raw_seller_tax if raw_seller_tax else f"REAL-COMP-{_short_hash(seller_name)}"
            buyer_name = (clean.get(mapping.buyer_name or "", "") if mapping.buyer_name else "") or (
                "HMRC UK Authority" if kind == "hmrc_uk_spend" else "City of Chicago Department" if kind == "chicago_payments" else "Buying Entity"
            )
            raw_buyer_tax = clean.get(mapping.buyer_tax_id or "", "") if mapping.buyer_tax_id else ""
            buyer_tax = raw_buyer_tax if raw_buyer_tax else f"REAL-COMP-{_short_hash(buyer_name)}"
            inv_num = (clean.get(mapping.invoice_number or "", "") if mapping.invoice_number else "") or f"DOC-{idx:06d}"
            currency = (
                clean.get(mapping.currency or "", "") if mapping.currency else ""
            ) or ("GBP" if kind == "hmrc_uk_spend" else "USD")

        if seller_name == "External Vendor" and buyer_name == "Buying Entity" and not mapping.invoice_number:
            skipped += 1
            continue

        s_addr = clean.get(mapping.seller_address or "", "") if mapping.seller_address else ""
        dir_name = clean.get(mapping.director_name or "", "") if mapping.director_name else ""
        bank_acc = clean.get(mapping.bank_account or "", "") if mapping.bank_account else ""

        companies.setdefault(seller_tax, NormalizedCompany(
            tax_id=seller_tax,
            name=seller_name[:180],
            address=s_addr[:240] or None,
            director_name=dir_name[:150] or None,
            country=country_val[:80] or None,
            dataset_tag=tag,
        ))
        companies.setdefault(buyer_tax, NormalizedCompany(
            tax_id=buyer_tax,
            name=buyer_name[:180],
            country=country_val[:80] or None,
            dataset_tag=tag,
        ))

        if s_addr:
            akey = f"REAL-ADDR-{_short_hash(s_addr)}"
            addresses[(seller_tax, akey)] = NormalizedAddress(
                address_key=akey, raw_text=s_addr[:240], normalized_text=s_addr[:240].upper(), tax_id=seller_tax
            )
        if dir_name:
            uid = f"REAL-PER-{_short_hash(dir_name)}"
            persons.setdefault(uid, NormalizedPerson(uid=uid, name=dir_name[:150]))
            directs.append(NormalizedDirectsRel(uid=uid, name=dir_name[:150], tax_id=seller_tax))
        if bank_acc:
            banks[(seller_tax, bank_acc)] = NormalizedBankAccount(account_number=bank_acc, tax_id=seller_tax)

        qty = _parse_amount(clean.get(mapping.quantity or "", 1.0) if mapping.quantity else 1.0, 1.0)
        uprice = _parse_amount(clean.get(mapping.unit_price or "", 0.0) if mapping.unit_price else 0.0, 0.0)
        if mapping.total_amount:
            raw_amt_str = str(clean.get(mapping.total_amount) or "").strip()
            if raw_amt_str:
                cleaned_num = re.sub(r"[^\d.\-]", "", raw_amt_str.replace(",", ""))
                try:
                    parsed_raw_amt = float(cleaned_num) if cleaned_num not in {"", "-", ".", "-."} else float("nan")
                except ValueError:
                    parsed_raw_amt = float("nan")
                if not math.isfinite(parsed_raw_amt):
                    skipped += 1
                    continue
                row_amt = round(parsed_raw_amt, 2)
                if kind != "uci_online_retail" and row_amt < 0 and not inv_num.upper().startswith("C"):
                    skipped += 1
                    continue
            else:
                row_amt = 0.0
        else:
            row_amt = round(qty * uprice, 2)

        if mapping.issue_date:
            raw_date_str = str(clean.get(mapping.issue_date) or "").strip()
            if raw_date_str:
                issue_date = _parse_date(raw_date_str, "")
                if not issue_date:
                    skipped += 1
                    continue
            else:
                issue_date = "2026-01-01"
        else:
            issue_date = "2026-01-01"
        inv_key = f"{kind.upper()}|{seller_tax}|{inv_num}"
        is_credit_note = inv_num.upper().startswith("C") or row_amt < 0

        if inv_key not in invoices:
            if len(invoices) >= max_rows:
                break
            invoices[inv_key] = NormalizedInvoice(
                invoice_key=inv_key,
                seller_tax_id=seller_tax,
                buyer_tax_id=buyer_tax,
                invoice_number=inv_num[:64],
                issue_date=issue_date,
                total_before_tax=abs(row_amt),
                total_amount=abs(row_amt),
                currency=currency[:10] or "USD",
                lifecycle_status="ADJUSTED" if is_credit_note else "VALID",
                dataset_tag=tag,
            )
            seen_records += 1
        elif kind == "uci_online_retail":
            invoices[inv_key].total_before_tax = round(invoices[inv_key].total_before_tax + abs(row_amt), 2)
            invoices[inv_key].total_amount = round(invoices[inv_key].total_amount + abs(row_amt), 2)
        else:
            existing_inv = invoices[inv_key]
            if (
                abs(existing_inv.total_amount - abs(row_amt)) > 0.01
                or existing_inv.buyer_tax_id != buyer_tax
                or existing_inv.issue_date != issue_date
            ):
                skipped += 1
                continue

        desc = (clean.get(mapping.item_description or "", "") if mapping.item_description else "") or clean.get("Description", "")
        if desc:
            line_no = sum(1 for it in items if it.invoice_key == inv_key) + 1
            if line_no <= 15:
                items.append(NormalizedInvoiceItem(
                    invoice_key=inv_key,
                    item_key=f"{inv_key}#L{line_no}",
                    line_number=line_no,
                    item_name=desc[:200],
                    item_code=(clean.get("StockCode") or "")[:40] or None,
                    quantity=qty,
                    unit_price=uprice if uprice else abs(row_amt),
                    total_amount=abs(row_amt),
                ))

        contract = clean.get(mapping.contract_number or "", "") if mapping.contract_number else ""
        if contract and inv_key not in pos:
            pos[inv_key] = NormalizedPurchaseOrder(
                po_number=contract[:80],
                seller_tax_id=seller_tax,
                buyer_tax_id=buyer_tax,
                invoice_key=inv_key,
                order_date=issue_date,
                currency=currency[:10] or "USD",
                total_amount=invoices[inv_key].total_amount,
            )

        tx_key = f"REAL-TX-{_short_hash(inv_key)}"
        if tx_key not in txs:
            txs[tx_key] = NormalizedTransaction(
                transaction_key=tx_key,
                transaction_date=issue_date,
                currency=currency[:10] or "USD",
                total_amount=invoices[inv_key].total_amount,
                seller_tax_id=seller_tax,
                buyer_tax_id=buyer_tax,
                invoice_keys=[inv_key],
            )
            if not is_credit_note and invoices[inv_key].total_amount > 0:
                pay_id = f"REAL-PAY-{_short_hash(inv_key)}"
                payments[pay_id] = NormalizedPayment(
                    transaction_key=tx_key,
                    payment_id=pay_id,
                    allocation_id=f"REAL-ALLOC-{_short_hash(inv_key)}",
                    payment_date=issue_date,
                    amount=invoices[inv_key].total_amount,
                    allocated_amount=invoices[inv_key].total_amount,
                    currency=currency[:10] or "USD",
                    reference=inv_num[:64],
                )
        else:
            txs[tx_key].total_amount = invoices[inv_key].total_amount
            pay_id = f"REAL-PAY-{_short_hash(inv_key)}"
            if pay_id in payments:
                payments[pay_id].amount = invoices[inv_key].total_amount
                payments[pay_id].allocated_amount = invoices[inv_key].total_amount

    return NormalizedGraphBatch(
        dataset_kind=kind,
        dataset_tag=tag,
        source_filename=filename,
        companies=list(companies.values()),
        persons=list(persons.values()),
        addresses=list(addresses.values()),
        directs_rels=directs,
        bank_accounts=list(banks.values()),
        invoices=list(invoices.values()),
        invoice_items=items,
        purchase_orders=list(pos.values()),
        transactions=list(txs.values()),
        payments=list(payments.values()),
        skipped_rows=skipped,
    )


def normalize_dataset_to_batch(
    file_path: Path,
    filename: str,
    *,
    mapping: DatasetMapping | None = None,
    zip_member: str | None = None,
    max_rows: int = 500,
    filter_country: str = "",
) -> NormalizedGraphBatch:
    """Normalize bounded slice (`1..GRAPHAI_INGEST_MAX_ROWS_CAP` rows) of uploaded dataset into Tier 2A payloads."""
    clamped_rows = max(1, min(int(max_rows), get_ingest_max_rows_cap()))
    suffix = Path(filename).suffix.lower() or file_path.suffix.lower()
    tag = f"{Path(filename).stem[:32]}-{_short_hash(filename, 6)}"

    if suffix == ".xml":
        return _normalize_invoice_record(parse_einvoice_xml(file_path.read_bytes()), filename, tag, "einvoice_xml")
    if suffix == ".pdf":
        return _normalize_invoice_record(parse_einvoice_pdf(file_path), filename, tag, "einvoice_pdf")

    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ValueError("Parquet ingestion requires pyarrow inside runtime environment") from exc
        pf = pq.ParquetFile(file_path)
        cols = [c for c in pf.schema.names if c.lower() not in FORBIDDEN_LABEL_KEYS]
        detected_kind, detected_map, _ = _detect_preset_kind_and_mapping(cols, suffix=".parquet")
        if detected_kind == "rvl_cdip_parquet":
            table = pf.read_row_group(0, columns=[c for c in ("filename", "extracted") if c in pf.schema.names]).slice(0, clamped_rows)
            mapped_rows: list[dict[str, str]] = []
            for rec in table.to_pylist():
                ext_raw = rec.get("extracted")
                ext = json.loads(ext_raw) if isinstance(ext_raw, str) else (ext_raw if isinstance(ext_raw, dict) else {})
                vendor = ext.get("vendor") if isinstance(ext.get("vendor"), dict) else {}
                mapped_rows.append({
                    "vendor": str(vendor.get("name") or "RVL Vendor"),
                    "filename": str(rec.get("filename") or "invoice"),
                    "total_amount": str(ext.get("total_amount") or 0),
                    "currency": str(ext.get("currency") or "USD"),
                })
            auto_map = mapping or DatasetMapping(
                seller_name="vendor", invoice_number="filename", total_amount="total_amount", currency="currency"
            )
            return _normalize_tabular_rows(
                "rvl_cdip_parquet", mapped_rows, auto_map, filename, tag, max_rows=clamped_rows, filter_country=filter_country
            )
        effective_map = mapping if mapping is not None else detected_map
        rows_iter: list[dict[str, str]] = []
        for rg in range(pf.num_row_groups):
            if len(rows_iter) >= clamped_rows:
                break
            table = pf.read_row_group(rg, columns=cols[:25])
            for raw in table.to_pylist():
                rows_iter.append(_sanitize_row(raw))
                if len(rows_iter) >= clamped_rows:
                    break
        return _normalize_tabular_rows(
            detected_kind, rows_iter, effective_map, filename, tag, max_rows=clamped_rows, filter_country=filter_country
        )

    headers, _, zip_members, selected = _open_csv_headers_and_sample(file_path, zip_member=zip_member, max_rows=1)
    detected_kind, detected_map, _ = _detect_preset_kind_and_mapping(headers, zip_members=zip_members, suffix=suffix)

    if detected_kind == "icij_offshore_leaks":
        return _normalize_icij_zip(
            file_path, filename, tag, max_rows=clamped_rows, filter_country=filter_country
        )

    effective_map = mapping if mapping is not None else detected_map

    if suffix == ".zip":
        assert selected is not None
        with zipfile.ZipFile(file_path, "r") as zf:
            with zf.open(selected, "r") as raw:
                reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline=""))
                return _normalize_tabular_rows(
                    detected_kind, reader, effective_map, filename, tag, max_rows=clamped_rows, filter_country=filter_country
                )

    with file_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as text_stream:
        reader = csv.DictReader(text_stream)
        return _normalize_tabular_rows(
            detected_kind, reader, effective_map, filename, tag, max_rows=clamped_rows, filter_country=filter_country
        )
