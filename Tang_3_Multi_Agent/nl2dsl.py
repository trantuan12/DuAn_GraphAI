"""Natural-language Vietnamese to safe logical DSL translator (Neuro -> Symbolic P1.2).

Combines:
1. Regex + EvidenceContext entity linking (tax IDs, company names, bank accounts, addresses, persons, invoices).
2. Deterministic Vietnamese grammar templates covering 1p/2p/3p/4p/2i/2u/2in audit queries.
3. Optional local Ollama translation with ontology validate-and-repair feedback loop.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, Field

from .models import EvidenceContext
from .query_dsl import DSLValidationError, RELATIONSHIP_SCHEMA, compile_to_cypher, parse_dsl

_TAX_ID_RE = re.compile(r"\b\d{10}(?:-\d{3})?\b")
_INVOICE_RE = re.compile(r"\bINV-[A-Za-z0-9_-]+\b", re.IGNORECASE)
_BANK_RE = re.compile(r"\bBA-[A-Za-z0-9_-]+\b", re.IGNORECASE)
_ADDR_RE = re.compile(r"\bADDR-[A-Za-z0-9_-]+\b", re.IGNORECASE)
_PERSON_RE = re.compile(r"\bDIR-[A-Za-z0-9_-]+\b", re.IGNORECASE)

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"


class NL2DSLResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    dsl: str = ""
    source: Literal["direct_dsl", "grammar_template", "ollama_nl2dsl", "unmatched"]
    repair_attempts: int = 0
    linked_entities: dict[str, str] = Field(default_factory=dict)
    valid: bool = False
    error: str | None = None


def _fold_vi(text: str) -> str:
    replaced = text.replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFKD", replaced)
    stripped = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return " ".join(stripped.lower().split())


def _qstr(value: str) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def extract_entity_links(
    question: str,
    finding: dict[str, Any] | None = None,
    context: EvidenceContext | None = None,
) -> dict[str, str]:
    """Link entity identifiers and Vietnamese display names from a question against EvidenceContext."""
    links: dict[str, str] = {}
    q_low = question.lower()

    if m := _TAX_ID_RE.search(question):
        links["tax_id"] = m.group(0)
    if m := _INVOICE_RE.search(question):
        links["invoice_key"] = m.group(0).upper()
    if m := _BANK_RE.search(question):
        links["bank_account"] = m.group(0).upper()
    if m := _ADDR_RE.search(question):
        links["address_key"] = m.group(0).upper()
    if m := _PERSON_RE.search(question):
        links["person_uid"] = m.group(0).upper()

    if context is not None:
        for node in context.nodes:
            props = node.properties or {}
            if "Company" in node.labels:
                tax_id = props.get("tax_id")
                name = props.get("name")
                if tax_id and str(tax_id).lower() in q_low and "tax_id" not in links:
                    links["tax_id"] = str(tax_id)
                if name and len(str(name).strip()) >= 3 and str(name).strip().lower() in q_low and "tax_id" not in links:
                    links["tax_id"] = str(tax_id or node.id)
                    links["company_name"] = str(name)
            elif "BankAccount" in node.labels:
                acc = props.get("account_number")
                if acc and str(acc).lower() in q_low and "bank_account" not in links:
                    links["bank_account"] = str(acc)
            elif "Address" in node.labels:
                ak = props.get("address_key") or props.get("normalized_text")
                if ak and len(str(ak)) >= 3 and str(ak).lower() in q_low and "address_key" not in links:
                    links["address_key"] = str(props.get("address_key") or ak)
            elif "Person" in node.labels:
                uid = props.get("uid")
                pname = props.get("name")
                if uid and str(uid).lower() in q_low and "person_uid" not in links:
                    links["person_uid"] = str(uid)
                if pname and len(str(pname).strip()) >= 3 and str(pname).strip().lower() in q_low and "person_uid" not in links:
                    links["person_uid"] = str(uid or node.id)
            elif "Invoice" in node.labels:
                ik = props.get("invoice_key") or props.get("invoice_number")
                if ik and str(ik).lower() in q_low and "invoice_key" not in links:
                    links["invoice_key"] = str(props.get("invoice_key") or ik)

    if finding and isinstance(finding.get("companies"), list) and finding["companies"]:
        links["seed_company"] = str(finding["companies"][0])
    return links


def _match_vietnamese_template(question: str, links: dict[str, str]) -> str | None:
    folded = _fold_vi(question)

    has_bank = any(k in folded for k in ("tai khoan ngan hang", "tai khoan nh", "tk nh", "dung tai khoan", "su dung tai khoan", "chung tai khoan", "tai khoan"))
    has_addr = any(k in folded for k in ("dia chi", "tru so", "dkkd"))
    has_dir = any(k in folded for k in ("giam doc", "dai dien phap luat", "nguoi dai dien"))
    has_issue = any(
        k in folded
        for k in ("xuat hoa don", "phat hanh hoa don", "xuat hd", "hoa don da xuat", "hoa don nao")
    ) or ("hoa don" in folded and any(v in folded for v in ("da xuat", "da phat hanh")))
    has_buy = any(k in folded for k in ("mua hoa don", "nhan hoa don", "ben mua", "doanh nghiep mua", "cong ty mua"))
    has_neg = any(k in folded for k in ("khong dung", "khong su dung", "chua co", "chua dung", "ngoai tru", "khong co"))
    has_or = " hoac " in f" {folded} "
    has_and = any(k in f" {folded} " for k in (" va ", " vua ", " dong thoi ", " lan "))
    has_pay = any(k in folded for k in ("lenh thanh toan", "thanh toan cho giao dich", "giao dich thanh toan", "dong tien thanh toan"))

    # 1. 2in: Intersection with negation
    if has_issue and has_neg and has_bank:
        if "bank_account" in links:
            return f"?C . EXISTS I : ISSUED(C, I) AND NOT USES_BANK(C, {_qstr(links['bank_account'])})"
        if "tax_id" in links:
            return f"?I . ISSUED({_qstr(links['tax_id'])}, I)"
        return None

    # 2. 2u: Disjunction (OR)
    if has_or and has_bank and has_addr:
        if "bank_account" in links and "address_key" in links:
            return (
                f"?C . USES_BANK(C, {_qstr(links['bank_account'])}) OR "
                f"REGISTERED_AT(C, {_qstr(links['address_key'])})"
            )
        if "bank_account" in links:
            return f"?C . EXISTS A : USES_BANK(C, {_qstr(links['bank_account'])}) OR REGISTERED_AT(C, A)"
        return "?C . EXISTS B, A : USES_BANK(C, B) OR REGISTERED_AT(C, A)"

    # 3. 4p: Bank -> Seller -> Invoice -> Buyer -> Address
    if has_addr and has_buy and has_bank:
        if "bank_account" in links:
            return (
                f"?A . EXISTS C1, I, C2 : USES_BANK(C1, {_qstr(links['bank_account'])}) "
                f"AND ISSUED(C1, I) AND RECEIVED_BY(I, C2) AND REGISTERED_AT(C2, A)"
            )
        return (
            "?A . EXISTS B, C1, I, C2 : USES_BANK(C1, B) AND ISSUED(C1, I) "
            "AND RECEIVED_BY(I, C2) AND REGISTERED_AT(C2, A)"
        )

    # 4. 3p: Director -> Seller -> Invoice -> Buyer
    if has_dir and has_buy:
        if "person_uid" in links:
            return f"?C2 . EXISTS C1, I : DIRECTS({_qstr(links['person_uid'])}, C1) AND ISSUED(C1, I) AND RECEIVED_BY(I, C2)"
        return "?C2 . EXISTS P, C1, I : DIRECTS(P, C1) AND ISSUED(C1, I) AND RECEIVED_BY(I, C2)"

    # 5. 2i: Two-branch conjunctions
    if has_and and has_bank and has_issue:
        if "bank_account" in links:
            return f"?C . EXISTS I : USES_BANK(C, {_qstr(links['bank_account'])}) AND ISSUED(C, I)"
        return "?C . EXISTS B, I : USES_BANK(C, B) AND ISSUED(C, I)"

    if has_and and has_bank and has_addr:
        if "bank_account" in links and "address_key" in links:
            return f"?C . USES_BANK(C, {_qstr(links['bank_account'])}) AND REGISTERED_AT(C, {_qstr(links['address_key'])})"
        if "bank_account" in links:
            return f"?C . EXISTS A : USES_BANK(C, {_qstr(links['bank_account'])}) AND REGISTERED_AT(C, A)"
        return "?C . EXISTS B, A : USES_BANK(C, B) AND REGISTERED_AT(C, A)"

    # 6. 2p: Companies buying/receiving invoices from seller
    if has_buy and ("tu " in folded or "cua " in folded or "tax_id" in links or "tu cong ty" in folded or "tu doanh nghiep" in folded or "ban " in folded):
        if "tax_id" in links:
            return f"?C2 . EXISTS I : ISSUED({_qstr(links['tax_id'])}, I) AND RECEIVED_BY(I, C2)"
        return "?C2 . EXISTS C1, I : ISSUED(C1, I) AND RECEIVED_BY(I, C2)"

    # 7. 1p: Companies using a bank account
    if has_bank:
        if "bank_account" in links:
            return f"?C . USES_BANK(C, {_qstr(links['bank_account'])})"
        return "?C . EXISTS B : USES_BANK(C, B)"

    # 8. 1p: Companies registered at an address
    if has_addr:
        if "address_key" in links:
            return f"?C . REGISTERED_AT(C, {_qstr(links['address_key'])})"
        return "?C . EXISTS A : REGISTERED_AT(C, A)"

    # 9. 1p: Director -> companies directed
    if has_dir:
        if "person_uid" in links:
            return f"?C . DIRECTS({_qstr(links['person_uid'])}, C)"
        return "?C . EXISTS P : DIRECTS(P, C)"

    # 10. 1p: Invoices issued by a company
    if has_issue:
        anchor = links.get("tax_id") or links.get("seed_company")
        if anchor and ("cua " in folded or "do " in folded or "tax_id" in links):
            return f"?I . ISSUED({_qstr(anchor)}, I)"
        return "?I . EXISTS C : ISSUED(C, I)"

    # 11. 1p: Payments settling commercial transactions
    if has_pay:
        return "?P . EXISTS T : SETTLES(P, T)"

    return None


def _validate_dsl(dsl: str) -> tuple[bool, str | None]:
    try:
        parsed = parse_dsl(dsl)
        compile_to_cypher(parsed, limit=50)
        return True, None
    except DSLValidationError as exc:
        return False, str(exc)


def _assert_loopback_url(url: str) -> None:
    from .local_reasoner import assert_ollama_url_allowed

    assert_ollama_url_allowed(url)


def _call_ollama_nl2dsl(
    prompt: str,
    *,
    url: str,
    model: str,
    timeout_seconds: float,
) -> str:
    from .local_reasoner import build_ollama_headers

    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "format": "json",
        "options": {"temperature": 0, "seed": 42},
    }, ensure_ascii=False).encode("utf-8")
    request = Request(url, data=body, headers=build_ollama_headers(), method="POST")
    with urlopen(request, timeout=timeout_seconds) as response:
        envelope = json.loads(response.read().decode("utf-8"))
    raw = envelope.get("response")
    if not isinstance(raw, str):
        raise ValueError("Ollama response is missing JSON text")
    parsed_json = json.loads(raw)
    dsl = parsed_json.get("dsl")
    if not isinstance(dsl, str) or not dsl.strip():
        raise ValueError("Ollama JSON output missing 'dsl' field")
    return dsl.strip()


def _env_float(name: str, default: float, low: float, high: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(low, min(float(raw), high))
    except ValueError:
        return default


def translate_nl_to_dsl(
    question: str,
    *,
    finding: dict[str, Any] | None = None,
    context: EvidenceContext | None = None,
    use_ollama: bool = False,
    ollama_url: str | None = None,
    ollama_model: str | None = None,
    timeout_seconds: float | None = None,
    max_repairs: int = 2,
) -> NL2DSLResult:
    """Translate a Vietnamese question or direct `?` query into validated logical DSL."""
    effective_timeout = (
        _env_float("GRAPHAI_NL2DSL_TIMEOUT", 15.0, 3.0, 120.0)
        if timeout_seconds is None
        else float(timeout_seconds)
    )
    q_stripped = question.strip()
    links = extract_entity_links(q_stripped, finding=finding, context=context)

    if q_stripped.startswith("?"):
        ok, err = _validate_dsl(q_stripped)
        return NL2DSLResult(
            question=question,
            dsl=q_stripped,
            source="direct_dsl",
            repair_attempts=0,
            linked_entities=links,
            valid=ok,
            error=err,
        )

    template_dsl = _match_vietnamese_template(q_stripped, links)
    if template_dsl is not None:
        ok, err = _validate_dsl(template_dsl)
        if ok:
            return NL2DSLResult(
                question=question,
                dsl=template_dsl,
                source="grammar_template",
                repair_attempts=0,
                linked_entities=links,
                valid=True,
                error=None,
            )

    if not use_ollama:
        return NL2DSLResult(
            question=question,
            dsl="",
            source="unmatched",
            repair_attempts=0,
            linked_entities=links,
            valid=False,
            error="No matching deterministic NL2DSL template",
        )

    resolved_url = ollama_url or os.getenv("GRAPHAI_OLLAMA_URL", DEFAULT_OLLAMA_URL)
    resolved_model = ollama_model or os.getenv("GRAPHAI_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    _assert_loopback_url(resolved_url)

    schema_lines = ", ".join(f"{rel}({dom}, {rng})" for rel, (dom, rng) in RELATIONSHIP_SCHEMA.items())
    base_prompt = (
        "[MODE: NL2DSL]\n"
        "Chuyển câu hỏi tiếng Việt sau thành GraphAI Logical DSL theo ngữ pháp:\n"
        "  query ::= '?' VAR '.' [ 'EXISTS' varlist ':' ] formula\n"
        "Quy tắc bắt buộc:\n"
        "1. Chỉ dùng ĐÚNG 1 biến mục tiêu trước dấu `.` (`?VAR .`), KHÔNG viết nhiều biến như `?C1, C2 .`.\n"
        "2. Mọi biến tồn tại dương PHẢI khai báo tập trung trong một mệnh đề `EXISTS V1, V2 :` đặt NGAY SAU dấu `.` (trước toàn bộ công thức); chỉ mệnh đề phủ định (\"thiếu...\", \"không có...\") mới dùng `NOT EXISTS V : REL(X, V)`.\n"
        "3. Chỉ dùng tên quan hệ hợp lệ đúng thứ tự `(domain, range)`.\n"
        "4. CHỈ đặt chuỗi trong ngoặc kép `\"...\"` cho mã định danh thật có trong câu hỏi hoặc `linked_entities` (MST, số hóa đơn, số tài khoản). TUYỆT ĐỐI KHÔNG đặt cụm từ mô tả chung như `\"một ngành nghề kinh doanh\"` làm hằng số — phải khai báo biến trong `EXISTS` (VD: `EXISTS T, S : SELLER_IN(C, T) AND OPERATES_IN(C, S)`).\n"
        "Ví dụ chuẩn:\n"
        '- ?C . EXISTS T, I : SELLER_IN(C, T) AND DOCUMENTED_BY(T, I)\n'
        '- ?C . EXISTS B, C2 : USES_BANK(C, B) AND USES_BANK(C2, B)\n'
        '- ?C . EXISTS T : SELLER_IN(C, T) AND NOT EXISTS I : DOCUMENTED_BY(T, I)\n'
        f"Các quan hệ hợp lệ: {schema_lines}\n"
        f"Thực thể liên kết sẵn: {json.dumps(links, ensure_ascii=False)}\n"
        f"Câu hỏi: {q_stripped}\n"
        'Trả về đúng JSON: {"dsl": "..."}'
    )

    last_error = ""
    candidate_dsl = ""
    transient_retried = False
    for attempt in range(max_repairs + 1):
        prompt = base_prompt if attempt == 0 else (
            f"{base_prompt}\n"
            f"Truy vấn trước ({candidate_dsl}) bị lỗi ontology/cú pháp: {last_error}\n"
            "Hãy sửa lại: giữ đúng 1 biến mục tiêu trước `.`, gom biến dương vào `EXISTS v1, v2 :` ngay sau `.`, chỉ dùng `NOT EXISTS v : ...` cho vế phủ định và không đặt cụm mô tả chung thành hằng số, sau đó trả về JSON {\"dsl\": \"...\"}."
        )
        for net_try in range(2):
            try:
                candidate_dsl = _call_ollama_nl2dsl(
                    prompt,
                    url=resolved_url,
                    model=resolved_model,
                    timeout_seconds=effective_timeout,
                )
                break
            except TimeoutError as exc:
                if net_try == 0 and not transient_retried:
                    transient_retried = True
                    continue
                return NL2DSLResult(
                    question=question,
                    dsl=candidate_dsl,
                    source="unmatched",
                    repair_attempts=attempt,
                    linked_entities=links,
                    valid=False,
                    error=f"Ollama NL2DSL unavailable: {type(exc).__name__}: {exc}",
                )
            except (HTTPError, URLError, OSError, ValueError, json.JSONDecodeError) as exc:
                return NL2DSLResult(
                    question=question,
                    dsl=candidate_dsl,
                    source="unmatched",
                    repair_attempts=attempt,
                    linked_entities=links,
                    valid=False,
                    error=f"Ollama NL2DSL unavailable: {type(exc).__name__}: {exc}",
                )

        ok, err = _validate_dsl(candidate_dsl)
        if ok:
            return NL2DSLResult(
                question=question,
                dsl=candidate_dsl,
                source="ollama_nl2dsl",
                repair_attempts=attempt,
                linked_entities=links,
                valid=True,
                error=None,
            )
        last_error = err or "DSL validation failed"

    return NL2DSLResult(
        question=question,
        dsl=candidate_dsl,
        source="unmatched",
        repair_attempts=max_repairs,
        linked_entities=links,
        valid=False,
        error=last_error,
    )
