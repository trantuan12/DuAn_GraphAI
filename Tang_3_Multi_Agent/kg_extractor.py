"""Tier 3 [MODE: KG_EXTRACT] Neuro-Symbolic Working Knowledge Graph Extractor.

Extracts structured `{nodes, edges}` JSON from unstructured Vietnamese/English financial
or legal text (BCTC notes, contracts, company profiles), strictly verifies exact
`evidence_span` substrings and endpoint grounding, enforces HITL `pending` gating
for uncertain/unverified relations, and falls back honestly when Ollama is unavailable.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, Field

from .local_reasoner import assert_ollama_url_allowed, build_ollama_headers

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
DEFAULT_OLLAMA_MODEL = "graphai-qwen38-27b"
FALLBACK_OLLAMA_MODELS: tuple[str, ...] = ("graphai-qwen38-27b", "graphai-qwen3", "graphai-qwen2.5", "qwen2.5:3b")

KG_EXTRACT_ALLOWED_NODE_TYPES: tuple[str, ...] = (
    "Company",
    "Person",
    "Invoice",
    "BankAccount",
    "Address",
    "Contract",
    "Asset",
    "RegulatoryBody",
    "Other",
)

KG_EXTRACT_ALLOWED_RELATIONS: tuple[str, ...] = (
    "ISSUED",
    "RECEIVED_BY",
    "SETTLED_BY",
    "USES_BANK",
    "REGISTERED_AT",
    "DIRECTS",
    "OWNS_STAKE",
    "SUBSIDIARY_OF",
    "RELATED_PARTY",
    "CONTRACTED_WITH",
    "SUPPLIES_TO",
    "PAID_TO",
    "GUARANTEES",
    "SUBJECT_TO",
)

_ALLOWED_REL_SET = frozenset(KG_EXTRACT_ALLOWED_RELATIONS)
_ALLOWED_NODE_TYPE_SET = frozenset(KG_EXTRACT_ALLOWED_NODE_TYPES)
_CONTRACT_PARTY_TYPES = {"Company", "Person", "RegulatoryBody"}
_CONTRACT_WARNING = "Loại CONTRACTED_WITH vì chứng cứ chưa xác định đủ hai bên ký"
_REGISTERED_AT_RE = re.compile(
    r"\b(?:co|dat|dang ky|dat dia chi)\s+tru so(?: chinh)?(?: tai| o)?(?:\s|:)|"
    r"\b(?:dang ky|dang ky kinh doanh)(?: tai| o)\s|"
    r"\btru so(?: chinh| giao dich| lam viec)?(?:\s+duoc)?(?:\s+dat)?(?: tai| o)\s|"
    r"\b(?:dia chi(?:\s+tru so(?:\s+chinh)?)?(?:\s+cua\s+cong\s+ty)?|tru so(?:\s+chinh|\s+giao dich|\s+lam viec)?)\s*:|"
    r"\bco\s+dia\s+chi\s+(?:tai|o)\s|"
    r"\b(?:registered (?:office|address)(?: is| at| in)*|registered (?:at|in)|"
    r"headquartered (?:at|in)|headquarters (?:are|is) (?:at|in))\b"
)
_INVALID_COMPANY_EXACT_RE = re.compile(
    r"^(?:cong ty|ngan hang|tap doan|tong cong ty|cong ty con|cac cong ty con|"
    r"cong ty me|cong ty lien ket|cong ty lien doanh|ben lien quan|cac ben lien quan|"
    r"ben thu ba|doi tac|ban giam doc|ban tong giam doc|hoi dong quan tri|hdqt|"
    r"ban kiem soat|bo tai chinh|bao cao tai chinh.*|company|bank|group|subsidiary|"
    r"parent company|related party|board of directors)$"
)
_INVALID_COMPANY_FRAGMENT_RE = re.compile(
    r"\b(?:chiu trach nhiem|duoc thanh lap theo|hoat dong theo giay|chuyen ve tang|"
    r"se tiep tuc hoat dong|ap dung cac chuan muc|la cong ty kiem toan cho|"
    r"quy\s+[1-4iv]+\s+nam\s+\d{4}\s+lai|lai\s+[\d.,]+\s+ty\s+dong|lo\s+[\d.,]+\s+ty\s+dong)\b"
)
_ACCOUNTING_BOILERPLATE_RE = re.compile(
    r"\b(?:chuan muc ke toan|che do ke toan|he thong ke toan|thong tu(?:\s+so)?\s*(?:200|45|53)\b|"
    r"quy dinh phap ly co lien quan|vas|ifrs)\b"
)
_OWNS_STAKE_RE = re.compile(
    r"\b(?:so huu|nam giu|ty le so huu|gop von|co phan|von dieu le|cong ty con|"
    r"owns?|owned|holds?|holding|stake|shares?|ownership|equity)\b|%"
)
_DIRECTS_RE = re.compile(
    r"\b(?:chu tich|tong giam doc|pho tong giam doc|giam doc|thanh vien|"
    r"hoi dong quan tri|hdqt|nguoi dai dien|ke toan truong|"
    r"director|ceo|cfo|chairman|chairperson|president|executive|manages?)\b"
)


_LEGAL_STATUTE_TITLE_RE = re.compile(
    r"^(?:bo\s+luat|luat|nghi\s+dinh|thong\s+tu|quyet\s+dinh|phap\s+lenh|nghi\s+quyet)\b"
)


def _is_invalid_company_label(label: str) -> bool:
    folded = normalize_doc_text(_fold_text(label)).strip(" .,:;|*-–—•\"'()“”")
    if not folded:
        return True
    if _INVALID_COMPANY_EXACT_RE.match(folded):
        return True
    if _INVALID_COMPANY_FRAGMENT_RE.search(folded):
        return True
    if _LEGAL_STATUTE_TITLE_RE.match(folded):
        return True
    if re.match(r"^(?:tai\s|tp\.\s*|thanh pho\s|tinh\s)", folded):
        return True
    return False
_EXPLICIT_SIGNING_RE = re.compile(
    r"^(?P<signer>(?:Công ty|CTCP|Tập đoàn) [^,.;\n]{1,110}?) đã ký hợp đồng[^,.;\n]{0,100}?"
    r" với (?P<partner>(?:Công ty|CTCP|Tập đoàn) [^,.;\n]{1,110}?)"
    r"(?= (?:trị giá|với giá|ngày|vào ngày)\b|[,.!?;]|$)"
)
_VI_ORG_PREFIX_RE = re.compile(r"^(?:Công ty(?: (?:Cổ phần|CP|TNHH(?: MTV)?))?|CTCP|Tập đoàn) ")
_EN_EXPLICIT_SIGNING_RE = re.compile(
    r"\b(?:agreement|contract)(?:\s+\([^()\n]{1,100}\))?\s+(?:is\s+)?"
    r"(?:entered into|made|executed)\s+(?:by and between|between|by)\s+"
    r"(?P<signer>[^!?;\n]{1,110}?)\s+and\s+(?P<partner>[^!?;\n]{1,110}?)"
    r"(?=\s+(?:effective|dated|as of|under|governed)\b|[.!?]?$)",
    re.IGNORECASE,
)
_EN_ORG_SUFFIX_RE = re.compile(r"\b(?:Inc\.?|Corp\.?|Corporation|Ltd\.?|Limited|LLC|LLP|LP|PLC|Company|GmbH)$", re.I)
_KG_SENTENCE_BREAK_RE = re.compile(
    r"(?<!\bQ\.)(?<!\bP\.)(?<!\bTX\.)"
    r"(?<!\bTP\.)(?<!\bInc\.)(?<!\bCorp\.)(?<!\bLtd\.)(?<!\bCo\.)(?<!\bMr\.)(?<!\bMrs\.)(?<!\bMs\.)(?<!\bDr\.)"
    r"(?<=[.!?;])\s+|\r?\n+",
    re.IGNORECASE,
)
_SUBSIDIARY_RE = re.compile(r"\b(?:cong ty con|cong ty me|subsidiary|parent company)\b")
_ACCOUNT_ACTION_RE = re.compile(
    r"\b(?:(?:su dung|dung|mo|so huu|duy tri|co)\s+tai khoan|"
    r"(?:uses?|using|opened|held|holds?|maintains?|established)\b[^.!?;]{0,30}\baccount)\b"
)
_BANK_CONTEXT_RE = re.compile(
    r"\b(?:ngan hang|vietcombank|bidv|vietinbank|techcombank|acb|mb\s*bank|agribank|vpbank|"
    r"bank|banking|iban|swift|stk|so tai khoan|tai khoan ngân hàng|tai khoan ngan hang|account number)\b"
    r"|\b\d{8,20}\b"
)
_ACCOUNT_LABEL_RE = re.compile(r"\b(?:tai khoan|stk|account)\b|\b\d{8,20}\b")
_CLAUSE_BOUNDARY_RE = re.compile(
    r"(?<!\bTP\.)(?<!\bQ\.)(?<!\bP\.)(?<!\bTX\.)"
    r"(?<!\bInc\.)(?<!\bCorp\.)(?<!\bLtd\.)(?<!\bCo\.)(?<!\bMr\.)(?<!\bMrs\.)(?<!\bMs\.)(?<!\bDr\.)"
    r"(?<=[.!?;])\s+|\b(?:was told|were told|cho biet rang)\b",
    re.IGNORECASE,
)
_TENTATIVE_MODIFIERS = (
    "dự kiến",
    "du kien",
    "có thể",
    "co the",
    "nếu",
    "nếu được",
    "đề xuất",
    "de xuat",
    "nghi vấn",
    "nghi van",
    "chưa xác nhận",
    "chua xac nhan",
    "proposed",
    "may ",
    "might ",
    "alleged",
    "potential",
    "conditional",
    "permitted to",
    "subject to approval",
)


class KGNodeDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(min_length=1, max_length=128)
    type: Literal[
        "Company",
        "Person",
        "Invoice",
        "BankAccount",
        "Address",
        "Contract",
        "Asset",
        "RegulatoryBody",
        "Other",
    ]
    label: str = Field(min_length=1, max_length=256)
    properties: dict[str, Any] = Field(default_factory=dict)


class KGEdgeDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    source: str = Field(min_length=1, max_length=128)
    target: str = Field(min_length=1, max_length=128)
    type: str = Field(min_length=1, max_length=64)
    confidence: float = Field(ge=0.0, le=1.0)
    review_status: Literal["accepted", "pending", "rejected"] = "pending"
    source_doc_id: str = Field(min_length=1, max_length=128)
    evidence_span: str = Field(min_length=1, max_length=1000)
    char_start: int | None = None
    char_end: int | None = None
    validation_notes: list[str] = Field(default_factory=list)


class KGExtractionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_doc_id: str
    nodes: list[KGNodeDraft]
    edges: list[KGEdgeDraft]
    extraction_source: Literal["ollama_kg_extract", "deterministic_fallback"]
    model_name: str
    accepted_count: int
    pending_count: int
    rejected_count: int
    warnings: list[str] = Field(default_factory=list)


def normalize_doc_text(text: str) -> str:
    """Normalize internal whitespace deterministically for exact span verification."""
    return " ".join(str(text or "").split())


def _fold_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", str(text or ""))
    no_marks = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return no_marks.replace("đ", "d").replace("Đ", "D").lower()


def _label_tokens(label: str, props: dict[str, Any] | None = None) -> list[str]:
    tokens: list[str] = []
    folded_full = _fold_text(label).strip()
    if len(folded_full) >= 3:
        tokens.append(folded_full)
    # Strip common corporate prefixes to allow short aliases like "Nam Phát" vs "CTCP Nam Phát"
    stripped = re.sub(
        r"\b(cong ty co phan|cong ty tnhh|ctcp|cty|tnhh|tap doan|ngan hang|bank|corp|corporation|inc|ltd|llc|co\.?)\b",
        " ",
        folded_full,
    )
    for part in re.findall(r"[a-z0-9]{2,}", stripped):
        if part not in tokens and part not in {"va", "and", "the", "for", "of"}:
            tokens.append(part)
    if props:
        for key in ("tax_id", "ticker", "account_number", "code"):
            val = props.get(key)
            if isinstance(val, str) and len(val.strip()) >= 2:
                tokens.append(_fold_text(val.strip()))
    return tokens


def _find_exact_span(span: str, source_text: str) -> tuple[str | None, int | None, int | None]:
    raw_span = str(span or "").strip()
    if len(raw_span) < 8:
        return None, None, None
    idx = source_text.find(raw_span)
    if idx >= 0:
        return raw_span, idx, idx + len(raw_span)
    pattern = r"\s+".join(re.escape(word) for word in raw_span.split())
    match = re.search(pattern, source_text, re.IGNORECASE)
    if match:
        return match.group(), match.start(), match.end()
    return None, None, None


def _mentions_label(label: str, text: str) -> bool:
    label = normalize_doc_text(_fold_text(label))
    return bool(label and re.search(rf"(?<!\w){re.escape(label)}(?!\w)", text))


def _mentions_node(node: KGNodeDraft, folded_text: str) -> bool:
    label = _fold_text(node.label)
    alias = _ORG_PREFIX_RE.sub("", label) if node.type == "Company" else label
    return _mentions_label(label, folded_text) or (len(alias) >= 3 and _mentions_label(alias, folded_text))


def _explicit_signing_payload(text: str, source_doc_id: str) -> dict[str, Any]:
    """Recover a plainly stated signing event when the model omits the counterparty."""
    nodes, edges = [], []
    for sentence in _KG_SENTENCE_BREAK_RE.split(text):
        match = _EXPLICIT_SIGNING_RE.match(sentence.strip()) or _EN_EXPLICIT_SIGNING_RE.search(sentence)
        if not match:
            continue
        labels = [match[role].strip(" ,") for role in ("signer", "partner")]
        if match.re is _EN_EXPLICIT_SIGNING_RE:
            valid_names = all(_EN_ORG_SUFFIX_RE.search(label) for label in labels)
        else:
            # Require proper names after the legal prefix, not trailing descriptive clauses.
            names = [_VI_ORG_PREFIX_RE.sub("", label).split() for label in labels]
            valid_names = all(parts and all(word[0].isupper() or word[0].isdigit() or word == "và" for word in parts)
                              for parts in names)
        if not valid_names or _canonical_entity_key("Company", labels[0]) == _canonical_entity_key("Company", labels[1]):
            continue
        ids = [f"signing_{len(nodes) + index}" for index in range(2)]
        nodes.extend({"id": node_id, "type": "Company", "label": label} for node_id, label in zip(ids, labels))
        edges.append(dict(source=ids[0], target=ids[1], type="CONTRACTED_WITH", confidence=0.95,
                          review_status="accepted", source_doc_id=source_doc_id, evidence_span=sentence.strip()))
    return {"nodes": nodes, "edges": edges}


# Only complete, single-assertion sentences with named endpoints qualify for recovery.
_CAPITAL = "A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚÝĂĐĨŨƠƯ" + "".join(chr(i) for i in range(0x1EA0, 0x1EFA, 2))
_NAME = rf"[{_CAPITAL}][^\W_]*(?: [{_CAPITAL}][^\W_]*){{0,9}}"
_ORG = rf"(?:Công ty(?: Cổ phần| CP| TNHH)?|CTCP|Tập đoàn) {_NAME}"
_VI_FACTS = (
    ("DIRECTS", "Person", "Company", rf"(?:Ông|Bà) ({_NAME}) làm (?:Tổng )?Giám đốc(?: điều hành)? tại ({_ORG})"),
    ("REGISTERED_AT", "Company", "Address", rf"({_ORG}) (?:có|đặt) trụ sở(?: chính)? tại (\d+\w* {_NAME}(?:, (?:TP\. )?{_NAME}(?: \d+)?)*)"),
    ("USES_BANK", "Company", "BankAccount", rf"({_ORG}) sử dụng tài khoản(?: ngân hàng)? (\d{{8,20}}) tại Ngân hàng {_NAME}(?: để thanh toán)?"),
    ("SUBSIDIARY_OF", "Company", "Company", rf"({_ORG}) là công ty con của ({_ORG})"),
    ("OWNS_STAKE", "Company", "Company", rf"({_ORG}) sở hữu (?:100|[1-9]\d?)% cổ phần tại ({_ORG})"),
    ("CONTRACTED_WITH", "Company", "Company", rf"Dự kiến(?: năm tới)?, ({_ORG}) sẽ đàm phán ký hợp đồng(?: cung cấp [a-zà-ỹđ ]{{1,45}})? với ({_ORG})"),
)


def _complete_explicit_facts(payload: dict[str, Any], chunk: str, doc_id: str) -> dict[str, Any]:
    for sentence in _KG_SENTENCE_BREAK_RE.split(chunk):
        span = sentence.strip()
        for rel, left, right, pattern in _VI_FACTS:
            match = re.fullmatch(pattern + r"\.?", span)
            if not match:
                continue
            candidate = validate_kg_extraction({
                "nodes": [{"id": "a", "label": match[1], "type": left},
                          {"id": "b", "label": match[2], "type": right}],
                "edges": [{"source": "a", "target": "b", "type": rel, "confidence": 0.95,
                           "review_status": "pending" if rel == "CONTRACTED_WITH" else "accepted",
                           "evidence_span": span}],
            }, chunk, doc_id)
            if not candidate.edges:
                continue
            fact = candidate.edges[0]
            same = [e for e in payload["edges"] if e["type"] == rel and
                    fact.char_start <= e["char_start"] < fact.char_end]
            labels = {n["id"]: n["label"] for n in payload["nodes"]}
            if any(labels[e["source"]] == match[1] and labels[e["target"]] == match[2]
                   and e["review_status"] == fact.review_status and e["evidence_span"] == span for e in same):
                continue
            # Replace only competing readings of this single assertion. Preserve review holds.
            if any(e["review_status"] == "pending" for e in same):
                fact.review_status = "pending"
            fact.validation_notes.append("Quy tắc bổ sung từ câu nguyên văn có hai đầu mút rõ ràng.")
            payload["edges"] = [e for e in payload["edges"] if e not in same]
            replaced = {e["target"] for e in same if right == "Address" and match[2].startswith(labels[e["target"]] + ",")}
            used = {e[key] for e in payload["edges"] for key in ("source", "target")}
            payload["nodes"] = [n for n in payload["nodes"] if n["id"] not in replaced - used]
            payload = _merge_kg_payloads([payload, candidate.model_dump()])
    return payload


def _contract_pairs(result: KGExtractionResult) -> set[tuple[str, str]]:
    labels = {node.id: _canonical_entity_key(node.type, node.label) for node in result.nodes}
    return {(labels[edge.source], labels[edge.target]) for edge in result.edges if edge.type == "CONTRACTED_WITH"}


_ISSUER_HEADING = re.compile(r"\s*((?:Tổng )?(?:Công ty|CTCP|Tập đoàn) ([^.;!?\n]{2,145}?))(?:\s*<br\s*/?>\s*Ký ngày)?[.\n]\s*", re.I)
_BOARD_HEADING = re.compile(r"^(?:#{1,6}\s*)?(?:ban (?:tong )?giam doc|hoi dong quan tri|nguoi dai dien theo phap luat)\b")


def _context_span(text: str, start: int, end: int, rel: str, src: KGNodeDraft,
                  tgt: KGNodeDraft) -> tuple[int, int] | None:
    """Recover only contiguous evidence tied to the current assertion."""
    span = text[start:end]
    if rel == "REGISTERED_AT" and tgt.type == "Address":
        if not re.search(r"\b(?:tp|q|p|tx)\.$", span, re.I):
            return None
        # The actual address must overlap the cut and end in the same field.
        addr = tgt.label
        pos = text.find(addr, start, end + len(addr))
        if (start <= pos < end < pos + len(addr) and pos + len(addr) - start <= 1000
                and not _KG_SENTENCE_BREAK_RE.search(addr) and ":" not in addr):
            return start, pos + len(addr)
        return None

    if rel not in {"DIRECTS", "OWNS_STAKE"} or end > 1000:
        return None
    issuer = tgt if rel == "DIRECTS" else src
    if issuer.type != "Company" or _mentions_node(issuer, _fold_text(span)):
        return None
    # Exactly one named issuer heading at the start of this window.
    head = _ISSUER_HEADING.match(text)
    if (not head or head.end() > start or _fold_text(head[1]) != _fold_text(issuer.label)
            or re.search(r"\b(?:Công ty|CTCP|Tập đoàn)\b", head[2], re.I)):
        return None
    body = normalize_doc_text(_fold_text(text[head.end():end]))
    if rel == "DIRECTS":
        if not _BOARD_HEADING.match(body):
            return None
        if re.search(r"\b(?:cong ty(?! trong nam\b)|ctcp|tap doan)\b|#{2,}", body.lstrip("#")):
            return None
        name = re.escape(_fold_text(src.label))
        if not re.search(rf"\b{name}\s*[,—:–-]?\s*(?:pho )?(?:tong )?(?:giam doc|chu tich)\b", _fold_text(span)):
            return None
    else:
        if tgt.type != "Company" or not _mentions_node(tgt, body):
            return None
        has_single_span = not _KG_SENTENCE_BREAK_RE.search(span) and not text[head.end():start].strip()
        if has_single_span:
            if len(re.findall(r"\b(?:cong ty|ctcp|tap doan)\b", body.replace("cong ty nay", ""))) != 2:
                return None
            subject = re.search(r"\bcong ty (?:da |dang )?(?:tien hanh )?(?:ky (?:ket )?hop dong mua|mua|nam giu|so huu)\b", body)
            if not subject or not _mentions_node(tgt, body[subject.end():]):
                return None
            if (not re.search(r"\b(?:nam giu|so huu)\s+(?:100|[1-9]\d?(?:[.,]\d+)?)\s*%", body)
                    or re.search(r"\b(?:khong|chua|phu nhan|da ban|thoai von)\b", body)):
                return None
        else:
            # V4/Q04: Allow bounded multi-sentence ownership recovery when the issuer heading
            # uniquely scopes an explicit share/percentage stake assertion in the contiguous paragraph.
            if not re.search(r"\bcong ty\s+(?:nam giu|so huu)\s+(?:[\d.,]+\s*co phan\s+voi\s+ty le so huu(?:\s+la)?\s*)?(?:100|[1-9]\d?(?:[.,]\d+)?)\s*%", body):
                return None
            if re.search(r"\b(?:khong\s+(?:nam giu|so huu)|chua\s+(?:nam giu|so huu)|phu nhan|da ban|thoai von)\b", body):
                return None
            if re.search(r"\b(?:nam giu|so huu)\b[^.]{0,120}\b0\s*%", body):
                return None
            if re.search(r"\bdoi ten\s+(?:tu|thanh)\b", body):
                return None
            # Reject if ANY named third-party company appears in body outside `tgt` mentions
            tgt_folded = normalize_doc_text(_fold_text(tgt.label))
            tgt_alias = _ORG_PREFIX_RE.sub("", tgt_folded).strip()
            body_wo_tgt = body.replace(tgt_folded, " ")
            if len(tgt_alias) >= 3:
                body_wo_tgt = re.sub(rf"(?<!\w){re.escape(tgt_alias)}(?!\w)", " ", body_wo_tgt)
            for phrase in ("cong ty nay", "cong ty lien ket", "cong ty con", "cong ty me"):
                body_wo_tgt = body_wo_tgt.replace(phrase, " ")
            if re.search(r"\b(?:cong ty\s+(?:cp|co phan|tnhh)|ctcp|tap doan)\b", body_wo_tgt):
                return None
            if re.search(r"\bva\s+cong ty\b", body_wo_tgt):
                return None
            return head.start(1), end
    return head.start(1), end


def validate_kg_extraction(
    raw_payload: dict[str, Any],
    source_text: str,
    source_doc_id: str,
    *,
    auto_accept_threshold: float = 0.85,
    extraction_source: Literal["ollama_kg_extract", "deterministic_fallback"] = "ollama_kg_extract",
    model_name: str = "deterministic",
) -> KGExtractionResult:
    """Validate and ground extracted KG nodes & edges against exact source_text."""
    folded_source = normalize_doc_text(_fold_text(source_text))
    warnings: list[str] = []

    raw_nodes = raw_payload.get("nodes") if isinstance(raw_payload, dict) else []
    raw_edges = raw_payload.get("edges") if isinstance(raw_payload, dict) else []
    if not isinstance(raw_nodes, list):
        raw_nodes = []
    if not isinstance(raw_edges, list):
        raw_edges = []

    nodes: list[KGNodeDraft] = []
    node_map: dict[str, KGNodeDraft] = {}
    for item in raw_nodes:
        if not isinstance(item, dict):
            continue
        nid = str(item.get("id") or "").strip()
        label = str(item.get("label") or "").strip()
        if not nid or not label or nid in node_map or len(nid) > 128 or len(label) > 256:
            continue
        ntype = str(item.get("type") or "Other").strip()
        if ntype == "Person" and label.endswith(" Giám") and label + " đốc" in source_text:
            label = label.removesuffix(" Giám")
        if ntype not in _ALLOWED_NODE_TYPE_SET:
            ntype = "Other"
        props = item.get("properties")
        clean_props = dict(props) if isinstance(props, dict) else {}
        node = KGNodeDraft(id=nid, type=ntype, label=label, properties=clean_props)  # type: ignore[arg-type]
        if not _mentions_node(node, folded_source):
            warnings.append(f"Loại nút thiếu tên trong văn bản nguồn: {nid}")
            continue
        if (ntype == "Contract" and _EXPLICIT_SIGNING_RE.match(label)) or (
            ntype == "Company" and _is_invalid_company_label(label)
        ):
            warnings.append(f"Loại nút có nhãn sai loại thực thể: {nid}")
            continue
        nodes.append(node)
        node_map[nid] = node

    edges: list[KGEdgeDraft] = []
    seen_edge_sigs: set[tuple[str, str, str, str]] = set()
    rejected_count = 0

    for item in raw_edges:
        if not isinstance(item, dict):
            rejected_count += 1
            continue
        src = str(item.get("source") or "").strip()
        tgt = str(item.get("target") or "").strip()
        rtype = str(item.get("type") or "").strip().upper()
        if src not in node_map or tgt not in node_map:
            rejected_count += 1
            warnings.append(f"Loại cạnh treo không tồn tại nút: {src} -> {tgt} ({rtype})")
            continue
        if src == tgt:
            rejected_count += 1
            warnings.append(f"Loại cạnh tự nối vòng (self-loop): {src} ({rtype})")
            continue
        if rtype not in _ALLOWED_REL_SET:
            rejected_count += 1
            warnings.append(f"Loại quan hệ ngoài ontology: {rtype}")
            continue

        matched_span, c_start, c_end = _find_exact_span(str(item.get("evidence_span") or ""), source_text)
        if matched_span is None or len(matched_span) > 1000:
            rejected_count += 1
            warnings.append(f"Loại cạnh thiếu hoặc sai lệch evidence_span nguyên văn: {src} -[{rtype}]-> {tgt}")
            continue

        extended = _context_span(source_text, c_start, c_end, rtype, node_map[src], node_map[tgt])
        if extended:
            c_start, c_end = extended
            matched_span = source_text[c_start:c_end]
        dedup_sig = (src, tgt, rtype, matched_span)
        if dedup_sig in seen_edge_sigs:
            continue
        seen_edge_sigs.add(dedup_sig)

        try:
            conf = float(item.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        conf = max(0.0, min(1.0, round(conf, 4)))

        raw_status = str(item.get("review_status") or "pending").strip().lower()
        status: Literal["accepted", "pending", "rejected"] = (
            "accepted" if raw_status == "accepted" else "pending"
        )
        notes: list[str] = []
        if extended:
            status = "pending"
            notes.append("V4: mở rộng trích đoạn nguyên văn theo ngữ cảnh, cần người duyệt kiểm tra.")

        span_folded = normalize_doc_text(_fold_text(matched_span))
        src_node, tgt_node = node_map[src], node_map[tgt]
        if rtype == "CONTRACTED_WITH" and not (
            src_node.type in _CONTRACT_PARTY_TYPES and tgt_node.type in _CONTRACT_PARTY_TYPES
            and any(
                _mentions_node(src_node, clause) and _mentions_node(tgt_node, clause)
                and re.search(r"\b(?:hop dong|thoa thuan|hop tac|contracts?|contracted|agreements?)\b", clause)
                and not re.search(r"\b(?:khong|chua|never|not|no)\b.{0,36}\b(?:ky|hop tac|sign\w*|contracts?|agreements?)\b", clause)
                for clause in _CLAUSE_BOUNDARY_RE.split(span_folded)
            )
        ):
            rejected_count += 1
            warnings.append(f"{_CONTRACT_WARNING}: {src} -> {tgt}")
            continue
        if rtype == "REGISTERED_AT":
            cue = _REGISTERED_AT_RE.search(span_folded)
            if not (
                src_node.type == "Company" and tgt_node.type == "Address" and cue
                and _mentions_node(src_node, span_folded)
                and _mentions_node(tgt_node, span_folded[cue.end():])
                and not re.search(r"\b(?:khong|chua|not|never)\s+(?:co |dat |duoc |been |is )?$", span_folded[:cue.start()])
            ):
                rejected_count += 1
                warnings.append(f"Loại REGISTERED_AT thiếu căn cứ đăng ký hoặc trụ sở: {src} -> {tgt}")
                continue
        if rtype == "RELATED_PARTY" and not re.search(
            r"\b(?:ben lien quan|doi tac lien quan|related part(?:y|ies)|affiliate[ds]?|under common control)\b",
            span_folded,
        ):
            rejected_count += 1
            warnings.append(f"Loại RELATED_PARTY thiếu căn cứ về bên liên quan: {src} -> {tgt}")
            continue
        if rtype == "SUBSIDIARY_OF" and not (
            src_node.type == tgt_node.type == "Company" and _SUBSIDIARY_RE.search(span_folded)
            and _mentions_node(src_node, span_folded) and _mentions_node(tgt_node, span_folded)
        ):
            rejected_count += 1
            warnings.append(f"Loại SUBSIDIARY_OF khi nguồn chưa nêu quan hệ công ty mẹ–con: {src} -> {tgt}")
            continue
        if rtype == "SUBJECT_TO" and _ACCOUNTING_BOILERPLATE_RE.search(normalize_doc_text(_fold_text(tgt_node.label))):
            rejected_count += 1
            warnings.append(f"Loại SUBJECT_TO vì mục tiêu là chuẩn mực/chế độ kế toán chung: {src} -> {tgt}")
            continue
        if rtype == "OWNS_STAKE":
            if not (
                _OWNS_STAKE_RE.search(span_folded)
                and _mentions_node(src_node, span_folded)
                and _mentions_node(tgt_node, span_folded)
            ):
                rejected_count += 1
                warnings.append(f"Loại OWNS_STAKE thiếu căn cứ sở hữu/góp vốn: {src} -> {tgt}")
                continue
            if re.search(r"\b(?:khong|chua)\s+(?:nam giu|so huu)\b|\b(?:nam giu|so huu)\s+0(?:[.,]0+)?\s*%", span_folded):
                rejected_count += 1
                warnings.append(f"Loại OWNS_STAKE bị phủ định hoặc tỷ lệ 0%: {src} -> {tgt}")
                continue
            if re.search(r"\bchua\s+gop\s+von\b", span_folded):
                status = "pending"
                notes.append("Nguồn nêu đã xác lập tỷ lệ sở hữu nhưng chưa góp vốn -> giữ pending chờ xác minh.")
        if rtype == "DIRECTS" and not (
            src_node.type == "Person"
            and tgt_node.type == "Company"
            and _DIRECTS_RE.search(span_folded)
            and _mentions_node(src_node, span_folded)
            and _mentions_node(tgt_node, span_folded)
        ):
            rejected_count += 1
            warnings.append(f"Loại DIRECTS thiếu căn cứ vai trò điều hành Person -> Company: {src} -> {tgt}")
            continue
        if rtype == "USES_BANK":
            matching_bank_clause = any(
                _ACCOUNT_ACTION_RE.search(clause)
                and _BANK_CONTEXT_RE.search(clause)
                and _mentions_node(src_node, clause)
                and _mentions_node(tgt_node, clause)
                for clause in _CLAUSE_BOUNDARY_RE.split(span_folded)
            )
            if tgt_node.type != "BankAccount":
                # Only normalize to BankAccount when BOTH entity label names an account AND clause proves banking context
                if matching_bank_clause and _ACCOUNT_LABEL_RE.search(_fold_text(tgt_node.label)):
                    tgt_node = tgt_node.model_copy(update={"type": "BankAccount"})
                    node_map[tgt] = tgt_node
                    for idx_n, n_obj in enumerate(nodes):
                        if n_obj.id == tgt:
                            nodes[idx_n] = tgt_node
                            break
                else:
                    rejected_count += 1
                    warnings.append(f"Loại USES_BANK vì chứng cứ chưa gắn tài khoản với bên sử dụng: {src} -> {tgt}")
                    continue
            elif not any(
                _ACCOUNT_ACTION_RE.search(clause) and _mentions_node(src_node, clause) and _mentions_node(tgt_node, clause)
                for clause in _CLAUSE_BOUNDARY_RE.split(span_folded)
            ):
                rejected_count += 1
                warnings.append(f"Loại USES_BANK vì chứng cứ chưa gắn tài khoản với bên sử dụng: {src} -> {tgt}")
                continue
        src_tokens = _label_tokens(node_map[src].label, node_map[src].properties)
        tgt_tokens = _label_tokens(node_map[tgt].label, node_map[tgt].properties)
        src_hit = any(tok in span_folded for tok in src_tokens) if src_tokens else False
        tgt_hit = any(tok in span_folded for tok in tgt_tokens) if tgt_tokens else False

        if not (src_hit and tgt_hit):
            status = "pending"
            notes.append("evidence_span chưa nhắc đủ cả 2 thực thể đầu-cuối -> ép pending để HITL kiểm tra.")
        if conf < auto_accept_threshold:
            status = "pending"
            notes.append(f"Độ tin cậy {conf:.2f} < ngưỡng {auto_accept_threshold:.2f} -> giữ pending.")
        if any(mod in span_folded or mod in matched_span.lower() for mod in _TENTATIVE_MODIFIERS):
            status = "pending"
            notes.append("Ngữ cảnh chứa từ khóa dự kiến/điều kiện/chưa xác nhận -> ép pending.")

        edges.append(
            KGEdgeDraft(
                source=src,
                target=tgt,
                type=rtype,
                confidence=conf,
                review_status=status,
                source_doc_id=source_doc_id,
                evidence_span=matched_span,
                char_start=c_start,
                char_end=c_end,
                validation_notes=notes,
            )
        )

    accepted_count = sum(1 for e in edges if e.review_status == "accepted")
    pending_count = sum(1 for e in edges if e.review_status == "pending")
    return KGExtractionResult(
        source_doc_id=source_doc_id,
        nodes=nodes,
        edges=edges,
        extraction_source=extraction_source,
        model_name=model_name,
        accepted_count=accepted_count,
        pending_count=pending_count,
        rejected_count=rejected_count,
        warnings=warnings,
    )


def _deterministic_kg_fallback(text: str, source_doc_id: str) -> KGExtractionResult:
    """Honest rule-based fallback extractor marking all inferred edges as pending for HITL review."""
    norm = normalize_doc_text(text)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if len(s.strip()) >= 8]

    company_pattern = re.compile(
        r"\b(?:Công ty(?:\s+Cổ phần|\s+TNHH)?|CTCP|TNHH|Tập đoàn|Ngân hàng)\s+[A-ZÀ-Ỹ0-9][\wÀ-ỹ&\-\.\s]{2,55}",
        re.UNICODE,
    )
    mst_pattern = re.compile(r"\b(?:MST|mã số thuế)[:\s]*(\d{10}(?:-\d{3})?)\b", re.IGNORECASE)
    director_pattern = re.compile(
        r"\b(?:Giám đốc|Tổng Giám đốc|Chủ tịch HĐQT|Người đại diện pháp luật)[:\s]+([A-ZÀ-Ỹ][\wÀ-ỹ\s]{3,40})",
        re.UNICODE,
    )

    nodes_raw: list[dict[str, Any]] = []
    edges_raw: list[dict[str, Any]] = []
    company_ids: dict[str, str] = {}

    def ensure_company(name: str, tax_id: str | None = None) -> str:
        clean_name = re.sub(r"[,;:.]+$", "", normalize_doc_text(name))[:120]
        key = clean_name.lower()
        if key not in company_ids:
            cid = f"ent_co_{len(company_ids) + 1}"
            company_ids[key] = cid
            nodes_raw.append({
                "id": cid,
                "type": "Company",
                "label": clean_name,
                "properties": {"tax_id": tax_id} if tax_id else {},
            })
        elif tax_id:
            for n in nodes_raw:
                if n["id"] == company_ids[key] and not n["properties"].get("tax_id"):
                    n["properties"]["tax_id"] = tax_id
        return company_ids[key]

    for sent in sentences:
        found_companies = [m.group(0).strip() for m in company_pattern.finditer(sent)]
        mst_match = mst_pattern.search(sent)
        sent_cids = [
            ensure_company(cname, mst_match.group(1) if (idx == 0 and mst_match) else None)
            for idx, cname in enumerate(found_companies)
        ]

        dir_match = director_pattern.search(sent)
        if dir_match and sent_cids:
            person_name = re.sub(r"[,;:.]+$", "", normalize_doc_text(dir_match.group(1)))[:80]
            if len(person_name) >= 4:
                pid = f"ent_p_{len(nodes_raw) + 1}"
                nodes_raw.append({"id": pid, "type": "Person", "label": person_name, "properties": {}})
                edges_raw.append({
                    "source": pid,
                    "target": sent_cids[0],
                    "type": "DIRECTS",
                    "confidence": 0.68,
                    "review_status": "pending",
                    "source_doc_id": source_doc_id,
                    "evidence_span": sent[:500],
                })

        if len(sent_cids) >= 2 and sent_cids[0] != sent_cids[1]:
            lower_sent = _fold_text(sent)
            if "so huu" in lower_sent or "%" in sent or "co dong" in lower_sent:
                rel = "OWNS_STAKE"
            elif "cong ty con" in lower_sent or "cong ty me" in lower_sent:
                rel = "SUBSIDIARY_OF"
            elif "hoa don" in lower_sent or "xuat" in lower_sent:
                rel = "SUPPLIES_TO"
            elif "thanh toan" in lower_sent or "chuyen tien" in lower_sent:
                rel = "PAID_TO"
            elif "hop dong" in lower_sent or "ky ket" in lower_sent:
                rel = "CONTRACTED_WITH"
            elif "ben lien quan" in lower_sent:
                rel = "RELATED_PARTY"
            else:
                rel = ""
            if rel:
                edges_raw.append({
                    "source": sent_cids[0],
                    "target": sent_cids[1],
                    "type": rel,
                    "confidence": 0.62,
                    "review_status": "pending",
                    "source_doc_id": source_doc_id,
                    "evidence_span": sent[:500],
                })

    if not norm:
        return KGExtractionResult(
            source_doc_id=source_doc_id,
            nodes=[],
            edges=[],
            extraction_source="deterministic_fallback",
            model_name="deterministic_regex",
            accepted_count=0,
            pending_count=0,
            rejected_count=0,
            warnings=["Văn bản đầu vào rỗng."],
        )

    return validate_kg_extraction(
        {"nodes": nodes_raw, "edges": edges_raw},
        text,
        source_doc_id,
        extraction_source="deterministic_fallback",
        model_name="deterministic_regex",
    )


def _resolve_model_candidates(preferred_model: str | None = None) -> list[str]:
    primary = (preferred_model or os.getenv("GRAPHAI_OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL).strip()
    raw_fb = os.getenv("GRAPHAI_OLLAMA_FALLBACK_MODELS", "").strip()
    fallbacks = tuple(m.strip() for m in raw_fb.split(",") if m.strip()) if raw_fb else FALLBACK_OLLAMA_MODELS
    out: list[str] = []
    for c in (primary, *fallbacks):
        if c and c not in out:
            out.append(c)
    return out


_ORG_PREFIX_RE = re.compile(
    r"^(?:cong\s+ty\s+co\s+phan|cong\s+ty\s+tnhh\s+mtv|cong\s+ty\s+tnhh|"
    r"cong\s+ty\s+cp|doanh\s+nghiep\s+tu\s+nhan|cong\s+ty|tap\s+doan|"
    r"ctcp|tnhh|dntn|cp)\s+",
    re.IGNORECASE,
)


def _kg_windows(text: str) -> list[tuple[int, str]]:
    boundaries = [m.end() for m in _KG_SENTENCE_BREAK_RE.finditer(text)] + [len(text)]
    limit = 900
    # Keep a standalone issuer heading with the first assertion it scopes.
    if len(boundaries) > 1 and boundaries[1] <= limit and _ISSUER_HEADING.fullmatch(text[:boundaries[0]]):
        following = _fold_text(text[boundaries[0]:boundaries[1]])
        if _BOARD_HEADING.match(following) or re.search(r"\bcong ty (?:da |dang )?(?:tien hanh |nam giu|so huu|mua)", following):
            boundaries.pop(0)
    # Keep short prose focused on individual assertions, and keep Markdown rows together.
    separate_sentences = 160 < len(text) <= limit and 2 <= len(boundaries) <= 6 and "|" not in text
    windows = []
    start = 0
    while start < len(text):
        cap = start + limit
        ends = [end for end in boundaries if start < end <= cap and text[start:end].strip()]
        if ends:
            end = ends[0] if separate_sentences else ends[-1]
        else:
            end = min(cap, len(text))
            cut = text.rfind(" ", start + limit // 2, end)
            if cut >= 0:
                end = cut + 1
        raw = text[start:end]
        if raw.strip():
            windows.append((start + len(raw) - len(raw.lstrip()), raw.strip()))
        # Overlap by 1 sentence on multi-sentence dense documents (> 900 chars) to avoid boundary misses
        if end < len(text) and not separate_sentences and len(ends) >= 2 and ends[-2] > start:
            next_start = ends[-2]
        else:
            next_start = end
        start = next_start if next_start > start else end
    return windows


def _canonical_entity_key(ntype: str, label: str, properties: dict[str, Any] | None = None) -> str:
    props = properties or {}
    tax_id = str(props.get("tax_id") or "").strip()
    if tax_id and ntype == "Company":
        return f"Company:tax:{tax_id}"
    folded = _fold_text(label)
    stripped = _ORG_PREFIX_RE.sub("", folded).strip()
    core = stripped if len(stripped) >= 4 else folded
    return f"{ntype}:{core}"


def _merge_kg_payloads(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge multiple chunk KG payloads, deduplicating aliased entity names and remapping edges."""
    merged_nodes: list[dict[str, Any]] = []
    canon_to_node: dict[str, dict[str, Any]] = {}
    local_id_map: dict[tuple[int, str], str] = {}

    for chunk_idx, payload in enumerate(payloads):
        raw_nodes = payload.get("nodes") or []
        if not isinstance(raw_nodes, list):
            continue
        for item in raw_nodes:
            if not isinstance(item, dict):
                continue
            nid = str(item.get("id") or "").strip()
            label = str(item.get("label") or "").strip()
            if not nid or not label:
                continue
            ntype = str(item.get("type") or "Other").strip()
            props = dict(item.get("properties") or {}) if isinstance(item.get("properties"), dict) else {}
            ckey = _canonical_entity_key(ntype, label, props)
            if ckey in canon_to_node:
                existing = canon_to_node[ckey]
                if len(label) > len(existing["label"]):
                    existing["label"] = label
                if props:
                    existing["properties"].update({k: v for k, v in props.items() if v is not None})
                local_id_map[(chunk_idx, nid)] = existing["id"]
            else:
                new_id = f"ent_{len(merged_nodes) + 1}"
                node_obj = {"id": new_id, "type": ntype, "label": label, "properties": props}
                merged_nodes.append(node_obj)
                canon_to_node[ckey] = node_obj
                local_id_map[(chunk_idx, nid)] = new_id

    merged_edges: list[dict[str, Any]] = []
    seen_edges: dict[tuple[str, str, str, int | None], int] = {}
    seen_span_edges: dict[tuple[str, str, str, str], int] = {}
    for chunk_idx, payload in enumerate(payloads):
        raw_edges = payload.get("edges") or []
        if not isinstance(raw_edges, list):
            continue
        for item in raw_edges:
            if not isinstance(item, dict):
                continue
            src = local_id_map.get((chunk_idx, str(item.get("source") or "").strip()))
            tgt = local_id_map.get((chunk_idx, str(item.get("target") or "").strip()))
            rtype = str(item.get("type") or "").strip().upper()
            if not src or not tgt or src == tgt or not rtype:
                continue
            sig = (src, tgt, rtype, item.get("char_start"))
            norm_span = normalize_doc_text(_fold_text(str(item.get("evidence_span") or "")))
            span_sig = (src, tgt, rtype, norm_span)
            dup_idx = seen_edges.get(sig)
            if dup_idx is None and norm_span:
                dup_idx = seen_span_edges.get(span_sig)
            if dup_idx is not None:
                prev = merged_edges[dup_idx]
                if float(item.get("confidence", 0.0)) > float(prev.get("confidence", 0.0)):
                    prev["confidence"] = item.get("confidence")
                if str(item.get("review_status") or "").lower() == "accepted":
                    prev["review_status"] = "accepted"
                continue
            edge_copy = dict(item)
            edge_copy["source"] = src
            edge_copy["target"] = tgt
            pos_idx = len(merged_edges)
            seen_edges[sig] = pos_idx
            if norm_span:
                seen_span_edges[span_sig] = pos_idx
            merged_edges.append(edge_copy)

    return {"nodes": merged_nodes, "edges": merged_edges}


def build_kg_extract_prompt(
    chunk_text: str,
    *,
    source_doc_id: str = "doc_input",
    allowed_types: str | None = None,
    allowed_rels: str | None = None,
    repair_contract: bool = False,
    document_context: dict[str, str] | None = None,
) -> str:
    """Build the canonical production prompt for [MODE: KG_EXTRACT]."""
    types_str = allowed_types if allowed_types is not None else ", ".join(KG_EXTRACT_ALLOWED_NODE_TYPES)
    rels_str = allowed_rels if allowed_rels is not None else ", ".join(KG_EXTRACT_ALLOWED_RELATIONS)
    meta_block = ""
    if document_context:
        clean_meta = {
            str(k): str(v).strip()
            for k, v in document_context.items()
            if v is not None and str(v).strip()
        }
        if clean_meta:
            meta_block = (
                f"VERIFIED_DOCUMENT_METADATA = {json.dumps(clean_meta, ensure_ascii=False)}\n"
                "(Metadata chỉ dùng tham khảo ngữ cảnh văn bản; TUYỆT ĐỐI không tạo evidence_span từ metadata.)\n"
            )
    prompt = (
        "[MODE: KG_EXTRACT]\n"
        "Bạn là kiến trúc sư trích xuất Đồ thị Tri thức kiểm toán từ văn bản tài chính/pháp lý. "
        "Chỉ trích xuất thực thể và quan hệ CÓ THẬT được chứng minh trực tiếp trong SOURCE_TEXT; "
        "tuyệt đối KHÔNG bịa quan hệ vì 2 bên chỉ đứng cạnh nhau, KHÔNG biến dự kiến/điều kiện thành sự kiện đã xảy ra.\n"
        "Quy tắc chất lượng bắt buộc:\n"
        "1. Trích xuất ĐẦY ĐỦ TẤT CẢ thực thể và mọi quan hệ trong từng mệnh đề (DIRECTS, REGISTERED_AT, USES_BANK, ISSUED, CONTRACTED_WITH, OWNS_STAKE, SUBSIDIARY_OF...), KHÔNG dừng lại sau 1 cạnh.\n"
        "2. KHÔNG tách trùng 1 tổ chức thành 2 nút (gộp tên ngắn và tên đầy đủ làm 1 nút) và KHÔNG bỏ sót tên công ty đối tác.\n"
        "3. `review_status`: đặt \"accepted\" nếu câu khẳng định sự kiện đã xảy ra/hiện tại (\"là Giám đốc\", \"đã ký hợp đồng\", \"đã xuất hóa đơn\", \"nắm giữ X%\"); chỉ đặt \"pending\" khi có từ dự kiến/có thể/chưa xác nhận.\n"
        "4. Giữ tên thực thể nguyên văn. Bảng số hoặc tiêu đề không nêu thực thể thì trả `nodes: [], edges: []`. "
        "Nếu bảng nêu tên tổ chức rõ ràng thì giữ nút đó và chỉ thêm cạnh khi văn bản khẳng định quan hệ.\n"
        "5. CONTRACTED_WITH nối hai bên ký được nhắc đích danh, ví dụ A ký hợp đồng mua thép với B thì nối A → B. "
        "Tên hợp đồng không phải bên ký. REGISTERED_AT cần câu hoặc tiêu đề xác nhận địa chỉ đăng ký hoặc trụ sở (kể cả 'Địa chỉ:', 'Địa chỉ trụ sở chính:', 'Trụ sở chính:'), "
        "không dùng nơi tổ chức sự kiện hoặc địa danh đứng cạnh công ty. "
        "Tên tài khoản ngân hàng là BankAccount. RELATED_PARTY cần bằng chứng rõ về bên liên quan.\n"
        "6. Giữ đầy đủ địa chỉ gồm số nhà/tòa nhà, đường, phường/xã, quận/huyện và thành phố (không cắt cụt sau dấu phẩy đầu). Người làm Giám đốc → DIRECTS → công ty. "
        "Đàm phán ký hợp đồng dự kiến giữa hai doanh nghiệp cụ thể là CONTRACTED_WITH pending. "
        "Công ty con → SUBSIDIARY_OF → công ty mẹ. Không có hành động giữa các bên thì edges rỗng.\n"
        "7. KHÔNG tạo nút Company từ đại từ/tiêu đề chung chung ('Công ty', 'Ngân hàng', 'công ty con', 'Ban Tổng Giám đốc', 'BÁO CÁO TÀI CHÍNH'), "
        "KHÔNG tạo cạnh SUBJECT_TO cho câu tuyên bố tuân thủ chuẩn mực/chế độ kế toán thông thường ('Chuẩn mực Kế toán Việt Nam', 'Chế độ Kế toán', 'Thông tư 200', 'VAS', 'IFRS'), "
        "và KHÔNG gắn quan hệ đầu tư/sở hữu chỉ vì xuất hiện tên cơ quan 'Sở Kế hoạch và Đầu tư'.\n"
        f"{meta_block}"
        f"SOURCE_DOC_ID = {source_doc_id}\n"
        f"ALLOWED_NODE_TYPES = [{types_str}]\n"
        f"ALLOWED_EDGE_TYPES = [{rels_str}]\n"
        f"SOURCE_TEXT:\n{chunk_text}\n\n"
        "Trả về DUY NHẤT một JSON object gồm 2 khóa `nodes` ([{id, type, label, properties}]) và `edges` "
        "([{source, target, type, confidence, review_status, source_doc_id, evidence_span}]). "
        "`evidence_span` PHẢI là chuỗi con NGUYÊN VĂN 100% trong SOURCE_TEXT."
    )
    if repair_contract:
        prompt += "\n[SỬA] Lần trước thiếu hoặc sai bên ký hợp đồng. Trích lại toàn bộ đoạn, nối đúng hai bên được nêu trong bằng chứng."
    return prompt


def _call_ollama_kg_chunk(
    chunk_text: str,
    *,
    source_doc_id: str,
    allowed_types: str,
    allowed_rels: str,
    resolved_url: str,
    candidates: list[str],
    effective_timeout: float,
    repair_contract: bool = False,
    document_context: dict[str, str] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    prompt = build_kg_extract_prompt(
        chunk_text,
        source_doc_id=source_doc_id,
        allowed_types=allowed_types,
        allowed_rels=allowed_rels,
        repair_contract=repair_contract,
        document_context=document_context,
    )

    for idx, model_name in enumerate(candidates):
        body = json.dumps({
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "format": "json",
            "options": {"temperature": 0, "seed": 42, "num_predict": 1024},
        }, ensure_ascii=False).encode("utf-8")
        req = Request(resolved_url, data=body, headers=build_ollama_headers(), method="POST")
        try:
            with urlopen(req, timeout=effective_timeout) as resp:
                envelope = json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            if exc.code == 404 and idx + 1 < len(candidates):
                continue
            return None, model_name
        except (URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
            return None, model_name

        if not isinstance(envelope, dict) or envelope.get("done_reason") == "length":
            return None, model_name
        raw = envelope.get("response")
        if not isinstance(raw, str):
            continue
        cleaned_raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        try:
            parsed = json.loads(cleaned_raw)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and all(isinstance(parsed.get(key), list) for key in ("nodes", "edges")):
            return parsed, model_name
    return None, (candidates[0] if candidates else DEFAULT_OLLAMA_MODEL)


def extract_kg_from_text(
    text: str,
    *,
    source_doc_id: str = "doc_input",
    use_ollama: bool = True,
    ollama_url: str | None = None,
    ollama_model: str | None = None,
    timeout_seconds: float | None = None,
    document_context: dict[str, str] | None = None,
) -> KGExtractionResult:
    """Run [MODE: KG_EXTRACT] via Ollama (sentence-window merging for dense texts) or deterministic fallback."""
    if not text or not text.strip():
        return _deterministic_kg_fallback("", source_doc_id)

    if not use_ollama:
        return _deterministic_kg_fallback(text, source_doc_id)

    resolved_url = (ollama_url or os.getenv("GRAPHAI_OLLAMA_URL") or DEFAULT_OLLAMA_URL).strip()
    assert_ollama_url_allowed(resolved_url)
    effective_timeout = float(timeout_seconds if timeout_seconds is not None else os.getenv("GRAPHAI_OLLAMA_TIMEOUT", "70"))
    candidates = _resolve_model_candidates(ollama_model)

    request_options = dict(
        source_doc_id=source_doc_id,
        allowed_types=", ".join(KG_EXTRACT_ALLOWED_NODE_TYPES),
        allowed_rels=", ".join(KG_EXTRACT_ALLOWED_RELATIONS),
        resolved_url=resolved_url,
        effective_timeout=effective_timeout,
        document_context=document_context,
    )

    parsed_chunks: list[dict[str, Any]] = []
    warnings: list[str] = []
    rejected_count = 0
    used_model = candidates[0] if candidates else DEFAULT_OLLAMA_MODEL
    for offset, chunk in _kg_windows(text):
        try:
            parsed, model_name = _call_ollama_kg_chunk(chunk, candidates=candidates, **request_options)
        except Exception as exc:
            parsed = None
            model_name = used_model
            warnings.append(f"Chưa xử lý được đoạn ký tự {offset + 1}–{offset + len(chunk)} ({type(exc).__name__}).")
            continue
        if parsed is None:
            warnings.append(f"Chưa xử lý được đoạn ký tự {offset + 1}–{offset + len(chunk)}.")
            continue
        checked = validate_kg_extraction(parsed, chunk, source_doc_id, model_name=model_name)
        checked_payload = checked.model_dump()
        stated = validate_kg_extraction(_explicit_signing_payload(chunk, source_doc_id), chunk, source_doc_id)
        stated_pairs = _contract_pairs(stated)
        missing_pairs = stated_pairs - _contract_pairs(checked)
        if missing_pairs or any(note.startswith(_CONTRACT_WARNING) for note in checked.warnings):
            repaired, _ = _call_ollama_kg_chunk(
                chunk, candidates=[model_name], repair_contract=True, **request_options,
            )
            if repaired is not None:
                repaired_kg = validate_kg_extraction(repaired, chunk, source_doc_id, model_name=model_name)
                contracts = [edge for edge in repaired_kg.edges if edge.type == "CONTRACTED_WITH"]
                if contracts:
                    # Keep the first response's other validated facts when repairing a contract.
                    repaired_payload = repaired_kg.model_dump()
                    endpoints = {entity for edge in contracts for entity in (edge.source, edge.target)}
                    repaired_payload["nodes"] = [node.model_dump() for node in repaired_kg.nodes if node.id in endpoints]
                    repaired_payload["edges"] = [edge.model_dump() for edge in contracts]
                    checked_payload = _merge_kg_payloads([checked_payload, repaired_payload])
                    missing_pairs -= _contract_pairs(repaired_kg)
            if missing_pairs:
                labels = {node.id: _canonical_entity_key(node.type, node.label) for node in stated.nodes}
                recovered = [edge for edge in stated.edges if (labels[edge.source], labels[edge.target]) in missing_pairs]
                for edge in recovered:
                    edge.validation_notes.append("Khôi phục từ câu nêu rõ hai bên đã ký hợp đồng.")
                stated_payload = stated.model_dump()
                stated_payload["edges"] = [edge.model_dump() for edge in recovered]
                checked_payload = _merge_kg_payloads([checked_payload, stated_payload])
        checked_payload = _complete_explicit_facts(checked_payload, chunk, source_doc_id)
        for edge in checked_payload["edges"]:
            edge["char_start"] += offset
            edge["char_end"] += offset
        warnings.extend(checked.warnings)
        rejected_count += checked.rejected_count
        used_model = model_name
        parsed_chunks.append(checked_payload)

    if not parsed_chunks:
        fallback = _deterministic_kg_fallback(text, source_doc_id)
        return fallback.model_copy(update={"warnings": warnings + fallback.warnings})

    merged_payload = _merge_kg_payloads(parsed_chunks)
    return KGExtractionResult(
        **merged_payload,
        source_doc_id=source_doc_id,
        extraction_source="ollama_kg_extract",
        model_name=used_model,
        accepted_count=sum(edge["review_status"] == "accepted" for edge in merged_payload["edges"]),
        pending_count=sum(edge["review_status"] == "pending" for edge in merged_payload["edges"]),
        rejected_count=rejected_count,
        warnings=warnings,
    )
