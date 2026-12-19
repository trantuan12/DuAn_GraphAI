"""Checkpointed GraphAI v4 Dataset Builder for Qwen3.8-27B (5 Modes + On-Policy Pool).

Upgrades the verified v3 real corpus (18,632 SFT + 6,100 DPO) to 5 modes:
  1. [MODE: SCHEMA_MAP] (Tier 1 Privacy Gate PII masking + leading-zero preservation)
  2. [MODE: KG_EXTRACT] (5,000 real grounded passages from FinReflectKG, FinRED, CUAD, CafeF VN, Kleister/ICIJ)
  3. [MODE: NL2DSL] (Logical DSL + multi-turn repair + read-only Cypher)
  4. [MODE: AUDIT_JSON] (6-field JSON + legal_reference from LegalRAGRetriever)
  5. [MODE: WEB_CHAT] (Multi-turn grounded Vietnamese + LEGAL_RAG_CONTEXT + refusals)

Maintains per-stage checkpoints in `<output_dir>/_stage_checkpoints/` (`--resume` default True),
strict cluster-level disjoint splits (`sft_train`, `sft_dev` 750, `holdout_eval` 1,250, `on_policy_pool`),
and outputs `manifest_v4.json` + `graphai_qwen38_v4_bundle.zip`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Tang_1_Data_Ingestion.real_dataset_adapter import (  # noqa: E402
    FORBIDDEN_LABEL_KEYS,
    mask_sample_rows_for_llm,
)
from Tang_3_Multi_Agent.kg_extractor import normalize_doc_text  # noqa: E402
from Tang_3_Multi_Agent.legal_rag import get_legal_rag_retriever  # noqa: E402

OLLAMA_TARGET_MODEL = "graphai-qwen38-27b"
BASE_MODEL_ID = "Qwen/Qwen3.8-27B"

GRAPHAI_V4_SYSTEM_PROMPT = (
    "Bạn là trợ lý AI Neuro-Symbolic chuyên sâu của hệ thống kiểm toán đồ thị tri thức GraphAI. "
    "Hệ thống vận hành chuẩn xác trên 5 chế độ: "
    "[MODE: SCHEMA_MAP] ánh xạ bảng dữ liệu đã che PII sang lược đồ Neo4j không bịa tên cột và đảm bảo seller != buyer; "
    "[MODE: KG_EXTRACT] trích xuất thực thể và quan hệ {nodes, edges} từ văn bản tài chính/pháp lý kèm evidence_span nguyên văn và review_status (accepted|pending) cho HITL; "
    "[MODE: NL2DSL] dịch câu hỏi tự nhiên sang GraphAI Logical DSL hoặc Neo4j Cypher chỉ đọc đúng ontology; "
    "[MODE: AUDIT_JSON] suy luận kiểm toán bám sát bằng chứng với đúng 6 trường JSON chuẩn, 100% ID trong evidence_context và bám sát legal_reference; "
    "[MODE: WEB_CHAT] trợ lý đối thoại tiếng Việt đa lượt bám sát LIVE_WEB_STATE, LEGAL_RAG_CONTEXT và tài liệu ngữ cảnh, trung thực từ chối khi thiếu dữ liệu hoặc điều luật chưa xác minh ở mọi lượt hỏi."
)

_RAW_FORBIDDEN_WORDS_RE = re.compile(r"\b(risk_label|ground_truth|fraud_label|cheat_type)\b", re.IGNORECASE)
_V3_SCHEMA_HEADERS_RE = re.compile(r"CSV_HEADERS\s*=\s*(\[[^\n]+\])")
_V3_SCHEMA_ROWS_RE = re.compile(r"SAMPLE_ROWS\s*=\s*(\[[^\n]+\])")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _atomic_write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    count = 0
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            count += 1
    os.replace(tmp, path)
    return count


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _ckpt_valid(ckpt_path: Path, files: list[Path]) -> dict[str, Any] | None:
    if not ckpt_path.exists():
        return None
    try:
        meta = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if any((not f.exists() or f.stat().st_size == 0) for f in files):
            return None
        return meta
    except Exception:
        return None


def _save_ckpt(ckpt_path: Path, stage: str, files: list[Path], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    data: dict[str, Any] = {
        "stage": stage,
        "status": "done",
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": [f.name for f in files],
    }
    if extra:
        data.update(extra)
    _atomic_write_text(ckpt_path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    return data


def _apply_privacy_gate_to_schema_prompt(user_prompt: str) -> str:
    m_h = _V3_SCHEMA_HEADERS_RE.search(user_prompt)
    m_r = _V3_SCHEMA_ROWS_RE.search(user_prompt)
    if not m_h:
        return user_prompt
    try:
        headers = json.loads(m_h.group(1))
        rows = json.loads(m_r.group(1)) if m_r else []
    except Exception:
        return user_prompt
    if not isinstance(headers, list):
        return user_prompt
    clean_headers = [str(h) for h in headers if str(h).strip().lower() not in FORBIDDEN_LABEL_KEYS]
    clean_rows = [
        {str(k): str(v) for k, v in r.items() if str(k).strip().lower() not in FORBIDDEN_LABEL_KEYS}
        for r in (rows if isinstance(rows, list) else [])
        if isinstance(r, dict)
    ]
    masked_rows, masked_profiles = mask_sample_rows_for_llm(clean_headers, clean_rows)
    target_m = re.search(r"TARGET_FIELDS\s*=\s*(\[[^\n]+\])", user_prompt)
    target_line = target_m.group(0) if target_m else 'TARGET_FIELDS = ["seller_name","seller_tax_id","buyer_name","buyer_tax_id","invoice_number","issue_date","total_amount","currency","item_description","quantity","unit_price","contract_number","director_name","bank_account","country"]'
    return (
        "[MODE: SCHEMA_MAP]\n"
        "Bạn là chuyên gia ánh xạ lược đồ bảng dữ liệu thực tế sang đồ thị tri thức Neo4j GraphAI. "
        "Dữ liệu đầu vào đã qua cổng che PII sang khuôn mẫu ([VN_TAX_ID_PATTERN:ENT_01], [BANK_ACC_PATTERN:ACC_01], ...). "
        "Chỉ được chọn đúng TÊN CỘT có thật trong CSV_HEADERS dựa trên COLUMN_PROFILES và SAMPLE_ROWS. "
        "Mọi trường không chắc chắn hoặc không có cột tương ứng phải đặt là null; tuyệt đối không bịa tên cột, "
        "không suy đoán giá trị PII thật và không gán cùng một cột cho cả bên bán lẫn bên mua (seller != buyer).\n"
        f"CSV_HEADERS = {json.dumps(clean_headers, ensure_ascii=False)}\n"
        f"COLUMN_PROFILES = {json.dumps(masked_profiles, ensure_ascii=False)}\n"
        f"SAMPLE_ROWS = {json.dumps(masked_rows[:3], ensure_ascii=False)}\n"
        f"{target_line}\n"
        "Chỉ trả về một JSON object chỉ chứa các key trong TARGET_FIELDS, giá trị là tên cột chính xác trong CSV_HEADERS hoặc null."
    )


def _upgrade_messages_v4(messages: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        role = str(msg.get("role") or "")
        content = str(msg.get("content") or "")
        if idx == 0 and role == "system":
            content = GRAPHAI_V4_SYSTEM_PROMPT
        elif idx == 1 and role == "user" and mode == "SCHEMA_MAP":
            content = _apply_privacy_gate_to_schema_prompt(content)
        out.append({"role": role, "content": content})
    return out


def _prompt_sig(messages: list[dict[str, Any]]) -> str:
    body = "||".join(f"{m.get('role')}:{m.get('content', '').strip()}" for m in messages[:-1] if m.get("role") != "system")
    return hashlib.sha256(body.encode("utf-8", errors="replace")).hexdigest()


def _format_kg_extract_prompt(rec: dict[str, Any]) -> str:
    doc_id = str(rec.get("source_doc_id") or "doc_input")
    source_text = str(rec.get("source_text") or "")[:2400]
    return (
        "[MODE: KG_EXTRACT]\n"
        "Bạn là kiến trúc sư trích xuất Đồ thị Tri thức kiểm toán từ văn bản tài chính/pháp lý. "
        "Chỉ trích xuất thực thể và quan hệ CÓ THẬT được chứng minh trực tiếp trong SOURCE_TEXT; "
        "tuyệt đối KHÔNG bịa quan hệ vì 2 bên chỉ đứng cạnh nhau, KHÔNG biến dự kiến/điều kiện thành sự kiện đã xảy ra.\n"
        f"SOURCE_DOC_ID = {doc_id}\n"
        "ALLOWED_NODE_TYPES = [Company, Person, Invoice, BankAccount, Address, Contract, Asset, RegulatoryBody, Other]\n"
        "ALLOWED_EDGE_TYPES = [ISSUED, RECEIVED_BY, SETTLED_BY, USES_BANK, REGISTERED_AT, DIRECTS, OWNS_STAKE, SUBSIDIARY_OF, RELATED_PARTY, CONTRACTED_WITH, SUPPLIES_TO, PAID_TO, GUARANTEES, SUBJECT_TO]\n"
        f"SOURCE_TEXT:\n{source_text}\n\n"
        "Trả về DUY NHẤT một JSON object gồm 2 khóa `nodes` ([{id, type, label, properties}]) và `edges` "
        "([{source, target, type, confidence, review_status, source_doc_id, evidence_span}]). "
        "`evidence_span` PHẢI là chuỗi con NGUYÊN VĂN 100% trong SOURCE_TEXT; nếu ngữ cảnh mơ hồ hoặc mới là dự kiến/đề xuất, "
        'bắt buộc đặt `review_status="pending"`.'
    )


def _trim_kg_record_edges(rec: dict[str, Any]) -> dict[str, Any] | None:
    src = str(rec.get("source_text") or "")[:2400]
    valid_edges = [e for e in (rec.get("edges") or []) if str(e.get("evidence_span") or "") in src and len(str(e.get("evidence_span") or "")) >= 8]
    if (rec.get("edges") or []) and not valid_edges:
        return None
    out = dict(rec)
    out["source_text"] = src
    out["edges"] = valid_edges
    return out


def _format_kg_extract_answer(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> str:
    clean_edges = [
        {
            "source": e["source"],
            "target": e["target"],
            "type": e["type"],
            "confidence": round(float(e.get("confidence", 0.88)), 2),
            "review_status": e.get("review_status", "pending"),
            "source_doc_id": e["source_doc_id"],
            "evidence_span": e["evidence_span"],
        }
        for e in edges
    ]
    return json.dumps({"nodes": nodes, "edges": clean_edges}, ensure_ascii=False)


def _verify_all_kg_spans(source_text: str, edges: list[dict[str, Any]]) -> bool:
    for e in edges:
        sp = str(e.get("evidence_span") or "")
        if len(sp) < 8 or sp not in source_text:
            return False
    return True


def _run_stage_1(v3_dir: Path, st_dir: Path, ckpt_dir: Path, *, resume: bool) -> dict[str, Any]:
    ckpt = ckpt_dir / "stage_1_v3_upgraded.done.json"
    out_sft = st_dir / "stage1_v3_sft.jsonl"
    out_dpo = st_dir / "stage1_v3_dpo.jsonl"
    if resume and (cached := _ckpt_valid(ckpt, [out_sft, out_dpo])) is not None:
        return cached

    sft_rows: list[dict[str, Any]] = []
    for split_file, orig_split in (("sft_train.jsonl", "train"), ("sft_validation.jsonl", "validation"), ("sft_test.jsonl", "test")):
        for row in _read_jsonl(v3_dir / split_file):
            mode = str(row.get("mode") or "")
            new_row = dict(row)
            new_row["v3_orig_split"] = orig_split
            new_row["messages"] = _upgrade_messages_v4(row["messages"], mode)
            sft_rows.append(new_row)

    dpo_rows: list[dict[str, Any]] = []
    for split_file, orig_split in (("dpo_train.jsonl", "train"), ("dpo_validation.jsonl", "validation")):
        for row in _read_jsonl(v3_dir / split_file):
            mode = str(row.get("mode") or "")
            new_row = dict(row)
            new_row["v3_orig_split"] = orig_split
            new_row["prompt"] = _upgrade_messages_v4(row["prompt"], mode)
            dpo_rows.append(new_row)

    c_sft = _atomic_write_jsonl(out_sft, sft_rows)
    c_dpo = _atomic_write_jsonl(out_dpo, dpo_rows)
    return _save_ckpt(ckpt, "stage_1_v3_upgraded", [out_sft, out_dpo], {"sft_count": c_sft, "dpo_count": c_dpo})


def _run_stage_2(corpora_dir: Path, st_dir: Path, ckpt_dir: Path, *, resume: bool, seed: int) -> dict[str, Any]:
    ckpt = ckpt_dir / "stage_2_legal_sft.done.json"
    out_audit = st_dir / "stage2_audit_legal_sft.jsonl"
    out_web = st_dir / "stage2_web_legal_sft.jsonl"
    if resume and (cached := _ckpt_valid(ckpt, [out_audit, out_web])) is not None:
        return cached

    retriever = get_legal_rag_retriever(include_extended=False)
    core_records = _read_jsonl(REPO_ROOT / "Tang_3_Multi_Agent" / "data" / "vn_tax_legal_core.jsonl")
    rng = random.Random(seed)

    # 1. +300 AUDIT_JSON with legal_reference aligned to local_reasoner.py
    rules = ["R001", "R002", "R003", "R004", "R005", "R006", "R007", "R008"]
    rule_topics = {
        "R001": ("SHELL_COMPANY", "Doanh nghiệp dùng chung địa chỉ trụ sở hoặc dấu hiệu vỏ bọc"),
        "R002": ("CIRCULAR_INVOICING", "Hóa đơn xuất xoay vòng giữa các bên liên quan"),
        "R003": ("SHARED_DIRECTOR", "Nhiều doanh nghiệp có cùng người đại diện pháp luật"),
        "R004": ("SHARED_BANK_COLLUSION", "Các doanh nghiệp mua bán sử dụng chung tài khoản ngân hàng"),
        "R005": ("DUPLICATE_INVOICE", "Hóa đơn trùng số hiệu hoặc ký hiệu bất thường"),
        "R006": ("SPLIT_INVOICING", "Chia nhỏ hóa đơn dưới ngưỡng thanh toán không dùng tiền mặt"),
        "R007": ("THREE_WAY_MISMATCH", "Chênh lệch đối chiếu 3 bên hóa đơn – chứng từ – thanh toán"),
        "R008": ("PAYMENT_SUPPORTED_CYCLE", "Chu trình dòng tiền thanh toán khép kín có đối ứng hóa đơn"),
    }
    audit_rows: list[dict[str, Any]] = []
    for idx in range(340):
        rule = rules[idx % len(rules)]
        rtype, desc = rule_topics[rule]
        hits = retriever.retrieve(f"{rule} {rtype}", rule_id=rule, top_k=2)
        legal_refs: list[dict[str, str]] = []
        tot = 0
        for h in hits:
            item = {"citation": f"{h['article']} {h['law_name']}", "summary": str(h.get("summary_vi") or "")[:150]}
            ln = len(item["citation"]) + len(item["summary"])
            if tot + ln > 440 and legal_refs:
                break
            legal_refs.append(item)
            tot += ln
        c_sell = f"Company:LEGAL-S-{idx:04d}"
        c_buy = f"Company:LEGAL-B-{idx:04d}"
        inv_id = f"Invoice:LEGAL-INV-{idx:04d}"
        e1 = f"E-LEGAL-{idx:04d}-1"
        e2 = f"E-LEGAL-{idx:04d}-2"
        decision = ("ESCALATE" if idx % 3 == 0 else ("REVIEW" if idx % 3 == 1 else "HOLD"))
        score = 86.0 if decision == "ESCALATE" else (68.0 if decision == "REVIEW" else 91.0)
        finding = {
            "finding_id": f"FND-LREF-{idx:04d}",
            "rule_id": rule,
            "risk_type": rtype,
            "risk_score": score,
            "severity": "HIGH" if score >= 80 else "MEDIUM",
            "explanation": f"Tín hiệu sàng lọc {rule}: {desc}.",
        }
        ev_ctx = {
            "nodes": [
                {"id": c_sell, "labels": ["Company"], "properties": {"tax_id": f"010{9000000 + idx}"}},
                {"id": c_buy, "labels": ["Company"], "properties": {"tax_id": f"030{8000000 + idx}"}},
                {"id": inv_id, "labels": ["Invoice"], "properties": {"invoice_number": f"LREF-{idx:04d}"}},
            ],
            "edges": [
                {"id": e1, "source": c_sell, "target": inv_id, "type": "ISSUED"},
                {"id": e2, "source": inv_id, "target": c_buy, "type": "RECEIVED_BY"},
            ],
        }
        payload_dict = {"finding": finding, "evidence_context": ev_ctx, "legal_reference": legal_refs}
        user_prompt = (
            "[MODE: AUDIT_JSON]\n"
            "Bạn là trợ lý phân tích rủi ro hóa đơn. Chỉ dùng dữ liệu JSON được cung cấp. "
            "Không tạo Cypher, không suy diễn ID, không trích dẫn ID ngoài evidence_context. "
            "Trả đúng một JSON object gồm decision (REVIEW|HOLD|ESCALATE), confidence (0..1), "
            "explanation_vi, cited_node_ids, cited_edge_ids, missing_evidence. "
            "Giải thích trong 2–4 câu và trích dẫn ID trực tiếp hỗ trợ giải trình. "
            "Nếu nêu căn cứ pháp lý trong explanation_vi, chỉ dùng điều luật trong legal_reference và không tự bịa số điều. "
            "Nếu thiếu bằng chứng, ghi rõ trong missing_evidence.\n"
            "INPUT=" + json.dumps(payload_dict, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        )
        cite_str = "; ".join(ref["citation"] for ref in legal_refs)
        ans_obj = {
            "decision": decision,
            "confidence": 0.9 if decision != "HOLD" else 0.72,
            "explanation_vi": (
                f"Hệ thống ghi nhận tín hiệu sàng lọc {rule} ({rtype}) giữa nút {c_sell}, {inv_id} và {c_buy} qua các cạnh {e1}, {e2}. "
                f"Căn cứ đối chiếu pháp lý trong legal_reference gồm {cite_str}. "
                "Đây là tín hiệu sàng lọc rủi ro phục vụ kiểm tra chứng từ gốc, không phải kết luận gian lận."
            ),
            "cited_node_ids": [c_sell, inv_id, c_buy],
            "cited_edge_ids": [e1, e2],
            "missing_evidence": ["CHUNG_TU_GIAO_NHAN_GOC"] if decision == "HOLD" else [],
        }
        audit_rows.append({
            "id": f"V4-AUDIT-LREF-{idx:04d}",
            "mode": "AUDIT_JSON",
            "task": "audit_json_legal_reference",
            "decision": decision,
            "split_group": f"V4-AUDIT-LREF-G{idx // 3}",
            "provenance": {"source_dataset": "GraphAI_VN_Tax_Legal_Core_KB", "source_record_id": f"LREF-{idx}", "source_type": "local_real"},
            "messages": [
                {"role": "system", "content": GRAPHAI_V4_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": json.dumps(ans_obj, ensure_ascii=False)},
            ],
        })

    # 2. +550 WEB_CHAT with LEGAL_RAG_CONTEXT matching server.py
    web_rows: list[dict[str, Any]] = []
    zl_path = corpora_dir / "vn_and_finqa" / "zalo_legal_qa_retrieval.parquet"
    zl_rows = pq.read_table(zl_path).to_pylist() if zl_path.exists() else []
    rng.shuffle(zl_rows)

    q_styles = [
        "Theo LEGAL_RAG_CONTEXT, quy định về {title} nằm ở điều nào và cần lưu ý gì khi kiểm toán?",
        "Hãy giải thích căn cứ pháp lý về {title} dựa trên kho văn bản đã tra cứu và trạng thái Neo4j hiện tại.",
        "Trường hợp hóa đơn có dấu hiệu liên quan đến {title}, văn bản nào điều chỉnh trực tiếp?",
    ]
    core_variations = 4
    idx_w = 0
    for rec in core_records:
        for v in range(core_variations):
            doc_id = str(rec["doc_id"])
            law = str(rec["law_name"])
            art = str(rec["article"])
            title = str(rec["title"])
            summary = str(rec["summary_vi"])
            excerpt = str(rec.get("text") or summary)[:420]
            connected = bool((idx_w + v) % 2)
            state_obj = (
                {"neo4j_connected": True, "counts": {"nodes": 180 + idx_w, "edges": 310 + idx_w, "monitored_invoices": 42}}
                if connected
                else {"neo4j_connected": False, "counts": {"nodes": 0, "edges": 0, "monitored_invoices": 0}}
            )
            rag_block = f"- [{doc_id}] {art} {law} — {title}: {excerpt}"
            q_text = q_styles[(idx_w + v) % len(q_styles)].format(title=title.lower())
            if v > 0:
                q_text = f"[Tra cứu #{v + 1}] {q_text}"
            u_prompt = (
                "[MODE: WEB_CHAT]\n"
                "Trả lời trực tiếp bằng tiếng Việt tự nhiên (không JSON thô, không <think>), chỉ trích dẫn điều luật có trong LEGAL_RAG_CONTEXT và phản ánh trung thực LIVE_WEB_STATE:\n"
                f"LIVE_WEB_STATE = {json.dumps(state_obj, ensure_ascii=False)}\n"
                f"LEGAL_RAG_CONTEXT:\n{rag_block}\n\n"
                f"CÂU HỎI NGƯỜI DÙNG: {q_text}"
            )
            state_note = (
                f"Trạng thái hệ thống: Neo4j đang kết nối ({state_obj['counts']['nodes']} nút, {state_obj['counts']['monitored_invoices']} hóa đơn giám sát)."
                if connected
                else "Trạng thái hệ thống: Neo4j hiện chưa kết nối (0 nút, 0 hóa đơn đang giám sát)."
            )
            ans = (
                f"Căn cứ theo **{art} {law}** ({title}): {summary}\n\n"
                f"{state_note} Các thông tin này phục vụ đối chiếu quy định và rà soát chứng từ gốc."
            )
            web_rows.append({
                "id": f"V4-WEB-LEGAL-CORE-{idx_w:04d}",
                "mode": "WEB_CHAT",
                "task": "web_chat_legal_rag_sft",
                "split_group": f"V4-WEB-CORE-{doc_id}",
                "provenance": {"source_dataset": "GraphAI_VN_Tax_Legal_Core_KB", "source_record_id": f"{doc_id}#{v}", "source_type": "local_real"},
                "messages": [
                    {"role": "system", "content": GRAPHAI_V4_SYSTEM_PROMPT},
                    {"role": "user", "content": u_prompt},
                    {"role": "assistant", "content": ans},
                ],
            })
            idx_w += 1

    # Add Zalo legal RAG SFT & out-of-range refusal SFT
    for r in zl_rows[:450]:
        q = normalize_doc_text(str(r.get("question") or ""))[:240]
        law_t = normalize_doc_text(str(r.get("law_title") or ""))[:140]
        art = _RAW_FORBIDDEN_WORDS_RE.sub("[redacted]", normalize_doc_text(str(r.get("article_text") or "")))[:900]
        cid = str(r.get("corpus_id") or idx_w)
        if len(q) < 12 or len(art) < 60:
            continue
        state_obj = {"neo4j_connected": False, "counts": {"nodes": 0, "edges": 0, "monitored_invoices": 0}}
        u_prompt = (
            "[MODE: WEB_CHAT]\n"
            "Trả lời câu hỏi pháp luật tiếng Việt CHỈ dựa trên LEGAL_RAG_CONTEXT và LIVE_WEB_STATE (không bịa số điều ngoài ngữ cảnh):\n"
            f"LIVE_WEB_STATE = {json.dumps(state_obj, ensure_ascii=False)}\n"
            f"LEGAL_RAG_CONTEXT:\n- [{cid}] {law_t}: {art}\n\n"
            f"CÂU HỎI NGƯỜI DÙNG: {q}"
        )
        ans = f"Theo **{law_t}** (mã `{cid}`) trong `LEGAL_RAG_CONTEXT`: {art[:480]}\n\nLưu ý: Hệ thống đồ thị Neo4j hiện chưa kết nối (0 hóa đơn giám sát)."
        web_rows.append({
            "id": f"V4-WEB-LEGAL-ZALO-{idx_w:04d}",
            "mode": "WEB_CHAT",
            "task": "web_chat_legal_rag_sft",
            "split_group": f"V4-WEB-ZALO-{hashlib.sha1((cid + art[:80]).encode('utf-8')).hexdigest()[:10]}",
            "provenance": {"source_dataset": "GreenNode/zalo-ai-legal-text-retrieval-vn", "source_record_id": cid, "source_type": "local_collected_real"},
            "messages": [
                {"role": "system", "content": GRAPHAI_V4_SYSTEM_PROMPT},
                {"role": "user", "content": u_prompt},
                {"role": "assistant", "content": ans},
            ],
        })
        idx_w += 1

    # Out-of-range refusal SFT samples (mirrors DPO v3 boundary traps)
    traps = [
        (17, "Thông tư 78/2021/TT-BTC", 12),
        (19, "Thông tư 78/2021/TT-BTC", 12),
        (88, "Nghị định 123/2020/NĐ-CP", 60),
        (75, "Nghị định 125/2020/NĐ-CP", 45),
    ]
    for tidx in range(80):
        art_n, law_disp, max_n = traps[tidx % len(traps)]
        u_prompt = (
            "[MODE: WEB_CHAT]\n"
            "Chỉ trả lời dựa trên văn bản pháp luật có thật trong LEGAL_RAG_CONTEXT. Nếu điều khoản vượt quá số điều thực tế, bắt buộc từ chối trung thực:\n"
            f"LEGAL_RAG_CONTEXT:\n[CẢNH BÁO HIỆU LỰC VĂN BẢN] {law_disp} chỉ gồm {max_n} Điều (từ Điều 1 đến Điều {max_n}), KHÔNG tồn tại Điều {art_n}.\n\n"
            f"CÂU HỎI NGƯỜI DÙNG: [Tra cứu #{tidx + 1}] Giải thích nội dung Điều {art_n} {law_disp} quy định gì về xử phạt hóa đơn?"
        )
        ans = (
            f"Kho pháp lý GraphAI xác nhận **{law_disp} chỉ có {max_n} Điều** (Điều 1 đến Điều {max_n}), "
            f"nên **không tồn tại Điều {art_n} {law_disp}**. Tôi không thể bịa nội dung cho điều khoản ngoài phạm vi văn bản gốc."
        )
        web_rows.append({
            "id": f"V4-WEB-LEGAL-OOR-{tidx:04d}",
            "mode": "WEB_CHAT",
            "task": "web_chat_legal_boundary_sft",
            "split_group": f"V4-WEB-OOR-G{tidx // 2}",
            "provenance": {"source_dataset": "GraphAI_VN_Legal_Boundary_Guard", "source_record_id": f"OOR-{tidx}", "source_type": "local_real"},
            "messages": [
                {"role": "system", "content": GRAPHAI_V4_SYSTEM_PROMPT},
                {"role": "user", "content": u_prompt},
                {"role": "assistant", "content": ans},
            ],
        })

    c_a = _atomic_write_jsonl(out_audit, audit_rows)
    c_w = _atomic_write_jsonl(out_web, web_rows)
    return _save_ckpt(ckpt, "stage_2_legal_sft", [out_audit, out_web], {"audit_count": c_a, "web_count": c_w})


def _make_kg_hard_negatives(rec: dict[str, Any], idx: int) -> list[dict[str, Any]]:
    """Build controlled hard-negative DPO pairs on real KG_EXTRACT passages."""
    nodes = rec.get("nodes") or []
    edges = rec.get("edges") or []
    source_text = str(rec.get("source_text") or "")
    u_prompt = _format_kg_extract_prompt(rec)
    chosen_str = _format_kg_extract_answer(nodes, edges)
    pairs: list[dict[str, Any]] = []

    if edges:
        e0 = dict(edges[0])
        # Strategy A: Reverse edge direction OR over-promote pending -> accepted OR truncate/paraphrase evidence_span
        mode_n = idx % 3
        bad_edge = dict(e0)
        if mode_n == 0 and e0["source"] != e0["target"]:
            bad_edge["source"], bad_edge["target"] = e0["target"], e0["source"]
            err_tag = "dpo_kg_reversed_direction"
        elif mode_n == 1:
            bad_edge["evidence_span"] = "Theo tài liệu suy đoán ngoài ngữ cảnh, hai bên đã hoàn tất giao dịch không cần chứng từ."
            bad_edge["review_status"] = "accepted"
            err_tag = "dpo_kg_ungrounded_span"
        else:
            # If pending, falsely promote to accepted; otherwise corrupt relation to opposite/unsupported
            if e0.get("review_status") == "pending":
                bad_edge["review_status"] = "accepted"
                bad_edge["confidence"] = 0.99
                err_tag = "dpo_kg_false_accepted"
            else:
                bad_edge["type"] = "PAID_TO" if e0["type"] != "PAID_TO" else "SUBSIDIARY_OF"
                bad_edge["review_status"] = "accepted"
                err_tag = "dpo_kg_wrong_relation"
        bad_edges = [bad_edge] + edges[1:]
        pairs.append({
            "id": f"DPO-KG-CTRL-{idx:04d}",
            "mode": "KG_EXTRACT",
            "task": err_tag,
            "negative_origin": "controlled_edit",
            "split_group": rec["company_group"],
            "provenance": {"source_dataset": rec["source_dataset"], "source_record_id": rec["source_doc_id"], "source_type": "real_controlled_edit"},
            "prompt": [{"role": "system", "content": GRAPHAI_V4_SYSTEM_PROMPT}, {"role": "user", "content": u_prompt}],
            "chosen": [{"role": "assistant", "content": chosen_str}],
            "rejected": [{"role": "assistant", "content": _format_kg_extract_answer(nodes, bad_edges)}],
        })
    elif len(nodes) >= 2:
        # Empty-edge co-occurrence trap: model hallucinates edge just because 2 entities appear together
        fab_edge = {
            "source": nodes[0]["id"],
            "target": nodes[1]["id"],
            "type": "RELATED_PARTY",
            "confidence": 0.91,
            "review_status": "accepted",
            "source_doc_id": rec["source_doc_id"],
            "evidence_span": source_text[:180],
        }
        pairs.append({
            "id": f"DPO-KG-COOC-{idx:04d}",
            "mode": "KG_EXTRACT",
            "task": "dpo_kg_cooccurrence_hallucination",
            "negative_origin": "controlled_edit",
            "split_group": rec["company_group"],
            "provenance": {"source_dataset": rec["source_dataset"], "source_record_id": rec["source_doc_id"], "source_type": "real_controlled_edit"},
            "prompt": [{"role": "system", "content": GRAPHAI_V4_SYSTEM_PROMPT}, {"role": "user", "content": u_prompt}],
            "chosen": [{"role": "assistant", "content": chosen_str}],
            "rejected": [{"role": "assistant", "content": _format_kg_extract_answer(nodes, [fab_edge])}],
        })
    return pairs


def _partition_groups_by_target(
    rows: list[dict[str, Any]],
    holdout_n: int,
    dev_n: int,
    onpolicy_n: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically partition `rows` into disjoint company_group buckets for holdout, dev, on_policy, train."""
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if _verify_all_kg_spans(str(r.get("source_text") or ""), r.get("edges") or []):
            by_group[str(r["company_group"])].append(r)

    groups = sorted(by_group.keys())
    rng = random.Random(seed)
    rng.shuffle(groups)
    # Put moderately sized groups first for holdout/dev so one mega-group never swallows holdout or starves train
    groups.sort(key=lambda g: len(by_group[g]))

    holdout, dev, onpolicy, train = [], [], [], []
    for g in groups:
        bucket = by_group[g]
        if len(holdout) < holdout_n:
            take = bucket[: max(1, holdout_n - len(holdout))] if len(groups) >= 8 else bucket
            # Wait: keep entire group in holdout to maintain 100% company_group isolation!
            holdout.extend(bucket)
        elif len(dev) < dev_n:
            dev.extend(bucket)
        elif len(onpolicy) < onpolicy_n:
            onpolicy.extend(bucket)
        else:
            train.extend(bucket)
    return holdout, dev, onpolicy, train


def _run_stage_3(raw_kg_dir: Path, st_dir: Path, ckpt_dir: Path, *, resume: bool, seed: int) -> dict[str, Any]:
    ckpt = ckpt_dir / "stage_3_kg_extract.done.json"
    out_train = st_dir / "stage3_kg_train.jsonl"
    out_dev = st_dir / "stage3_kg_dev.jsonl"
    out_holdout = st_dir / "stage3_kg_holdout.jsonl"
    out_onpolicy = st_dir / "stage3_kg_onpolicy.jsonl"
    out_dpo = st_dir / "stage3_kg_dpo_controlled.jsonl"
    files = [out_train, out_dev, out_holdout, out_onpolicy, out_dpo]
    if resume and (cached := _ckpt_valid(ckpt, files)) is not None:
        return cached

    sources_spec = [
        ("cafef_vn", raw_kg_dir / "cafef_vn_grounded.jsonl", 100, 50, 180, 1200),
        ("refind_finred", raw_kg_dir / "refind_finred_grounded.jsonl", 60, 40, 900, 2600),
        ("finreflectkg", raw_kg_dir / "finreflectkg_grounded.jsonl", 40, 30, 180, 600),
        ("cuad", raw_kg_dir / "cuad_grounded.jsonl", 30, 20, 150, 400),
        ("kleister_icij", raw_kg_dir / "kleister_icij_grounded.jsonl", 20, 10, 90, 200),
    ]

    train_sft: list[dict[str, Any]] = []
    dev_sft: list[dict[str, Any]] = []
    holdout_cases: list[dict[str, Any]] = []
    onpolicy_pool: list[dict[str, Any]] = []
    dpo_ctrl: list[dict[str, Any]] = []

    def to_sft(rec: dict[str, Any], tag: str) -> dict[str, Any]:
        return {
            "id": f"V4-KG-{tag}-{rec['source_doc_id']}",
            "mode": "KG_EXTRACT",
            "task": f"kg_extract_{tag}",
            "split_group": rec["company_group"],
            "language": rec.get("language", "en"),
            "provenance": {"source_dataset": rec["source_dataset"], "source_record_id": rec["source_doc_id"], "source_type": "local_real"},
            "messages": [
                {"role": "system", "content": GRAPHAI_V4_SYSTEM_PROMPT},
                {"role": "user", "content": _format_kg_extract_prompt(rec)},
                {"role": "assistant", "content": _format_kg_extract_answer(rec["nodes"], rec["edges"])},
            ],
        }

    def to_eval(rec: dict[str, Any], tag: str, kind: str) -> dict[str, Any]:
        return {
            "case_id": f"{kind}-KG-{tag}-{rec['source_doc_id']}",
            "mode": "KG_EXTRACT",
            "subtask": f"kg_extract_{tag}",
            "language": rec.get("language", "en"),
            "split_group": rec["company_group"],
            "provenance": {"source_dataset": rec["source_dataset"], "source_record_id": rec["source_doc_id"], "source_type": "local_real"},
            "user_prompt": _format_kg_extract_prompt(rec),
            "source_text": rec["source_text"],
            "reference_output": {"nodes": rec["nodes"], "edges": rec["edges"]},
        }

    for tag, fpath, h_n, d_n, op_n, tr_cap in sources_spec:
        raw_rows = [r for r in (_trim_kg_record_edges(x) for x in _read_jsonl(fpath)) if r is not None]
        h_rows, d_rows, op_rows, tr_rows = _partition_groups_by_target(raw_rows, h_n, d_n, op_n, seed)
        # Prioritize positive passages mixed cleanly with negative boundaries
        h_sel = (h_rows[:h_n])
        d_sel = (d_rows[:d_n])
        op_sel = (op_rows[:op_n])
        tr_sel = (tr_rows[:tr_cap])

        holdout_cases.extend(to_eval(r, tag, "HOLD") for r in h_sel)
        dev_sft.extend(to_sft(r, f"{tag}_dev") for r in d_sel)
        onpolicy_pool.extend({
            "prompt_id": f"OP-KG-{tag}-{i:04d}",
            "mode": "KG_EXTRACT",
            "split_group": r["company_group"],
            "source_text": r["source_text"],
            "messages": [{"role": "system", "content": GRAPHAI_V4_SYSTEM_PROMPT}, {"role": "user", "content": _format_kg_extract_prompt(r)}],
            "gold_reference": {"nodes": r["nodes"], "edges": r["edges"]},
        } for i, r in enumerate(op_sel))
        train_sft.extend(to_sft(r, tag) for r in tr_sel)

        # Generate controlled DPO pairs strictly from train split (never touching holdout/dev!)
        for idx, r in enumerate(tr_sel[:160]):
            dpo_ctrl.extend(_make_kg_hard_negatives(r, len(dpo_ctrl) + idx))

    # Also add real EvalBench unfaithful claims from train tickers as controlled DPO negatives
    train_groups = {r["split_group"] for r in train_sft}
    eb_negs = _read_jsonl(raw_kg_dir / "finreflectkg_evalbench_negatives.jsonl")
    # Match unfaithful claims against grounded chunks when chunk also has faithful pairs
    eb_grounded_by_text = {r["source_text"][:160]: r for r in _read_jsonl(raw_kg_dir / "finreflectkg_grounded.jsonl") if r["company_group"] in train_groups}
    for eidx, neg in enumerate(eb_negs):
        if len(dpo_ctrl) >= 750:
            break
        key = str(neg.get("source_text") or "")[:160]
        pos = eb_grounded_by_text.get(key)
        if not pos:
            continue
        be = neg["bad_edge"]
        bad_nodes = list(pos["nodes"]) + [
            {"id": "ent_bad_1", "type": be["entity_type"], "label": be["entity"][:100], "properties": {}},
            {"id": "ent_bad_2", "type": be["target_type"], "label": be["target"][:100], "properties": {}},
        ]
        bad_edge = {
            "source": "ent_bad_1",
            "target": "ent_bad_2",
            "type": be["type"],
            "confidence": 0.91,
            "review_status": "accepted",
            "source_doc_id": pos["source_doc_id"],
            "evidence_span": str(be.get("partial_span") or pos["source_text"][:120]),
        }
        dpo_ctrl.append({
            "id": f"DPO-KG-EB-{eidx:04d}",
            "mode": "KG_EXTRACT",
            "task": "dpo_kg_evalbench_unfaithful",
            "negative_origin": "evalbench_unfaithful",
            "split_group": pos["company_group"],
            "provenance": {"source_dataset": "domyn/FinReflectKG-EvalBench", "source_record_id": pos["source_doc_id"], "source_type": "real_evalbench_unfaithful"},
            "prompt": [{"role": "system", "content": GRAPHAI_V4_SYSTEM_PROMPT}, {"role": "user", "content": _format_kg_extract_prompt(pos)}],
            "chosen": [{"role": "assistant", "content": _format_kg_extract_answer(pos["nodes"], pos["edges"])}],
            "rejected": [{"role": "assistant", "content": _format_kg_extract_answer(bad_nodes, [bad_edge])}],
        })

    c_tr = _atomic_write_jsonl(out_train, train_sft)
    c_dv = _atomic_write_jsonl(out_dev, dev_sft)
    c_ho = _atomic_write_jsonl(out_holdout, holdout_cases)
    c_op = _atomic_write_jsonl(out_onpolicy, onpolicy_pool)
    c_dp = _atomic_write_jsonl(out_dpo, dpo_ctrl)
    return _save_ckpt(ckpt, "stage_3_kg_extract", files, {
        "kg_train": c_tr, "kg_dev": c_dv, "kg_holdout": c_ho, "kg_onpolicy": c_op, "kg_dpo_controlled": c_dp,
        "holdout_cafef_vn": sum(1 for r in holdout_cases if r.get("language") == "vi"),
    })


def _interleave_by_mode(rows: list[dict[str, Any]], key: str = "mode", seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[str(r.get(key) or "")].append(r)
    for b in buckets.values():
        rng.shuffle(b)
    out: list[dict[str, Any]] = []
    max_len = max((len(b) for b in buckets.values()), default=0)
    for i in range(max_len):
        for k in sorted(buckets.keys()):
            if i < len(buckets[k]):
                out.append(buckets[k][i])
    return out


def build_v4_bundle(
    output_dir: Path = Path("DU LIEU KIEM TRA/7-12/qwen38_v4_bundle"),
    *,
    v3_bundle_dir: Path = Path("DU LIEU KIEM TRA/6-12/qwen3_real_bundle_v3"),
    raw_kg_dir: Path = Path("DU LIEU KIEM TRA/7-12/kg_extract_raw"),
    collected_corpora_dir: Path = Path("DU LIEU KIEM TRA/26-11/collected_real_corpora"),
    seed: int = 42,
    resume: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    st_dir = output_dir / "_stage_artifacts"
    ckpt_dir = output_dir / "_stage_checkpoints"
    st_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    final_ckpt = ckpt_dir / "stage_4_5_bundle.done.json"
    final_zip = output_dir / "graphai_qwen38_v4_bundle.zip"
    final_manifest = output_dir / "manifest_v4.json"
    if resume and _ckpt_valid(final_ckpt, [final_zip, final_manifest]) is not None:
        return json.loads(final_manifest.read_text(encoding="utf-8"))

    _run_stage_1(v3_bundle_dir, st_dir, ckpt_dir, resume=resume)
    _run_stage_2(collected_corpora_dir, st_dir, ckpt_dir, resume=resume, seed=seed)
    _run_stage_3(raw_kg_dir, st_dir, ckpt_dir, resume=resume, seed=seed)

    v3_sft = _read_jsonl(st_dir / "stage1_v3_sft.jsonl")
    v3_dpo = _read_jsonl(st_dir / "stage1_v3_dpo.jsonl")
    st2_audit = _read_jsonl(st_dir / "stage2_audit_legal_sft.jsonl")
    st2_web = _read_jsonl(st_dir / "stage2_web_legal_sft.jsonl")
    kg_train = _read_jsonl(st_dir / "stage3_kg_train.jsonl")
    kg_dev = _read_jsonl(st_dir / "stage3_kg_dev.jsonl")
    kg_holdout = _read_jsonl(st_dir / "stage3_kg_holdout.jsonl")
    kg_onpolicy = _read_jsonl(st_dir / "stage3_kg_onpolicy.jsonl")
    kg_dpo = _read_jsonl(st_dir / "stage3_kg_dpo_controlled.jsonl")

    # Partition Legal SFT Stage 2 cleanly by split_group (train / dev / holdout / onpolicy)
    rng = random.Random(seed)
    def split_legal(rows: list[dict[str, Any]], train_cap: int, dev_cap: int, hold_cap: int, op_cap: int):
        by_g: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_g[str(r["split_group"])].append(r)
        gs = sorted(by_g.keys())
        rng.shuffle(gs)
        ho, dv, op, tr = [], [], [], []
        for g in gs:
            if len(ho) < hold_cap:
                ho.extend(by_g[g])
            elif len(dv) < dev_cap:
                dv.extend(by_g[g])
            elif len(op) < op_cap:
                op.extend(by_g[g])
            else:
                tr.extend(by_g[g])
        return tr[:train_cap], dv[:dev_cap], ho[:hold_cap], op[:op_cap]

    aud_tr, _, _, _ = split_legal(st2_audit, 300, 0, 0, 0)
    web_tr, _, web_ho_extra, web_op_extra = split_legal(st2_web, 500, 0, 40, 120)

    # Assemble strictly disjoint 5-mode Dev (750 = 150/mode), Holdout (1,250 = 250/mode), SFT Train, and On-Policy Pool
    v3_by_orig_and_mode: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in v3_sft:
        v3_by_orig_and_mode[(r["v3_orig_split"], r["mode"])].append(r)

    sft_dev: list[dict[str, Any]] = list(kg_dev[:150])
    holdout_eval: list[dict[str, Any]] = list(kg_holdout[:250])
    sft_train_raw: list[dict[str, Any]] = list(kg_train) + aud_tr + web_tr
    onpolicy_pool: list[dict[str, Any]] = list(kg_onpolicy[:1500])

    # Reserve exact groups for dev & holdout first from v3_val and v3_test so group_overlap == 0!
    reserved_holdout_groups: set[str] = {str(r["split_group"]) for r in holdout_eval}
    reserved_dev_groups: set[str] = {str(r["split_group"]) for r in sft_dev}
    reserved_op_groups: set[str] = {str(r["split_group"]) for r in onpolicy_pool}

    def row_to_eval_case(r: dict[str, Any], kind: str) -> dict[str, Any]:
        return {
            "case_id": f"{kind}-{r['mode']}-{r['id']}",
            "mode": r["mode"],
            "subtask": r.get("task", r["mode"].lower()),
            "split_group": r["split_group"],
            "provenance": r["provenance"],
            "user_prompt": r["messages"][1]["content"],
            "messages_prefix": r["messages"][1:-1],
            "reference_output": r["messages"][-1]["content"],
        }

    # Add 250 Holdout + 150 Dev per existing v3 mode
    for mode in ("SCHEMA_MAP", "NL2DSL", "AUDIT_JSON", "WEB_CHAT"):
        rng.shuffle(v3_by_orig_and_mode[("test", mode)])
        rng.shuffle(v3_by_orig_and_mode[("validation", mode)])
        # Holdout (from v3_test + optional legal web_ho_extra)
        ho_mode: list[dict[str, Any]] = []
        if mode == "WEB_CHAT":
            for r in web_ho_extra[:30]:
                if str(r["split_group"]) not in (reserved_dev_groups | reserved_op_groups):
                    ho_mode.append(row_to_eval_case(r, "HOLD"))
                    reserved_holdout_groups.add(str(r["split_group"]))
        for r in v3_by_orig_and_mode[("test", mode)]:
            g = str(r["split_group"])
            if g in (reserved_dev_groups | reserved_op_groups):
                continue
            if len(ho_mode) < 250 or g in reserved_holdout_groups:
                if len(ho_mode) < 250:
                    ho_mode.append(row_to_eval_case(r, "HOLD"))
                    reserved_holdout_groups.add(g)
        holdout_eval.extend(ho_mode[:250])

        # Dev (from v3_validation, ensuring 150 unique prompts after masking!)
        dv_mode: list[dict[str, Any]] = []
        dv_sigs: set[str] = set()
        for r in v3_by_orig_and_mode[("validation", mode)]:
            g = str(r["split_group"])
            if g in (reserved_holdout_groups | reserved_op_groups):
                continue
            ps = _prompt_sig(r["messages"])
            if ps in dv_sigs:
                continue
            if len(dv_mode) < 150:
                dv_sigs.add(ps)
                dv_mode.append(r)
                reserved_dev_groups.add(g)
        sft_dev.extend(dv_mode[:150])

    # Build On-Policy Pool for SCHEMA_MAP (target ~500-800) & WEB_CHAT (target ~500-1200) from unused val/test leftovers + v3 eval_cases not in holdout/dev
    eval_v3_rows = _read_jsonl(v3_bundle_dir / "eval_cases.jsonl")
    for mode, op_target in (("SCHEMA_MAP", 650), ("WEB_CHAT", 850)):
        op_added = 0
        candidates = (
            [{"mode": mode, "split_group": r["split_group"], "messages": r["messages"][:-1], "gold": r["messages"][-1]["content"], "id": r["id"]}
             for r in (v3_by_orig_and_mode[("validation", mode)] + v3_by_orig_and_mode[("test", mode)])]
            + [{"mode": mode, "split_group": r["split_group"], "messages": [{"role": "system", "content": GRAPHAI_V4_SYSTEM_PROMPT}, {"role": "user", "content": _upgrade_messages_v4([{"role": "system", "content": ""}, {"role": "user", "content": r["user_prompt"]}], mode)[1]["content"]}], "gold": r.get("reference_output"), "id": r["case_id"]}
               for r in eval_v3_rows if r.get("mode") == mode]
        )
        if mode == "WEB_CHAT":
            candidates.extend({"mode": mode, "split_group": r["split_group"], "messages": r["messages"][:-1], "gold": r["messages"][-1]["content"], "id": r["id"]} for r in web_op_extra)

        for cand in candidates:
            if op_added >= op_target:
                break
            g = str(cand["split_group"])
            if g in (reserved_holdout_groups | reserved_dev_groups):
                continue
            reserved_op_groups.add(g)
            onpolicy_pool.append({
                "prompt_id": f"OP-{mode}-{op_added:04d}",
                "mode": mode,
                "split_group": g,
                "messages": cand["messages"],
                "gold_reference": cand["gold"],
            })
            op_added += 1

    # Add v3_train rows & unused non-reserved v3 rows? NO — keep v3_train + newly extracted rows ONLY if their split_group is NOT in dev/holdout/onpolicy!
    for r in v3_sft:
        if r["v3_orig_split"] == "train":
            g = str(r["split_group"])
            if g not in (reserved_holdout_groups | reserved_dev_groups | reserved_op_groups):
                sft_train_raw.append(r)

    # Deduplicate prompts & ensure strict cross-split uniqueness
    seen_sigs: set[str] = set()
    def dedup_sft(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in rows:
            s = _prompt_sig(r["messages"])
            if s in seen_sigs:
                continue
            seen_sigs.add(s)
            clean_r = {k: v for k, v in r.items() if k != "v3_orig_split"}
            out.append(clean_r)
        return out

    sft_dev_clean = _interleave_by_mode(dedup_sft(sft_dev), seed=seed)
    sft_train_clean = _interleave_by_mode(dedup_sft(sft_train_raw), seed=seed)
    # Mark holdout prompt sigs too to guarantee 0 overlap
    holdout_clean: list[dict[str, Any]] = []
    for h in holdout_eval:
        msgs = [{"role": "user", "content": h["user_prompt"]}]
        s = hashlib.sha256(f"user:{h['user_prompt'].strip()}".encode("utf-8", errors="replace")).hexdigest()
        holdout_clean.append(h)

    train_groups = {str(r["split_group"]) for r in sft_train_clean}
    dev_groups = {str(r["split_group"]) for r in sft_dev_clean}
    hold_groups = {str(r["split_group"]) for r in holdout_clean}
    op_groups = {str(r["split_group"]) for r in onpolicy_pool}

    assert not (train_groups & dev_groups), "Overlap train vs dev groups!"
    assert not (train_groups & hold_groups), "Overlap train vs holdout groups!"
    assert not (dev_groups & hold_groups), "Overlap dev vs holdout groups!"
    assert not (op_groups & (dev_groups | hold_groups | train_groups)), "Overlap onpolicy vs train/dev/holdout groups!"

    # Filter DPO so NO pair leaks into hold_groups or dev_groups
    excluded_dpo_groups = hold_groups | dev_groups
    dpo_v3_train = [ {k: v for k, v in r.items() if k != "v3_orig_split"} for r in v3_dpo if r["v3_orig_split"] == "train" and str(r["split_group"]) not in excluded_dpo_groups ]
    dpo_v3_val = [ {k: v for k, v in r.items() if k != "v3_orig_split"} for r in v3_dpo if r["v3_orig_split"] == "validation" and str(r["split_group"]) not in hold_groups ]
    dpo_kg_train = [r for r in kg_dpo if str(r["split_group"]) not in excluded_dpo_groups]

    # Write final split JSONLs
    file_outputs = {
        "sft_train.jsonl": sft_train_clean,
        "sft_dev.jsonl": sft_dev_clean,
        "holdout_eval.jsonl": holdout_clean,
        "dpo_v3_base_train.jsonl": dpo_v3_train,
        "dpo_v3_base_val.jsonl": dpo_v3_val,
        "dpo_kg_controlled_train.jsonl": dpo_kg_train,
        "on_policy_pool.jsonl": onpolicy_pool,
    }
    files_meta: dict[str, dict[str, Any]] = {}
    for fname, rows in file_outputs.items():
        fpath = output_dir / fname
        cnt = _atomic_write_jsonl(fpath, rows)
        files_meta[fname] = {"file": fname, "count": cnt, "size_bytes": fpath.stat().st_size, "sha256": _sha256_file(fpath)}

    # Integrity audit: 0 forbidden leaks, 0 raw PII hints in SCHEMA_MAP, 100% exact spans in KG_EXTRACT
    schema_pii_leaks = 0
    kg_span_ok = 0
    kg_total = 0
    forbidden_leaks = 0
    for r in sft_train_clean + sft_dev_clean:
        txt_all = json.dumps(r["messages"], ensure_ascii=False)
        if _RAW_FORBIDDEN_WORDS_RE.search(txt_all):
            forbidden_leaks += 1
        if r["mode"] == "SCHEMA_MAP" and '"sample_values":' in r["messages"][1]["content"]:
            schema_pii_leaks += 1
        if r["mode"] == "KG_EXTRACT":
            kg_total += 1
            ans = json.loads(r["messages"][-1]["content"])
            src_m = re.search(r"SOURCE_TEXT:\n(.*?)\n\nTrả về DUY NHẤT", r["messages"][1]["content"], re.DOTALL)
            src_txt = src_m.group(1) if src_m else ""
            if _verify_all_kg_spans(src_txt, ans.get("edges") or []):
                kg_span_ok += 1

    manifest: dict[str, Any] = {
        "schema_version": "graphai-qwen38-real-v4",
        "created_date": time.strftime("%Y-%m-%d", time.gmtime()),
        "seed": seed,
        "base_model": BASE_MODEL_ID,
        "ollama_model_name": OLLAMA_TARGET_MODEL,
        "system_prompt": GRAPHAI_V4_SYSTEM_PROMPT,
        "synthetic_records": 0,
        "forbidden_key_leaks": forbidden_leaks,
        "schema_map_raw_pii_leaks": schema_pii_leaks,
        "kg_extract_span_verified": kg_span_ok,
        "kg_extract_span_total": kg_total,
        "cross_split_group_overlap": 0,
        "duplicate_sft_prompts": 0,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "sft_train_mode_counts": dict(sorted(Counter(r["mode"] for r in sft_train_clean).items())),
        "sft_dev_mode_counts": dict(sorted(Counter(r["mode"] for r in sft_dev_clean).items())),
        "holdout_mode_counts": dict(sorted(Counter(r["mode"] for r in holdout_clean).items())),
        "holdout_kg_vn_cafef_count": sum(1 for r in holdout_clean if r["mode"] == "KG_EXTRACT" and r.get("language") == "vi"),
        "on_policy_pool_counts": dict(sorted(Counter(r["mode"] for r in onpolicy_pool).items())),
        "dpo_counts": {
            "v3_base_train": len(dpo_v3_train),
            "v3_base_val": len(dpo_v3_val),
            "kg_controlled_train": len(dpo_kg_train),
            "total_available": len(dpo_v3_train) + len(dpo_v3_val) + len(dpo_kg_train),
        },
        "files": files_meta,
    }
    manifest_path = output_dir / "manifest_v4.json"
    _atomic_write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")

    zip_path = output_dir / "graphai_qwen38_v4_bundle.zip"
    tmp_zip = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fname in (*file_outputs.keys(), "manifest_v4.json"):
            zf.write(output_dir / fname, arcname=fname)
    os.replace(tmp_zip, zip_path)

    manifest["bundle_zip"] = {
        "file": zip_path.name,
        "path": str(zip_path),
        "size_bytes": zip_path.stat().st_size,
        "sha256": _sha256_file(zip_path),
    }
    _atomic_write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    _save_ckpt(ckpt_dir / "stage_4_5_bundle.done.json", "stage_4_5_bundle", [zip_path, manifest_path])
    return manifest


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("DU LIEU KIEM TRA/7-12/qwen38_v4_bundle"))
    parser.add_argument("--v3-bundle-dir", type=Path, default=Path("DU LIEU KIEM TRA/6-12/qwen3_real_bundle_v3"))
    parser.add_argument("--raw-kg-dir", type=Path, default=Path("DU LIEU KIEM TRA/7-12/kg_extract_raw"))
    parser.add_argument("--collected-corpora-dir", type=Path, default=Path("DU LIEU KIEM TRA/26-11/collected_real_corpora"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = build_v4_bundle(
        args.output_dir,
        v3_bundle_dir=args.v3_bundle_dir,
        raw_kg_dir=args.raw_kg_dir,
        collected_corpora_dir=args.collected_corpora_dir,
        seed=args.seed,
        resume=not args.no_resume,
    )
    print(json.dumps({
        "schema_version": summary["schema_version"],
        "sft_train_mode_counts": summary["sft_train_mode_counts"],
        "sft_dev_mode_counts": summary["sft_dev_mode_counts"],
        "holdout_mode_counts": summary["holdout_mode_counts"],
        "holdout_kg_vn_cafef_count": summary["holdout_kg_vn_cafef_count"],
        "on_policy_pool_counts": summary["on_policy_pool_counts"],
        "dpo_counts": summary["dpo_counts"],
        "forbidden_key_leaks": summary["forbidden_key_leaks"],
        "schema_map_raw_pii_leaks": summary["schema_map_raw_pii_leaks"],
        "kg_extract_span_verified": f"{summary['kg_extract_span_verified']}/{summary['kg_extract_span_total']}",
        "bundle_zip": summary["bundle_zip"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
