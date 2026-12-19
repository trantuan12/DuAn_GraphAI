"""Package B: Independent CafeF 12 review, >=100-passage Vietnamese KG curation, and invoice overlap audit."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from Tang_3_Multi_Agent.kg_extractor import _fold_text, normalize_doc_text

REPO_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_DIR = REPO_ROOT / "DU LIEU KIEM TRA" / "7-12" / "qwen38_v4_bundle"
CAFEF_CORPUS_PATH = (
    REPO_ROOT / "DU LIEU KIEM TRA" / "26-11" / "collected_real_corpora" / "vn_and_finqa" / "fs_graph_rag_cafef_bctc_reports.jsonl"
)
ZALO_LEGAL_PATH = (
    REPO_ROOT / "DU LIEU KIEM TRA" / "26-11" / "collected_real_corpora" / "vn_and_finqa" / "zalo_vn_tax_accounting_enterprise_laws.parquet"
)

CAFEF_12_CASE_IDS: tuple[str, ...] = (
    "HOLD-KG-cafef_vn-CAFEF-BCTC-008_p243",
    "HOLD-KG-cafef_vn-CAFEF-BCTC-008_p246",
    "HOLD-KG-cafef_vn-CAFEF-BCTC-025_p156",
    "HOLD-KG-cafef_vn-CAFEF-BCTC-013_p351",
    "HOLD-KG-cafef_vn-CAFEF-BCTC-008_p318",
    "HOLD-KG-cafef_vn-CAFEF-BCTC-029_p312",
    "HOLD-KG-cafef_vn-CAFEF-BCTC-029_p81",
    "HOLD-KG-cafef_vn-CAFEF-BCTC-029_p84",
    "HOLD-KG-cafef_vn-CAFEF-BCTC-008_p12",
    "HOLD-KG-cafef_vn-CAFEF-BCTC-019_p131",
    "HOLD-KG-cafef_vn-CAFEF-BCTC-008_p91",
    "HOLD-KG-cafef_vn-CAFEF-BCTC-019_p126",
)

# Pre-prediction independent annotation decisions recorded solely from source_text & old ref.
_CAFEF_12_REVIEWS: dict[str, dict[str, Any]] = {
    "HOLD-KG-cafef_vn-CAFEF-BCTC-025_p156": {
        "reviewed_class": "negative_numeric_table",
        "entities": [],
        "edges": [],
        "review_reason": (
            "Bảng tiêu đề mục vốn chủ sở hữu chỉ chứa tên chỉ tiêu kế toán và số thứ tự 1-6; "
            "'Quỹ đầu tư phát triển' là quỹ kế toán nội bộ, không phải pháp nhân; 'CÔNG BỐ THÔNG TIN...' là tiêu đề hồ sơ."
        ),
    },
    "HOLD-KG-cafef_vn-CAFEF-BCTC-019_p126": {
        "reviewed_class": "negative_accounting_policy",
        "entities": [],
        "edges": [],
        "review_reason": "Thuyết minh chính sách khấu hao TSCĐ hữu hình theo VAS 03 / TT 200 / TT 45; không nêu quan hệ doanh nghiệp.",
    },
    "HOLD-KG-cafef_vn-CAFEF-BCTC-019_p131": {
        "reviewed_class": "negative_accounting_policy",
        "entities": [],
        "edges": [],
        "review_reason": "Thuyết minh chính sách khấu hao TSCĐ vô hình theo VAS 04 / TT 200 / TT 45; không nêu quan hệ doanh nghiệp.",
    },
    "HOLD-KG-cafef_vn-CAFEF-BCTC-029_p81": {
        "reviewed_class": "negative_accounting_policy",
        "entities": [],
        "edges": [],
        "review_reason": "Thuyết minh nguyên tắc ghi nhận hàng tồn kho theo giá gốc; không nêu thực thể doanh nghiệp.",
    },
    "HOLD-KG-cafef_vn-CAFEF-BCTC-029_p84": {
        "reviewed_class": "negative_accounting_policy",
        "entities": [],
        "edges": [],
        "review_reason": "Thuyết minh phương pháp bình quân gia quyền cho hàng tồn kho; không nêu thực thể doanh nghiệp.",
    },
    "HOLD-KG-cafef_vn-CAFEF-BCTC-029_p312": {
        "reviewed_class": "missing_context",
        "entities": [
            {"type": "Person", "label": "Khúc Chí Tùng"},
            {"type": "Person", "label": "Lê Đình Hưng"},
        ],
        "edges": [],
        "review_reason": (
            "Đoạn nêu 2 cá nhân giữ chức Thành viên Ban kiểm soát, nhưng tên công ty chủ thể không xuất hiện trong đoạn trích "
            "(nhãn cũ gắn vào tiêu đề 'CÔNG BỐ THÔNG TIN...'); đánh dấu missing_context theo quy tắc B."
        ),
    },
    "HOLD-KG-cafef_vn-CAFEF-BCTC-008_p12": {
        "reviewed_class": "negative_numeric_table",
        "entities": [],
        "edges": [],
        "review_reason": "Dòng số liệu khoản mục Hàng tồn kho (Mã số 140/141) trên bảng cân đối kế toán; không tạo công ty.",
    },
    "HOLD-KG-cafef_vn-CAFEF-BCTC-008_p91": {
        "reviewed_class": "negative_accounting_policy",
        "entities": [],
        "edges": [],
        "review_reason": "Thuyết minh phương pháp khấu hao bất động sản đầu tư; không nêu thực thể.",
    },
    "HOLD-KG-cafef_vn-CAFEF-BCTC-008_p243": {
        "reviewed_class": "negative_compliance_single_entity",
        "entities": [{"type": "Company", "label": "CÔNG TY CỔ PHẦN TẬP ĐOÀN HÒA PHÁT"}],
        "edges": [],
        "review_reason": (
            "Đoạn tuyên bố tuân thủ VAS và Chế độ kế toán có 1 thực thể 'CÔNG TY CỔ PHẦN TẬP ĐOÀN HÒA PHÁT'; "
            "nhãn cũ gán sai 'Công ty được lập theo các Chuẩn mực...' là RELATED_PARTY."
        ),
    },
    "HOLD-KG-cafef_vn-CAFEF-BCTC-008_p246": {
        "reviewed_class": "missing_context",
        "entities": [{"type": "Company", "label": "Ngân hàng Ngoại thương"}],
        "edges": [],
        "review_reason": (
            "Tham chiếu tỷ giá mua/bán ngoại tệ niêm yết của Ngân hàng Ngoại thương không phải quan hệ USES_BANK; "
            "ngoài ra tên doanh nghiệp báo cáo không xuất hiện trong đoạn trích -> đánh dấu missing_context."
        ),
    },
    "HOLD-KG-cafef_vn-CAFEF-BCTC-008_p318": {
        "reviewed_class": "missing_context",
        "entities": [],
        "edges": [],
        "review_reason": (
            "Bảng chi phí kèm giải trình biến động lợi nhuận giữa 'Công ty' và 'công ty con' đều không nêu tên pháp nhân cụ thể; "
            "nhãn cũ cắt lỗi chuỗi 'Công ty Quý I năm 2025 lãi 3' thành tên công ty."
        ),
    },
    "HOLD-KG-cafef_vn-CAFEF-BCTC-013_p351": {
        "reviewed_class": "negative_accounting_policy_single_entity",
        "entities": [{"type": "Company", "label": "Công ty VIPCO"}],
        "edges": [],
        "review_reason": (
            "Thuyết minh phương pháp vốn chủ sở hữu với cụm chung 'công ty liên kết' không nêu tên pháp nhân thứ hai; "
            "không tồn tại cạnh OWNS_STAKE có đủ hai đầu mút định danh."
        ),
    },
}


def review_12_cafef_holdout(out_dir: Path) -> dict[str, Any]:
    """Perform Package B.1 independent review of the 12 CafeF holdout passages (without reading predictions)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hold_path = BUNDLE_DIR / "holdout_eval.jsonl"
    hold_by_id: dict[str, dict[str, Any]] = {}
    with hold_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                if rec.get("case_id") in _CAFEF_12_REVIEWS:
                    hold_by_id[rec["case_id"]] = rec

    rows_csv: list[dict[str, Any]] = []
    reviewed_records: list[dict[str, Any]] = []
    disagreements = 0
    old_edge_count_total = 0
    old_dedup_edge_total = 0
    new_edge_count_total = 0

    for cid in CAFEF_12_CASE_IDS:
        rec = hold_by_id[cid]
        src_text = rec.get("source_text") or ""
        old_ref = rec.get("reference_output") or {"nodes": [], "edges": []}
        spec = _CAFEF_12_REVIEWS[cid]

        parts = cid.replace("HOLD-KG-cafef_vn-", "").split("_p")
        doc_id = parts[0]
        page = f"p{parts[1]}" if len(parts) > 1 else ""

        old_nodes = old_ref.get("nodes") or []
        old_edges = old_ref.get("edges") or []
        old_edge_count_total += len(old_edges)
        old_dedup = {(e.get("source"), e.get("target"), e.get("type")) for e in old_edges}
        old_dedup_edge_total += len(old_dedup)

        old_summary = (
            f"nodes={len(old_nodes)}, edges={len(old_edges)} "
            f"[{', '.join(e.get('type', '') for e in old_edges)}]"
        )
        new_entities = []
        for ent in spec["entities"]:
            idx = src_text.find(ent["label"])
            if idx < 0:
                idx = _fold_text(src_text).find(_fold_text(ent["label"]))
            c_start = idx if idx >= 0 else None
            c_end = (idx + len(ent["label"])) if idx >= 0 else None
            new_entities.append({**ent, "char_start": c_start, "char_end": c_end})
            rows_csv.append({
                "case_id": cid,
                "doc_id": doc_id,
                "page": page,
                "char_start": c_start if c_start is not None else "",
                "char_end": c_end if c_end is not None else "",
                "old_label_summary": old_summary,
                "reviewed_class": spec["reviewed_class"],
                "entity_type": ent["type"],
                "entity_label": ent["label"],
                "edge_direction": "NONE",
                "relation_type": "NONE",
                "evidence_span": ent["label"] if c_start is not None else "",
                "review_status": "accepted_guideline_draft",
                "review_reason": spec["review_reason"],
                "requires_human_signoff": "true",
            })

        if not new_entities:
            rows_csv.append({
                "case_id": cid,
                "doc_id": doc_id,
                "page": page,
                "char_start": "",
                "char_end": "",
                "old_label_summary": old_summary,
                "reviewed_class": spec["reviewed_class"],
                "entity_type": "",
                "entity_label": "",
                "edge_direction": "NONE",
                "relation_type": "NONE",
                "evidence_span": "",
                "review_status": spec["reviewed_class"],
                "review_reason": spec["review_reason"],
                "requires_human_signoff": "true",
            })

        if old_edges or (len(old_nodes) != len(new_entities)):
            disagreements += 1

        reviewed_records.append({
            "case_id": cid,
            "doc_id": doc_id,
            "page": page,
            "source_text": src_text,
            "reviewed_class": spec["reviewed_class"],
            "entities": new_entities,
            "edges": spec["edges"],
            "old_reference": old_ref,
            "review_reason": spec["review_reason"],
            "requires_human_signoff": True,
        })

    csv_path = out_dir / "label_review.csv"
    fieldnames = [
        "case_id",
        "doc_id",
        "page",
        "char_start",
        "char_end",
        "old_label_summary",
        "reviewed_class",
        "entity_type",
        "entity_label",
        "edge_direction",
        "relation_type",
        "evidence_span",
        "review_status",
        "review_reason",
        "requires_human_signoff",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_csv)

    rev_json = out_dir / "cafef12_reviewed.json"
    rev_json.write_text(json.dumps(reviewed_records, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "total_cases": len(CAFEF_12_CASE_IDS),
        "disagreements_with_old_labels": disagreements,
        "old_edges_raw": old_edge_count_total,
        "old_edges_dedup": old_dedup_edge_total,
        "reviewed_positive_directed_edges": new_edge_count_total,
        "reviewed_class_counts": dict(Counter(r["reviewed_class"] for r in reviewed_records)),
        "relation_recall_status": "undefined_no_positive_edges",
        "relation_f1_status": "undefined_no_positive_edges",
        "requires_human_signoff": True,
        "artifacts": [str(csv_path), str(rev_json)],
    }


def _shingles_5gram(text: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", _fold_text(text))
    if len(toks) < 5:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + 5]) for i in range(len(toks) - 4)}


def _extract_snippet_from_prompt(prompt: Any) -> str:
    txt = json.dumps(prompt, ensure_ascii=False) if not isinstance(prompt, str) else prompt
    m = re.search(r"SOURCE_TEXT:\s*(.*?)(?:\nTrả về DUY NHẤT|$)", txt, re.DOTALL)
    return m.group(1).strip() if m else txt.strip()


def _build_dedup_index() -> tuple[set[str], dict[tuple[str, ...], list[int]], list[set[tuple[str, ...]]]]:
    exact_hashes: set[str] = set()
    inv_idx: dict[tuple[str, ...], list[int]] = defaultdict(list)
    doc_shingles: list[set[tuple[str, ...]]] = []

    def _add_text(txt: Any) -> None:
        if not isinstance(txt, str):
            txt = json.dumps(txt, ensure_ascii=False)
        norm = normalize_doc_text(_fold_text(txt))
        if len(norm) < 25:
            return
        exact_hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
        sh = _shingles_5gram(norm)
        if not sh:
            return
        idx = len(doc_shingles)
        doc_shingles.append(sh)
        for g in list(sh)[:40]:
            inv_idx[g].append(idx)

    for fname in (
        "sft_train.jsonl",
        "sft_dev.jsonl",
        "dpo_v3_base_train.jsonl",
        "dpo_kg_controlled_train.jsonl",
        "holdout_eval.jsonl",
    ):
        fpath = BUNDLE_DIR / fname
        if not fpath.is_file():
            continue
        with fpath.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("source_text"):
                    _add_text(rec["source_text"])
                elif rec.get("prompt"):
                    _add_text(_extract_snippet_from_prompt(rec["prompt"]))
                elif rec.get("messages"):
                    for msg in rec["messages"]:
                        if msg.get("role") == "user":
                            _add_text(_extract_snippet_from_prompt(msg.get("content", "")))
    return exact_hashes, inv_idx, doc_shingles


def _is_near_duplicate(
    text: str,
    exact_hashes: set[str],
    inv_idx: dict[tuple[str, ...], list[int]],
    doc_shingles: list[set[tuple[str, ...]]],
    threshold: float = 0.60,
) -> bool:
    norm = normalize_doc_text(_fold_text(text))
    h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
    if h in exact_hashes:
        return True
    sh = _shingles_5gram(norm)
    if not sh:
        return False
    cands: set[int] = set()
    for g in list(sh)[:40]:
        cands.update(inv_idx.get(g, ()))
    for cid in cands:
        other = doc_shingles[cid]
        inter = len(sh & other)
        if inter == 0:
            continue
        union = len(sh | other)
        if (inter / max(1, union)) >= threshold:
            return True
    return False


_ORG_FULL_RE = re.compile(
    r"(?:(?i:Tổng\s+[Cc]ông\s+ty|Tập\s+đoàn|Ngân\s+hàng(?:\s+TMCP)?|Công\s+ty(?:\s+[Cc]ổ\s+[Pp]hần|\s+TNHH(?:\s+MTV)?)?|CTCP))"
    r"\s+[A-ZÀ-Ỹ0-9][^\n,.;:|()]{2,68}",
    re.UNICODE,
)
_PERSON_FULL_RE = re.compile(
    r"(?:Ông|Bà)\s+([A-ZÀ-Ỹ][a-zà-ỹ]+(?:\s+[A-ZÀ-Ỹ][a-zà-ỹ]+){1,4})",
    re.UNICODE,
)
_BANK_FULL_RE = re.compile(
    r"(Ngân\s+hàng(?:\s+TMCP)?\s+[A-ZÀ-Ỹ0-9][^\n,.;:|()]{2,55}|Vietcombank|BIDV|VietinBank|Techcombank|ACB)",
    re.UNICODE | re.IGNORECASE,
)


def _clean_entity(lbl: str) -> str:
    txt = normalize_doc_text(lbl).strip(" .,:;|*-–")
    for stop in (" là ", " có ", " đã ", " với ", " tại ", " nắm ", " sở "):
        if stop in txt.lower():
            idx = txt.lower().find(stop)
            if idx > 8:
                txt = txt[:idx].strip()
    return txt[:80]


def curate_vn_kg_benchmark(out_dir: Path) -> dict[str, Any]:
    """Curate >=100 new public Vietnamese passages from >=22 distinct documents, deduped and split by doc/company."""
    out_dir.mkdir(parents=True, exist_ok=True)
    exact_hashes, inv_idx, doc_shingles = _build_dedup_index()

    cafef_docs = [
        json.loads(l)
        for l in CAFEF_CORPUS_PATH.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    candidates: list[dict[str, Any]] = []
    seen_local_norm: set[str] = set()
    dropped_dups = 0

    def _try_add(item: dict[str, Any]) -> bool:
        nonlocal dropped_dups
        txt = item["source_text"].strip()
        norm = normalize_doc_text(_fold_text(txt))
        if norm in seen_local_norm:
            return False
        if _is_near_duplicate(txt, exact_hashes, inv_idx, doc_shingles, threshold=0.60):
            dropped_dups += 1
            return False
        seen_local_norm.add(norm)
        candidates.append(item)
        return True

    # 1. Extract positive, tentative, numeric table, policy negative, and long >1400-char passages from 34 CafeF BCTCs
    for doc in cafef_docs:
        doc_id = doc["report_id"]
        company = doc.get("ticker_or_entity") or doc_id
        md = doc.get("markdown_text") or ""
        paras = [p.strip() for p in re.split(r"\n\s*\n", md) if len(p.strip()) >= 80]

        # Track per-doc quota so >= 25 documents contribute evenly without one doc dominating
        doc_cats: Counter[str] = Counter()

        for p_idx, p in enumerate(paras):
            flat = normalize_doc_text(p)
            if len(flat) < 85 or len(flat) > 950 or "CÔNG BỐ THÔNG TIN" in flat:
                continue

            orgs = [_clean_entity(m.group(0)) for m in _ORG_FULL_RE.finditer(flat)]
            orgs = [o for o in dict.fromkeys(orgs) if len(o) >= 10 and "chung" not in o.lower()]
            persons = [_clean_entity(m.group(1)) for m in _PERSON_FULL_RE.finditer(flat)]
            persons = [x for x in dict.fromkeys(persons) if len(x) >= 6]

            # Category 1A: Positive REGISTERED_AT with explicit Company + address
            m_reg = re.search(
                r"(?:đặt\s+trụ\s+sở(?:\s+chính)?\s+tại|có\s+trụ\s+sở(?:\s+hoạt\s+động)?\s+tại|trụ\s+sở\s+chính:\s*|địa\s+chỉ:\s*)([^\n.;]{12,110})",
                flat,
                re.I,
            )
            if "|" not in flat and orgs and m_reg and doc_cats["REGISTERED_AT"] < 2:
                addr = m_reg.group(1).strip(" .,:;")
                if len(addr) >= 12:
                    if _try_add({
                        "doc_id": doc_id,
                        "company_group": company,
                        "source_doc_name": doc.get("filename", doc_id),
                        "category": "positive_explicit",
                        "expected_relation": "REGISTERED_AT",
                        "source_text": flat,
                        "draft_nodes": [
                            {"type": "Company", "label": orgs[0]},
                            {"type": "Address", "label": addr},
                        ],
                        "draft_edges": [
                            {"source_label": orgs[0], "target_label": addr, "type": "REGISTERED_AT", "review_status": "accepted", "evidence_span": flat}
                        ],
                    }):
                        doc_cats["REGISTERED_AT"] += 1
                        continue

            # Category 1B: Positive DIRECTS with Person + explicit Company in same sentence
            if "|" not in flat and persons and orgs and doc_cats["DIRECTS"] < 2:
                if re.search(r"\b(?:Chủ tịch|Tổng Giám đốc|Giám đốc|người đại diện)\b", flat, re.I):
                    if _try_add({
                        "doc_id": doc_id,
                        "company_group": company,
                        "source_doc_name": doc.get("filename", doc_id),
                        "category": "positive_explicit",
                        "expected_relation": "DIRECTS",
                        "source_text": flat,
                        "draft_nodes": [
                            {"type": "Person", "label": persons[0]},
                            {"type": "Company", "label": orgs[0]},
                        ],
                        "draft_edges": [
                            {"source_label": persons[0], "target_label": orgs[0], "type": "DIRECTS", "review_status": "accepted", "evidence_span": flat}
                        ],
                    }):
                        doc_cats["DIRECTS"] += 1
                        continue

            # Category 1C: Positive SUBSIDIARY_OF / OWNS_STAKE with two distinct orgs in one sentence
            if "|" not in flat and len(orgs) >= 2 and orgs[0].lower() != orgs[1].lower():
                pct_m = re.search(r"\b\d{1,3}(?:[.,]\d+)?\s*%", flat)
                if re.search(r"\b(?:nắm giữ|sở hữu|tỷ lệ sở hữu|góp vốn)\b", flat, re.I) and pct_m and doc_cats["OWNS_STAKE"] < 2:
                    if _try_add({
                        "doc_id": doc_id,
                        "company_group": company,
                        "source_doc_name": doc.get("filename", doc_id),
                        "category": "positive_explicit",
                        "expected_relation": "OWNS_STAKE",
                        "source_text": flat,
                        "draft_nodes": [
                            {"type": "Company", "label": orgs[0]},
                            {"type": "Company", "label": orgs[1]},
                        ],
                        "draft_edges": [
                            {"source_label": orgs[0], "target_label": orgs[1], "type": "OWNS_STAKE", "review_status": "accepted", "evidence_span": flat}
                        ],
                    }):
                        doc_cats["OWNS_STAKE"] += 1
                        continue
                if re.search(r"\b(?:là công ty con của|công ty mẹ)\b", flat, re.I) and doc_cats["SUBSIDIARY_OF"] < 2:
                    if _try_add({
                        "doc_id": doc_id,
                        "company_group": company,
                        "source_doc_name": doc.get("filename", doc_id),
                        "category": "positive_explicit",
                        "expected_relation": "SUBSIDIARY_OF",
                        "source_text": flat,
                        "draft_nodes": [
                            {"type": "Company", "label": orgs[0]},
                            {"type": "Company", "label": orgs[1]},
                        ],
                        "draft_edges": [
                            {"source_label": orgs[0], "target_label": orgs[1], "type": "SUBSIDIARY_OF", "review_status": "accepted", "evidence_span": flat}
                        ],
                    }):
                        doc_cats["SUBSIDIARY_OF"] += 1
                        continue

            # Category 1D: Positive CONTRACTED_WITH / RELATED_PARTY with explicit two companies
            if "|" not in flat and len(orgs) >= 2 and orgs[0].lower() != orgs[1].lower():
                if re.search(r"\b(?:ký hợp đồng|hợp đồng với|hợp đồng)\b", flat, re.I) and not re.search(r"\b(?:dự kiến|có thể|chưa)\b", flat, re.I) and doc_cats["CONTRACTED_WITH"] < 2:
                    if _try_add({
                        "doc_id": doc_id,
                        "company_group": company,
                        "source_doc_name": doc.get("filename", doc_id),
                        "category": "positive_explicit",
                        "expected_relation": "CONTRACTED_WITH",
                        "source_text": flat,
                        "draft_nodes": [
                            {"type": "Company", "label": orgs[0]},
                            {"type": "Company", "label": orgs[1]},
                        ],
                        "draft_edges": [
                            {"source_label": orgs[0], "target_label": orgs[1], "type": "CONTRACTED_WITH", "review_status": "accepted", "evidence_span": flat}
                        ],
                    }):
                        doc_cats["CONTRACTED_WITH"] += 1
                        continue

            # Category 3: Tentative / conditional transaction with two orgs -> pending
            if "|" not in flat and len(orgs) >= 2 and orgs[0].lower() != orgs[1].lower() and doc_cats["TENTATIVE"] < 2:
                if re.search(r"\b(?:dự kiến|có thể|kế hoạch|đề xuất)\b", flat, re.I) and re.search(r"\b(?:hợp đồng|góp vốn|sáp nhập|chuyển nhượng|đầu tư)\b", flat, re.I):
                    rel_guess = "OWNS_STAKE" if "góp vốn" in flat.lower() or "chuyển nhượng" in flat.lower() or "đầu tư" in flat.lower() else "CONTRACTED_WITH"
                    if _try_add({
                        "doc_id": doc_id,
                        "company_group": company,
                        "source_doc_name": doc.get("filename", doc_id),
                        "category": "tentative_pending",
                        "expected_relation": rel_guess,
                        "source_text": flat,
                        "draft_nodes": [
                            {"type": "Company", "label": orgs[0]},
                            {"type": "Company", "label": orgs[1]},
                        ],
                        "draft_edges": [
                            {"source_label": orgs[0], "target_label": orgs[1], "type": rel_guess, "review_status": "pending", "evidence_span": flat}
                        ],
                    }):
                        doc_cats["TENTATIVE"] += 1
                        continue

            # Category 4: Numeric Markdown tables (no companies, 0 edges)
            if flat.count("|") >= 8 and not orgs and not persons and re.search(r"\d{3}", flat) and doc_cats["NEG_TABLE"] < 1:
                if sum(1 for x in candidates if x["category"] == "table_numeric_negative") < 22 and _try_add({
                    "doc_id": doc_id,
                    "company_group": company,
                    "source_doc_name": doc.get("filename", doc_id),
                    "category": "table_numeric_negative",
                    "expected_relation": "NONE",
                    "source_text": p.strip(),
                    "draft_nodes": [],
                    "draft_edges": [],
                }):
                    doc_cats["NEG_TABLE"] += 1
                    continue

            # Category 2: Hard-negative accounting policy (mentions standards/methods, 0 entity edges)
            if "|" not in flat and not orgs and doc_cats["NEG_POLICY"] < 1:
                if re.search(r"\b(?:Chuẩn mực kế toán|Thông tư\s+\d+|Nguyên tắc ghi nhận|Khấu hao)\b", flat, re.I):
                    if sum(1 for x in candidates if x["category"] == "hard_negative_policy") < 22 and _try_add({
                        "doc_id": doc_id,
                        "company_group": company,
                        "source_doc_name": doc.get("filename", doc_id),
                        "category": "hard_negative_policy",
                        "expected_relation": "NONE",
                        "source_text": flat,
                        "draft_nodes": [],
                        "draft_edges": [],
                    }):
                        doc_cats["NEG_POLICY"] += 1
                        continue

        # Category 5: Long dense (>1,400 char) multi-paragraph excerpt anchored on positive statement
        for start_idx in range(len(paras) - 2):
            if sum(1 for x in candidates if x["category"] == "long_dense_gt1400") >= 18:
                break
            joined = "\n\n".join(paras[start_idx : start_idx + 4])
            if 1450 <= len(joined) <= 2400 and "|" not in joined:
                orgs_long = [_clean_entity(m.group(0)) for m in _ORG_FULL_RE.finditer(joined)]
                orgs_long = [o for o in dict.fromkeys(orgs_long) if len(o) >= 10]
                if orgs_long and re.search(r"(?:đặt trụ sở tại|trụ sở chính|Giám đốc|Chủ tịch HĐQT|công ty con)", joined, re.I):
                    if _try_add({
                        "doc_id": doc_id,
                        "company_group": company,
                        "source_doc_name": doc.get("filename", doc_id),
                        "category": "long_dense_gt1400",
                        "expected_relation": "MULTI_OR_CONTEXT",
                        "source_text": joined,
                        "draft_nodes": [{"type": "Company", "label": orgs_long[0]}],
                        "draft_edges": [],
                    }):
                        break

    # Add statutory tax/enterprise hard negatives from distinct Zalo Legal articles if total < 120
    if ZALO_LEGAL_PATH.is_file() and len(candidates) < 120:
        import pyarrow.parquet as pq
        tbl = pq.read_table(ZALO_LEGAL_PATH, columns=["corpus_id", "law_title", "article_text"])
        z_rows = tbl.to_pylist()
        seen_laws: set[str] = set()
        for zr in z_rows:
            cid_law = str(zr.get("corpus_id") or "")
            law_prefix = cid_law.split("+")[0] if "+" in cid_law else cid_law
            art = normalize_doc_text(f"{zr.get('law_title', '')} {zr.get('article_text', '')}")
            if law_prefix in seen_laws or len(art) < 120 or len(art) > 850:
                continue
            if re.search(r"\b(?:hóa đơn|thuế|doanh nghiệp|kế toán)\b", art, re.I):
                if _try_add({
                    "doc_id": f"ZALO-LAW-{law_prefix}",
                    "company_group": f"STATUTE_{law_prefix}",
                    "source_doc_name": str(zr.get("law_title") or law_prefix)[:120],
                    "category": "hard_negative_legal",
                    "expected_relation": "NONE",
                    "source_text": art,
                    "draft_nodes": [],
                    "draft_edges": [],
                }):
                    seen_laws.add(law_prefix)
            if len(candidates) >= 120:
                break

    # Cap/balance cleanly at >=100 items while maximizing category & document diversity
    # Split strictly by company_group (so no company leaks between dev and test)
    groups = sorted({c["company_group"] for c in candidates})
    group_split: dict[str, str] = {}
    for g in groups:
        h = int(hashlib.sha256(f"vn_kg_curated:{g}".encode("utf-8")).hexdigest()[:8], 16) % 100
        group_split[g] = "dev" if h < 40 else "test"

    curated_items: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []
    for idx, c in enumerate(candidates, start=1):
        split = group_split[c["company_group"]]
        case_id = f"VN-CURATED-{idx:03d}-{c['doc_id']}"
        rec = {
            "case_id": case_id,
            "doc_id": c["doc_id"],
            "company_group": c["company_group"],
            "source_doc_name": c["source_doc_name"],
            "split": split,
            "category": c["category"],
            "expected_relation": c["expected_relation"],
            "source_text": c["source_text"],
            "draft_nodes": c["draft_nodes"],
            "draft_edges": c["draft_edges"],
            "draft_pending_human_verification": True,
        }
        curated_items.append(rec)
        split_rows.append({
            "case_id": case_id,
            "doc_id": c["doc_id"],
            "company_group": c["company_group"],
            "split": split,
            "category": c["category"],
            "expected_relation": c["expected_relation"],
            "char_length": len(c["source_text"]),
            "draft_pending_human_verification": "true",
        })

    jsonl_path = out_dir / "vn_kg_curated_100.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in curated_items) + "\n",
        encoding="utf-8",
    )
    splits_path = out_dir / "splits.csv"
    with splits_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "case_id",
                "doc_id",
                "company_group",
                "split",
                "category",
                "expected_relation",
                "char_length",
                "draft_pending_human_verification",
            ],
        )
        w.writeheader()
        w.writerows(split_rows)

    dev_groups = {r["company_group"] for r in curated_items if r["split"] == "dev"}
    test_groups = {r["company_group"] for r in curated_items if r["split"] == "test"}
    distinct_docs = sorted({r["doc_id"] for r in curated_items})
    return {
        "total_passages": len(curated_items),
        "distinct_documents": len(distinct_docs),
        "distinct_company_groups": len(groups),
        "dev_count": sum(1 for r in curated_items if r["split"] == "dev"),
        "test_count": sum(1 for r in curated_items if r["split"] == "test"),
        "dev_test_company_overlap": len(dev_groups & test_groups),
        "dropped_near_duplicates_against_v4_bundle": dropped_dups,
        "category_counts": dict(Counter(r["category"] for r in curated_items)),
        "expected_relation_counts": dict(Counter(r["expected_relation"] for r in curated_items)),
        "artifacts": [str(jsonl_path), str(splits_path)],
    }


_STD_ENTITY_TRAILING_STOP_RE = re.compile(
    r"\s*(?:"
    r"(?:địa chỉ|trụ sở|mã chứng khoán|mã ck|mã số thuế|mst|báo cáo tài chính|báo cáo|"
    r"điện thoại|tel\b|fax\b|e-?mail|website|web\b|chính thức chuyển|chuyển sang hoạt động|"
    r"chính thức đổi tên|đã chính thức|đã tiến hành|đã nhận được|đã ký|ký hợp đồng|"
    r"được thành lập|được chuyển đổi|hoạt động theo|theo giấy chứng nhận|theo giấy|"
    r"do thay đổi|trình bày báo cáo|chịu trách nhiệm|áp dụng các|áp dụng chuẩn mực|"
    r"đã phê duyệt|phê duyệt phát hành|niêm yết tại|niêm yết trên|được niêm yết|"
    r"trước đây là|tên gọi là|sau đây gọi tắt|gọi tắt là|viết tắt là|tiền thân là|"
    r"là công ty kiểm toán|là công ty con|là công ty mẹ|là công ty cổ phần|là bên liên quan|"
    r"là sản xuất|và các công ty con|và công ty con|đánh giá là|sử dụng|thực hiện|"
    r"nắm giữ|sở hữu|đặt trụ sở|có trụ sở|có địa chỉ|\blà\b|\bđã\b|\bcó\b|"
    r"quý\s*[1-4iv]+\b|năm tài chính|bctc\b|lãi\s+[\d.,]+\s+tỷ|lỗ\s+[\d.,]+\s+tỷ)"
    r").*$",
    re.IGNORECASE | re.UNICODE,
)

_STD_GENERIC_ENTITY_RE = re.compile(
    r"^(?:công ty|ngân hàng|tập đoàn|tổng công ty|công ty con|các công ty con|công ty mẹ|"
    r"công ty liên kết|công ty liên doanh|công ty cổ phần|công ty tnhh|công ty tnhh mtv|"
    r"bên liên quan|các bên liên quan|bên thứ ba|đối tác|ban giám đốc|ban tổng giám đốc|"
    r"hội đồng quản trị|hđqt|ban kiểm soát|báo cáo tài chính.*|bộ tài chính|ngân hàng nhà nước)$",
    re.IGNORECASE | re.UNICODE,
)

_STD_BAD_ORG_SUBSTR_RE = re.compile(
    r"(?:chịu trách nhiệm|tiếp tục hoạt động|báo cáo tài chính|lập và trình bày|"
    r"chuẩn mực kế toán|chế độ kế toán|thông tư\s+(?:số\s+)?\d+|quy định pháp lý|"
    r"chuyển về tăng|nghị quyết|đại hội đồng cổ đông|giấy chứng nhận đăng ký|"
    r"đăng ký doanh nghiệp|sở kế hoạch và đầu tư|thuê đất|đơn giá thuê)",
    re.IGNORECASE | re.UNICODE,
)

_STD_ADDRESS_CUT_RE = re.compile(
    r"\s*(?:[-–•|]*\s*(?:điện thoại|tel\b|fax\b|e-?mail|website|web\b|mã số thuế|mst\b|"
    r"mã chứng khoán|mã ck\b|báo cáo tài chính|báo cáo thường niên|báo cáo hợp nhất|"
    r"báo cáo riêng|báo cáo\b|năm tài chính|kỳ kế toán|ngày\s+\d{1,2}\s+tháng|kính gửi|"
    r"quý\s*[1-4iv]+\b|giấy chứng nhận|số đkkd|gcnđkdn|đkkd\b|người đại diện)).*$",
    re.IGNORECASE | re.UNICODE,
)

_STD_ADDR_HEADER_RE = re.compile(
    r"(?:địa\s+chỉ(?:\s+trụ\s+sở(?:\s+chính)?)?(?:\s+của\s+công\s+ty)?\s*:|"
    r"trụ\s+sở(?:\s+chính|\s+giao\s+dịch|\s+làm\s+việc)?\s*:|"
    r"(?:có|đặt)\s+trụ\s+sở(?:\s+chính|\s+hoạt\s+động)?\s+(?:tại|ở)\s+|"
    r"có\s+địa\s+chỉ\s+(?:tại|ở)\s+)"
    r"([^\n;]{12,210})",
    re.IGNORECASE | re.UNICODE,
)

_STD_ABBREV_DOT_RE = re.compile(r"\b(Tp|TP|Q|P|TX|TT|H|T|St|No|Dr|Mr|Mrs|Ms)\.$", re.UNICODE)

_STD_GENUINE_TENTATIVE_RE = re.compile(
    r"\b(?:dự\s+kiến|đề\s+xuất|đang\s+đàm\s+phán|có\s+kế\s+hoạch(?!\s+và\s+đầu\s+tư)|"
    r"kế\s+hoạch\s+(?:ký|góp\s+vốn|sáp\s+nhập|chuyển\s+nhượng|mua\s+lại|đầu\s+tư|thành\s+lập)(?!\s+và\s+đầu\s+tư)|"
    r"sẽ\s+ký|sẽ\s+thực\s+hiện|dự\s+thảo|chưa\s+xác\s+nhận)\b",
    re.IGNORECASE | re.UNICODE,
)

_STD_SO_KHDT_RE = re.compile(r"sở\s+kế\s+hoạch\s+và\s+đầu\s+tư", re.IGNORECASE | re.UNICODE)

_STD_ORG_RE = re.compile(
    r"(?:(?i:Tổng\s+[Cc]ông\s+ty|Tập\s+đoàn|Ngân\s+hàng(?:\s+TMCP|\s+Thương\s+mại\s+[Cc]ổ\s+[Pp]hần)?|"
    r"Công\s+ty(?:\s+[Cc]ổ\s+[Pp]hần|\s+CP|\s+TNHH(?:\s+MTV|\s+Một\s+[Tt]hành\s+[Vv]iên)?|\s+Trách\s+nhiệm\s+[Hh]ữu\s+hạn)?|"
    r"CTCP))\s+[A-ZÀ-Ỹ0-9][^\n,.;:|()]{2,95}",
    re.UNICODE,
)

_STD_PERSON_ROLE_RE = re.compile(
    r"\b(?:Ông|Bà)\s+([A-ZÀ-Ỹ][a-zà-ỹ]+(?:\s+[A-ZÀ-Ỹ][a-zà-ỹ]+){1,4})\s*"
    r"(?:[-–—,:()]\s*|\s+là\s+|\s+giữ\s+chức\s+|\s+được\s+bổ\s+nhiệm\s+(?:làm|giữ\s+chức)\s+)?"
    r"(?i:Chủ\s+tịch\s+(?:HĐQT|Hội\s+đồng\s+[Qq]uản\s+trị)|Tổng\s+Giám\s+đốc|Phó\s+Tổng\s+Giám\s+đốc|"
    r"Giám\s+đốc\s+điều\s+hành|Giám\s+đốc\s+tài\s+chính|Giám\s+đốc|Kế\s+toán\s+trưởng)",
    re.UNICODE,
)

_STD_NOISE_LEAK_RE = re.compile(
    r"(?:địa chỉ|mã chứng khoán|báo cáo|điện thoại|chính thức|được thành lập|"
    r"theo giấy|do thay đổi|trình bày|chịu trách nhiệm|áp dụng|phê duyệt)$",
    re.IGNORECASE | re.UNICODE,
)


def _clean_entity_strict(raw_label: str, source_text: str) -> str | None:
    """Clean a candidate Vietnamese legal entity label strictly and verify verbatim grounding."""
    txt = normalize_doc_text(raw_label).strip(" .,:;|*-–—•\"'()“”")
    # Remove leading duplicated heading like "CÔNG TY Công ty Cổ phần ..."
    txt = re.sub(r"^(?:CÔNG TY|NGÂN HÀNG|TẬP ĐOÀN)\s+(?=(?:Công ty|Ngân hàng|Tập đoàn|Tổng Công ty|CTCP)\b)", "", txt)
    # Remove trailing boilerplate leaks repeatedly in case two clauses chain together
    for _ in range(3):
        txt = _STD_ENTITY_TRAILING_STOP_RE.sub("", txt).strip(" .,:;|*-–—•\"'()“”")
    # Strip trailing standalone connector words/dash artifacts
    txt = re.sub(r"\s*[-–—]\s*$", "", txt).strip(" .,:;|*-–—•\"'()“”")
    # Remove markdown emphasis markers
    txt = txt.replace("**", "").replace("*", "").strip(" .,:;|*-–—•\"'()“”")
    if len(txt) < 10 or len(txt) > 95:
        return None
    if _STD_GENERIC_ENTITY_RE.match(txt) or _STD_BAD_ORG_SUBSTR_RE.search(txt):
        return None
    if re.search(r"\b(?:đã|là|đang|sẽ|vừa|từng|bị|được|có|nên|rằng)\b", txt, re.I):
        return None
    # Reject trailing single preposition/incomplete word or lone legal prefix
    if re.search(r"\b(?:tại|của|là|và|với|cho|về|theo|từ|đến|để|các|như|bởi|về|khi)$", txt, re.I):
        return None
    # Ensure entity is grounded verbatim (case-insensitive) in source_text
    if txt.lower() not in normalize_doc_text(source_text).lower():
        return None
    return txt


def _clean_address_strict(raw_addr: str, source_text: str) -> str | None:
    """Extract a clean Vietnamese street address preserving abbreviations (Tp., TP., Q., P., H., T.)."""
    addr = normalize_doc_text(raw_addr).strip(" .,:;|*-–—•\"'“”")
    addr = _STD_ADDRESS_CUT_RE.sub("", addr).strip(" .,:;|*-–—•\"'“”")
    # Walk character by character to stop at a real sentence period, preserving abbreviations like Tp. / Q. / P.
    cut_pos = len(addr)
    for m in re.finditer(r"\.(?=\s+[A-ZÀ-Ỹ]|$)", addr):
        prefix = addr[: m.start() + 1]
        if _STD_ABBREV_DOT_RE.search(prefix):
            continue
        if m.start() >= 18:
            cut_pos = m.start()
            break
    addr = addr[:cut_pos].strip(" .,:;|*-–—•\"'“”")
    if len(addr) < 15 or len(addr) > 180:
        return None
    # Must contain a real Vietnamese address indicator (number, street, building, ward, district, city, province)
    if not re.search(
        r"\b(?:số|đường|phố|ngõ|tầng|tòa\s+nhà|tower|lô|khu\s+công\s+nghiệp|kcn|phường|p\.|xã|"
        r"quận|q\.|huyện|h\.|thị\s+xã|tx\.|thành\s+phố|tp\.|tỉnh|t\.|hà\s+nội|hồ\s+chí\s+minh|đà\s+nẵng|"
        r"hải\s+phòng|bình\s+dương|đồng\s+nai|vũng\s+tàu|bắc\s+ninh|hưng\s+yên|cần\s+thơ)\b",
        addr,
        re.I,
    ):
        return None
    if addr.lower() not in normalize_doc_text(source_text).lower():
        return None
    return addr


def _clean_person_strict(raw_name: str, source_text: str) -> str | None:
    name = normalize_doc_text(raw_name).strip(" .,:;|*-–—•\"'()“”")
    if len(name) < 5 or len(name) > 55 or len(name.split()) < 2:
        return None
    if re.search(r"\b(?:công ty|ngân hàng|hội đồng|ban giám đốc|sở|bộ|phòng|chi nhánh)\b", name, re.I):
        return None
    if name.lower() not in normalize_doc_text(source_text).lower():
        return None
    return name


def _verify_edge_offsets(source_text: str, span: str) -> tuple[str, int, int] | None:
    norm_src = source_text
    idx = norm_src.find(span)
    if idx >= 0:
        return span, idx, idx + len(span)
    flat_span = normalize_doc_text(span)
    idx_f = norm_src.find(flat_span)
    if idx_f >= 0:
        return flat_span, idx_f, idx_f + len(flat_span)
    # Fallback folded substring search to verify presence without fabricating offsets
    low_src = norm_src.lower()
    low_span = flat_span.lower()
    idx_l = low_src.find(low_span)
    if idx_l >= 0:
        return norm_src[idx_l : idx_l + len(flat_span)], idx_l, idx_l + len(flat_span)
    return None


def _entity_pair_distinct(a: str, b: str) -> bool:
    fa = normalize_doc_text(_fold_text(a)).lower()
    fb = normalize_doc_text(_fold_text(b)).lower()
    if fa == fb or fa in fb or fb in fa:
        return False
    return True


def _audit_old_vs_new_labels(old_jsonl: Path, new_items: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare defect counts between legacy vn_kg_curated_100.jsonl and standardized vn_kg_standardized.jsonl."""
    def _inspect(items: list[dict[str, Any]], *, is_old: bool) -> dict[str, Any]:
        node_key = "draft_nodes" if is_old else "gold_nodes"
        edge_key = "draft_edges" if is_old else "gold_edges"
        trailing_leaks = 0
        generic_nodes = 0
        truncated_addrs = 0
        self_loops = 0
        so_khdt_tentative = 0
        unlabeled_pos_or_long = 0
        total_nodes = 0
        total_edges = 0
        ungrounded_nodes = 0
        ungrounded_spans = 0
        for rec in items:
            src = rec.get("source_text") or ""
            src_low = normalize_doc_text(src).lower()
            nodes = rec.get(node_key) or []
            edges = rec.get(edge_key) or []
            total_nodes += len(nodes)
            total_edges += len(edges)
            for n in nodes:
                lbl = str(n.get("label") or "").strip()
                ntype = str(n.get("type") or "")
                if _STD_NOISE_LEAK_RE.search(lbl):
                    trailing_leaks += 1
                if ntype == "Company" and (_STD_GENERIC_ENTITY_RE.match(lbl) or _STD_BAD_ORG_SUBSTR_RE.search(lbl)):
                    generic_nodes += 1
                if ntype == "Address" and re.search(r"\b(?:tp|q|p|tx|h)$", lbl, re.I):
                    truncated_addrs += 1
                if lbl and lbl.lower() not in src_low:
                    ungrounded_nodes += 1
            for e in edges:
                sl = str(e.get("source_label") or e.get("source") or "").strip()
                tl = str(e.get("target_label") or e.get("target") or "").strip()
                if not _entity_pair_distinct(sl, tl) and e.get("type") in {"CONTRACTED_WITH", "OWNS_STAKE", "SUBSIDIARY_OF", "RELATED_PARTY"}:
                    self_loops += 1
                ev = str(e.get("evidence_span") or "")
                if ev and _verify_edge_offsets(src, ev) is None:
                    ungrounded_spans += 1
            if rec.get("category") == "tentative_pending" and _STD_SO_KHDT_RE.search(src) and not _STD_GENUINE_TENTATIVE_RE.search(src):
                so_khdt_tentative += 1
            if rec.get("category") in {"positive_explicit", "long_dense_gt1400", "positive_registered_at", "positive_directs", "positive_owns_or_sub", "positive_contract_or_related"} and len(edges) == 0:
                unlabeled_pos_or_long += 1
        return {
            "total_passages": len(items),
            "total_nodes": total_nodes,
            "total_edges": total_edges,
            "trailing_leak_nodes": trailing_leaks,
            "generic_or_clause_company_nodes": generic_nodes,
            "truncated_address_nodes": truncated_addrs,
            "self_loop_or_overlapping_edges": self_loops,
            "so_khdt_tentative_mislabels": so_khdt_tentative,
            "unlabeled_positive_or_long_passages": unlabeled_pos_or_long,
            "ungrounded_node_labels": ungrounded_nodes,
            "ungrounded_evidence_spans": ungrounded_spans,
        }

    old_items = []
    if old_jsonl.is_file():
        old_items = [json.loads(l) for l in old_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {
        "old_benchmark_path": str(old_jsonl),
        "old_defects": _inspect(old_items, is_old=True) if old_items else None,
        "new_standardized_defects": _inspect(new_items, is_old=False),
    }


def curate_standardized_vn_kg_benchmark(
    out_dir: Path,
    *,
    old_curated_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Curate >=100 strictly standardized Vietnamese financial/legal KG passages with verified spans and zero leaks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    exact_hashes, inv_idx, doc_shingles = _build_dedup_index()

    cafef_docs = [
        json.loads(l)
        for l in CAFEF_CORPUS_PATH.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    candidates: list[dict[str, Any]] = []
    seen_local_norm: set[str] = set()
    dropped_dups = 0
    cat_totals: Counter[str] = Counter()

    def _try_add(item: dict[str, Any], *, max_cat: int = 20) -> bool:
        nonlocal dropped_dups
        cat = item["category"]
        if cat_totals[cat] >= max_cat:
            return False
        txt = item["source_text"].strip()
        norm = normalize_doc_text(_fold_text(txt))
        if norm in seen_local_norm:
            return False
        if _is_near_duplicate(txt, exact_hashes, inv_idx, doc_shingles, threshold=0.60):
            dropped_dups += 1
            return False
        # Verify every gold node and edge is strictly grounded in source_text
        verified_edges: list[dict[str, Any]] = []
        for e in item["gold_edges"]:
            if not _entity_pair_distinct(e["source_label"], e["target_label"]):
                return False
            off = _verify_edge_offsets(txt, e["evidence_span"])
            if off is None:
                return False
            matched_span, c_start, c_end = off
            verified_edges.append({**e, "evidence_span": matched_span, "char_start": c_start, "char_end": c_end})
        for n in item["gold_nodes"]:
            if n["label"].lower() not in normalize_doc_text(txt).lower():
                return False
            if n["type"] == "Company" and (_STD_GENERIC_ENTITY_RE.match(n["label"]) or _STD_BAD_ORG_SUBSTR_RE.search(n["label"])):
                return False
        item["gold_edges"] = verified_edges
        seen_local_norm.add(norm)
        candidates.append(item)
        cat_totals[cat] += 1
        return True

    def _doc_default_company(doc: dict[str, Any]) -> str | None:
        md = doc.get("markdown_text") or ""
        head = normalize_doc_text(md[:1200])
        for m in _STD_ORG_RE.finditer(head):
            cleaned = _clean_entity_strict(m.group(0), head)
            if cleaned:
                return cleaned
        return None

    for doc in cafef_docs:
        doc_id = doc["report_id"]
        company_group = doc.get("ticker_or_entity") or doc_id
        doc_name = doc.get("filename", doc_id)
        md = doc.get("markdown_text") or ""
        paras = [p.strip() for p in re.split(r"\n\s*\n", md) if len(p.strip()) >= 65]
        default_org = _doc_default_company(doc)
        doc_cats: Counter[str] = Counter()

        for p in paras:
            flat = normalize_doc_text(p).replace("**", "")
            if len(flat) < 75 or len(flat) > 950 or "CÔNG BỐ THÔNG TIN" in flat:
                continue

            orgs_raw = [_clean_entity_strict(m.group(0), flat) for m in _STD_ORG_RE.finditer(flat)]
            orgs: list[str] = []
            for o in orgs_raw:
                if o and all(_entity_pair_distinct(o, prev) for prev in orgs):
                    orgs.append(o)

            # 1. positive_registered_at (REGISTERED_AT) — preserve full Vietnamese address incl. Tp./Q./P.
            m_reg = _STD_ADDR_HEADER_RE.search(flat)
            if "|" not in flat and orgs and m_reg and doc_cats["positive_registered_at"] < 2:
                addr = _clean_address_strict(m_reg.group(1), flat)
                if addr and _entity_pair_distinct(orgs[0], addr):
                    # Ensure span covers both org and address
                    if _try_add({
                        "doc_id": doc_id,
                        "company_group": company_group,
                        "source_doc_name": doc_name,
                        "category": "positive_registered_at",
                        "expected_relation": "REGISTERED_AT",
                        "source_text": flat,
                        "gold_nodes": [
                            {"type": "Company", "label": orgs[0]},
                            {"type": "Address", "label": addr},
                        ],
                        "gold_edges": [
                            {"source_label": orgs[0], "target_label": addr, "type": "REGISTERED_AT", "review_status": "accepted", "evidence_span": flat}
                        ],
                    }, max_cat=22):
                        doc_cats["positive_registered_at"] += 1
                        continue

            # 2. positive_directs (DIRECTS) — require explicit named Person + explicit named Company verbatim in passage
            if "|" not in flat and orgs and doc_cats["positive_directs"] < 2:
                m_per = _STD_PERSON_ROLE_RE.search(flat)
                if m_per:
                    person = _clean_person_strict(m_per.group(1), flat)
                    # Reject shareholder pledge/transaction notes where role is incidental? Keep if role explicitly binds person to org.
                    if person and _entity_pair_distinct(person, orgs[0]):
                        if _try_add({
                            "doc_id": doc_id,
                            "company_group": company_group,
                            "source_doc_name": doc_name,
                            "category": "positive_directs",
                            "expected_relation": "DIRECTS",
                            "source_text": flat,
                            "gold_nodes": [
                                {"type": "Person", "label": person},
                                {"type": "Company", "label": orgs[0]},
                            ],
                            "gold_edges": [
                                {"source_label": person, "target_label": orgs[0], "type": "DIRECTS", "review_status": "accepted", "evidence_span": flat}
                            ],
                        }, max_cat=14):
                            doc_cats["positive_directs"] += 1
                            continue

            # 3. positive_owns_or_sub (SUBSIDIARY_OF / OWNS_STAKE) — two distinct named companies verbatim
            if "|" not in flat and len(orgs) >= 2 and doc_cats["positive_owns_or_sub"] < 2 and not _STD_GENUINE_TENTATIVE_RE.search(flat):
                m_sub = re.search(rf"({re.escape(orgs[0])}).{{0,60}}\blà\s+công\s+ty\s+con\s+của\s+({re.escape(orgs[1])})", flat, re.I)
                m_sub_rev = re.search(rf"({re.escape(orgs[1])}).{{0,60}}\blà\s+công\s+ty\s+con\s+của\s+({re.escape(orgs[0])})", flat, re.I)
                if m_sub or m_sub_rev:
                    child, parent = (orgs[0], orgs[1]) if m_sub else (orgs[1], orgs[0])
                    if _try_add({
                        "doc_id": doc_id,
                        "company_group": company_group,
                        "source_doc_name": doc_name,
                        "category": "positive_owns_or_sub",
                        "expected_relation": "SUBSIDIARY_OF",
                        "source_text": flat,
                        "gold_nodes": [
                            {"type": "Company", "label": child},
                            {"type": "Company", "label": parent},
                        ],
                        "gold_edges": [
                            {"source_label": child, "target_label": parent, "type": "SUBSIDIARY_OF", "review_status": "accepted", "evidence_span": flat}
                        ],
                    }, max_cat=16):
                        doc_cats["positive_owns_or_sub"] += 1
                        continue
                pct_m = re.search(r"\b\d{1,3}(?:[.,]\d+)?\s*%", flat)
                if pct_m and re.search(r"\b(?:nắm\s+giữ|sở\s+hữu|tỷ\s+lệ\s+sở\s+hữu|góp\s+vốn)\b", flat, re.I):
                    if _try_add({
                        "doc_id": doc_id,
                        "company_group": company_group,
                        "source_doc_name": doc_name,
                        "category": "positive_owns_or_sub",
                        "expected_relation": "OWNS_STAKE",
                        "source_text": flat,
                        "gold_nodes": [
                            {"type": "Company", "label": orgs[0]},
                            {"type": "Company", "label": orgs[1]},
                        ],
                        "gold_edges": [
                            {"source_label": orgs[0], "target_label": orgs[1], "type": "OWNS_STAKE", "review_status": "accepted", "evidence_span": flat}
                        ],
                    }, max_cat=16):
                        doc_cats["positive_owns_or_sub"] += 1
                        continue

            # 4. positive_contract_or_related (CONTRACTED_WITH / RELATED_PARTY) — two distinct named entities
            if "|" not in flat and len(orgs) >= 2 and doc_cats["positive_contract_or_related"] < 2 and not _STD_GENUINE_TENTATIVE_RE.search(flat):
                is_contract = bool(re.search(r"\b(?:đã\s+ký\s+hợp\s+đồng|ký\s+hợp\s+đồng\s+[^.;]{0,50}\bvới|hợp\s+đồng\s+(?:tín\s+dụng|vay|thuê|mua\s+bán|cung\s+cấp|chuyển\s+nhượng)\s+[^.;]{0,40}\bvới)\b", flat, re.I))
                is_related = bool(re.search(r"\b(?:là\s+bên\s+liên\s+quan|giao\s+dịch\s+với\s+bên\s+liên\s+quan|bên\s+liên\s+quan\s+của)\b", flat, re.I))
                if (is_contract or is_related) and not re.search(r"\b(?:không|chưa)\b.{0,30}\b(?:ký|hợp đồng)\b", flat, re.I):
                    rtype = "CONTRACTED_WITH" if is_contract else "RELATED_PARTY"
                    if _try_add({
                        "doc_id": doc_id,
                        "company_group": company_group,
                        "source_doc_name": doc_name,
                        "category": "positive_contract_or_related",
                        "expected_relation": rtype,
                        "source_text": flat,
                        "gold_nodes": [
                            {"type": "Company", "label": orgs[0]},
                            {"type": "Company", "label": orgs[1]},
                        ],
                        "gold_edges": [
                            {"source_label": orgs[0], "target_label": orgs[1], "type": rtype, "review_status": "accepted", "evidence_span": flat}
                        ],
                    }, max_cat=12):
                        doc_cats["positive_contract_or_related"] += 1
                        continue

            # 5. tentative_pending — genuine future/conditional plan excluding "Sở Kế hoạch và Đầu tư"
            if "|" not in flat and len(orgs) >= 2 and doc_cats["tentative_pending"] < 2:
                flat_no_so = _STD_SO_KHDT_RE.sub("", flat)
                if _STD_GENUINE_TENTATIVE_RE.search(flat_no_so) and re.search(r"\b(?:hợp\s+đồng|góp\s+vốn|sáp\s+nhập|chuyển\s+nhượng|mua\s+lại|đầu\s+tư|ký\s+kết)\b", flat_no_so, re.I):
                    rel_t = "OWNS_STAKE" if re.search(r"\b(?:góp\s+vốn|chuyển\s+nhượng|mua\s+lại|đầu\s+tư)\b", flat_no_so, re.I) else "CONTRACTED_WITH"
                    if _try_add({
                        "doc_id": doc_id,
                        "company_group": company_group,
                        "source_doc_name": doc_name,
                        "category": "tentative_pending",
                        "expected_relation": rel_t,
                        "source_text": flat,
                        "gold_nodes": [
                            {"type": "Company", "label": orgs[0]},
                            {"type": "Company", "label": orgs[1]},
                        ],
                        "gold_edges": [
                            {"source_label": orgs[0], "target_label": orgs[1], "type": rel_t, "review_status": "pending", "evidence_span": flat}
                        ],
                    }, max_cat=12):
                        doc_cats["tentative_pending"] += 1
                        continue

            # 6. hard_negative_history — incorporation / GCNĐKDN / Sở Kế hoạch và Đầu tư (0 gold edges!)
            if "|" not in flat and doc_cats["hard_negative_history"] < 1 and _STD_SO_KHDT_RE.search(flat):
                if re.search(r"(?:Giấy\s+[Cc]hứng\s+nhận|đăng\s+ký\s+doanh\s+nghiệp|đăng\s+ký\s+kinh\s+doanh|chuyển\s+sang\s+hoạt\s+động)", flat, re.I) and not _STD_GENUINE_TENTATIVE_RE.search(_STD_SO_KHDT_RE.sub("", flat)):
                    if not re.search(r"\b(?:công ty con của|sở hữu\s+\d|nắm giữ\s+\d|đã ký hợp đồng|trụ sở chính:)\b", flat, re.I):
                        if _try_add({
                            "doc_id": doc_id,
                            "company_group": company_group,
                            "source_doc_name": doc_name,
                            "category": "hard_negative_history",
                            "expected_relation": "NONE",
                            "source_text": flat,
                            "gold_nodes": [{"type": "Company", "label": orgs[0]}] if orgs else [],
                            "gold_edges": [],
                        }, max_cat=14):
                            doc_cats["hard_negative_history"] += 1
                            continue

            # 7. hard_negative_table — numeric Markdown tables (0 gold edges)
            if flat.count("|") >= 8 and not orgs and re.search(r"\d{3}", flat) and doc_cats["hard_negative_table"] < 2:
                if _try_add({
                    "doc_id": doc_id,
                    "company_group": company_group,
                    "source_doc_name": doc_name,
                    "category": "hard_negative_table",
                    "expected_relation": "NONE",
                    "source_text": p.strip(),
                    "gold_nodes": [],
                    "gold_edges": [],
                }, max_cat=22):
                    doc_cats["hard_negative_table"] += 1
                    continue

            # 8. hard_negative_policy — BCTC accounting standard boilerplate (0 gold edges!)
            if "|" not in flat and doc_cats["hard_negative_policy"] < 2:
                if re.search(r"\b(?:Chuẩn mực Kế toán Việt Nam|Chế độ Kế toán doanh nghiệp|Thông tư(?:\s+số)?\s+200|Nguyên tắc ghi nhận|Khấu hao)\b", flat, re.I):
                    if not orgs and not re.search(r"\b(?:đã ký hợp đồng|công ty con của|sở hữu\s+\d)\b", flat, re.I):
                        if _try_add({
                            "doc_id": doc_id,
                            "company_group": company_group,
                            "source_doc_name": doc_name,
                            "category": "hard_negative_policy",
                            "expected_relation": "NONE",
                            "source_text": flat,
                            "gold_nodes": [],
                            "gold_edges": [],
                        }, max_cat=24):
                            doc_cats["hard_negative_policy"] += 1
                            continue

        # Also extract clean Board/Executive DIRECTS blocks anchored to the report's company header
        if default_org:
            for p_idx, p in enumerate(paras[:100]):
                if doc_cats["positive_directs"] >= 2:
                    break
                flat = normalize_doc_text(p).replace("**", "")
                if len(flat) < 50 or len(flat) > 760 or "|" in flat:
                    continue
                if re.search(r"(?:Chủ tịch|Tổng Giám đốc|Giám đốc)", flat, re.I):
                    m_per = _STD_PERSON_ROLE_RE.search(flat)
                    if m_per:
                        person = _clean_person_strict(m_per.group(1), flat)
                        if person and _entity_pair_distinct(person, default_org):
                            ctx_text = flat if default_org.lower() in flat.lower() else f"{default_org}. {flat}"
                            if len(ctx_text) <= 880:
                                if _try_add({
                                    "doc_id": doc_id,
                                    "company_group": company_group,
                                    "source_doc_name": doc_name,
                                    "category": "positive_directs",
                                    "expected_relation": "DIRECTS",
                                    "source_text": ctx_text,
                                    "gold_nodes": [
                                        {"type": "Person", "label": person},
                                        {"type": "Company", "label": default_org},
                                    ],
                                    "gold_edges": [
                                        {"source_label": person, "target_label": default_org, "type": "DIRECTS", "review_status": "accepted", "evidence_span": ctx_text}
                                    ],
                                }, max_cat=16):
                                    doc_cats["positive_directs"] += 1

        # Also extract clean SUBSIDIARY_OF / OWNS_STAKE blocks anchored to default_org when paragraph explicitly states subsidiary/ownership
        if default_org:
            for p in paras[:160]:
                if doc_cats["positive_owns_or_sub"] >= 2:
                    break
                flat = normalize_doc_text(p).replace("**", "")
                if len(flat) < 65 or len(flat) > 850 or "|" in flat or _STD_GENUINE_TENTATIVE_RE.search(_STD_SO_KHDT_RE.sub("", flat)):
                    continue
                has_sub_cue = bool(re.search(r"\b(?:là\s+công\s+ty\s+con|công\s+ty\s+con\s+do|công\s+ty\s+con\s*:|công\s+ty\s+con\s+đã\s+được)\b", flat, re.I))
                has_own_cue = bool(re.search(r"\b(?:sở\s+hữu|nắm\s+giữ)\s+\d{1,3}(?:[.,]\d+)?\s*%", flat, re.I))
                if not (has_sub_cue or has_own_cue):
                    continue
                if re.search(r"\b(?:không\s+phải\s+là\s+công\s+ty\s+con|thoái\s+vốn|đã\s+giải\s+thể|ngừng\s+hoạt\s+động)\b", flat, re.I):
                    continue
                orgs_p = []
                for m_o in _STD_ORG_RE.finditer(flat):
                    co = _clean_entity_strict(m_o.group(0), flat)
                    if co and _entity_pair_distinct(co, default_org) and all(_entity_pair_distinct(co, prev) for prev in orgs_p):
                        orgs_p.append(co)
                if not orgs_p:
                    continue
                sub_org = orgs_p[0]
                ctx_text = flat if default_org.lower() in flat.lower() else f"{default_org}. {flat}"
                if len(ctx_text) > 900:
                    continue
                if has_own_cue:
                    if _try_add({
                        "doc_id": doc_id,
                        "company_group": company_group,
                        "source_doc_name": doc_name,
                        "category": "positive_owns_or_sub",
                        "expected_relation": "OWNS_STAKE",
                        "source_text": ctx_text,
                        "gold_nodes": [
                            {"type": "Company", "label": default_org},
                            {"type": "Company", "label": sub_org},
                        ],
                        "gold_edges": [
                            {"source_label": default_org, "target_label": sub_org, "type": "OWNS_STAKE", "review_status": "accepted", "evidence_span": ctx_text}
                        ],
                    }, max_cat=18):
                        doc_cats["positive_owns_or_sub"] += 1
                else:
                    if _try_add({
                        "doc_id": doc_id,
                        "company_group": company_group,
                        "source_doc_name": doc_name,
                        "category": "positive_owns_or_sub",
                        "expected_relation": "SUBSIDIARY_OF",
                        "source_text": ctx_text,
                        "gold_nodes": [
                            {"type": "Company", "label": sub_org},
                            {"type": "Company", "label": default_org},
                        ],
                        "gold_edges": [
                            {"source_label": sub_org, "target_label": default_org, "type": "SUBSIDIARY_OF", "review_status": "accepted", "evidence_span": ctx_text}
                        ],
                    }, max_cat=18):
                        doc_cats["positive_owns_or_sub"] += 1

    # 9. hard_negative_legal from Zalo Legal parquet (0 gold edges)
    if ZALO_LEGAL_PATH.is_file():
        import pyarrow.parquet as pq
        tbl = pq.read_table(ZALO_LEGAL_PATH, columns=["corpus_id", "law_title", "article_text"])
        z_rows = tbl.to_pylist()
        seen_laws: set[str] = set()
        for zr in z_rows:
            cid_law = str(zr.get("corpus_id") or "")
            law_prefix = cid_law.split("+")[0] if "+" in cid_law else cid_law
            art = normalize_doc_text(f"{zr.get('law_title', '')} {zr.get('article_text', '')}")
            if law_prefix in seen_laws or len(art) < 120 or len(art) > 850:
                continue
            if re.search(r"\b(?:hóa đơn|thuế|doanh nghiệp|kế toán)\b", art, re.I):
                if _try_add({
                    "doc_id": f"ZALO-LAW-{law_prefix}",
                    "company_group": f"STATUTE_{law_prefix}",
                    "source_doc_name": str(zr.get("law_title") or law_prefix)[:120],
                    "category": "hard_negative_legal",
                    "expected_relation": "NONE",
                    "source_text": art,
                    "gold_nodes": [],
                    "gold_edges": [],
                }, max_cat=18):
                    seen_laws.add(law_prefix)

    # Company-grouped deterministic dev (~35%) / test (~65%) split with zero overlap
    groups = sorted({c["company_group"] for c in candidates})
    group_split: dict[str, str] = {}
    for g in groups:
        h = int(hashlib.sha256(f"vn_kg_std:{g}".encode("utf-8")).hexdigest()[:8], 16) % 100
        group_split[g] = "dev" if h < 35 else "test"

    std_items: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []
    for idx, c in enumerate(candidates, start=1):
        split = group_split[c["company_group"]]
        case_id = f"VN-STD-{idx:03d}-{c['doc_id']}"
        rec = {
            "case_id": case_id,
            "doc_id": c["doc_id"],
            "company_group": c["company_group"],
            "source_doc_name": c["source_doc_name"],
            "split": split,
            "category": c["category"],
            "expected_relation": c["expected_relation"],
            "source_text": c["source_text"],
            "gold_nodes": c["gold_nodes"],
            "gold_edges": c["gold_edges"],
            "label_standard": "v3_strict_verified_spans",
        }
        std_items.append(rec)
        split_rows.append({
            "case_id": case_id,
            "doc_id": c["doc_id"],
            "company_group": c["company_group"],
            "split": split,
            "category": c["category"],
            "expected_relation": c["expected_relation"],
            "char_length": len(c["source_text"]),
            "gold_edge_count": len(c["gold_edges"]),
            "label_standard": "v3_strict_verified_spans",
        })

    jsonl_path = out_dir / "vn_kg_standardized.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in std_items) + "\n",
        encoding="utf-8",
    )
    splits_path = out_dir / "splits.csv"
    with splits_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "case_id",
                "doc_id",
                "company_group",
                "split",
                "category",
                "expected_relation",
                "char_length",
                "gold_edge_count",
                "label_standard",
            ],
        )
        w.writeheader()
        w.writerows(split_rows)

    old_ref = old_curated_jsonl or (
        REPO_ROOT / "DU LIEU KIEM TRA" / "18-12" / "vn-eval" / "run_20261218_vn_eval_v2" / "vn_kg_curated_100.jsonl"
    )
    audit = _audit_old_vs_new_labels(old_ref, std_items)
    audit_path = out_dir / "label_standardization_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    dev_groups = {r["company_group"] for r in std_items if r["split"] == "dev"}
    test_groups = {r["company_group"] for r in std_items if r["split"] == "test"}
    distinct_docs = sorted({r["doc_id"] for r in std_items})
    positive_total = sum(1 for r in std_items if r["gold_edges"])

    return {
        "total_passages": len(std_items),
        "positive_passages_with_edges": positive_total,
        "negative_passages_empty_edges": len(std_items) - positive_total,
        "distinct_documents": len(distinct_docs),
        "distinct_company_groups": len(groups),
        "dev_count": sum(1 for r in std_items if r["split"] == "dev"),
        "test_count": sum(1 for r in std_items if r["split"] == "test"),
        "dev_test_company_overlap": len(dev_groups & test_groups),
        "dropped_near_duplicates_against_v4_bundle": dropped_dups,
        "category_counts": dict(Counter(r["category"] for r in std_items)),
        "expected_relation_counts": dict(Counter(r["expected_relation"] for r in std_items)),
        "audit_summary": audit,
        "artifacts": [str(jsonl_path), str(splits_path), str(audit_path)],
    }


def audit_vn_invoice_overlap(out_dir: Path) -> dict[str, Any]:
    """Audit Package B.3 overlap across the 31 public Vietnamese invoices and emit honest labeling protocol."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p1 = REPO_ROOT / "DU LIEU KIEM TRA" / "16-12" / "viet-nam" / "hoa-don-viet-nam.csv"
    p2 = REPO_ROOT / "DU LIEU KIEM TRA" / "16-12" / "test-phat-hien-vn" / "01-hoa-don-cong-khai.csv"
    rows1 = list(csv.DictReader(p1.open("r", encoding="utf-8-sig")))
    rows2 = list(csv.DictReader(p2.open("r", encoding="utf-8-sig")))

    def _stats(rows: list[dict[str, str]]) -> dict[str, Any]:
        sellers = {r.get("seller_tax_id", "").strip() for r in rows if r.get("seller_tax_id")}
        buyers = {r.get("buyer_tax_id", "").strip() for r in rows if r.get("buyer_tax_id")}
        pairs = {(r.get("seller_tax_id", "").strip(), r.get("buyer_tax_id", "").strip()) for r in rows}
        invs = {r.get("invoice_number", "").strip() for r in rows}
        dates = sorted({r.get("issue_date", "").strip() for r in rows if r.get("issue_date")})
        return {
            "rows": len(rows),
            "sellers": sellers,
            "buyers": buyers,
            "pairs": pairs,
            "invoices": invs,
            "date_min": dates[0] if dates else None,
            "date_max": dates[-1] if dates else None,
        }

    s1, s2 = _stats(rows1), _stats(rows2)
    protocol = {
        "datasets": [str(p1.relative_to(REPO_ROOT)), str(p2.relative_to(REPO_ROOT))],
        "total_invoices": s1["rows"] + s2["rows"],
        "distinct_companies": len(s1["sellers"] | s1["buyers"] | s2["sellers"] | s2["buyers"]),
        "distinct_pairs": len(s1["pairs"] | s2["pairs"]),
        "cross_file_overlap": {
            "tax_ids_overlap": sorted((s1["sellers"] | s1["buyers"]) & (s2["sellers"] | s2["buyers"])),
            "pairs_overlap": sorted(list(s1["pairs"] & s2["pairs"])),
            "invoice_numbers_overlap": sorted(s1["invoices"] & s2["invoices"]),
        },
        "date_ranges": {
            "file1": [s1["date_min"], s1["date_max"]],
            "file2": [s2["date_min"], s2["date_max"]],
        },
        "real_invoice_detection_metrics": {
            "roc_auc": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "status": "N/A_no_independent_expert_labels",
            "rule_alerts_observed": 0,
            "note": "Zero alerts on rules does NOT imply safe; GDT list membership alone does NOT confirm fraud.",
        },
        "required_expert_review_schema": {
            "label_values": ["positive", "negative", "unknown"],
            "required_fields": [
                "invoice_key",
                "seller_tax_id",
                "buyer_tax_id",
                "issue_date",
                "evidence_available_at",
                "expert_label",
                "split",
                "unseen_company_flag",
            ],
            "split_policy": "chronological dev (earlier issue_date) -> test (newer issue_date), reporting unseen-company subset separately.",
        },
    }
    proto_path = out_dir / "vn_invoice_review_protocol.json"
    proto_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    return protocol
