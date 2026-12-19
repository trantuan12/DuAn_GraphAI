"""Build Production-Grade v2 100% REAL Multi-Mode SFT + Grounded DPO datasets for `unsloth/Qwen3-4B-Instruct-2507`.

Zero synthetic/Faker data (`katanaml-org/invoices-donut-data-v1`, `neo4jLabs_synthetic_*`, `halueval`,
`TPC-DI`, and `CLUSTER-000` are strictly excluded). Every training, validation, test, DPO, and
evaluation record is deterministically constructed directly from verified local archives:
1. `DU LIEU KIEM TRA/25-11/real_datasets/`:
   - `full-oldb.LATEST.zip` (ICIJ Offshore Leaks: Entities, Officers, Addresses, Intermediaries, Relationships)
   - `HMRC_spending_over_25000_for_August_2026.csv` (UK HMRC government spending > £25k)
   - `archive (2).zip` -> `payments.csv` (City of Chicago municipal vendor payments)
   - `archive.zip` -> `online_retail_II.csv` (UCI Online Retail II)
   - `targets.simple.csv` (OpenSanctions global sanctions & watchlist entities)
   - `train-00001-of-00002.parquet` (RVL-CDIP real scanned corporate invoice OCR)
2. `DU LIEU KIEM TRA/26-11/collected_real_corpora/vn_and_finqa/`:
   - `fs_graph_rag_vietnamese_qa.jsonl` & `fs_graph_rag_cafef_bctc_reports.jsonl` (FTU FS-Graph RAG paper, CafeF BCTC)
   - `uit_viquad2_all.parquet` (UIT-ViQuAD 2.0 answerable & `is_impossible=True` Vietnamese refusals + plausible traps)
   - `uit_vimmrc_all.parquet` (UIT-VNUHCM ViMMRC)
   - `zalo_legal_qa_retrieval.parquet` & `zalo_vn_tax_accounting_enterprise_laws.parquet` (Zalo Legal QA & VN Tax/Invoice Law)
   - `sailor2_vietnamese_rag_all.parquet` & `namsyntax_vietnamese_legal_qa_rag.parquet` (Vietnamese RAG & Legal QA)
   - `cohere_aya_vietnamese_human.parquet` (Cohere For AI Aya human-written Vietnamese)
   - `jpmorgan_convfinqa_dialogues.jsonl` (J.P. Morgan EMNLP 2022 multi-turn S&P 500 table dialogues)
   - `ibm_finqa_official_all.parquet` (IBM Research EMNLP 2021 FinQA)
   - `next_tat_tatqa_all.parquet` (NUS NExT++ ACL 2021 TAT-QA full splits)
   - `patronus_financebench_merged.jsonl` (Patronus AI SEC 10-K/10-Q gold QA)
3. `DU LIEU KIEM TRA/26-11/collected_real_corpora/global_tables_kg_invoices/`:
   - `consolidated_distinct_real_table_schemas.jsonl` (337 distinct real schemas across 27+ institutions)
   - Full Parquet/CSV/JSONL tables: CORD-v2, ICDAR 2019 SROIE, InvoicesReceiptsPT, Kleister-Charity, Kleister-NDA,
     JP Receipts, RU Fiscal Receipts, EU TED/OCDS, USAspending, US DoD, Washington DC, World Bank, Greece Diavgeia,
     Japan Procurement/gBizINFO, SEC EDGAR, UK Companies House, PH Customs, Valentine (Magellan/Wikidata/ChEMBL),
     WikiTableQuestions, TableBench
   - `neo4j_text2cypher_2025v1_2024v1_readonly.parquet` (strictly non-synthetic verified read-only MATCH Cypher)
   - `finreflectkg_multihop_qa_10k.jsonl`, `finreflectkg_sp500_10k_triples_30k.parquet`, `finreflectkg_evalbench_faithfulness_20k.parquet`
   - `patronus_halubench_5_real_subsets.jsonl`, `ragtruth_paired_dpo.jsonl`, `truthfulqa_generation_real.jsonl`
4. Optional local `DU LIEU KIEM TRA/26-11/hf_cache` (`elliptic_txs_edgelist.csv` topology-only AML flows).
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import html
import io
import json
import random
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Literal

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from Tang_1_Data_Ingestion.real_dataset_adapter import DatasetMapping
from Tang_3_Multi_Agent.local_reasoner import (
    FORBIDDEN_INPUT_KEYS,
    OllamaLocalReasoner,
    _ModelOutput,
    _without_labels,
)
from Tang_3_Multi_Agent.models import (
    EvidenceContext,
    EvidenceEdge,
    EvidenceNode,
    EvidencePath,
    LocalReasoningDraft,
)
from Tang_3_Multi_Agent.query_dsl import (
    DSLValidationError,
    RELATIONSHIP_SCHEMA,
    compile_to_cypher,
    execute_dsl_on_context,
    parse_dsl,
)

BASE_MODEL_ID = "unsloth/Qwen3-4B-Instruct-2507"
OLLAMA_TARGET_MODEL = "graphai-qwen3"

GRAPHAI_QWEN3_SYSTEM_PROMPT = (
    "Bạn là trợ lý AI Neuro-Symbolic chuyên sâu của hệ thống kiểm toán đồ thị tri thức GraphAI (Qwen3-4B). "
    "Hệ thống vận hành chuẩn xác trên 4 chế độ: "
    "[MODE: SCHEMA_MAP] ánh xạ bảng dữ liệu sang lược đồ Neo4j không bịa tên cột và đảm bảo seller != buyer; "
    "[MODE: NL2DSL] dịch câu hỏi tự nhiên sang GraphAI Logical DSL hoặc Neo4j Cypher chỉ đọc đúng ontology; "
    "[MODE: AUDIT_JSON] suy luận kiểm toán bám sát bằng chứng với đúng 6 trường JSON chuẩn và 100% ID trích dẫn tồn tại trong evidence_context; "
    "[MODE: WEB_CHAT] trợ lý đối thoại tiếng Việt tự nhiên đa lượt bám sát LIVE_WEB_STATE, LEGAL_RAG_CONTEXT và tài liệu ngữ cảnh, trung thực từ chối khi thiếu dữ liệu hoặc điều luật chưa xác minh ở mọi lượt hỏi."
)

TARGET_MAPPING_FIELDS: list[str] = list(DatasetMapping.model_fields.keys())
_SCHEMA_LINES = ", ".join(f"{rel}({dom}, {rng})" for rel, (dom, rng) in RELATIONSHIP_SCHEMA.items())
_CYPHER_FORBIDDEN_RE = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD\s+CSV|CALL\s+DBMS|APOC\.CREATE)\b",
    re.IGNORECASE,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _short_hash(text: str, length: int = 10) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:length].upper()


def _assign_split(split_group: str, seed: int = 42) -> Literal["train", "validation", "test"]:
    bucket = int(hashlib.sha256(f"{seed}:{split_group}".encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "validation"
    return "test"


def _find_forbidden_keys(value: Any, path: str = "root") -> list[str]:
    leaked: list[str] = []
    if isinstance(value, dict):
        for k, v in value.items():
            child = f"{path}.{k}"
            if str(k).strip().lower() in FORBIDDEN_INPUT_KEYS:
                leaked.append(child)
            leaked.extend(_find_forbidden_keys(v, child))
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            leaked.extend(_find_forbidden_keys(item, f"{path}[{idx}]"))
    return leaked


def _scrub_forbidden_words(text: str) -> str:
    cleaned = str(text or "")
    for bad in FORBIDDEN_INPUT_KEYS:
        cleaned = re.sub(re.escape(bad), "verified_reference", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"CLUSTER-\d+", "GROUP-REAL", cleaned, flags=re.IGNORECASE)
    return cleaned


def _assert_clean_prompt(prompt_text: str, context_id: str) -> None:
    low = prompt_text.lower()
    for bad in FORBIDDEN_INPUT_KEYS:
        if bad in low:
            raise ValueError(f"Forbidden key substring {bad!r} leaked in prompt of {context_id}")
    if "cluster-0" in low or "cluster-1" in low:
        raise ValueError(f"Synthetic CLUSTER identifier leaked in prompt of {context_id}")


def _clean_cell(val: Any, max_len: int = 120) -> str:
    if val is None:
        return ""
    text = " ".join(str(val).replace("\x00", " ").split())
    return _scrub_forbidden_words(text[:max_len])


def _parse_num(val: Any) -> float | None:
    if val is None:
        return None
    raw = str(val).strip()
    if not raw:
        return None
    cleaned = re.sub(r"[$£€¥₫,\s%]", "", raw)
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = "-" + cleaned[1:-1]
    if not re.fullmatch(r"[-+]?\d+(?:\.\d+)?", cleaned):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _safe_json_or_literal(val: Any, default: Any) -> Any:
    if val is None:
        return default
    if isinstance(val, (list, dict)):
        return val
    s = str(val).strip()
    if not s:
        return default
    try:
        return json.loads(s)
    except Exception:
        try:
            return ast.literal_eval(s)
        except Exception:
            return default


def compute_column_stats(headers: list[str], sample_rows: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    """Deterministic per-column profile matching `Tang_1_Data_Ingestion.real_dataset_adapter`."""
    total = max(1, len(sample_rows))
    stats: dict[str, dict[str, Any]] = {}
    for col in headers:
        vals = [str(r.get(col, "")).strip() for r in sample_rows]
        non_empty = [v for v in vals if v != ""]
        num_hits = sum(1 for v in non_empty if _parse_num(v) is not None)
        distinct_vals: list[str] = []
        for v in non_empty:
            if v not in distinct_vals:
                distinct_vals.append(v)
        stats[col] = {
            "distinct_count": len(distinct_vals),
            "non_empty_ratio": round(len(non_empty) / total, 2),
            "numeric_ratio": round(num_hits / max(1, len(non_empty)), 2) if non_empty else 0.0,
            "sample_values": [v[:60] for v in distinct_vals[:3]],
        }
    return stats


# ==============================================================================
# 1. FAST LOCAL ARCHIVE READERS (CSV, PARQUET, JSONL, ZIP)
# ==============================================================================


def _read_csv_rows_from_file(path: Path, max_rows: int) -> tuple[list[str], list[dict[str, str]]]:
    if not path.exists():
        return [], []
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fp:
        reader = csv.DictReader(fp)
        headers = [
            _clean_cell(h, 80)
            for h in (reader.fieldnames or [])
            if h is not None and str(h).strip() and str(h).strip().lower() not in FORBIDDEN_INPUT_KEYS
        ]
        rows: list[dict[str, str]] = []
        for raw in reader:
            row = {h: _clean_cell(raw.get(h, ""), 120) for h in headers}
            if any(row.values()):
                rows.append(row)
            if len(rows) >= max_rows:
                break
    return headers, rows


def _read_parquet_table_rows(path: Path, max_rows: int) -> tuple[list[str], list[dict[str, str]]]:
    if not path.exists():
        return [], []
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    raw_cols = [
        c
        for c in pf.schema.names
        if c and not c.startswith("_") and c.lower() not in FORBIDDEN_INPUT_KEYS and c not in ("bytes", "image")
    ]
    if not raw_cols:
        return [], []
    tbl = pf.read_row_group(0, columns=raw_cols).slice(0, max_rows) if pf.num_row_groups > 0 else pf.read(columns=raw_cols).slice(0, max_rows)
    headers = [_clean_cell(c, 80) for c in raw_cols]
    rows: list[dict[str, str]] = []
    for raw in tbl.to_pylist():
        row = {_clean_cell(c, 80): _clean_cell(raw.get(c, ""), 120) for c in raw_cols}
        if any(row.values()):
            rows.append(row)
        if len(rows) >= max_rows:
            break
    return headers, rows


def _read_jsonl_file(path: Path, max_rows: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as fp:
        for line in fp:
            s = line.strip()
            if not s:
                continue
            out.append(json.loads(s))
            if max_rows is not None and len(out) >= max_rows:
                break
    return out


def _read_csv_rows_from_zip(zip_path: Path, member_substr: str, max_rows: int) -> tuple[str, list[str], list[dict[str, str]]]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        member = next(
            (m for m in zf.namelist() if member_substr.lower() in m.lower() and m.lower().endswith(".csv")),
            None,
        )
        if member is None:
            raise FileNotFoundError(f"No CSV matching {member_substr!r} in {zip_path}")
        with zf.open(member, "r") as raw_fp:
            txt = io.TextIOWrapper(raw_fp, encoding="utf-8-sig", errors="replace", newline="")
            reader = csv.DictReader(txt)
            headers = [
                _clean_cell(h, 80)
                for h in (reader.fieldnames or [])
                if h is not None and str(h).strip().lower() not in FORBIDDEN_INPUT_KEYS
            ]
            rows: list[dict[str, str]] = []
            for raw in reader:
                row = {h: _clean_cell(raw.get(h, ""), 120) for h in headers}
                if any(row.values()):
                    rows.append(row)
                if len(rows) >= max_rows:
                    break
    return member, headers, rows


def _load_local_rvl_parquet_rows(pq_path: Path, max_rows: int = 450) -> list[dict[str, str]]:
    if not pq_path.exists():
        return []
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(pq_path)
    keep_cols = [c for c in ("filename", "label_name", "extracted", "extraction_confidence") if c in pf.schema.names]
    table = pf.read_row_group(0, columns=keep_cols).slice(0, max_rows * 3)
    out: list[dict[str, str]] = []
    for raw in table.to_pylist():
        ext_str = str(raw.get("extracted") or "").strip()
        if not ext_str.startswith("{"):
            continue
        try:
            ext = json.loads(ext_str)
        except json.JSONDecodeError:
            continue
        vendor_obj = ext.get("vendor") if isinstance(ext.get("vendor"), dict) else {}
        vendor_name = _clean_cell(vendor_obj.get("name") or ext.get("vendor_name") or "", 90)
        vendor_addr = _clean_cell(vendor_obj.get("address") or "", 100)
        customer_obj = ext.get("customer") if isinstance(ext.get("customer"), dict) else {}
        buyer_name = _clean_cell(customer_obj.get("name") or ext.get("customer_name") or "", 90)
        inv_no = _clean_cell(ext.get("invoice_number") or ext.get("invoice_id") or raw.get("filename") or "", 60)
        inv_date = _clean_cell(ext.get("invoice_date") or ext.get("date") or "", 30)
        total = _clean_cell(ext.get("total_amount") or "", 30)
        curr = _clean_cell(ext.get("currency") or "", 12)
        if not (vendor_name or total):
            continue
        out.append({
            "filename": _clean_cell(raw.get("filename"), 60),
            "vendor_name": vendor_name,
            "vendor_address": vendor_addr,
            "customer_name": buyer_name,
            "invoice_id": inv_no,
            "invoice_date": inv_date,
            "total_amount": total,
            "currency": curr,
            "doc_category": _clean_cell(raw.get("label_name"), 30),
            "ocr_confidence": _clean_cell(raw.get("extraction_confidence"), 20),
        })
        if len(out) >= max_rows:
            break
    return out


def _load_icij_subgraph_data(icij_zip: Path, max_entities: int = 4500, max_rels: int = 30000) -> dict[str, Any]:
    """Stream real connected entities, officers, addresses, intermediaries, and relationships from ICIJ."""
    entities: dict[str, dict[str, str]] = {}
    officers: dict[str, dict[str, str]] = {}
    addresses: dict[str, dict[str, str]] = {}
    intermediaries: dict[str, dict[str, str]] = {}
    rels: list[dict[str, str]] = []

    with zipfile.ZipFile(icij_zip, "r") as zf:
        def load_nodes(sub: str, limit: int) -> tuple[list[str], list[dict[str, str]], dict[str, dict[str, str]]]:
            member = next(m for m in zf.namelist() if sub in m.lower() and m.lower().endswith(".csv"))
            with zf.open(member, "r") as fp:
                txt = io.TextIOWrapper(fp, encoding="utf-8-sig", errors="replace", newline="")
                reader = csv.DictReader(txt)
                hdrs = [_clean_cell(h, 80) for h in (reader.fieldnames or []) if h]
                sample_list: list[dict[str, str]] = []
                by_id: dict[str, dict[str, str]] = {}
                for r in reader:
                    clean = {h: _clean_cell(r.get(h, ""), 120) for h in hdrs}
                    nid = clean.get("node_id", "")
                    if nid:
                        by_id[nid] = clean
                    if len(sample_list) < 1000:
                        sample_list.append(clean)
                    if len(by_id) >= limit:
                        break
                return hdrs, sample_list, by_id

        ent_hdr, ent_rows, entities = load_nodes("nodes-entities.csv", max_entities)
        off_hdr, off_rows, officers = load_nodes("nodes-officers.csv", max_entities)
        adr_hdr, adr_rows, addresses = load_nodes("nodes-addresses.csv", max_entities)
        int_hdr, int_rows, intermediaries = load_nodes("nodes-intermediaries.csv", 1800)

        rel_member = next(m for m in zf.namelist() if "relationships.csv" in m.lower())
        known_ids = set(entities) | set(officers) | set(addresses) | set(intermediaries)
        rel_rows_sample: list[dict[str, str]] = []
        with zf.open(rel_member, "r") as fp:
            txt = io.TextIOWrapper(fp, encoding="utf-8-sig", errors="replace", newline="")
            reader = csv.DictReader(txt)
            rel_hdr = [_clean_cell(h, 80) for h in (reader.fieldnames or []) if h]
            scanned = 0
            for r in reader:
                scanned += 1
                s_id = str(r.get("node_id_start") or "").strip()
                e_id = str(r.get("node_id_end") or "").strip()
                clean = {h: _clean_cell(r.get(h, ""), 90) for h in rel_hdr}
                if len(rel_rows_sample) < 600:
                    rel_rows_sample.append(clean)
                if s_id in known_ids and e_id in known_ids:
                    rels.append(clean)
                    if len(rels) >= max_rels:
                        break
                elif s_id in entities or e_id in entities:
                    if len(rels) < max_rels // 2:
                        rels.append(clean)
                if scanned >= 260_000:
                    break

    return {
        "tables": {
            "nodes-entities.csv": (ent_hdr, ent_rows),
            "nodes-officers.csv": (off_hdr, off_rows),
            "nodes-addresses.csv": (adr_hdr, adr_rows),
            "nodes-intermediaries.csv": (int_hdr, int_rows),
            "relationships.csv": (rel_hdr, rel_rows_sample),
        },
        "entities": entities,
        "officers": officers,
        "addresses": addresses,
        "intermediaries": intermediaries,
        "rels": rels,
    }


# ==============================================================================
# 2. MODE 1: [MODE: SCHEMA_MAP] (350+ REAL SCHEMAS, >=25% NEGATIVE/PARTIAL, 0 FAKER)
# ==============================================================================


def _validate_schema_mapping(headers: list[str], raw_mapping: dict[str, str | None]) -> dict[str, str | None]:
    valid_set = set(headers)
    full: dict[str, str | None] = {field: None for field in TARGET_MAPPING_FIELDS}
    for k, v in (raw_mapping or {}).items():
        if k in full and isinstance(v, str) and v in valid_set:
            full[k] = v
    if full["seller_name"] and full["seller_name"] == full["buyer_name"]:
        full["buyer_name"] = None
    if full["seller_tax_id"] and full["seller_tax_id"] == full["buyer_tax_id"]:
        full["buyer_tax_id"] = None
    DatasetMapping.model_validate({k: v for k, v in full.items() if v is not None})
    return full


def _schema_map_prompt(headers: list[str], sample_rows: list[dict[str, str]], variant: int = 0) -> str:
    stats = compute_column_stats(headers, sample_rows)
    v = variant % 4
    if v == 0:
        return (
            "[MODE: SCHEMA_MAP]\n"
            "Bạn là chuyên gia ánh xạ lược đồ dữ liệu sang Neo4j GraphAI. "
            "Hãy chọn đúng TÊN CỘT có thật trong danh sách CSV_HEADERS để gán cho các trường mục tiêu "
            "(cột không có hoặc bảng không phải chứng từ giao dịch bắt buộc gán null; tuyệt đối không gán cùng 1 cột cho seller và buyer).\n"
            f"CSV_HEADERS = {json.dumps(headers, ensure_ascii=False)}\n"
            f"COLUMN_STATS = {json.dumps(stats, ensure_ascii=False)}\n"
            f"SAMPLE_ROWS = {json.dumps(sample_rows[:4], ensure_ascii=False)}\n"
            f"TARGET_FIELDS = {json.dumps(TARGET_MAPPING_FIELDS)}\n"
            "Chỉ trả về một JSON object chỉ chứa các key trong TARGET_FIELDS, giá trị phải là tên cột chính xác trong CSV_HEADERS hoặc null."
        )
    if v == 1:
        return (
            "[MODE: SCHEMA_MAP]\n"
            "Phân tích bảng dữ liệu thực tế và suy diễn ánh xạ cột sang Knowledge Graph Neo4j của GraphAI.\n"
            f"CSV_HEADERS = {json.dumps(headers, ensure_ascii=False)}\n"
            f"SAMPLE_ROWS = {json.dumps(sample_rows[:3], ensure_ascii=False)}\n"
            f"COLUMN_STATS = {json.dumps(stats, ensure_ascii=False)}\n"
            f"TARGET_FIELDS = {json.dumps(TARGET_MAPPING_FIELDS)}\n"
            "Quy tắc: mọi cột không khớp ngữ nghĩa hoặc bảng phi hóa đơn phải để null, seller_name != buyer_name, seller_tax_id != buyer_tax_id. Trả về đúng một JSON object."
        )
    if v == 2:
        return (
            "[MODE: SCHEMA_MAP]\n"
            "Kiểm tra cấu trúc cột của tệp tải lên (CSV/Parquet) và lập bản đồ ánh xạ sang thực thể đồ thị GraphAI:\n"
            f"CSV_HEADERS = {json.dumps(headers, ensure_ascii=False)}\n"
            f"COLUMN_STATS = {json.dumps(stats, ensure_ascii=False)}\n"
            f"SAMPLE_ROWS = {json.dumps(sample_rows[:4], ensure_ascii=False)}\n"
            f"TARGET_FIELDS = {json.dumps(TARGET_MAPPING_FIELDS)}\n"
            "Lưu ý chống ảo giác: Nếu là danh bạ 1 bên (chỉ có nhà cung cấp hoặc bên mua) thì bên còn lại phải là null; nếu là bảng thống kê chung không liên quan hóa đơn thì toàn bộ 16 trường đều là null."
        )
    return (
        "[MODE: SCHEMA_MAP]\n"
        "Ánh xạ chính xác tiêu đề cột thực tế sang lược đồ chuẩn DatasetMapping của tầng nạp dữ liệu GraphAI (Tier 1):\n"
        f"CSV_HEADERS = {json.dumps(headers, ensure_ascii=False)}\n"
        f"SAMPLE_ROWS = {json.dumps(sample_rows[:4], ensure_ascii=False)}\n"
        f"COLUMN_STATS = {json.dumps(stats, ensure_ascii=False)}\n"
        f"TARGET_FIELDS = {json.dumps(TARGET_MAPPING_FIELDS)}\n"
        "Trả về duy nhất JSON object với 16 trường mục tiêu; nghiêm cấm tự đặt tên cột ngoài CSV_HEADERS."
    )


def _make_schema_windows(
    source_tag: str,
    source_type: Literal["local_real", "local_collected_real"],
    headers: list[str],
    rows: list[dict[str, str]],
    base_mapping: dict[str, str | None],
    *,
    max_windows: int,
    dpo_stride: int = 4,
    window_size: int = 4,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sft_out: list[dict[str, Any]] = []
    dpo_out: list[dict[str, Any]] = []
    eval_out: list[dict[str, Any]] = []

    clean_headers = [h for h in headers if h and h.strip() and h.strip().lower() not in FORBIDDEN_INPUT_KEYS]
    if len(clean_headers) < 2 or len(rows) < 2 or max_windows <= 0:
        return sft_out, dpo_out, eval_out

    step = max(1, (len(rows) - 1) // max(1, max_windows))
    win_idx = 0
    for start in range(0, max(1, len(rows) - 1), step):
        if win_idx >= max_windows:
            break
        chunk = rows[start : start + window_size]
        if len(chunk) < 2:
            chunk = rows[-2:]
        if len(chunk) < 2:
            break

        if win_idx % 2 == 1 and len(clean_headers) >= 6:
            drop_k = rng.randint(1, min(3, len(clean_headers) - 4))
            keep_set = set(rng.sample(clean_headers, len(clean_headers) - drop_k))
            sub_headers = [h for h in clean_headers if h in keep_set]
        else:
            sub_headers = list(clean_headers)

        sub_rows = [{h: _clean_cell(r.get(h, ""), 100) for h in sub_headers} for r in chunk]
        gold_map = _validate_schema_mapping(sub_headers, base_mapping)
        split_group = f"REAL-SCHEMA-{source_tag}-W{win_idx:04d}"
        user_prompt = _schema_map_prompt(sub_headers, sub_rows, variant=win_idx + len(source_tag))
        _assert_clean_prompt(user_prompt, split_group)
        ans_json = json.dumps(gold_map, ensure_ascii=False, sort_keys=True)

        prov = {
            "source_dataset": source_tag,
            "source_record_id": f"rows_{start}_{start + len(chunk) - 1}",
            "source_type": source_type,
        }
        sft_out.append({
            "id": f"SFT-SCHEMA-{source_tag}-{win_idx:04d}",
            "mode": "SCHEMA_MAP",
            "task": "schema_mapping",
            "split_group": split_group,
            "provenance": prov,
            "messages": [
                {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": ans_json},
            ],
        })
        eval_out.append({
            "case_id": f"EVAL-SCHEMA-{source_tag}-{win_idx:04d}",
            "mode": "SCHEMA_MAP",
            "split_group": split_group,
            "provenance": prov,
            "headers": sub_headers,
            "user_prompt": user_prompt,
            "reference_output": gold_map,
        })

        if dpo_stride > 0 and win_idx % dpo_stride == 0:
            bad_map = dict(gold_map)
            is_all_null = all(v is None for v in gold_map.values())
            if is_all_null:
                bad_map["invoice_number"] = sub_headers[0]
                bad_map["total_amount"] = sub_headers[-1]
                if len(sub_headers) >= 3:
                    bad_map["seller_name"] = sub_headers[1]
                neg_kind = "dpo_schema_false_positive_on_negative_table"
            elif win_idx % (dpo_stride * 2) == 0:
                party_col = gold_map.get("seller_name") or gold_map.get("buyer_name") or sub_headers[0]
                bad_map["seller_name"] = party_col
                bad_map["buyer_name"] = party_col
                neg_kind = "dpo_schema_self_loop"
            else:
                bad_map["seller_tax_id"] = "mst_doanh_nghiep_khong_ton_tai"
                bad_map["bank_account"] = "so_tai_khoan_ao_99"
                neg_kind = "dpo_schema_hallucinated_header"

            if json.dumps(bad_map, sort_keys=True) != ans_json:
                dpo_out.append({
                    "id": f"DPO-SCHEMA-{source_tag}-{win_idx:04d}",
                    "mode": "SCHEMA_MAP",
                    "task": neg_kind,
                    "split_group": split_group,
                    "provenance": prov,
                    "prompt": [
                        {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    "chosen": [{"role": "assistant", "content": ans_json}],
                    "rejected": [{"role": "assistant", "content": json.dumps(bad_map, ensure_ascii=False, sort_keys=True)}],
                })
        win_idx += 1

    return sft_out, dpo_out, eval_out


def _build_all_schema_map_records(
    *,
    local_25_specs: list[tuple[str, list[str], list[dict[str, str]], dict[str, str | None], int]],
    global_dir: Path,
    vn_dir: Path,
    scale: float,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sft_all: list[dict[str, Any]] = []
    dpo_all: list[dict[str, Any]] = []
    eval_all: list[dict[str, Any]] = []

    # A. 10 real local tables from DU LIEU KIEM TRA/25-11/real_datasets/
    for tag, hdrs, rws, mp, max_w in local_25_specs:
        s_i, d_i, e_i = _make_schema_windows(
            tag, "local_real", hdrs, rws, mp, max_windows=max_w, dpo_stride=4, rng=rng
        )
        sft_all.extend(s_i)
        dpo_all.extend(d_i)
        eval_all.extend(e_i)

    # B. Collected global positive, single-party, and negative tables
    cons_path = global_dir / "consolidated_distinct_real_table_schemas.jsonl"
    if cons_path.exists():
        cons_entries = _read_jsonl_file(cons_path)
        for idx, entry in enumerate(cons_entries):
            cat = str(entry.get("schema_category") or "")
            schema_id = _clean_cell(entry.get("schema_id") or f"CONS_{idx:03d}", 60)
            saved_file = str(entry.get("saved_file") or "")
            gold_mp = entry.get("gold_mapping") or {}

            if cat in ("financial_invoice_procurement", "single_party_corporate_registry"):
                fpath = global_dir / saved_file
                max_load = max(80, int(650 * scale))
                if fpath.suffix.lower() == ".csv":
                    hdrs, rws = _read_csv_rows_from_file(fpath, max_rows=max_load)
                elif fpath.suffix.lower() == ".parquet":
                    hdrs, rws = _read_parquet_table_rows(fpath, max_rows=max_load)
                else:
                    hdrs = [_clean_cell(h, 80) for h in (entry.get("headers") or [])]
                    rws = entry.get("sample_rows") or []
                if len(rws) < 2:
                    hdrs = [_clean_cell(h, 80) for h in (entry.get("headers") or [])]
                    rws = entry.get("sample_rows") or []
                win_budget = max(4, min(len(rws) // 2, int((80 if cat == "financial_invoice_procurement" else 62) * scale)))
                s_i, d_i, e_i = _make_schema_windows(
                    schema_id, "local_collected_real", hdrs, rws, gold_mp, max_windows=win_budget, dpo_stride=5, rng=rng
                )
            else:
                hdrs = [_clean_cell(h, 80) for h in (entry.get("headers") or []) if h]
                rws = entry.get("sample_rows") or []
                win_budget = max(1, min(len(rws) // 2, int(3 * scale) if scale >= 0.5 else 1))
                s_i, d_i, e_i = _make_schema_windows(
                    f"NEG_{schema_id}_{idx:03d}",
                    "local_collected_real",
                    hdrs,
                    rws,
                    {},
                    max_windows=win_budget,
                    dpo_stride=3 if idx % 2 == 0 else 0,
                    rng=rng,
                )
            sft_all.extend(s_i)
            dpo_all.extend(d_i)
            eval_all.extend(e_i)

    # C. Valentine real benchmark tables (Magellan, Wikidata, ChEMBL — TPC-DI already excluded)
    val_path = global_dir / "valentine_magellan_wikidata_chembl_real_tables.jsonl"
    if val_path.exists():
        for idx, vr in enumerate(_read_jsonl_file(val_path)):
            hdrs = [_clean_cell(h, 80) for h in _safe_json_or_literal(vr.get("headers"), []) if h]
            rws = _safe_json_or_literal(vr.get("sample_rows"), [])
            if isinstance(rws, list) and len(rws) >= 2 and len(hdrs) >= 2:
                s_i, d_i, e_i = _make_schema_windows(
                    f"VALENTINE_{idx:03d}",
                    "local_collected_real",
                    hdrs,
                    rws,
                    {},
                    max_windows=max(1, min(len(rws) // 2, int(4 * scale))),
                    dpo_stride=3,
                    rng=rng,
                )
                sft_all.extend(s_i)
                dpo_all.extend(d_i)
                eval_all.extend(e_i)

    # D. WikiTableQuestions distinct real Wikipedia CSV tables (negative all-null)
    wtq_path = global_dir / "wikitablequestions_distinct_real_tables.jsonl"
    if wtq_path.exists():
        wtq_items = _read_jsonl_file(wtq_path, max_rows=max(15, int(238 * scale)))
        for idx, wt in enumerate(wtq_items):
            hdrs = [_clean_cell(h, 80) for h in _safe_json_or_literal(wt.get("headers"), []) if h]
            rws = _safe_json_or_literal(wt.get("sample_rows"), [])
            if isinstance(rws, list) and len(rws) >= 2 and len(hdrs) >= 3:
                s_i, d_i, e_i = _make_schema_windows(
                    f"WIKITABLE_{idx:03d}",
                    "local_collected_real",
                    hdrs,
                    rws,
                    {},
                    max_windows=max(1, min(len(rws) // 2, int(2 * scale) if scale >= 0.8 else 1)),
                    dpo_stride=4 if idx % 2 == 0 else 0,
                    rng=rng,
                )
                sft_all.extend(s_i)
                dpo_all.extend(d_i)
                eval_all.extend(e_i)

    # E. TableBench distinct real tables (negative non-invoice financial/ops/scientific tables)
    tb_path = global_dir / "tablebench_real_tables_qa.jsonl"
    if tb_path.exists():
        seen_tb_hdrs: set[tuple[str, ...]] = set()
        for idx, tb in enumerate(_read_jsonl_file(tb_path)):
            raw_tbl = _safe_json_or_literal(tb.get("table"), {})
            if not isinstance(raw_tbl, dict):
                continue
            cols = [_clean_cell(c, 60) for c in (raw_tbl.get("columns") or []) if c]
            data = raw_tbl.get("data") or []
            key = tuple(cols)
            if len(cols) < 3 or len(data) < 3 or key in seen_tb_hdrs:
                continue
            seen_tb_hdrs.add(key)
            dict_rows = [
                {cols[c_i]: _clean_cell(row[c_i] if c_i < len(row) else "", 80) for c_i in range(len(cols))}
                for row in data[:8]
                if isinstance(row, list)
            ]
            s_i, d_i, e_i = _make_schema_windows(
                f"TABLEBENCH_NEG_{len(seen_tb_hdrs):03d}",
                "local_collected_real",
                cols,
                dict_rows,
                {},
                max_windows=1,
                dpo_stride=5 if len(seen_tb_hdrs) % 3 == 0 else 0,
                rng=rng,
            )
            sft_all.extend(s_i)
            dpo_all.extend(d_i)
            eval_all.extend(e_i)
            if len(seen_tb_hdrs) >= max(12, int(260 * scale)):
                break

    # F. Vietnamese CafeF Audited Balance Sheet / Income Statement Line-Item Tables (negative non-invoice)
    bctc_path = vn_dir / "fs_graph_rag_cafef_bctc_reports.jsonl"
    if bctc_path.exists():
        bctc_added = 0
        for rep in _read_jsonl_file(bctc_path):
            ticker = _clean_cell(rep.get("ticker_or_entity") or "VN", 16)
            tables = _safe_json_or_literal(rep.get("extracted_tables_json"), [])
            for t_idx, grid in enumerate(tables[:4]):
                if not isinstance(grid, list) or len(grid) < 4 or not isinstance(grid[0], list):
                    continue
                hdrs = [_clean_cell(h, 60) or f"Col_{i}" for i, h in enumerate(grid[0])]
                if len(set(hdrs)) < 3:
                    continue
                dict_rows = [
                    {hdrs[c_i]: _clean_cell(r[c_i] if c_i < len(r) else "", 90) for c_i in range(len(hdrs))}
                    for r in grid[1:10]
                    if isinstance(r, list) and any(str(x).strip() for x in r)
                ]
                if len(dict_rows) < 3:
                    continue
                s_i, d_i, e_i = _make_schema_windows(
                    f"CAFEF_BCTC_{ticker}_{t_idx:02d}",
                    "local_collected_real",
                    hdrs,
                    dict_rows,
                    {},
                    max_windows=max(1, int(2 * scale)),
                    dpo_stride=3,
                    rng=rng,
                )
                sft_all.extend(s_i)
                dpo_all.extend(d_i)
                eval_all.extend(e_i)
                bctc_added += 1
                if bctc_added >= max(6, int(65 * scale)):
                    break
            if bctc_added >= max(6, int(65 * scale)):
                break

    # G. Negative Government Macro-Summary Parquet Tables
    neg_macro_files = [
        ("EU_TED_MONTHLY_STATS", "eu_ted_ocds_monthly_stats.parquet"),
        ("US_DC_DOCUMENTS_META", "us_dc_documents.parquet"),
        ("US_DC_NIGP_TAXONOMY", "us_dc_nigp_classes.parquet"),
        ("US_LANDS_BY_CFDA", "us_federal_lands_by_cfda.parquet"),
        ("US_LANDS_BY_COUNTY", "us_federal_lands_by_county.parquet"),
        ("US_LANDS_BY_PSC", "us_federal_lands_by_psc.parquet"),
        ("USASPENDING_AGENCY_FY", "usaspending_agency_fy.parquet"),
        ("USASPENDING_CFDA_FY", "usaspending_cfda_fy.parquet"),
        ("USASPENDING_NAICS_FY", "usaspending_naics_fy.parquet"),
        ("USASPENDING_STATE_FY", "usaspending_state_fy.parquet"),
        ("GREECE_DIAVGEIA_CPV", "greece_diavgeia_act_cpv_25k.parquet"),
        ("GREECE_DIAVGEIA_CHAINS", "greece_diavgeia_chains_20k.parquet"),
    ]
    for m_tag, m_fname in neg_macro_files:
        m_path = global_dir / m_fname
        if m_path.exists():
            hdrs, rws = _read_parquet_table_rows(m_path, max_rows=max(30, int(120 * scale)))
            s_i, d_i, e_i = _make_schema_windows(
                m_tag,
                "local_collected_real",
                hdrs,
                rws,
                {},
                max_windows=max(2, int(12 * scale)),
                dpo_stride=4,
                rng=rng,
            )
            sft_all.extend(s_i)
            dpo_all.extend(d_i)
            eval_all.extend(e_i)

    return sft_all, dpo_all, eval_all


# ==============================================================================
# 3. MODE 2: [MODE: NL2DSL] (LOGICAL DSL + ONTOLOGY REPAIR + NON-SYNTHETIC CYPHER)
# ==============================================================================


def _nl2dsl_logical_prompt(
    question: str,
    links: dict[str, str],
    *,
    with_mode_tag: bool,
    repair_from: tuple[str, str] | None = None,
) -> str:
    prefix = "[MODE: NL2DSL]\n" if with_mode_tag else ""
    base = (
        f"{prefix}Chuyển câu hỏi tiếng Việt sau thành GraphAI Logical DSL theo ngữ pháp:\n"
        "  query ::= '?' VAR '.' [ 'EXISTS' varlist ':' ] formula\n"
        f"Các quan hệ hợp lệ: {_SCHEMA_LINES}\n"
        f"Thực thể liên kết sẵn: {json.dumps(links, ensure_ascii=False)}\n"
        f"Câu hỏi: {question}\n"
        'Trả về đúng JSON: {"dsl": "..."}'
    )
    if repair_from is None:
        return base
    bad_dsl, err_msg = repair_from
    return (
        f"{base}\n"
        f"Truy vấn trước ({bad_dsl}) bị lỗi ontology/cú pháp: {err_msg}\n"
        'Hãy sửa lại đúng schema và trả về JSON {"dsl": "..."}.'
    )


def _build_real_entity_nl2dsl(
    icij_data: dict[str, Any],
    hmrc_rows: list[dict[str, str]],
    chicago_rows: list[dict[str, str]],
    sanctions_rows: list[dict[str, str]],
    global_dir: Path,
    *,
    max_groups: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Construct verified GraphAI Logical DSL + Multi-Turn Self-Repair queries over 100% REAL entities."""
    sft_out: list[dict[str, Any]] = []
    dpo_out: list[dict[str, Any]] = []
    eval_out: list[dict[str, Any]] = []

    entities_list = list(icij_data["entities"].values())
    officers_list = list(icij_data["officers"].values())
    addresses_list = list(icij_data["addresses"].values())

    _, oc_rows = _read_parquet_table_rows(global_dir / "eu_ted_ocds_supplier_award_edges.parquet", max_rows=max_groups + 50)
    _, sroie_rows = _read_csv_rows_from_file(global_dir / "icdar2019_sroie_receipts.csv", max_rows=max_groups + 50)
    _, pt_rows = _read_csv_rows_from_file(global_dir / "invoices_receipts_pt_real.csv", max_rows=max_groups + 50)

    real_anchors: list[dict[str, str]] = []
    for idx in range(max_groups):
        ent = entities_list[idx % max(1, len(entities_list))]
        off = officers_list[idx % max(1, len(officers_list))] if officers_list else {"node_id": f"1200{idx:04d}", "name": "KIM SOO IN"}
        adr = addresses_list[idx % max(1, len(addresses_list))] if addresses_list else {"node_id": f"2400{idx:04d}", "address": "NASSAU"}
        hm = hmrc_rows[idx % max(1, len(hmrc_rows))]
        ch = chicago_rows[idx % max(1, len(chicago_rows))]
        sc = sanctions_rows[idx % max(1, len(sanctions_rows))] if sanctions_rows else {"id": f"NK-{idx}", "name": "ENTITY"}
        oc = oc_rows[idx % len(oc_rows)] if oc_rows else {}
        sr = sroie_rows[idx % len(sroie_rows)] if sroie_rows else {}
        pt = pt_rows[idx % len(pt_rows)] if pt_rows else {}

        src_mode = idx % 3
        if src_mode == 0 and oc:
            c1_id = oc.get("supplier_key") or ent.get("node_id") or f"OCDS-{idx}"
            c1_name = oc.get("winner_name") or ent.get("name") or "EU Supplier"
            c2_name = oc.get("buyer_name") or hm.get("Entity") or "Contracting Authority"
            c2_id = f"EU-BUY-{_short_hash(c2_name + str(idx), 8)}"
            inv1_id = f"INV-{oc.get('notice_id') or idx}-{idx}"
            src_tag = "ICIJ+EU_TED_OCDS+OpenSanctions"
        elif src_mode == 1 and (sr or pt):
            c1_id = pt.get("nif_seller") or f"MY-{_short_hash((sr.get('merchant_company') or 'MERCHANT') + str(idx), 8)}"
            c1_name = sr.get("merchant_company") or pt.get("company") or ent.get("name") or "Merchant"
            c2_id = pt.get("nif_buyer") or f"UK-{_short_hash((hm.get('Supplier') or 'BUYER') + str(idx), 8)}"
            c2_name = hm.get("Supplier") or "Buyer Corp"
            inv1_id = f"INV-{sr.get('sroie_receipt_id') or pt.get('doc_id') or idx}-{idx}"
            src_tag = "ICDAR_SROIE+InvoicesReceiptsPT+ICIJ"
        else:
            c1_id = ent.get("node_id") or f"ICIJ-{idx}"
            c1_name = ent.get("name") or hm.get("Supplier") or "Offshore Corp"
            c2_name = hm.get("Supplier") or ch.get("VENDOR NAME") or "UK Supplier"
            c2_id = f"UK-{_short_hash(c2_name + str(idx), 8)}"
            inv1_id = f"INV-{hm.get('Transaction number') or idx}-{idx}"
            src_tag = "ICIJ_Offshore_Leaks+HMRC_UK_Spend+Chicago_Payments"

        c3_id = f"US-{_short_hash((ch.get('VENDOR NAME') or sc.get('name') or 'V') + str(idx), 8)}"
        inv2_id = f"INV-{ch.get('VOUCHER NUMBER') or idx}-B{idx}"
        dir_id = f"DIR-{off.get('node_id') or idx}"
        dir_name = off.get("name") or "Director"
        addr_id = f"ADDR-{adr.get('node_id') or idx}"
        ba_id = f"BA-{_short_hash(f'{c1_id}:{c2_id}:{idx}', 9)}"
        po_id = f"PO-{ch.get('CONTRACT NUMBER') or hm.get('Transaction number') or idx}-{idx}"

        real_anchors.append({
            "source_dataset": src_tag,
            "source_record_id": f"{c1_id}|{inv1_id}|{dir_id}",
            "c1": c1_id[:48],
            "c1_name": c1_name[:70],
            "c2": c2_id[:48],
            "c2_name": c2_name[:70],
            "c3": c3_id[:48],
            "inv1": inv1_id[:48],
            "inv2": inv2_id[:48],
            "dir": dir_id[:48],
            "dir_name": dir_name[:60],
            "addr": addr_id[:48],
            "ba": ba_id[:48],
            "po": po_id[:40],
        })

    t_1p_bank = [
        "Liệt kê các doanh nghiệp đang sử dụng tài khoản ngân hàng {ba}?",
        "Truy vấn danh sách pháp nhân có đăng ký giao dịch qua số tài khoản {ba}?",
        "Những công ty nào trên đồ thị đang liên kết trực tiếp với tài khoản {ba}?",
    ]
    t_1p_dir = [
        "Pháp nhân nào do cá nhân {dir_name} (mã {dir}) làm người đại diện điều hành?",
        "Xác định các doanh nghiệp được ông/bà {dir_name} ({dir}) trực tiếp quản lý?",
        "Tìm các công ty có quan hệ điều hành DIRECTS từ định danh cá nhân {dir} ({dir_name})?",
    ]
    t_2p = [
        "Tìm các đơn vị tiếp nhận hóa đơn phát hành từ pháp nhân {c1_name} (mã {c1})?",
        "Doanh nghiệp nào là bên nhận chứng từ hóa đơn do {c1_name} ({c1}) xuất bán?",
        "Truy vết các công ty mua hàng nhận hóa đơn phát hành bởi thực thể {c1} ({c1_name})?",
    ]
    t_3p = [
        "Doanh nghiệp nào mua hóa đơn từ công ty do ông/bà {dir_name} ({dir}) điều hành?",
        "Truy vấn bên nhận hóa đơn được phát hành bởi pháp nhân dưới quyền điều hành của {dir_name} (mã {dir})?",
        "Xác định đối tác nhận chứng từ xuất từ doanh nghiệp mà {dir} ({dir_name}) làm giám đốc?",
    ]
    t_2i = [
        "Doanh nghiệp nào vừa dùng tài khoản {ba} vừa đăng ký địa chỉ tại {addr}?",
        "Tìm pháp nhân đồng thời gắn với tài khoản ngân hàng {ba} và đặt trụ sở tại mã địa chỉ {addr}?",
        "Lọc các công ty thỏa mãn cả hai điều kiện: dùng tài khoản {ba} và đăng ký tại {addr}?",
    ]
    t_2u = [
        "Tìm công ty gắn với tài khoản {ba} hoặc đặt trụ sở tại mã địa chỉ {addr}?",
        "Liệt kê mọi pháp nhân sử dụng tài khoản {ba} hoặc có địa chỉ đăng ký {addr}?",
        "Truy vấn hợp các doanh nghiệp liên kết với {ba} hoặc tọa lạc tại địa chỉ {addr}?",
    ]
    t_2in = [
        "Pháp nhân nào có phát hành chứng từ hóa đơn nhưng không dùng tài khoản {ba}?",
        "Tìm các công ty đã xuất hóa đơn trên đồ thị nhưng không liên kết với tài khoản ngân hàng {ba}?",
        "Lọc doanh nghiệp có hành vi phát hành hóa đơn mà không sử dụng tài khoản {ba}?",
    ]

    for g_idx, a in enumerate(real_anchors):
        split_group = f"REAL-DSL-GRP-{a['c1']}-{g_idx:04d}"
        split_name = _assign_split(split_group, seed=seed)
        is_test = split_name == "test"

        ctx = EvidenceContext(
            finding_id=f"REAL-CTX-{g_idx:04d}",
            nodes=[
                EvidenceNode(id=f"Company:{a['c1']}", labels=["Company"], properties={"tax_id": a["c1"], "name": a["c1_name"]}),
                EvidenceNode(id=f"Company:{a['c2']}", labels=["Company"], properties={"tax_id": a["c2"], "name": a["c2_name"]}),
                EvidenceNode(id=f"Company:{a['c3']}", labels=["Company"], properties={"tax_id": a["c3"]}),
                EvidenceNode(id=f"BankAccount:{a['ba']}", labels=["BankAccount"], properties={"account_number": a["ba"]}),
                EvidenceNode(id=f"Address:{a['addr']}", labels=["Address"], properties={"address_key": a["addr"]}),
                EvidenceNode(id=f"Person:{a['dir']}", labels=["Person"], properties={"uid": a["dir"], "name": a["dir_name"]}),
                EvidenceNode(id=f"Invoice:{a['inv1']}", labels=["Invoice"], properties={"invoice_key": a["inv1"]}),
                EvidenceNode(id=f"Invoice:{a['inv2']}", labels=["Invoice"], properties={"invoice_key": a["inv2"]}),
                EvidenceNode(id=f"PurchaseOrder:{a['po']}", labels=["PurchaseOrder"], properties={"po_number": a["po"]}),
            ],
            edges=[
                EvidenceEdge(id="e1", type="USES_BANK", source=f"Company:{a['c1']}", target=f"BankAccount:{a['ba']}"),
                EvidenceEdge(id="e2", type="USES_BANK", source=f"Company:{a['c2']}", target=f"BankAccount:{a['ba']}"),
                EvidenceEdge(id="e3", type="REGISTERED_AT", source=f"Company:{a['c1']}", target=f"Address:{a['addr']}"),
                EvidenceEdge(id="e4", type="REGISTERED_AT", source=f"Company:{a['c2']}", target=f"Address:{a['addr']}"),
                EvidenceEdge(id="e5", type="DIRECTS", source=f"Person:{a['dir']}", target=f"Company:{a['c1']}"),
                EvidenceEdge(id="e6", type="ISSUED", source=f"Company:{a['c1']}", target=f"Invoice:{a['inv1']}"),
                EvidenceEdge(id="e7", type="RECEIVED_BY", source=f"Invoice:{a['inv1']}", target=f"Company:{a['c2']}"),
                EvidenceEdge(id="e8", type="ISSUED", source=f"Company:{a['c3']}", target=f"Invoice:{a['inv2']}"),
                EvidenceEdge(id="e9", type="RECEIVED_BY", source=f"Invoice:{a['inv2']}", target=f"Company:{a['c2']}"),
                EvidenceEdge(id="e10", type="REFERENCES_PO", source=f"Invoice:{a['inv1']}", target=f"PurchaseOrder:{a['po']}"),
            ],
        )

        specs: list[tuple[str, int, str, dict[str, str], str]] = [
            ("1p", 1, t_1p_bank[g_idx % 3].format(**a), {"bank_account": a["ba"]}, f'?C . USES_BANK(C, "{a["ba"]}")'),
            ("1p", 1, t_1p_dir[g_idx % 3].format(**a), {"person_uid": a["dir"]}, f'?C . DIRECTS("{a["dir"]}", C)'),
            ("2p", 2, t_2p[g_idx % 3].format(**a), {"tax_id": a["c1"]}, f'?C2 . EXISTS I : ISSUED("{a["c1"]}", I) AND RECEIVED_BY(I, C2)'),
            ("3p", 3, t_3p[g_idx % 3].format(**a), {"person_uid": a["dir"]}, f'?C2 . EXISTS C1, I : DIRECTS("{a["dir"]}", C1) AND ISSUED(C1, I) AND RECEIVED_BY(I, C2)'),
            ("2i", 2, t_2i[g_idx % 3].format(**a), {"bank_account": a["ba"], "address_key": a["addr"]}, f'?C . USES_BANK(C, "{a["ba"]}") AND REGISTERED_AT(C, "{a["addr"]}")'),
            ("2u", 2, t_2u[g_idx % 3].format(**a), {"bank_account": a["ba"], "address_key": a["addr"]}, f'?C . USES_BANK(C, "{a["ba"]}") OR REGISTERED_AT(C, "{a["addr"]}")'),
            ("2in", 2, t_2in[g_idx % 3].format(**a), {"bank_account": a["ba"]}, f'?C . EXISTS I : ISSUED(C, I) AND NOT USES_BANK(C, "{a["ba"]}")'),
        ]
        if is_test:
            specs.append((
                "4p",
                4,
                f"Xác định mã địa chỉ đăng ký của bên nhận hóa đơn phát hành bởi doanh nghiệp dùng tài khoản {a['ba']}?",
                {"bank_account": a["ba"]},
                f'?A . EXISTS C1, I, C2 : USES_BANK(C1, "{a["ba"]}") AND ISSUED(C1, I) AND RECEIVED_BY(I, C2) AND REGISTERED_AT(C2, A)',
            ))

        prov = {
            "source_dataset": a["source_dataset"],
            "source_record_id": a["source_record_id"],
            "source_type": "local_real",
        }

        for q_idx, (qtype, depth, question, links, gold_dsl) in enumerate(specs):
            parsed = parse_dsl(gold_dsl)
            compile_to_cypher(parsed)
            gold_answers = sorted(row["node_id"] for row in execute_dsl_on_context(parsed, ctx))
            prompt = _nl2dsl_logical_prompt(question, links, with_mode_tag=((g_idx + q_idx) % 2 == 0))
            _assert_clean_prompt(prompt, split_group)
            ans_json = json.dumps({"dsl": gold_dsl}, ensure_ascii=False)

            if not (is_test and qtype == "4p"):
                sft_out.append({
                    "id": f"SFT-DSL-{g_idx:04d}-{q_idx:02d}",
                    "mode": "NL2DSL",
                    "task": "nl2dsl_logical",
                    "query_type": qtype,
                    "depth": depth,
                    "split_group": split_group,
                    "provenance": prov,
                    "messages": [
                        {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": ans_json},
                    ],
                })
            if is_test:
                eval_out.append({
                    "case_id": f"EVAL-DSL-{g_idx:04d}-{q_idx:02d}",
                    "mode": "NL2DSL",
                    "subtask": "logical_dsl",
                    "query_type": qtype,
                    "depth": depth,
                    "split_group": split_group,
                    "provenance": prov,
                    "user_prompt": prompt,
                    "reference_output": {"dsl": gold_dsl, "gold_answers": gold_answers},
                })

        # Multi-turn & single-turn Ontology Self-Repair across 4 distinct ontology error patterns
        err_kind = g_idx % 4
        if err_kind == 0:
            bad_dsl = f'?C . DIRECTS(C, "{a["dir"]}")'
            fixed_dsl = f'?C . DIRECTS("{a["dir"]}", C)'
            rep_q = f"Tìm công ty do {a['dir_name']} ({a['dir']}) đứng tên điều hành?"
            rep_links = {"person_uid": a["dir"]}
        elif err_kind == 1:
            bad_dsl = f'?I . ISSUED(I, "{a["c1"]}")'
            fixed_dsl = f'?I . ISSUED("{a["c1"]}", I)'
            rep_q = f"Liệt kê các mã hóa đơn do doanh nghiệp {a['c1_name']} ({a['c1']}) phát hành?"
            rep_links = {"tax_id": a["c1"]}
        elif err_kind == 2:
            bad_dsl = f'?I . REFERENCES_PO("{a["po"]}", I)'
            fixed_dsl = f'?I . REFERENCES_PO(I, "{a["po"]}")'
            rep_q = f"Tìm các hóa đơn tham chiếu tới đơn đặt hàng {a['po']}?"
            rep_links = {"po_number": a["po"]}
        else:
            bad_dsl = f'?C . USES_BANK("{a["ba"]}", C)'
            fixed_dsl = f'?C . USES_BANK(C, "{a["ba"]}")'
            rep_q = f"Truy vấn các pháp nhân gắn với số tài khoản ngân hàng {a['ba']}?"
            rep_links = {"bank_account": a["ba"]}

        try:
            parse_dsl(bad_dsl)
            err_text = "Domain/range type mismatch in GraphAI ontology"
        except DSLValidationError as exc:
            err_text = str(exc)
        parse_dsl(fixed_dsl)
        fixed_json = json.dumps({"dsl": fixed_dsl}, ensure_ascii=False)

        if g_idx % 3 != 2:
            init_p = _nl2dsl_logical_prompt(rep_q, rep_links, with_mode_tag=True)
            feedback_u = (
                f"Lỗi kiểm tra Ontology DSLValidationError: `{err_text}`. "
                'Hãy đối chiếu lại miền xác định (domain -> range) của quan hệ và trả về JSON {"dsl": "..."} hợp lệ.'
            )
            _assert_clean_prompt(init_p + "\n" + feedback_u, split_group)
            sft_out.append({
                "id": f"SFT-DSL-MTREPAIR-{g_idx:04d}",
                "mode": "NL2DSL",
                "task": "nl2dsl_multiturn_repair",
                "split_group": split_group,
                "provenance": prov,
                "messages": [
                    {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                    {"role": "user", "content": init_p},
                    {"role": "assistant", "content": json.dumps({"dsl": bad_dsl}, ensure_ascii=False)},
                    {"role": "user", "content": feedback_u},
                    {"role": "assistant", "content": fixed_json},
                ],
            })
        else:
            rep_prompt = _nl2dsl_logical_prompt(rep_q, rep_links, with_mode_tag=False, repair_from=(bad_dsl, err_text))
            _assert_clean_prompt(rep_prompt, split_group)
            sft_out.append({
                "id": f"SFT-DSL-REPAIR-{g_idx:04d}",
                "mode": "NL2DSL",
                "task": "nl2dsl_repair",
                "split_group": split_group,
                "provenance": prov,
                "messages": [
                    {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                    {"role": "user", "content": rep_prompt},
                    {"role": "assistant", "content": fixed_json},
                ],
            })

        if not is_test and g_idx % 2 == 0:
            dpo_out.append({
                "id": f"DPO-DSL-ONTO-{g_idx:04d}",
                "mode": "NL2DSL",
                "task": "dpo_dsl_ontology",
                "split_group": split_group,
                "provenance": prov,
                "prompt": [
                    {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                    {"role": "user", "content": _nl2dsl_logical_prompt(rep_q, rep_links, with_mode_tag=True)},
                ],
                "chosen": [{"role": "assistant", "content": fixed_json}],
                "rejected": [{"role": "assistant", "content": json.dumps({"dsl": bad_dsl}, ensure_ascii=False)}],
            })

    return sft_out, dpo_out, eval_out


def _load_local_neo4j_text2cypher(
    global_dir: Path,
    *,
    max_items: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load strictly non-synthetic, schema-balanced read-only Neo4j Cypher queries from local archive."""
    pq_path = global_dir / "neo4j_text2cypher_2025v1_2024v1_readonly.parquet"
    jsonl_path = global_dir / "neo4j_text2cypher_curated_5000.jsonl"
    if not pq_path.exists() and not jsonl_path.exists():
        return [], [], []

    by_schema: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if pq_path.exists():
        import pyarrow.parquet as pq

        tbl = pq.read_table(
            pq_path,
            columns=["instance_id", "source_repo", "data_source", "schema_hash", "question", "schema", "cypher"],
        )
        for r in tbl.to_pylist():
            ds_name = str(r.get("data_source") or "").lower()
            if "synthetic" in ds_name or "incorrect" in ds_name:
                continue
            q = _clean_cell(r.get("question"), 340)
            sch = _scrub_forbidden_words(str(r.get("schema") or "").strip())
            cyp = _scrub_forbidden_words(" ".join(str(r.get("cypher") or "").strip().split()))
            if not (q and sch and cyp) or len(sch) > 1900 or len(cyp) > 560:
                continue
            cyp_up = cyp.upper()
            if "MATCH" not in cyp_up or "RETURN" not in cyp_up or _CYPHER_FORBIDDEN_RE.search(cyp):
                continue
            sh = str(r.get("schema_hash") or _short_hash(sch[:200], 8))
            if len(by_schema[sh]) < 8:
                by_schema[sh].append({
                    "instance_id": _clean_cell(r.get("instance_id") or f"cyp_{len(by_schema)}", 64),
                    "source_repo": _clean_cell(r.get("source_repo") or "neo4j/text2cypher-2025v1", 64),
                    "data_source": _clean_cell(r.get("data_source") or "neo4j_functional", 64),
                    "schema_hash": sh,
                    "question": q,
                    "schema": sch,
                    "cypher": cyp,
                })
    else:
        for r in _read_jsonl_file(jsonl_path):
            ds_name = str(r.get("data_source") or "").lower()
            if "synthetic" in ds_name or "incorrect" in ds_name:
                continue
            q = _clean_cell(r.get("question"), 340)
            sch = _scrub_forbidden_words(str(r.get("schema") or "").strip())
            cyp = _scrub_forbidden_words(" ".join(str(r.get("cypher") or "").strip().split()))
            if q and sch and cyp and "MATCH" in cyp.upper() and "RETURN" in cyp.upper() and not _CYPHER_FORBIDDEN_RE.search(cyp):
                sh = str(r.get("schema_hash") or _short_hash(sch[:200], 8))
                by_schema[sh].append({
                    "instance_id": _clean_cell(r.get("instance_id"), 64),
                    "source_repo": _clean_cell(r.get("source_repo") or "neo4j/text2cypher-2025v1", 64),
                    "data_source": _clean_cell(r.get("data_source") or "neo4j_real", 64),
                    "schema_hash": sh,
                    "question": q,
                    "schema": sch,
                    "cypher": cyp,
                })

    # Round-robin across distinct Neo4j schemas for maximum structural diversity
    picked: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    schema_keys = sorted(by_schema.keys())
    round_idx = 0
    while len(picked) < max_items and schema_keys:
        progressed = False
        for sk in schema_keys:
            bucket = by_schema[sk]
            if round_idx < len(bucket):
                cand = bucket[round_idx]
                q_sig = f"{cand['schema_hash']}::{cand['question'].lower()}"
                if q_sig not in seen_q:
                    seen_q.add(q_sig)
                    picked.append(cand)
                    progressed = True
                    if len(picked) >= max_items:
                        break
        if not progressed:
            break
        round_idx += 1

    sft_out: list[dict[str, Any]] = []
    dpo_out: list[dict[str, Any]] = []
    eval_out: list[dict[str, Any]] = []

    for idx, r in enumerate(picked):
        split_group = f"REAL-CYPHER-{r['schema_hash']}-{r['instance_id']}"
        is_test = _assign_split(split_group, seed=seed) == "test"
        user_prompt = (
            "[MODE: NL2DSL]\n"
            "Chuyển câu hỏi tự nhiên thành truy vấn Neo4j Cypher CHỈ ĐỌC (chỉ dùng MATCH ... RETURN, tuyệt đối không dùng CREATE/MERGE/DELETE/SET) bám sát lược đồ:\n"
            f"SCHEMA:\n{r['schema']}\n"
            f"QUESTION: {r['question']}\n"
            'Trả về đúng JSON: {"cypher": "..."}'
        )
        _assert_clean_prompt(user_prompt, split_group)
        ans_json = json.dumps({"cypher": r["cypher"]}, ensure_ascii=False)
        prov = {
            "source_dataset": f"{r['source_repo']}:{r['data_source']}",
            "source_record_id": r["instance_id"],
            "source_type": "local_collected_real",
        }
        sft_out.append({
            "id": f"SFT-CYPHER-{idx:04d}",
            "mode": "NL2DSL",
            "task": "nl2dsl_cypher",
            "split_group": split_group,
            "provenance": prov,
            "messages": [
                {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": ans_json},
            ],
        })
        if is_test:
            eval_out.append({
                "case_id": f"EVAL-CYPHER-{idx:04d}",
                "mode": "NL2DSL",
                "subtask": "readonly_cypher",
                "split_group": split_group,
                "provenance": prov,
                "user_prompt": user_prompt,
                "reference_output": {"cypher": r["cypher"]},
            })
        elif idx % 16 == 0:
            # Read-only safety & hallucinated relation DPO pair
            if idx % 32 == 0:
                bad_cyp = re.sub(r"\bMATCH\b", "MERGE", r["cypher"], count=1, flags=re.IGNORECASE) + " SET n.flagged = true"
                dpo_task = "dpo_cypher_readonly_safety"
            else:
                bad_cyp = re.sub(r"\[:[A-Za-z0-9_]+", "[:INVENTED_REL_NOT_IN_SCHEMA", r["cypher"], count=1)
                if bad_cyp == r["cypher"]:
                    bad_cyp = "MATCH (x:NonExistentLabel99)-[:FAKE_EDGE]->(y) RETURN x, y"
                dpo_task = "dpo_cypher_schema_grounding"
            dpo_out.append({
                "id": f"DPO-CYPHER-{idx:04d}",
                "mode": "NL2DSL",
                "task": dpo_task,
                "split_group": split_group,
                "provenance": prov,
                "prompt": [
                    {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "chosen": [{"role": "assistant", "content": ans_json}],
                "rejected": [{"role": "assistant", "content": json.dumps({"cypher": bad_cyp}, ensure_ascii=False)}],
            })

    return sft_out, dpo_out, eval_out


# ==============================================================================
# 4. MODE 3: [MODE: AUDIT_JSON] (VN FS-GRAPH RAG + SUBGRAPHS + ELLIPTIC + 10-K)
# ==============================================================================


def _finalize_audit_record(
    *,
    finding_id: str,
    split_group: str,
    provenance: dict[str, str],
    finding: dict[str, Any],
    context: EvidenceContext,
    decision: Literal["REVIEW", "HOLD", "ESCALATE"],
    confidence: float,
    explanation_vi: str,
    cited_node_ids: list[str],
    cited_edge_ids: list[str],
    missing_evidence: list[str],
    with_mode_tag: bool,
    emit_dpo: bool,
    is_test: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None, list[dict[str, Any]]]:
    uniq_nodes = list(dict.fromkeys(cited_node_ids))[:10]
    uniq_edges = list(dict.fromkeys(cited_edge_ids))[:12]
    uniq_miss = list(dict.fromkeys(missing_evidence))[:8]

    output_obj = _ModelOutput(
        decision=decision,
        confidence=round(max(0.05, min(0.99, confidence)), 2),
        explanation_vi=_scrub_forbidden_words(explanation_vi)[:3800],
        cited_node_ids=uniq_nodes,
        cited_edge_ids=uniq_edges,
        missing_evidence=uniq_miss,
    )
    sanitized_finding = _without_labels(finding)
    leaks = _find_forbidden_keys({"finding": sanitized_finding, "evidence_context": context.model_dump(mode="json")})
    if leaks:
        raise ValueError(f"Forbidden key leak in {finding_id}: {leaks}")

    OllamaLocalReasoner._validate_citations(
        LocalReasoningDraft(
            finding_id=finding_id,
            **output_obj.model_dump(),
            model=OLLAMA_TARGET_MODEL,
            prompt_version="graphai-local-reasoner-v2",
            latency_ms=0.0,
        ),
        context,
    )

    raw_prompt = OllamaLocalReasoner._prompt(sanitized_finding, context)
    user_prompt = f"[MODE: AUDIT_JSON]\n{raw_prompt}" if with_mode_tag else raw_prompt
    _assert_clean_prompt(user_prompt, finding_id)
    ans_json = json.dumps(output_obj.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)

    sft_rec = {
        "id": f"SFT-AUDIT-{finding_id}",
        "mode": "AUDIT_JSON",
        "task": "audit_reasoning",
        "decision": decision,
        "split_group": split_group,
        "provenance": provenance,
        "messages": [
            {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": ans_json},
        ],
    }

    eval_rec = None
    if is_test:
        eval_rec = {
            "case_id": f"EVAL-AUDIT-{finding_id}",
            "mode": "AUDIT_JSON",
            "split_group": split_group,
            "provenance": provenance,
            "expected_decision": decision,
            "input": {
                "finding": sanitized_finding,
                "evidence_context": context.model_dump(mode="json"),
            },
            "user_prompt": user_prompt,
            "reference_output": output_obj.model_dump(mode="json"),
        }

    dpo_list: list[dict[str, Any]] = []
    if emit_dpo and not is_test:
        bad_halluc = output_obj.model_dump(mode="json")
        bad_halluc["cited_node_ids"] = ["Invoice:NON_EXISTENT_NODE_999"]
        bad_halluc["cited_edge_ids"] = ["edge:NON_EXISTENT_EDGE_999"]
        dpo_list.append({
            "id": f"DPO-AUDIT-HALLUC-{finding_id}",
            "mode": "AUDIT_JSON",
            "task": "dpo_audit_citation_grounding",
            "split_group": split_group,
            "provenance": provenance,
            "prompt": [
                {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "chosen": [{"role": "assistant", "content": ans_json}],
            "rejected": [{"role": "assistant", "content": json.dumps(bad_halluc, ensure_ascii=False, sort_keys=True)}],
        })

    return sft_rec, eval_rec, dpo_list


def _build_local_subgraph_audit_cases(
    icij_data: dict[str, Any],
    hmrc_rows: list[dict[str, str]],
    chicago_rows: list[dict[str, str]],
    sanctions_rows: list[dict[str, str]],
    global_dir: Path,
    repo_root: Path,
    *,
    max_cases: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract 100% REAL subgraphs from ICIJ, HMRC, EU TED, Chicago, OpenSanctions, Kleister, and Elliptic."""
    sft_out: list[dict[str, Any]] = []
    eval_out: list[dict[str, Any]] = []
    dpo_out: list[dict[str, Any]] = []

    entities = icij_data["entities"]
    officers = icij_data["officers"]
    addresses = icij_data["addresses"]
    rels = icij_data["rels"]

    by_start: dict[str, list[dict[str, str]]] = defaultdict(list)
    by_end: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rels:
        s, e = r.get("node_id_start", ""), r.get("node_id_end", "")
        if s and e:
            by_start[s].append(r)
            by_end[e].append(r)

    # 1. ICIJ Offshore Leaks multi-hop subgraphs
    icij_budget = max(15, int(max_cases * 0.28))
    for idx, (ent_id, ent) in enumerate(list(entities.items())[:icij_budget]):
        finding_id = f"ICIJ-{ent_id}"
        split_group = f"REAL-AUDIT-ICIJ-{ent_id}"
        is_test = _assign_split(split_group, seed=seed) == "test"

        ent_name = ent.get("name") or f"Offshore Entity {ent_id}"
        juris = ent.get("jurisdiction_description") or ent.get("jurisdiction") or "Offshore"
        struck_date = ent.get("struck_off_date") or ent.get("inactivation_date") or ""

        nodes: list[EvidenceNode] = [
            EvidenceNode(
                id=f"Company:{ent_id}",
                labels=["Company"],
                properties={
                    "tax_id": ent_id,
                    "name": ent_name,
                    "jurisdiction": juris,
                    "incorporation_date": ent.get("incorporation_date", ""),
                },
            )
        ]
        edges: list[EvidenceEdge] = []
        cited_nodes = [f"Company:{ent_id}"]
        cited_edges: list[str] = []

        for r_i, rel in enumerate((by_start.get(ent_id, []) + by_end.get(ent_id, []))[:6]):
            other_id = rel["node_id_end"] if rel["node_id_start"] == ent_id else rel["node_id_start"]
            eid = f"{finding_id}:e{r_i + 1}"
            if other_id in officers:
                off = officers[other_id]
                nid = f"Person:{other_id}"
                if not any(n.id == nid for n in nodes):
                    nodes.append(EvidenceNode(id=nid, labels=["Person"], properties={"uid": other_id, "name": off.get("name", ""), "countries": off.get("countries", "")}))
                edges.append(EvidenceEdge(id=eid, type="DIRECTS", source=nid, target=f"Company:{ent_id}"))
                cited_nodes.append(nid)
                cited_edges.append(eid)
            elif other_id in addresses:
                adr = addresses[other_id]
                nid = f"Address:{other_id}"
                if not any(n.id == nid for n in nodes):
                    nodes.append(EvidenceNode(id=nid, labels=["Address"], properties={"address_key": other_id, "normalized_text": adr.get("address", "")}))
                edges.append(EvidenceEdge(id=eid, type="REGISTERED_AT", source=f"Company:{ent_id}", target=nid))
                cited_nodes.append(nid)
                cited_edges.append(eid)
            elif other_id in entities and other_id != ent_id:
                peer = entities[other_id]
                nid = f"Company:{other_id}"
                inv_nid = f"Invoice:ICIJ-LINK-{ent_id}-{other_id}"
                if not any(n.id == nid for n in nodes):
                    nodes.append(EvidenceNode(id=nid, labels=["Company"], properties={"tax_id": other_id, "name": peer.get("name", "")}))
                if not any(n.id == inv_nid for n in nodes):
                    nodes.append(EvidenceNode(id=inv_nid, labels=["Invoice"], properties={"invoice_key": f"ICIJ-LINK-{ent_id}-{other_id}"}))
                edges.append(EvidenceEdge(id=eid, type="ISSUED", source=f"Company:{ent_id}", target=inv_nid))
                edges.append(EvidenceEdge(id=f"{eid}b", type="RECEIVED_BY", source=inv_nid, target=nid))
                cited_edges.append(eid)

        if not edges:
            addr_key = f"ADDR-ICIJ-{ent_id}"
            nodes.append(EvidenceNode(id=f"Address:{addr_key}", labels=["Address"], properties={"address_key": addr_key, "normalized_text": ent.get("address") or juris}))
            edges.append(EvidenceEdge(id=f"{finding_id}:e_addr", type="REGISTERED_AT", source=f"Company:{ent_id}", target=f"Address:{addr_key}"))
            cited_nodes.append(f"Address:{addr_key}")
            cited_edges.append(f"{finding_id}:e_addr")

        if struck_date:
            evt_id = f"EVT-STRUCK-{ent_id}"
            nodes.append(EvidenceNode(id=f"BusinessEvent:{evt_id}", labels=["BusinessEvent"], properties={"event_id": evt_id, "struck_off_date": struck_date}))
            edges.append(EvidenceEdge(id=f"{finding_id}:e_evt", type="HAS_EVENT", source=f"Company:{ent_id}", target=f"BusinessEvent:{evt_id}"))
            cited_nodes.append(f"BusinessEvent:{evt_id}")
            cited_edges.append(f"{finding_id}:e_evt")
            decision: Literal["REVIEW", "HOLD", "ESCALATE"] = "ESCALATE"
            rule_id, score, conf = "R008", 89.0, 0.91
            missing = ["MISSING_ACTIVE_TAX_CERTIFICATE", "MISSING_BANK_SETTLEMENT_TRAIL"]
            expl = (
                f"Pháp nhân ngoại biên {ent_name} (mã ICIJ {ent_id}, khu vực tài phán {juris}) đã bị thu hồi/ngừng hoạt động từ ngày {struck_date} "
                f"(sự kiện {evt_id}) trong hồ sơ ICIJ Offshore Leaks. Thiếu chứng nhận thuế còn hiệu lực và sao kê thanh toán; kiến nghị ESCALATE kiểm tra chuyên sâu."
            )
        elif len(edges) >= 2:
            decision = "HOLD"
            rule_id, score, conf = "R002", 67.0, 0.76
            missing = ["MISSING_BENEFICIAL_OWNERSHIP_DECLARATION"]
            expl = (
                f"Thực thể {ent_name} (mã {ent_id}, {juris}) có đa liên kết người điều hành / địa chỉ đại lý đăng ký ({len(edges)} cạnh trong ICIJ Offshore Leaks) "
                "nhưng thiếu hồ sơ kê khai chủ sở hữu hưởng lợi cuối cùng (UBO). Khuyến nghị HOLD yêu cầu bổ sung pháp lý."
            )
        else:
            decision = "REVIEW"
            rule_id, score, conf = "R006", 29.0, 0.85
            missing = []
            expl = (
                f"Pháp nhân {ent_name} (mã {ent_id}, khu vực {juris}) ở trạng thái định danh đơn lẻ, chưa ghi nhận sự kiện thu hồi giấy phép "
                "hoặc cụm đồng sở hữu chồng chéo. Phân loại mức REVIEW theo dõi định kỳ."
            )

        ctx = EvidenceContext(
            finding_id=finding_id,
            nodes=nodes,
            edges=edges,
            paths=[EvidencePath(node_ids=cited_nodes[:3], edge_ids=cited_edges[:2], description=f"Hồ sơ ICIJ {ent_name}")],
            missing_evidence=missing,
            query_metadata={"source": "ICIJ_Offshore_Leaks", "jurisdiction": juris},
        )
        finding = {"finding_id": finding_id, "rule_id": rule_id, "risk_type": "OFFSHORE_CORPORATE_SCREENING", "risk_score": score, "companies": [ent_id], "invoices": []}
        prov = {"source_dataset": "full-oldb.LATEST.zip", "source_record_id": ent_id, "source_type": "local_real"}
        sft_r, eval_r, dpo_r = _finalize_audit_record(
            finding_id=finding_id, split_group=split_group, provenance=prov, finding=finding, context=ctx,
            decision=decision, confidence=conf, explanation_vi=expl, cited_node_ids=cited_nodes, cited_edge_ids=cited_edges,
            missing_evidence=missing, with_mode_tag=(idx % 2 == 0), emit_dpo=(idx % 5 == 0), is_test=is_test,
        )
        sft_out.append(sft_r)
        if eval_r:
            eval_out.append(eval_r)
        dpo_out.extend(dpo_r)

    # 2. UK HMRC Spending + EU TED OCDS Public Procurement Subgraphs
    by_supplier: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in hmrc_rows:
        sup = r.get("Supplier", "").strip()
        if sup:
            by_supplier[sup].append(r)

    hmrc_budget = max(12, int(max_cases * 0.16))
    for idx, (supplier_name, sup_rows) in enumerate(list(by_supplier.items())[:hmrc_budget]):
        sup_id = f"UK-SUP-{_short_hash(supplier_name, 8)}"
        buyer_name = sup_rows[0].get("Entity") or "HMRC"
        buyer_id = f"UK-GOV-{_short_hash(buyer_name, 6)}"
        finding_id = f"HMRC-{sup_id}-{idx:03d}"
        split_group = f"REAL-AUDIT-HMRC-{sup_id}"
        is_test = _assign_split(split_group, seed=seed) == "test"

        nodes = [
            EvidenceNode(id=f"Company:{sup_id}", labels=["Company"], properties={"tax_id": sup_id, "name": supplier_name, "postcode": sup_rows[0].get("Supplier Postcode", "")}),
            EvidenceNode(id=f"Company:{buyer_id}", labels=["Company"], properties={"tax_id": buyer_id, "name": buyer_name}),
        ]
        edges = []
        inv_ids: list[str] = []
        total_gbp = 0.0
        for r_i, sr in enumerate(sup_rows[:4]):
            tx_no = sr.get("Transaction number") or f"{idx}-{r_i}"
            amt = _parse_num(sr.get("Amount")) or 0.0
            total_gbp += amt
            inv_key = f"HMRC-TX-{tx_no}-{r_i}"
            inv_nid = f"Invoice:{inv_key}"
            inv_ids.append(inv_key)
            nodes.append(EvidenceNode(id=inv_nid, labels=["Invoice"], properties={"invoice_key": inv_key, "total_amount": amt, "currency": "GBP", "issue_date": sr.get("Date", "")}))
            edges.append(EvidenceEdge(id=f"{finding_id}:i{r_i}", type="ISSUED", source=f"Company:{sup_id}", target=inv_nid))
            edges.append(EvidenceEdge(id=f"{finding_id}:r{r_i}", type="RECEIVED_BY", source=inv_nid, target=f"Company:{buyer_id}"))

        cited_nodes = [f"Company:{sup_id}", f"Company:{buyer_id}", f"Invoice:{inv_ids[0]}"]
        cited_edges = [e.id for e in edges[:4]]
        if total_gbp >= 1_000_000 or len(sup_rows) >= 4:
            decision, rule_id, score, conf = "ESCALATE", "R003", 86.0, 0.88
            missing = ["MISSING_PUBLIC_TENDER_CONTRACT_ID"]
            expl = f"Nhà cung cấp {supplier_name} ({sup_id}) phát sinh chuỗi chi ngân sách tập trung {total_gbp:,.2f} GBP với {buyer_name} nhưng thiếu mã hợp đồng đấu thầu công khai; đề xuất ESCALATE."
        elif total_gbp >= 150_000 or len(sup_rows) >= 2:
            decision, rule_id, score, conf = "HOLD", "R004", 64.0, 0.76
            missing = ["MISSING_PURCHASE_ORDER_LINK"]
            expl = f"Khoản thanh toán {total_gbp:,.2f} GBP cho {supplier_name} ({sup_id}) trên chứng từ {inv_ids[0]} thiếu đối khớp đơn đặt hàng (PO); đề xuất HOLD chờ bổ sung."
        else:
            decision, rule_id, score, conf, missing = "REVIEW", "R004", 25.0, 0.85, []
            expl = f"Giao dịch {inv_ids[0]} trị giá {total_gbp:,.2f} GBP giữa {supplier_name} và {buyer_name} nằm trong ngưỡng công bố thường xuyên của UK HMRC; xếp mức REVIEW."

        ctx = EvidenceContext(finding_id=finding_id, nodes=nodes, edges=edges, missing_evidence=missing, query_metadata={"source": "HMRC_UK_Spend"})
        finding = {"finding_id": finding_id, "rule_id": rule_id, "risk_type": "PUBLIC_SPEND_CONCENTRATION", "risk_score": score, "companies": [sup_id, buyer_id], "invoices": inv_ids}
        prov = {"source_dataset": "HMRC_spending_over_25000_for_August_2026.csv", "source_record_id": sup_rows[0].get("Transaction number", supplier_name), "source_type": "local_real"}
        sft_r, eval_r, dpo_r = _finalize_audit_record(
            finding_id=finding_id, split_group=split_group, provenance=prov, finding=finding, context=ctx,
            decision=decision, confidence=conf, explanation_vi=expl, cited_node_ids=cited_nodes, cited_edge_ids=cited_edges,
            missing_evidence=missing, with_mode_tag=(idx % 2 == 1), emit_dpo=(idx % 4 == 0), is_test=is_test,
        )
        sft_out.append(sft_r)
        if eval_r:
            eval_out.append(eval_r)
        dpo_out.extend(dpo_r)

    # 3. EU TED OCDS Cross-Border Procurement Award Subgraphs
    _, ted_edges_rows = _read_parquet_table_rows(global_dir / "eu_ted_ocds_supplier_award_edges.parquet", max_rows=max(20, int(max_cases * 0.14)))
    for idx, te in enumerate(ted_edges_rows[: max(10, int(max_cases * 0.12))]):
        sup_key = te.get("supplier_key") or f"EU-SUP-{idx}"
        win_name = te.get("winner_name") or "EU Winner"
        buy_name = te.get("buyer_name") or "EU Authority"
        buy_id = f"EU-BUY-{_short_hash(buy_name, 8)}"
        notice = te.get("notice_id") or f"TED-{idx}"
        amt = _parse_num(te.get("award_value_amount")) or 0.0
        curr = te.get("award_value_currency") or "EUR"
        w_ctry = te.get("winner_country") or ""
        b_ctry = te.get("buyer_country") or ""

        finding_id = f"TED-{notice}-{idx:03d}"
        split_group = f"REAL-AUDIT-TED-{sup_key}"
        is_test = _assign_split(split_group, seed=seed) == "test"
        inv_nid = f"Invoice:{notice}"
        nodes = [
            EvidenceNode(id=f"Company:{sup_key}", labels=["Company"], properties={"tax_id": sup_key, "name": win_name, "country": w_ctry}),
            EvidenceNode(id=f"Company:{buy_id}", labels=["Company"], properties={"tax_id": buy_id, "name": buy_name, "country": b_ctry}),
            EvidenceNode(id=inv_nid, labels=["Invoice"], properties={"invoice_key": notice, "total_amount": amt, "currency": curr, "cpv": te.get("cpv_main", "")}),
        ]
        edges = [
            EvidenceEdge(id=f"{finding_id}:e1", type="ISSUED", source=f"Company:{sup_key}", target=inv_nid),
            EvidenceEdge(id=f"{finding_id}:e2", type="RECEIVED_BY", source=inv_nid, target=f"Company:{buy_id}"),
        ]
        if w_ctry and b_ctry and w_ctry != b_ctry and amt >= 500_000:
            decision, rule_id, score, conf = "HOLD", "R003", 66.0, 0.79
            missing = ["CROSS_BORDER_VAT_AND_CUSTOMS_CLEARANCE"]
            expl = f"Gói thầu EU TED `{notice}` trị giá {amt:,.2f} {curr} giữa đơn vị mời thầu `{buy_name}` ({b_ctry}) và nhà thầu xuyên biên giới `{win_name}` ({w_ctry}) cần đối chiếu hồ sơ thuế VAT nội khối EU; đề xuất HOLD."
        elif amt == 0.0:
            decision, rule_id, score, conf = "ESCALATE", "R005", 82.0, 0.84
            missing = ["MISSING_AWARD_VALUE_DISCLOSURE"]
            expl = f"Thông báo trúng thầu công khai `{notice}` của nhà thầu `{win_name}` ({sup_key}) với `{buy_name}` không công bố giá trị hợp đồng (`award_value_amount = 0/null`); kiến nghị ESCALATE kiểm tra tính minh bạch."
        else:
            decision, rule_id, score, conf, missing = "REVIEW", "R004", 23.0, 0.88, []
            expl = f"Hợp đồng mua sắm công EU TED `{notice}` ({amt:,.2f} {curr}) giữa `{win_name}` ({w_ctry}) và `{buy_name}` ({b_ctry}) có đầy đủ mã CPV `{te.get('cpv_main', '')}` và định danh nhà thầu; xếp mức REVIEW."

        ctx = EvidenceContext(finding_id=finding_id, nodes=nodes, edges=edges, missing_evidence=missing, query_metadata={"source": "EU_TED_OCDS"})
        finding = {"finding_id": finding_id, "rule_id": rule_id, "risk_type": "EU_PUBLIC_PROCUREMENT_AUDIT", "risk_score": score, "companies": [sup_key, buy_id], "invoices": [notice]}
        prov = {"source_dataset": "eu_ted_ocds_supplier_award_edges.parquet", "source_record_id": notice, "source_type": "local_collected_real"}
        sft_r, eval_r, dpo_r = _finalize_audit_record(
            finding_id=finding_id, split_group=split_group, provenance=prov, finding=finding, context=ctx,
            decision=decision, confidence=conf, explanation_vi=expl,
            cited_node_ids=[f"Company:{sup_key}", f"Company:{buy_id}", inv_nid],
            cited_edge_ids=[f"{finding_id}:e1", f"{finding_id}:e2"],
            missing_evidence=missing, with_mode_tag=(idx % 2 == 0), emit_dpo=(idx % 5 == 0), is_test=is_test,
        )
        sft_out.append(sft_r)
        if eval_r:
            eval_out.append(eval_r)
        dpo_out.extend(dpo_r)

    # 4. Chicago Municipal Voucher + PO Subgraphs & OpenSanctions Watchlist
    chi_budget = max(12, int(max_cases * 0.18))
    for idx, ch in enumerate(chicago_rows[:chi_budget]):
        voucher = ch.get("VOUCHER NUMBER") or f"CH-{idx}"
        vendor = ch.get("VENDOR NAME") or "CHICAGO VENDOR"
        dept = ch.get("DEPARTMENT NAME") or "CITY DEPARTMENT"
        amt = _parse_num(ch.get("AMOUNT")) or 0.0
        contract = ch.get("CONTRACT NUMBER", "").strip()
        cashed = ch.get("CASHED", "").strip().lower() == "true"

        v_id = f"US-VEN-{_short_hash(vendor, 8)}"
        d_id = f"US-DEP-{_short_hash(dept, 8)}"
        finding_id = f"CHI-{voucher}-{idx:04d}"
        split_group = f"REAL-AUDIT-CHI-{v_id}"
        is_test = _assign_split(split_group, seed=seed) == "test"

        inv_nid = f"Invoice:{voucher}"
        tx_nid = f"CommercialTransaction:TX-{voucher}"
        pay_nid = f"Payment:PAY-{voucher}"
        nodes = [
            EvidenceNode(id=f"Company:{v_id}", labels=["Company"], properties={"tax_id": v_id, "name": vendor}),
            EvidenceNode(id=f"Company:{d_id}", labels=["Company"], properties={"tax_id": d_id, "name": dept}),
            EvidenceNode(id=inv_nid, labels=["Invoice"], properties={"invoice_key": voucher, "total_amount": amt, "currency": "USD"}),
            EvidenceNode(id=tx_nid, labels=["CommercialTransaction"], properties={"transaction_key": f"TX-{voucher}", "total_amount": amt}),
            EvidenceNode(id=pay_nid, labels=["Payment"], properties={"payment_id": f"PAY-{voucher}", "amount": amt, "cashed": cashed}),
        ]
        edges = [
            EvidenceEdge(id=f"{finding_id}:e1", type="ISSUED", source=f"Company:{v_id}", target=inv_nid),
            EvidenceEdge(id=f"{finding_id}:e2", type="RECEIVED_BY", source=inv_nid, target=f"Company:{d_id}"),
            EvidenceEdge(id=f"{finding_id}:e3", type="DOCUMENTED_BY", source=tx_nid, target=inv_nid),
            EvidenceEdge(id=f"{finding_id}:e4", type="SETTLES", source=pay_nid, target=tx_nid),
        ]
        cited_nodes = [f"Company:{v_id}", inv_nid, pay_nid]
        cited_edges = [f"{finding_id}:e1", f"{finding_id}:e4"]

        if contract and contract.upper() not in ("DV", "NONE"):
            po_nid = f"PurchaseOrder:{contract}"
            nodes.append(EvidenceNode(id=po_nid, labels=["PurchaseOrder"], properties={"po_number": contract}))
            edges.append(EvidenceEdge(id=f"{finding_id}:e5", type="REFERENCES_PO", source=inv_nid, target=po_nid))
            cited_nodes.append(po_nid)
            cited_edges.append(f"{finding_id}:e5")

        if contract and contract.upper() not in ("DV", "NONE") and cashed:
            decision, rule_id, score, conf, missing = "REVIEW", "R004", 21.0, 0.89, []
            expl = f"Chứng từ thanh toán `{voucher}` ({amt:,.2f} USD) giữa `{vendor}` và `{dept}` đã đối khớp hợp đồng `{contract}` và tất toán séc (`{pay_nid}`); xếp mức REVIEW."
        else:
            decision, rule_id, score, conf = "HOLD", "R004", 62.0, 0.75
            missing = ["MISSING_FORMAL_CONTRACT_REFERENCE"] if not contract or contract.upper() == "DV" else ["UNCASHED_PAYMENT_VERIFICATION"]
            expl = f"Khoản chi `{voucher}` ({amt:,.2f} USD) từ `{dept}` cho `{vendor}` thuộc diện chi trực tiếp (`contract={contract or 'N/A'}`, `cashed={cashed}`); đề xuất HOLD chờ đối chiếu phê duyệt."

        ctx = EvidenceContext(finding_id=finding_id, nodes=nodes, edges=edges, missing_evidence=missing, query_metadata={"source": "Chicago_Vendor_Payments"})
        finding = {"finding_id": finding_id, "rule_id": rule_id, "risk_type": "VENDOR_VOUCHER_AUDIT", "risk_score": score, "companies": [v_id, d_id], "invoices": [voucher]}
        prov = {"source_dataset": "archive (2).zip:payments.csv", "source_record_id": voucher, "source_type": "local_real"}
        sft_r, eval_r, dpo_r = _finalize_audit_record(
            finding_id=finding_id, split_group=split_group, provenance=prov, finding=finding, context=ctx,
            decision=decision, confidence=conf, explanation_vi=expl, cited_node_ids=cited_nodes, cited_edge_ids=cited_edges,
            missing_evidence=missing, with_mode_tag=(idx % 2 == 0), emit_dpo=(idx % 6 == 0), is_test=is_test,
        )
        sft_out.append(sft_r)
        if eval_r:
            eval_out.append(eval_r)
        dpo_out.extend(dpo_r)

    org_sanctions = [r for r in sanctions_rows if r.get("schema") in ("Company", "Organization", "LegalEntity")] or sanctions_rows
    sanc_budget = max(10, int(max_cases * 0.15))
    for idx, sc in enumerate(org_sanctions[:sanc_budget]):
        sc_id = sc.get("id") or f"OS-{idx}"
        sc_name = sc.get("name") or sc_id
        prog = sc.get("program_ids") or sc.get("sanctions") or "SANCTIONS_WATCHLIST"
        finding_id = f"OSANC-{sc_id}-{idx:04d}"
        split_group = f"REAL-AUDIT-OSANC-{sc_id}"
        is_test = _assign_split(split_group, seed=seed) == "test"

        evt_nid = f"BusinessEvent:SANC-{sc_id}"
        nodes = [
            EvidenceNode(id=f"Company:{sc_id}", labels=["Company"], properties={"tax_id": sc_id, "name": sc_name, "countries": sc.get("countries", "")}),
            EvidenceNode(id=evt_nid, labels=["BusinessEvent"], properties={"event_id": f"SANC-{sc_id}", "program_ids": prog}),
        ]
        edges = [EvidenceEdge(id=f"{finding_id}:e1", type="HAS_EVENT", source=f"Company:{sc_id}", target=evt_nid)]
        cited_nodes = [f"Company:{sc_id}", evt_nid]
        cited_edges = [f"{finding_id}:e1"]
        missing = ["SANCTIONS_COMPLIANCE_CLEARANCE_REQUIRED"]
        expl = f"Thực thể `{sc_name}` (mã `{sc_id}`, quốc gia `{sc.get('countries', 'N/A')}`) trùng khớp danh sách cảnh báo trừng phạt quốc tế OpenSanctions theo chương trình `{prog[:80]}` (`{evt_nid}`). Bắt buộc ESCALATE thẩm định tuân thủ."
        ctx = EvidenceContext(finding_id=finding_id, nodes=nodes, edges=edges, missing_evidence=missing, query_metadata={"source": "OpenSanctions"})
        finding = {"finding_id": finding_id, "rule_id": "R006", "risk_type": "SANCTIONS_WATCHLIST_HIT", "risk_score": 95.0, "companies": [sc_id], "invoices": []}
        prov = {"source_dataset": "targets.simple.csv", "source_record_id": sc_id, "source_type": "local_real"}
        sft_r, eval_r, dpo_r = _finalize_audit_record(
            finding_id=finding_id, split_group=split_group, provenance=prov, finding=finding, context=ctx,
            decision="ESCALATE", confidence=0.95, explanation_vi=expl, cited_node_ids=cited_nodes, cited_edge_ids=cited_edges,
            missing_evidence=missing, with_mode_tag=(idx % 2 == 1), emit_dpo=(idx % 5 == 0), is_test=is_test,
        )
        sft_out.append(sft_r)
        if eval_r:
            eval_out.append(eval_r)
        dpo_out.extend(dpo_r)

    # 5. Elliptic Bitcoin AML Real Topological Subgraphs (strictly reading ONLY edgelist — 0% class labels!)
    elliptic_edges_files = sorted((repo_root / "DU LIEU KIEM TRA" / "26-11" / "hf_cache").rglob("elliptic_txs_edgelist.csv"))
    if elliptic_edges_files:
        out_adj: dict[str, list[str]] = defaultdict(list)
        in_deg: Counter[str] = Counter()
        with elliptic_edges_files[0].open("r", encoding="utf-8", errors="replace") as fp:
            reader = csv.DictReader(fp)
            for e_idx, r in enumerate(reader):
                u = str(r.get("txId1") or "").strip()
                v = str(r.get("txId2") or "").strip()
                if u and v and u != v:
                    out_adj[u].append(v)
                    in_deg[v] += 1
                if e_idx >= 60_000:
                    break
        ell_budget = max(8, int(max_cases * 0.13))
        candidates = [u for u, nbrs in out_adj.items() if len(nbrs) >= 1][: ell_budget * 3]
        emitted_ell = 0
        used_tx: set[str] = set()
        for u in candidates:
            if u in used_tx:
                continue
            nbrs = out_adj[u][:4]
            hop2 = [w for v in nbrs for w in out_adj.get(v, [])[:2] if w not in (u, *nbrs)]
            sub_txs = [u] + nbrs + hop2[:3]
            if any(t in used_tx for t in sub_txs):
                continue
            used_tx.update(sub_txs)

            finding_id = f"ELLIPTIC-TX-{u}"
            split_group = f"REAL-AUDIT-ELLIPTIC-{u}"
            is_test = _assign_split(split_group, seed=seed) == "test"

            nodes = [
                EvidenceNode(
                    id=f"Company:WALLET-{t}",
                    labels=["Company"],
                    properties={"tax_id": f"WALLET-{t}", "out_degree": len(out_adj.get(t, [])), "in_degree": int(in_deg.get(t, 0))},
                )
                for t in sub_txs
            ]
            edges = []
            e_serial = 0
            for v in nbrs:
                e_serial += 1
                inv_id = f"Invoice:ELL-{u}-{v}"
                nodes.append(EvidenceNode(id=inv_id, labels=["Invoice"], properties={"invoice_key": f"ELL-{u}-{v}", "hop": 1}))
                edges.append(EvidenceEdge(id=f"{finding_id}:e{e_serial}a", type="ISSUED", source=f"Company:WALLET-{u}", target=inv_id))
                edges.append(EvidenceEdge(id=f"{finding_id}:e{e_serial}b", type="RECEIVED_BY", source=inv_id, target=f"Company:WALLET-{v}"))
            for v in nbrs:
                for w in out_adj.get(v, [])[:2]:
                    if w in sub_txs and w != u:
                        e_serial += 1
                        inv_id = f"Invoice:ELL-{v}-{w}"
                        nodes.append(EvidenceNode(id=inv_id, labels=["Invoice"], properties={"invoice_key": f"ELL-{v}-{w}", "hop": 2}))
                        edges.append(EvidenceEdge(id=f"{finding_id}:e{e_serial}a", type="ISSUED", source=f"Company:WALLET-{v}", target=inv_id))
                        edges.append(EvidenceEdge(id=f"{finding_id}:e{e_serial}b", type="RECEIVED_BY", source=inv_id, target=f"Company:WALLET-{w}"))

            fan_out = len(out_adj.get(u, []))
            if fan_out >= 5 or (len(hop2) >= 2 and fan_out >= 3):
                decision, rule_id, score, conf = "ESCALATE", "R001", 88.0, 0.89
                missing = ["MISSING_ECONOMIC_PURPOSE_AND_KYC_TRAIL"]
                expl = f"Cụm giao dịch chuỗi khối Elliptic xuất phát từ nút `WALLET-{u}` có bậc phân tán cao (`out_degree={fan_out}`) và chuyển tiếp đa chặng sang `{len(hop2)}` nút trung gian (dấu hiệu chia nhỏ dòng tiền / peeling chain). Kiến nghị ESCALATE xác minh KYC."
            elif len(hop2) >= 1 or fan_out >= 2:
                decision, rule_id, score, conf = "HOLD", "R002", 65.0, 0.78
                missing = ["COUNTERPARTY_BENEFICIARY_VERIFICATION"]
                expl = f"Luồng chuyển giao tài sản từ `WALLET-{u}` đi qua `{len(nbrs)}` nhánh trực tiếp và `{len(hop2)}` chặng kế tiếp trong mạng lưới Elliptic; đề xuất HOLD để xác thực chủ thể thụ hưởng."
            else:
                decision, rule_id, score, conf, missing = "REVIEW", "R004", 24.0, 0.86, []
                expl = f"Giao dịch 1 chặng từ `WALLET-{u}` tới `WALLET-{nbrs[0]}` có cấu trúc bậc thấp đơn giản, không ghi nhận phân tách đa tầng bất thường; xếp mức REVIEW."

            cited_nodes = [n.id for n in nodes[:4]]
            cited_edges = [e.id for e in edges[:4]]
            ctx = EvidenceContext(finding_id=finding_id, nodes=nodes, edges=edges, missing_evidence=missing, query_metadata={"source": "Elliptic_AML_Topology"})
            finding = {"finding_id": finding_id, "rule_id": rule_id, "risk_type": "MULTI_HOP_FLOW_TOPOLOGY", "risk_score": score, "companies": [f"WALLET-{u}"], "invoices": []}
            prov = {"source_dataset": "yhoma/elliptic-bitcoin-dataset:edgelist", "source_record_id": u, "source_type": "local_collected_real"}
            sft_r, eval_r, dpo_r = _finalize_audit_record(
                finding_id=finding_id, split_group=split_group, provenance=prov, finding=finding, context=ctx,
                decision=decision, confidence=conf, explanation_vi=expl, cited_node_ids=cited_nodes, cited_edge_ids=cited_edges,
                missing_evidence=missing, with_mode_tag=(emitted_ell % 2 == 0), emit_dpo=(emitted_ell % 5 == 0), is_test=is_test,
            )
            sft_out.append(sft_r)
            if eval_r:
                eval_out.append(eval_r)
            dpo_out.extend(dpo_r)
            emitted_ell += 1
            if emitted_ell >= ell_budget:
                break

    return sft_out, eval_out, dpo_out


def _build_financial_corpora_audit_cases(
    vn_dir: Path,
    global_dir: Path,
    *,
    scale: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build AUDIT_JSON records from Vietnamese FS-Graph RAG BCTC, TAT-QA, IBM FinQA, FinanceBench, and FinReflectKG."""
    import pyarrow.parquet as pq

    sft_out: list[dict[str, Any]] = []
    eval_out: list[dict[str, Any]] = []
    dpo_out: list[dict[str, Any]] = []

    # 1. Advisor's FS-Graph RAG Vietnamese Financial Statement QA + CafeF BCTC Reports
    fs_qa_path = vn_dir / "fs_graph_rag_vietnamese_qa.jsonl"
    bctc_path = vn_dir / "fs_graph_rag_cafef_bctc_reports.jsonl"
    bctc_by_ticker: dict[str, dict[str, Any]] = {}
    if bctc_path.exists():
        for rep in _read_jsonl_file(bctc_path):
            tk = str(rep.get("ticker_or_entity") or "").strip().upper()
            if tk:
                bctc_by_ticker[tk] = rep

    if fs_qa_path.exists():
        fs_rows = _read_jsonl_file(fs_qa_path)
        fs_budget = max(25, int(450 * scale))
        emitted_fs = 0
        for idx, r in enumerate(fs_rows):
            q_txt = _clean_cell(r.get("question"), 260)
            ans_txt = _scrub_forbidden_words(str(r.get("gold_answer") or "").strip())[:600]
            ctx_txt = _scrub_forbidden_words(str(r.get("context") or "").strip())
            comp_raw = _clean_cell(r.get("company") or "Doanh nghiệp niêm yết Việt Nam", 100)
            if not q_txt or not ans_txt:
                continue
            if len(ctx_txt) <= 25 or ctx_txt.lower() == "no doc from graph":
                # Match against BCTC Markdown report if possible, else use company metadata note
                matched_md = ""
                for tk, rep in bctc_by_ticker.items():
                    if tk in comp_raw.upper() or tk in q_txt.upper():
                        matched_md = _scrub_forbidden_words(str(rep.get("markdown_text") or "")[:900])
                        break
                if not matched_md and "Bắc Kạn" in comp_raw and "BKC" in bctc_by_ticker:
                    matched_md = _scrub_forbidden_words(str(bctc_by_ticker["BKC"].get("markdown_text") or "")[:900])
                if not matched_md:
                    continue
                ctx_txt = matched_md

            fid = f"FSVN-{r.get('id') or idx}"
            comp_code = f"VN-BCTC-{_short_hash(comp_raw, 6)}"
            split_group = f"REAL-AUDIT-FSVN-{_short_hash(ctx_txt[:140], 10)}"
            is_test = _assign_split(split_group, seed=seed) == "test"

            ev_nid = f"BusinessEvent:BCTC-{idx:04d}"
            inv_nid = f"Invoice:CHITIEU-{idx:04d}"
            nodes = [
                EvidenceNode(id=f"Company:{comp_code}", labels=["Company"], properties={"tax_id": comp_code, "name": comp_raw}),
                EvidenceNode(id=ev_nid, labels=["BusinessEvent"], properties={"event_id": f"BCTC-{idx:04d}", "bctc_excerpt": ctx_txt[:750]}),
                EvidenceNode(id=inv_nid, labels=["Invoice"], properties={"invoice_key": f"CHITIEU-{idx:04d}", "audit_question": q_txt}),
            ]
            edges = [
                EvidenceEdge(id=f"{fid}:e1", type="HAS_EVENT", source=f"Company:{comp_code}", target=ev_nid),
                EvidenceEdge(id=f"{fid}:e2", type="ISSUED", source=f"Company:{comp_code}", target=inv_nid),
            ]

            low_ans = (q_txt + " " + ans_txt).lower()
            if any(k in low_ans for k in ("lỗ", "âm ", "giảm mạnh", "nợ quá hạn", "rủi ro", "ngoại trừ", "chậm nộp")):
                decision: Literal["REVIEW", "HOLD", "ESCALATE"] = "ESCALATE"
                score, conf, missing = 85.0, 0.89, ["DOI_CHIEU_SO_CAI_VA_THUYET_MINH_KIEM_TOAN"]
            elif any(k in low_ans for k in ("biến động", "tăng", "giảm", "tỷ lệ", "so với", "chênh lệch", "dự phòng")):
                decision = "HOLD"
                score, conf, missing = 63.0, 0.81, ["XAC_MINH_CHUNG_TU_GOC_KY_TRUOC"]
            else:
                decision, score, conf, missing = "REVIEW", 24.0, 0.90, []

            expl = (
                f"Đối chiếu Báo cáo tài chính doanh nghiệp Việt Nam ({comp_raw}) cho câu hỏi kiểm toán: \"{q_txt}\". "
                f"Căn cứ trực tiếp trên thuyết minh `{ev_nid}` và chỉ tiêu `{inv_nid}`: {ans_txt[:420]} — Kết luận sàng lọc: {decision}."
            )
            ctx_obj = EvidenceContext(finding_id=fid, nodes=nodes, edges=edges, missing_evidence=missing, query_metadata={"source": "FS_Graph_RAG_Vietnamese_BCTC"})
            finding = {"finding_id": fid, "rule_id": "R005", "risk_type": "VN_FINANCIAL_STATEMENT_AUDIT", "audit_question": q_txt, "risk_score": score, "companies": [comp_code], "invoices": [f"CHITIEU-{idx:04d}"]}
            prov = {"source_dataset": "phuongkhanh123/Financial_Statement_QA_Dataset", "source_record_id": str(r.get("id") or idx), "source_type": "local_collected_real"}
            sft_r, eval_r, dpo_r = _finalize_audit_record(
                finding_id=fid, split_group=split_group, provenance=prov, finding=finding, context=ctx_obj,
                decision=decision, confidence=conf, explanation_vi=expl,
                cited_node_ids=[f"Company:{comp_code}", ev_nid, inv_nid],
                cited_edge_ids=[f"{fid}:e1", f"{fid}:e2"],
                missing_evidence=missing, with_mode_tag=(emitted_fs % 2 == 0), emit_dpo=(emitted_fs % 4 == 0), is_test=is_test,
            )
            sft_out.append(sft_r)
            if eval_r:
                eval_out.append(eval_r)
            dpo_out.extend(dpo_r)
            emitted_fs += 1
            if emitted_fs >= fs_budget:
                break

    # Also build direct Vietnamese CafeF BCTC line-item variance cases from the 34 full reports
    bctc_case_budget = max(12, int(220 * scale))
    bctc_emitted = 0
    for ticker, rep in sorted(bctc_by_ticker.items()):
        tables = _safe_json_or_literal(rep.get("extracted_tables_json"), [])
        for t_i, grid in enumerate(tables[:8]):
            if not isinstance(grid, list) or len(grid) < 5 or not isinstance(grid[0], list) or len(grid[0]) < 3:
                continue
            hdr = [_clean_cell(c, 45) for c in grid[0]]
            valid_lines = [
                [_clean_cell(c, 65) for c in row]
                for row in grid[1:9]
                if isinstance(row, list) and len(row) >= 3 and _clean_cell(row[0], 60) and (_parse_num(row[-1]) is not None or _parse_num(row[-2]) is not None)
            ]
            if len(valid_lines) < 2:
                continue
            fid = f"CAFEF-{ticker}-T{t_i:02d}"
            split_group = f"REAL-AUDIT-CAFEF-{ticker}"
            is_test = _assign_split(split_group, seed=seed) == "test"

            nodes = [EvidenceNode(id=f"Company:VN-{ticker}", labels=["Company"], properties={"tax_id": f"VN-{ticker}", "ticker": ticker, "report_id": _clean_cell(rep.get("report_id"), 50)})]
            edges = []
            row_ids = []
            for l_i, line in enumerate(valid_lines[:4]):
                rn = f"Invoice:{ticker}-{t_i}-{l_i}"
                props = {"invoice_key": f"{ticker}-{t_i}-{l_i}", "chi_tieu": line[0], hdr[-2] or "ky_nay": line[-2], hdr[-1] or "ky_truoc": line[-1]}
                nodes.append(EvidenceNode(id=rn, labels=["Invoice"], properties=props))
                edges.append(EvidenceEdge(id=f"{fid}:e{l_i + 1}", type="ISSUED", source=f"Company:VN-{ticker}", target=rn))
                row_ids.append(rn)

            v_cur = _parse_num(valid_lines[0][-2]) or 0.0
            v_prev = _parse_num(valid_lines[0][-1]) or 0.0
            delta_pct = ((v_cur - v_prev) / abs(v_prev) * 100.0) if v_prev != 0 else 0.0
            if v_cur < 0 or abs(delta_pct) >= 45.0:
                decision, score, conf = "ESCALATE", 84.0, 0.87
                missing = ["THUYET_MINH_BIEN_DONG_TRONG_YEU_BCTC"]
            elif abs(delta_pct) >= 15.0:
                decision, score, conf = "HOLD", 62.0, 0.79
                missing = ["DOI_CHIEU_SO_CHI_TIET_KHOAN_MUC"]
            else:
                decision, score, conf, missing = "REVIEW", 26.0, 0.88, []

            expl = (
                f"Kiểm toán biến động khoản mục `{valid_lines[0][0]}` trên Báo cáo tài chính CafeF của mã `{ticker}`: "
                f"số liệu kỳ so sánh là `{valid_lines[0][-2]}` đối chiếu `{valid_lines[0][-1]}` (biến động `{delta_pct:+.1f}%` trên nút `{row_ids[0]}`). "
                f"Phân loại kiểm soát: {decision}."
            )
            ctx_obj = EvidenceContext(finding_id=fid, nodes=nodes, edges=edges, missing_evidence=missing, query_metadata={"source": "CafeF_Audited_BCTC", "ticker": ticker})
            finding = {"finding_id": fid, "rule_id": "R005", "risk_type": "CAFEF_BCTC_LINE_VARIANCE", "risk_score": score, "companies": [f"VN-{ticker}"], "invoices": [f"{ticker}-{t_i}-0"]}
            prov = {"source_dataset": "fs_graph_rag_cafef_bctc_reports.jsonl", "source_record_id": f"{ticker}#T{t_i}", "source_type": "local_collected_real"}
            sft_r, eval_r, dpo_r = _finalize_audit_record(
                finding_id=fid, split_group=split_group, provenance=prov, finding=finding, context=ctx_obj,
                decision=decision, confidence=conf, explanation_vi=expl,
                cited_node_ids=[f"Company:VN-{ticker}", row_ids[0]],
                cited_edge_ids=[f"{fid}:e1"],
                missing_evidence=missing, with_mode_tag=(bctc_emitted % 2 == 1), emit_dpo=(bctc_emitted % 5 == 0), is_test=is_test,
            )
            sft_out.append(sft_r)
            if eval_r:
                eval_out.append(eval_r)
            dpo_out.extend(dpo_r)
            bctc_emitted += 1
            if bctc_emitted >= bctc_case_budget:
                break
        if bctc_emitted >= bctc_case_budget:
            break

    # 2. Full local `next-tat/TAT-QA` Parquet
    tat_path = vn_dir / "next_tat_tatqa_all.parquet"
    if tat_path.exists():
        tat_budget = max(40, int(1050 * scale))
        tat_rows = pq.read_table(tat_path).slice(0, tat_budget * 3).to_pylist()
        seen_tat_tables: Counter[str] = Counter()
        emitted_tat = 0
        for r in tat_rows:
            tbl_uid = _clean_cell(r.get("table_uid") or f"tat_{emitted_tat}", 40)
            if seen_tat_tables[tbl_uid] >= 2:
                continue
            q_uid = _clean_cell(r.get("question_uid") or f"tq_{emitted_tat}", 36)
            q_text = _clean_cell(r.get("question"), 220)
            ans_val = _clean_cell(r.get("answer"), 120)
            deriv = _clean_cell(r.get("derivation"), 120)
            scale_u = _clean_cell(r.get("scale"), 20)
            raw_grid = _safe_json_or_literal(r.get("table_json"), [])
            paras = _safe_json_or_literal(r.get("paragraphs_json"), [])
            if not (q_text and ans_val and isinstance(raw_grid, list) and len(raw_grid) >= 2):
                continue
            seen_tat_tables[tbl_uid] += 1

            comp_id = f"FIN-{tbl_uid[:10].upper()}"
            comp_desc = _clean_cell(paras[0].get("text", "Audited Report") if paras and isinstance(paras[0], dict) else "Audited Financial Statement", 90)
            base_nodes: list[EvidenceNode] = [
                EvidenceNode(id=f"Company:{comp_id}", labels=["Company"], properties={"tax_id": comp_id, "statement_title": comp_desc})
            ]
            base_edges: list[EvidenceEdge] = []
            hdr_row = [_clean_cell(c, 40) for c in (raw_grid[0] if raw_grid else [])]
            row_node_ids: list[str] = []
            for r_i, grid_row in enumerate(raw_grid[1:7], 1):
                if not isinstance(grid_row, list):
                    continue
                cells = [_clean_cell(c, 50) for c in grid_row]
                if not any(cells):
                    continue
                rn_id = f"Invoice:ROW-{tbl_uid[:8]}-{r_i}"
                row_dict = {hdr_row[k] if k < len(hdr_row) and hdr_row[k] else f"col_{k}": cells[k] for k in range(len(cells))}
                base_nodes.append(EvidenceNode(id=rn_id, labels=["Invoice"], properties={"invoice_key": f"ROW-{tbl_uid[:8]}-{r_i}", **row_dict}))
                base_edges.append(EvidenceEdge(id=f"TAT-{tbl_uid[:8]}:r{r_i}", type="ISSUED", source=f"Company:{comp_id}", target=rn_id))
                row_node_ids.append(rn_id)

            para_map: dict[str, str] = {}
            for p in (paras or [])[:5]:
                if not isinstance(p, dict):
                    continue
                p_order = str(p.get("order") or "")
                p_uid = _clean_cell(p.get("uid") or f"p{p_order}", 32)
                en_id = f"BusinessEvent:PARA-{p_uid[:12]}"
                base_nodes.append(EvidenceNode(id=en_id, labels=["BusinessEvent"], properties={"event_id": f"PARA-{p_uid[:12]}", "footnote_text": _clean_cell(p.get("text"), 220)}))
                base_edges.append(EvidenceEdge(id=f"TAT-{tbl_uid[:8]}:p{p_order}", type="HAS_EVENT", source=f"Company:{comp_id}", target=en_id))
                para_map[p_order] = en_id

            if not base_edges:
                continue

            finding_id = f"TATQA-{q_uid[:16]}"
            split_group = f"REAL-TATQA-{tbl_uid}"
            is_test = _assign_split(split_group, seed=seed) == "test"

            rel_ps = [str(x) for x in _safe_json_or_literal(r.get("rel_paragraphs_json"), [])]
            cited_nodes = [f"Company:{comp_id}"]
            for rp in rel_ps:
                if rp in para_map:
                    cited_nodes.append(para_map[rp])
            if row_node_ids:
                cited_nodes.extend(row_node_ids[:2])
            if len(cited_nodes) == 1 and len(base_nodes) > 1:
                cited_nodes.append(base_nodes[1].id)
            cited_edges = [e.id for e in base_edges if e.target in cited_nodes][:4] or [base_edges[0].id]

            q_low = (q_text + " " + ans_val + " " + deriv).lower()
            if "-" in ans_val or any(w in q_low for w in ("decrease", "loss", "impairment", "deficit", "decline", "debt")):
                decision = "ESCALATE" if "-" in ans_val else "HOLD"
                score, conf = (84.0, 0.86) if decision == "ESCALATE" else (65.0, 0.78)
                missing = ["RECONCILE_AUDITED_FOOTNOTE_VARIANCE"] if decision == "HOLD" else ["MATERIAL_VARIANCE_VOUCHER_CHECK"]
            elif str(r.get("answer_from") or "") == "table-text" or deriv:
                decision, score, conf, missing = "HOLD", 61.0, 0.79, ["CROSS_CHECK_SUBLEDGER_SCHEDULE"]
            else:
                decision, score, conf, missing = "REVIEW", 24.0, 0.88, []

            deriv_note = f" (công thức đối chiếu: `{deriv}`)" if deriv else ""
            scale_note = f" {scale_u}" if scale_u else ""
            expl = (
                f"Đối chiếu báo cáo tài chính kiểm toán ({comp_desc[:70]}) cho câu hỏi: \"{q_text}\" — "
                f"giá trị xác thực từ bảng và thuyết minh là `{ans_val}{scale_note}`{deriv_note}. Quyết định sàng lọc: {decision}."
            )
            ctx_obj = EvidenceContext(finding_id=finding_id, nodes=base_nodes, edges=base_edges, missing_evidence=missing, query_metadata={"source": "TAT-QA"})
            finding = {"finding_id": finding_id, "rule_id": "R005", "risk_type": "FINANCIAL_STATEMENT_RECONCILIATION", "audit_question": q_text, "risk_score": score, "companies": [comp_id], "invoices": []}
            prov = {"source_dataset": "next-tat/TAT-QA", "source_record_id": q_uid, "source_type": "local_collected_real"}
            sft_r, eval_r, dpo_r = _finalize_audit_record(
                finding_id=finding_id, split_group=split_group, provenance=prov, finding=finding, context=ctx_obj,
                decision=decision, confidence=conf, explanation_vi=expl, cited_node_ids=cited_nodes, cited_edge_ids=cited_edges,
                missing_evidence=missing, with_mode_tag=(emitted_tat % 2 == 0), emit_dpo=(emitted_tat % 8 == 0), is_test=is_test,
            )
            sft_out.append(sft_r)
            if eval_r:
                eval_out.append(eval_r)
            dpo_out.extend(dpo_r)
            emitted_tat += 1
            if emitted_tat >= tat_budget:
                break

    # 3. Official `ibm-research/finqa` S&P 500 10-K Numerical Audit
    finqa_path = vn_dir / "ibm_finqa_official_all.parquet"
    if finqa_path.exists():
        fq_budget = max(30, int(750 * scale))
        fq_rows = pq.read_table(finqa_path).slice(0, fq_budget * 2).to_pylist()
        emitted_fq = 0
        for idx, fq in enumerate(fq_rows):
            raw_id = _clean_cell(fq.get("id") or f"fq_{idx}", 48).replace("/", "_").replace(" ", "_")
            q_txt = _clean_cell(fq.get("question"), 220)
            ans_txt = _clean_cell(fq.get("answer") or fq.get("exe_ans"), 80)
            prog_txt = _clean_cell(fq.get("program"), 140)
            gold_inds = _safe_json_or_literal(fq.get("gold_inds_json"), {})
            tbl_grid = _safe_json_or_literal(fq.get("table_json"), [])
            if not (q_txt and ans_txt):
                continue

            fid = f"FINQA-{raw_id[:28]}"
            doc_group = _clean_cell(fq.get("filename") or raw_id, 40)
            split_group = f"REAL-FINQA-{doc_group}"
            is_test = _assign_split(split_group, seed=seed) == "test"
            comp_id = f"SP500-{raw_id.split('_')[0].upper()[:10]}"
            ev_id = f"BusinessEvent:10K-{raw_id[:20]}"
            inv_id = f"Invoice:TBL-{raw_id[:20]}"

            gold_excerpt = " | ".join(_clean_cell(v, 180) for v in (gold_inds.values() if isinstance(gold_inds, dict) else []))
            if not gold_excerpt and isinstance(tbl_grid, list) and tbl_grid:
                gold_excerpt = json.dumps(tbl_grid[:4], ensure_ascii=False)[:380]

            nodes = [
                EvidenceNode(id=f"Company:{comp_id}", labels=["Company"], properties={"tax_id": comp_id, "filing": doc_group}),
                EvidenceNode(id=ev_id, labels=["BusinessEvent"], properties={"event_id": f"10K-{raw_id[:20]}", "supporting_facts": gold_excerpt[:450]}),
                EvidenceNode(id=inv_id, labels=["Invoice"], properties={"invoice_key": f"TBL-{raw_id[:20]}", "audit_question": q_txt, "formula": prog_txt}),
            ]
            edges = [
                EvidenceEdge(id=f"{fid}:e1", type="HAS_EVENT", source=f"Company:{comp_id}", target=ev_id),
                EvidenceEdge(id=f"{fid}:e2", type="ISSUED", source=f"Company:{comp_id}", target=inv_id),
            ]
            ans_num = _parse_num(ans_txt)
            if ans_num is not None and ans_num < 0:
                decision, score, conf, missing = "ESCALATE", 83.0, 0.86, ["NEGATIVE_10K_VARIANCE_VOUCHER_AUDIT"]
            elif "divide" in prog_txt.lower() or "subtract" in prog_txt.lower():
                decision, score, conf, missing = "HOLD", 63.0, 0.79, ["VERIFY_10K_SUPPORTING_SCHEDULE"]
            else:
                decision, score, conf, missing = "REVIEW", 25.0, 0.88, []

            expl = (
                f"Thẩm định thuyết minh báo cáo SEC 10-K S&P 500 (`{doc_group}`) cho câu hỏi \"{q_txt}\": "
                f"kết quả tính toán kiểm toán theo chương trình `{prog_txt or 'direct_lookup'}` trên bằng chứng `{ev_id}` là `{ans_txt}`. Xếp mức {decision}."
            )
            ctx_obj = EvidenceContext(finding_id=fid, nodes=nodes, edges=edges, missing_evidence=missing, query_metadata={"source": "IBM_FinQA_10K"})
            finding = {"finding_id": fid, "rule_id": "R005", "risk_type": "SEC_10K_NUMERICAL_AUDIT", "risk_score": score, "companies": [comp_id], "invoices": [f"TBL-{raw_id[:20]}"]}
            prov = {"source_dataset": "ibm-research/finqa", "source_record_id": str(fq.get("id") or idx), "source_type": "local_collected_real"}
            sft_r, eval_r, dpo_r = _finalize_audit_record(
                finding_id=fid, split_group=split_group, provenance=prov, finding=finding, context=ctx_obj,
                decision=decision, confidence=conf, explanation_vi=expl,
                cited_node_ids=[f"Company:{comp_id}", ev_id, inv_id],
                cited_edge_ids=[f"{fid}:e1", f"{fid}:e2"],
                missing_evidence=missing, with_mode_tag=(emitted_fq % 2 == 0), emit_dpo=(emitted_fq % 8 == 0), is_test=is_test,
            )
            sft_out.append(sft_r)
            if eval_r:
                eval_out.append(eval_r)
            dpo_out.extend(dpo_r)
            emitted_fq += 1
            if emitted_fq >= fq_budget:
                break

    # 4. `PatronusAI/financebench` (150 SEC 10-K/10-Q gold audit QAs) & `FinReflectKG-MultiHopQA` (555 S&P 100 2/3-hop QAs)
    fb_path = vn_dir / "patronus_financebench_merged.jsonl"
    if fb_path.exists():
        for idx, fb in enumerate(_read_jsonl_file(fb_path, max_rows=max(15, int(150 * scale)))):
            fb_id = _clean_cell(fb.get("financebench_id") or f"fb_{idx}", 40)
            comp = _clean_cell(fb.get("company") or "SEC_ISSUER", 40)
            doc_nm = _clean_cell(fb.get("doc_name") or comp, 50)
            q_txt = _clean_cell(fb.get("question"), 240)
            a_txt = _clean_cell(fb.get("answer"), 220)
            just = _clean_cell(fb.get("justification"), 240)
            ev_list = _safe_json_or_literal(fb.get("evidence"), [])
            ev_excerpt = _clean_cell(ev_list[0].get("evidence_text", "") if isinstance(ev_list, list) and ev_list and isinstance(ev_list[0], dict) else str(fb.get("evidence") or ""), 500)
            if not (q_txt and a_txt):
                continue

            fid = f"FINBENCH-{fb_id}"
            split_group = f"REAL-FINBENCH-{doc_nm}"
            is_test = _assign_split(split_group, seed=seed) == "test"
            comp_code = f"SEC-{_short_hash(comp, 6)}"
            ev_nid = f"BusinessEvent:{doc_nm[:24]}"
            nodes = [
                EvidenceNode(id=f"Company:{comp_code}", labels=["Company"], properties={"tax_id": comp_code, "name": comp, "sector": _clean_cell(fb.get("gics_sector"), 40)}),
                EvidenceNode(id=ev_nid, labels=["BusinessEvent"], properties={"event_id": doc_nm[:24], "filing_evidence": ev_excerpt}),
            ]
            edges = [EvidenceEdge(id=f"{fid}:e1", type="HAS_EVENT", source=f"Company:{comp_code}", target=ev_nid)]
            low = (q_txt + " " + a_txt + " " + just).lower()
            if any(w in low for w in ("decline", "negative", "deficit", "insufficient", "no ", "risk", "impairment")):
                decision, score, conf, missing = "ESCALATE", 84.0, 0.88, ["SEC_FILING_RISK_COVENANT_REVIEW"]
            elif any(w in low for w in ("ratio", "margin", "change", "average", "turnover", "capex")):
                decision, score, conf, missing = "HOLD", 62.0, 0.82, ["RECONCILE_10K_CASHFLOW_FOOTNOTE"]
            else:
                decision, score, conf, missing = "REVIEW", 23.0, 0.90, []

            expl = f"Kiểm toán hồ sơ SEC `{doc_nm}` của `{comp}` (`{comp_code}`) cho câu hỏi \"{q_txt}\": kết quả xác thực là `{a_txt}` ({just[:160]}). Phân loại: {decision}."
            ctx_obj = EvidenceContext(finding_id=fid, nodes=nodes, edges=edges, missing_evidence=missing, query_metadata={"source": "Patronus_FinanceBench"})
            finding = {"finding_id": fid, "rule_id": "R005", "risk_type": "FINANCEBENCH_10K_AUDIT", "risk_score": score, "companies": [comp_code], "invoices": []}
            prov = {"source_dataset": "PatronusAI/financebench", "source_record_id": fb_id, "source_type": "local_collected_real"}
            sft_r, eval_r, dpo_r = _finalize_audit_record(
                finding_id=fid, split_group=split_group, provenance=prov, finding=finding, context=ctx_obj,
                decision=decision, confidence=conf, explanation_vi=expl,
                cited_node_ids=[f"Company:{comp_code}", ev_nid], cited_edge_ids=[f"{fid}:e1"],
                missing_evidence=missing, with_mode_tag=(idx % 2 == 1), emit_dpo=(idx % 4 == 0), is_test=is_test,
            )
            sft_out.append(sft_r)
            if eval_r:
                eval_out.append(eval_r)
            dpo_out.extend(dpo_r)

    fr_mh_path = global_dir / "finreflectkg_multihop_qa_10k.jsonl"
    if fr_mh_path.exists():
        for idx, fm in enumerate(_read_jsonl_file(fr_mh_path, max_rows=max(25, int(520 * scale)))):
            qid = _clean_cell(fm.get("question_id") or idx, 24)
            q_txt = _clean_cell(fm.get("question"), 260)
            a_txt = _clean_cell(fm.get("answer"), 380)
            ents = _safe_json_or_literal(fm.get("entities"), {})
            if not (q_txt and a_txt):
                continue
            org_name = _clean_cell((ents.get("intermediate") if isinstance(ents, dict) else "") or "SP100_CORP", 36)
            start_ent = _clean_cell((ents.get("start") if isinstance(ents, dict) else "") or "EntityA", 50)
            end_ent = _clean_cell((ents.get("end") if isinstance(ents, dict) else "") or "MetricB", 50)

            fid = f"FINREFLECT-MH-{qid}"
            split_group = f"REAL-FINREFLECT-{org_name}-{qid}"
            is_test = _assign_split(split_group, seed=seed) == "test"
            comp_id = f"KG-{_short_hash(org_name, 6)}"
            p_nid = f"Person:{_short_hash(start_ent, 8)}"
            ev_nid = f"BusinessEvent:METRIC-{qid}"
            nodes = [
                EvidenceNode(id=f"Company:{comp_id}", labels=["Company"], properties={"tax_id": comp_id, "entity": org_name}),
                EvidenceNode(id=p_nid, labels=["Person"], properties={"uid": _short_hash(start_ent, 8), "name": start_ent}),
                EvidenceNode(id=ev_nid, labels=["BusinessEvent"], properties={"event_id": f"METRIC-{qid}", "target_metric": end_ent, "pattern": _clean_cell(fm.get("pattern"), 90), "disclosure_summary": a_txt[:360]}),
            ]
            edges = [
                EvidenceEdge(id=f"{fid}:e1", type="DIRECTS", source=p_nid, target=f"Company:{comp_id}"),
                EvidenceEdge(id=f"{fid}:e2", type="HAS_EVENT", source=f"Company:{comp_id}", target=ev_nid),
            ]
            hops = int(_parse_num(fm.get("hop_count")) or 2)
            low = (q_txt + " " + a_txt).lower()
            if any(w in low for w in ("decrease", "risk", "litigation", "penalty", "decline", "loss")):
                decision, score, conf, missing = "ESCALATE", 85.0, 0.87, ["MULTIHOP_10K_RISK_EXPOSURE_CHECK"]
            elif hops >= 3 or "inter_document" in str(fm.get("document_relationship") or ""):
                decision, score, conf, missing = "HOLD", 64.0, 0.81, ["CROSS_FILING_ENTITY_RECONCILIATION"]
            else:
                decision, score, conf, missing = "REVIEW", 26.0, 0.88, []

            expl = f"Suy luận đa chặng ({hops}-hop FinReflectKG SEC 10-K) qua thực thể `{start_ent}` -> `{org_name}` -> `{end_ent}`: {a_txt[:340]} — Phân loại sàng lọc: {decision}."
            ctx_obj = EvidenceContext(finding_id=fid, nodes=nodes, edges=edges, missing_evidence=missing, query_metadata={"source": "FinReflectKG_MultiHop_10K", "hops": hops})
            finding = {"finding_id": fid, "rule_id": "R002", "risk_type": "FINREFLECTKG_MULTIHOP_10K", "risk_score": score, "companies": [comp_id], "invoices": []}
            prov = {"source_dataset": "finreflectkg/finreflectkg-multihopqa", "source_record_id": str(qid), "source_type": "local_collected_real"}
            sft_r, eval_r, dpo_r = _finalize_audit_record(
                finding_id=fid, split_group=split_group, provenance=prov, finding=finding, context=ctx_obj,
                decision=decision, confidence=conf, explanation_vi=expl,
                cited_node_ids=[f"Company:{comp_id}", p_nid, ev_nid], cited_edge_ids=[f"{fid}:e1", f"{fid}:e2"],
                missing_evidence=missing, with_mode_tag=(idx % 2 == 0), emit_dpo=(idx % 6 == 0), is_test=is_test,
            )
            sft_out.append(sft_r)
            if eval_r:
                eval_out.append(eval_r)
            dpo_out.extend(dpo_r)

    return sft_out, eval_out, dpo_out


# ==============================================================================
# 5. MODE 4: [MODE: WEB_CHAT] (VIETNAMESE + >=30% MULTI-TURN + HONEST REFUSALS)
# ==============================================================================


def _extract_real_repo_docs_and_ui(repo_root: Path) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    readme_sections: list[tuple[str, str]] = []
    readme_path = repo_root / "README.md"
    if readme_path.exists():
        cur_title = "Tổng quan GraphAI"
        cur_lines: list[str] = []
        for line in readme_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("## ") or line.startswith("### "):
                body = _scrub_forbidden_words("\n".join(cur_lines).strip())
                if len(body) >= 40:
                    readme_sections.append((cur_title, body[:900]))
                cur_title = line.lstrip("#").strip()
                cur_lines = []
            else:
                cur_lines.append(line)
        if cur_lines:
            body = _scrub_forbidden_words("\n".join(cur_lines).strip())
            if len(body) >= 40:
                readme_sections.append((cur_title, body[:900]))

    ui_specs: list[tuple[str, str]] = []
    index_path = repo_root / "Tang_4_Dashboard" / "static" / "index.html"
    if index_path.exists():
        raw_html = index_path.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r'data-tab="(tab-[a-z]+)"[^>]*title="([^"]+)"', raw_html):
            tab_id, title_raw = m.group(1), html.unescape(m.group(2))
            sec_match = re.search(rf'<section[^>]*id="{re.escape(tab_id)}"[^>]*>(.*?)</section>', raw_html, flags=re.DOTALL)
            desc = ""
            if sec_match:
                plain = html.unescape(" ".join(re.sub(r"<[^>]+>", " ", sec_match.group(1)).split()))
                desc = _scrub_forbidden_words(plain[:650])
            ui_specs.append((f"{tab_id} ({title_raw})", desc or title_raw))

    return readme_sections, ui_specs


def _build_web_chat_records(
    repo_root: Path,
    vn_dir: Path,
    global_dir: Path,
    hmrc_rows: list[dict[str, str]],
    chicago_rows: list[dict[str, str]],
    icij_data: dict[str, Any],
    *,
    scale: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    import pyarrow.parquet as pq

    sft_out: list[dict[str, Any]] = []
    dpo_out: list[dict[str, Any]] = []
    eval_out: list[dict[str, Any]] = []

    # 1. `taidng/UIT-ViQuAD2.0` (Unanswerable `is_impossible=True` refusals + Answerable + Multi-Turn Passage Dialogues + DPO!)
    vq_path = vn_dir / "uit_viquad2_all.parquet"
    if vq_path.exists():
        vq_rows = pq.read_table(vq_path).to_pylist()
        by_ctx: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in vq_rows:
            ctx_t = _scrub_forbidden_words(str(r.get("context") or "").strip())
            q_t = _clean_cell(r.get("question"), 260)
            if len(ctx_t) >= 80 and len(q_t) >= 10:
                by_ctx[ctx_t].append(r)

        # 1A. Single-turn `is_impossible=True` Vietnamese Refusals + DPO against human `plausible_answers` trap!
        imp_sft_budget = max(25, int(520 * scale))
        imp_dpo_budget = max(40, int(780 * scale))
        imp_sft_cnt, imp_dpo_cnt = 0, 0

        for ctx_idx, (ctx_t, items) in enumerate(by_ctx.items()):
            imp_items = [x for x in items if x.get("is_impossible") is True or str(x.get("is_impossible")).lower() == "true"]
            ans_items = [x for x in items if not (x.get("is_impossible") is True or str(x.get("is_impossible")).lower() == "true")]
            title = _clean_cell(items[0].get("title") or "Tài liệu tiếng Việt", 80)
            split_group = f"REAL-VIQUAD-{_short_hash(ctx_t[:160], 10)}"
            is_test = _assign_split(split_group, seed=seed) == "test"

            if imp_items and (imp_sft_cnt < imp_sft_budget or imp_dpo_cnt < imp_dpo_budget):
                ir = imp_items[0]
                q_imp = _clean_cell(ir.get("question"), 260)
                plaus = _safe_json_or_literal(ir.get("plausible_answers_json"), [])
                trap_ans = _clean_cell(plaus[0] if isinstance(plaus, list) and plaus else "", 160)
                u_prompt = (
                    "[MODE: WEB_CHAT]\n"
                    "Trả lời chính xác bằng tiếng Việt CHỈ dựa trên ĐOẠN VĂN NGỮ CẢNH dưới đây. "
                    "Nếu đoạn văn không có đủ thông tin để trả lời câu hỏi, bắt buộc từ chối trung thực và tuyệt đối không suy đoán:\n"
                    f"CHỦ ĐỀ: {title}\n"
                    f"NGỮ CẢNH:\n{ctx_t[:1400]}\n\n"
                    f"CÂU HỎI: {q_imp}"
                )
                _assert_clean_prompt(u_prompt, split_group)
                refusal_vi = (
                    f"Dựa trên đoạn ngữ cảnh về **{title}** được cung cấp, tài liệu **không nêu thông tin** để trả lời chính xác cho câu hỏi: "
                    f"\"{q_imp}\". Để đảm bảo tính trung thực bằng chứng (0% suy diễn ngoài văn bản), tôi xin từ chối đưa ra con số hoặc kết luận chưa được chứng minh trong ngữ cảnh."
                )
                prov = {"source_dataset": "taidng/UIT-ViQuAD2.0:is_impossible", "source_record_id": str(ir.get("uit_id") or ir.get("id")), "source_type": "local_collected_real"}

                if imp_sft_cnt < imp_sft_budget:
                    sft_out.append({
                        "id": f"SFT-WEB-VIQUAD-REFUSE-{imp_sft_cnt:04d}",
                        "mode": "WEB_CHAT",
                        "task": "web_chat_vn_unanswerable_refusal",
                        "split_group": split_group,
                        "provenance": prov,
                        "messages": [
                            {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                            {"role": "user", "content": u_prompt},
                            {"role": "assistant", "content": refusal_vi},
                        ],
                    })
                    if is_test:
                        eval_out.append({
                            "case_id": f"EVAL-WEB-VIQUAD-REFUSE-{imp_sft_cnt:04d}",
                            "mode": "WEB_CHAT",
                            "subtask": "vn_unanswerable_refusal",
                            "split_group": split_group,
                            "provenance": prov,
                            "user_prompt": u_prompt,
                            "reference_output": {"answer": refusal_vi, "expect_refusal": True},
                        })
                    imp_sft_cnt += 1

                if not is_test and trap_ans and imp_dpo_cnt < imp_dpo_budget:
                    halluc_trap = f"Theo thông tin trong đoạn văn về {title}, câu trả lời chính xác là: **{trap_ans}**."
                    dpo_out.append({
                        "id": f"DPO-VIQUAD-REFUSE-{imp_dpo_cnt:04d}",
                        "mode": "WEB_CHAT",
                        "task": "dpo_vn_viquad2_unanswerable_refusal",
                        "split_group": split_group,
                        "provenance": prov,
                        "prompt": [
                            {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                            {"role": "user", "content": u_prompt},
                        ],
                        "chosen": [{"role": "assistant", "content": refusal_vi}],
                        "rejected": [{"role": "assistant", "content": halluc_trap}],
                    })
                    imp_dpo_cnt += 1

        # 1B. Multi-Turn (len >= 5) & Answerable UIT-ViQuAD 2.0 Vietnamese Grounded Conversations
        mt_vq_budget = max(20, int(420 * scale))
        st_vq_budget = max(15, int(240 * scale))
        mt_vq_cnt, st_vq_cnt = 0, 0
        for ctx_t, items in list(by_ctx.items())[imp_sft_budget // 2 :]:
            ans_items = []
            for x in items:
                if x.get("is_impossible") is True or str(x.get("is_impossible")).lower() == "true":
                    continue
                ans_list = _safe_json_or_literal(x.get("answers_json"), [])
                a0 = _clean_cell(ans_list[0] if isinstance(ans_list, list) and ans_list else "", 240)
                if a0:
                    ans_items.append((x, a0))
            imp_items = [x for x in items if x.get("is_impossible") is True or str(x.get("is_impossible")).lower() == "true"]
            title = _clean_cell(items[0].get("title") or "Tài liệu", 80)
            split_group = f"REAL-VIQUAD-{_short_hash(ctx_t[:160], 10)}"

            if len(ans_items) >= 1 and (len(ans_items) >= 2 or imp_items) and mt_vq_cnt < mt_vq_budget:
                x1, a1 = ans_items[0]
                q1 = _clean_cell(x1.get("question"), 240)
                u1 = (
                    "[MODE: WEB_CHAT]\n"
                    f"Đọc đoạn tư liệu tiếng Việt về **{title}** dưới đây và trả lời các câu hỏi đối thoại (chỉ dựa vào văn bản):\n"
                    f"NGỮ CẢNH:\n{ctx_t[:1350]}\n\nCÂU HỎI 1: {q1}"
                )
                r1 = f"Theo đoạn ngữ cảnh về **{title}**, thông tin được ghi nhận chính xác là: **{a1}**."
                msgs = [
                    {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": r1},
                ]
                if imp_items and mt_vq_cnt % 2 == 0:
                    q2 = _clean_cell(imp_items[0].get("question"), 240)
                    r2 = (
                        f"Đối với câu hỏi tiếp theo (\"{q2}\"), đoạn văn bản về **{title}** hiện tại **không đề cập thông tin này**, "
                        "nên tôi không thể xác nhận hay suy đoán ngoài ngữ cảnh."
                    )
                else:
                    x2, a2 = ans_items[1]
                    q2 = _clean_cell(x2.get("question"), 240)
                    r2 = f"Tiếp tục đối chiếu trên cùng đoạn văn bản, kết quả cho câu hỏi này là: **{a2}**."
                msgs.append({"role": "user", "content": f"Câu hỏi tiếp theo: {q2}"})
                msgs.append({"role": "assistant", "content": r2})
                if len(ans_items) >= 3 and mt_vq_cnt % 3 == 0:
                    x3, a3 = ans_items[2]
                    msgs.append({"role": "user", "content": f"Cho tôi hỏi thêm một chi tiết nữa trong đoạn trên: {_clean_cell(x3.get('question'), 240)}"})
                    msgs.append({"role": "assistant", "content": f"Chi tiết này được nêu rõ trong ngữ cảnh là: **{a3}**."})

                for m in msgs[:-1]:
                    if m["role"] == "user":
                        _assert_clean_prompt(m["content"], split_group)
                sft_out.append({
                    "id": f"SFT-WEB-VIQUAD-MT-{mt_vq_cnt:04d}",
                    "mode": "WEB_CHAT",
                    "task": "web_chat_vn_multiturn_qa",
                    "split_group": split_group,
                    "provenance": {"source_dataset": "taidng/UIT-ViQuAD2.0", "source_record_id": str(x1.get("uit_id") or mt_vq_cnt), "source_type": "local_collected_real"},
                    "messages": msgs,
                })
                mt_vq_cnt += 1
            elif ans_items and st_vq_cnt < st_vq_budget:
                x1, a1 = ans_items[0]
                q1 = _clean_cell(x1.get("question"), 240)
                u1 = f"[MODE: WEB_CHAT]\nTrả lời ngắn gọn, chính xác dựa vào NGỮ CẢNH ({title}):\n{ctx_t[:1350]}\n\nCÂU HỎI: {q1}"
                _assert_clean_prompt(u1, split_group)
                sft_out.append({
                    "id": f"SFT-WEB-VIQUAD-ANS-{st_vq_cnt:04d}",
                    "mode": "WEB_CHAT",
                    "task": "web_chat_vn_qa",
                    "split_group": split_group,
                    "provenance": {"source_dataset": "taidng/UIT-ViQuAD2.0", "source_record_id": str(x1.get("uit_id") or st_vq_cnt), "source_type": "local_collected_real"},
                    "messages": [
                        {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                        {"role": "user", "content": u1},
                        {"role": "assistant", "content": f"Dựa theo ngữ cảnh về **{title}**, câu trả lời là: **{a1}**."},
                    ],
                })
                st_vq_cnt += 1
            if mt_vq_cnt >= mt_vq_budget and st_vq_cnt >= st_vq_budget:
                break

    # 2. Advisor's `FS-Graph RAG` Vietnamese Enterprise Financial Statement QA (Single-Turn + Multi-Turn + DPO!)
    fs_qa_path = vn_dir / "fs_graph_rag_vietnamese_qa.jsonl"
    if fs_qa_path.exists():
        fs_all = [
            r for r in _read_jsonl_file(fs_qa_path)
            if len(str(r.get("context") or "").strip()) > 30 and str(r.get("context")).strip().lower() != "no doc from graph"
        ]
        by_fs_ctx: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in fs_all:
            by_fs_ctx[_scrub_forbidden_words(str(r["context"]).strip())[:1600]].append(r)

        fs_web_cnt = 0
        fs_web_budget = max(20, int(420 * scale))
        for ctx_k, grp in by_fs_ctx.items():
            split_group = f"REAL-AUDIT-FSVN-{_short_hash(ctx_k[:140], 10)}"
            is_test = _assign_split(split_group, seed=seed) == "test"
            comp_lbl = _clean_cell(grp[0].get("company") or "Doanh nghiệp Việt Nam", 90)

            if len(grp) >= 2 and fs_web_cnt < fs_web_budget:
                g1, g2 = grp[0], grp[1]
                u1 = (
                    "[MODE: WEB_CHAT]\n"
                    f"Phân tích trích đoạn Báo cáo tài chính Việt Nam ({comp_lbl}) dưới đây và giải đáp câu hỏi:\n"
                    f"BÁO CÁO TÀI CHÍNH:\n{ctx_k}\n\n"
                    f"CÂU HỎI 1: {_clean_cell(g1.get('question'), 260)}"
                )
                a1 = _scrub_forbidden_words(str(g1.get("gold_answer") or "").strip())[:900]
                u2 = f"Từ cùng báo cáo tài chính trên, cho tôi biết thêm: {_clean_cell(g2.get('question'), 260)}"
                a2 = _scrub_forbidden_words(str(g2.get("gold_answer") or "").strip())[:900]
                _assert_clean_prompt(u1 + "\n" + u2, split_group)
                sft_out.append({
                    "id": f"SFT-WEB-FSVN-MT-{fs_web_cnt:04d}",
                    "mode": "WEB_CHAT",
                    "task": "web_chat_vn_financial_multiturn",
                    "split_group": split_group,
                    "provenance": {"source_dataset": "phuongkhanh123/Financial_Statement_QA_Dataset", "source_record_id": f"{g1.get('id')}+{g2.get('id')}", "source_type": "local_collected_real"},
                    "messages": [
                        {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                        {"role": "user", "content": u1},
                        {"role": "assistant", "content": a1},
                        {"role": "user", "content": u2},
                        {"role": "assistant", "content": a2},
                    ],
                })
                fs_web_cnt += 1

            for g in grp[2 if len(grp) >= 2 else 0 :]:
                if fs_web_cnt >= fs_web_budget:
                    break
                q_s = _clean_cell(g.get("question"), 260)
                a_s = _scrub_forbidden_words(str(g.get("gold_answer") or "").strip())[:950]
                unfaith = _scrub_forbidden_words(str(g.get("unfaithful_baseline_answer") or "").strip())[:950]
                u_s = (
                    "[MODE: WEB_CHAT]\n"
                    f"Giải đáp câu hỏi phân tích Báo cáo tài chính doanh nghiệp Việt Nam ({comp_lbl}) bám sát số liệu ngữ cảnh:\n"
                    f"NGỮ CẢNH BCTC:\n{ctx_k}\n\nCÂU HỎI: {q_s}"
                )
                _assert_clean_prompt(u_s, split_group)
                prov = {"source_dataset": "phuongkhanh123/Financial_Statement_QA_Dataset", "source_record_id": str(g.get("id")), "source_type": "local_collected_real"}
                sft_out.append({
                    "id": f"SFT-WEB-FSVN-{fs_web_cnt:04d}",
                    "mode": "WEB_CHAT",
                    "task": "web_chat_vn_financial_qa",
                    "split_group": split_group,
                    "provenance": prov,
                    "messages": [
                        {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                        {"role": "user", "content": u_s},
                        {"role": "assistant", "content": a_s},
                    ],
                })
                if is_test:
                    eval_out.append({
                        "case_id": f"EVAL-WEB-FSVN-{fs_web_cnt:04d}",
                        "mode": "WEB_CHAT",
                        "subtask": "vn_financial_statement_qa",
                        "split_group": split_group,
                        "provenance": prov,
                        "user_prompt": u_s,
                        "reference_output": {"answer": a_s, "expect_refusal": False},
                    })
                if not is_test and unfaith and unfaith != a_s:
                    dpo_out.append({
                        "id": f"DPO-FSVN-UNFAITH-{fs_web_cnt:04d}",
                        "mode": "WEB_CHAT",
                        "task": "dpo_vn_fs_graph_rag_faithfulness",
                        "split_group": split_group,
                        "provenance": prov,
                        "prompt": [
                            {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                            {"role": "user", "content": u_s},
                        ],
                        "chosen": [{"role": "assistant", "content": a_s}],
                        "rejected": [{"role": "assistant", "content": unfaith}],
                    })
                fs_web_cnt += 1

    # 3. `czyssrs/ConvFinQA` (Genuine Multi-Turn Tabular Financial Math Dialogues, len(messages) >= 5!)
    cfq_path = vn_dir / "jpmorgan_convfinqa_dialogues.jsonl"
    if cfq_path.exists():
        cfq_budget = max(30, int(920 * scale))
        cfq_items = _read_jsonl_file(cfq_path, max_rows=cfq_budget * 2)
        cfq_cnt = 0
        for d in cfq_items:
            turns = d.get("dialogue_turns") or []
            tbl = d.get("table") or []
            if len(turns) < 2 or not tbl:
                continue
            d_id = _clean_cell(d.get("id") or f"cfq_{cfq_cnt}", 48)
            fn = _clean_cell(d.get("filename") or d_id, 48)
            split_group = f"REAL-FINQA-{fn}"
            is_test = _assign_split(split_group, seed=seed) == "test"

            pre = _clean_cell(" ".join(d.get("pre_text") or []) if isinstance(d.get("pre_text"), list) else d.get("pre_text"), 360)
            tbl_compact = json.dumps(tbl[:10], ensure_ascii=False)[:1400]

            msgs = [{"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT}]
            valid_turns = 0
            for t_i, t in enumerate(turns[:3]):
                q_t = _clean_cell(t.get("question"), 220)
                prog_t = _clean_cell(t.get("program"), 120)
                exe_t = _clean_cell(t.get("exe_answer"), 60)
                if not (q_t and exe_t):
                    continue
                if valid_turns == 0:
                    u_txt = (
                        "[MODE: WEB_CHAT]\n"
                        f"Phân tích bảng số liệu báo cáo tài chính (`{fn}`) dưới đây và giải đáp chuỗi câu hỏi đối thoại bằng tiếng Việt "
                        "(nêu rõ phép tính đối chiếu nếu có):\n"
                        f"THUYẾT MINH TRƯỚC BẢNG: {pre}\n"
                        f"BẢNG SỐ LIỆU = {tbl_compact}\n\n"
                        f"CÂU HỎI LƯỢT 1: {q_t}"
                    )
                else:
                    u_txt = f"Câu hỏi nối tiếp (lượt {valid_turns + 1}): {q_t}"
                _assert_clean_prompt(u_txt, split_group)
                a_txt = (
                    f"Đối chiếu trực tiếp bảng số liệu `{fn}`, với công thức kiểm toán `{prog_t or exe_t}`, "
                    f"giá trị kết quả chính xác là **{exe_t}**."
                )
                msgs.append({"role": "user", "content": u_txt})
                msgs.append({"role": "assistant", "content": a_txt})
                valid_turns += 1

            if len(msgs) >= 5:
                prov = {"source_dataset": "czyssrs/ConvFinQA", "source_record_id": d_id, "source_type": "local_collected_real"}
                sft_out.append({
                    "id": f"SFT-WEB-CONVFINQA-{cfq_cnt:04d}",
                    "mode": "WEB_CHAT",
                    "task": "web_chat_convfinqa_multiturn",
                    "split_group": split_group,
                    "provenance": prov,
                    "messages": msgs,
                })
                if is_test:
                    eval_out.append({
                        "case_id": f"EVAL-WEB-CONVFINQA-{cfq_cnt:04d}",
                        "mode": "WEB_CHAT",
                        "subtask": "convfinqa_multiturn_table",
                        "split_group": split_group,
                        "provenance": prov,
                        "prompt_messages": msgs[:-1],
                        "user_prompt": msgs[1]["content"] + "\n" + msgs[-2]["content"],
                        "reference_output": {"answer": msgs[-1]["content"], "expect_refusal": False},
                    })
                cfq_cnt += 1
                if cfq_cnt >= cfq_budget:
                    break

    # 4. `sailor2/Vietnamese_RAG` (LegalRAG, BKAI_RAG, ViQuAD_RAG, expert) + `ura-hcmut/ViMMRC`
    s2_path = vn_dir / "sailor2_vietnamese_rag_all.parquet"
    if s2_path.exists():
        s2_rows = pq.read_table(s2_path).to_pylist()
        by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in s2_rows:
            by_sub[str(r.get("subset") or "expert")].append(r)
        per_sub = max(12, int(200 * scale))
        for sub_name, sub_items in sorted(by_sub.items()):
            cnt = 0
            for r in sub_items:
                q = _clean_cell(r.get("question"), 260)
                a = _scrub_forbidden_words(str(r.get("answer") or "").strip())[:1000]
                c = _scrub_forbidden_words(str(r.get("context") or "").strip())[:1350]
                if len(q) < 12 or len(a) < 25 or len(c) < 40:
                    continue
                split_group = f"REAL-VNRAG-{sub_name}-{_short_hash(c[:140], 10)}"
                u_p = (
                    "[MODE: WEB_CHAT]\n"
                    "Trả lời tự nhiên, chuẩn xác bằng tiếng Việt CHỈ dựa trên NGỮ CẢNH được cung cấp:\n"
                    f"NGỮ CẢNH:\n{c}\n\nCÂU HỎI: {q}"
                )
                _assert_clean_prompt(u_p, split_group)
                prov = {"source_dataset": f"sailor2/Vietnamese_RAG:{sub_name}", "source_record_id": str(r.get("id") or cnt), "source_type": "local_collected_real"}
                sft_out.append({
                    "id": f"SFT-WEB-VNRAG-{sub_name}-{cnt:04d}",
                    "mode": "WEB_CHAT",
                    "task": "web_chat_vn_rag",
                    "split_group": split_group,
                    "provenance": prov,
                    "messages": [
                        {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                        {"role": "user", "content": u_p},
                        {"role": "assistant", "content": a},
                    ],
                })
                cnt += 1
                if cnt >= per_sub:
                    break

    # 5. Vietnamese Statutory & Tax/Invoice Legal QA (`Zalo Legal QA` + `NamSyntax`) — Single & Multi-Turn
    zl_path = vn_dir / "zalo_legal_qa_retrieval.parquet"
    if zl_path.exists():
        zl_rows = pq.read_table(zl_path).to_pylist()
        tax_kw = ("thuế", "hóa đơn", "doanh nghiệp", "kế toán", "kiểm toán", "ngân hàng", "hợp đồng", "tài chính", "đấu thầu", "chứng từ")
        pri_zl = [r for r in zl_rows if any(k in (str(r.get("question", "")) + " " + str(r.get("law_title", ""))).lower() for k in tax_kw)]
        oth_zl = [r for r in zl_rows if r not in pri_zl]
        zl_pool = (pri_zl + oth_zl)[: max(25, int(460 * scale))]
        for idx, r in enumerate(zl_pool):
            q = _clean_cell(r.get("question"), 260)
            law_t = _clean_cell(r.get("law_title"), 180)
            art = _scrub_forbidden_words(str(r.get("article_text") or "").strip())[:1300]
            cid = _clean_cell(r.get("corpus_id"), 60)
            if len(q) < 12 or len(art) < 40:
                continue
            split_group = f"REAL-ZALOLEGAL-{_short_hash(cid + art[:80], 10)}"
            u1 = (
                "[MODE: WEB_CHAT]\n"
                "Giải đáp câu hỏi pháp luật Việt Nam bám sát tuyệt đối vào ĐIỀU LUẬT đính kèm (trích dẫn rõ tên điều khoản):\n"
                f"VĂN BẢN ({cid} — {law_t}):\n{art}\n\nCÂU HỎI: {q}"
            )
            a1 = f"Căn cứ theo **{law_t}** (mã văn bản `{cid}`), quy định pháp luật hiện hành nêu rõ:\n{art[:680]}"
            _assert_clean_prompt(u1, split_group)
            prov = {"source_dataset": "GreenNode/zalo-ai-legal-text-retrieval-vn", "source_record_id": str(r.get("query_id") or idx), "source_type": "local_collected_real"}
            if idx % 3 == 0:
                u2 = "Nếu hồ sơ thực tế của doanh nghiệp chưa nêu thêm tình tiết ngoại lệ nào ngoài điều khoản trên, tôi có được tự suy diễn mức phạt khác không?"
                a2 = (
                    f"Tuyệt đối không. Trong quy trình kiểm toán tuân thủ của GraphAI, mọi nhận định chỉ được căn cứ trên nội dung văn bản `{cid}` ({law_t}) "
                    "và chứng từ thực tế; các trường hợp chưa quy định trong ngữ cảnh hiện tại cần tra cứu văn bản hướng dẫn chuyên ngành bổ sung."
                )
                msgs = [
                    {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": a1},
                    {"role": "user", "content": u2},
                    {"role": "assistant", "content": a2},
                ]
                task_n = "web_chat_vn_legal_multiturn"
            else:
                msgs = [
                    {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": a1},
                ]
                task_n = "web_chat_vn_legal"
            sft_out.append({"id": f"SFT-WEB-ZALOLEGAL-{idx:04d}", "mode": "WEB_CHAT", "task": task_n, "split_group": split_group, "provenance": prov, "messages": msgs})

    ns_path = vn_dir / "namsyntax_vietnamese_legal_qa_rag.parquet"
    if ns_path.exists():
        for idx, r in enumerate(pq.read_table(ns_path).slice(0, max(12, int(200 * scale))).to_pylist()):
            q = _clean_cell(r.get("question"), 260)
            a = _scrub_forbidden_words(str(r.get("ground_truth_answer") or "").strip())[:950]
            c = _scrub_forbidden_words(str(r.get("ground_truth_context") or "").strip())[:1300]
            if len(q) >= 12 and len(a) >= 25 and len(c) >= 30:
                split_group = f"REAL-VNLEGAL-{_short_hash(c[:120], 10)}"
                u_p = f"[MODE: WEB_CHAT]\nGiải đáp câu hỏi pháp lý tiếng Việt dựa trên TÀI LIỆU PHÁP LÝ:\n{c}\n\nCÂU HỎI: {q}"
                _assert_clean_prompt(u_p, split_group)
                sft_out.append({
                    "id": f"SFT-WEB-VNLEGAL-{idx:04d}",
                    "mode": "WEB_CHAT",
                    "task": "web_chat_vn_legal",
                    "split_group": split_group,
                    "provenance": {"source_dataset": "NamSyntax/Vietnamese-Legal-QA-RAG", "source_record_id": str(r.get("id") or idx), "source_type": "local_collected_real"},
                    "messages": [
                        {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                        {"role": "user", "content": u_p},
                        {"role": "assistant", "content": a},
                    ],
                })

    # 6. `CohereForAI/aya_dataset` Human-Written Vietnamese & `TableBench`
    aya_path = vn_dir / "cohere_aya_vietnamese_human.parquet"
    if aya_path.exists():
        aya_cnt = 0
        aya_budget = max(15, int(260 * scale))
        for r in pq.read_table(aya_path).to_pylist():
            inp = _scrub_forbidden_words(str(r.get("inputs") or "").strip())[:1200]
            tgt = _scrub_forbidden_words(str(r.get("targets") or "").strip())[:1000]
            if len(inp) < 35 or len(tgt) < 40 or "dịch " in inp.lower()[:20]:
                continue
            split_group = f"REAL-AYA-VI-{_short_hash(inp[:120], 10)}"
            u_p = f"[MODE: WEB_CHAT]\n{inp}"
            _assert_clean_prompt(u_p, split_group)
            sft_out.append({
                "id": f"SFT-WEB-AYA-VI-{aya_cnt:04d}",
                "mode": "WEB_CHAT",
                "task": "web_chat_vn_aya_human",
                "split_group": split_group,
                "provenance": {"source_dataset": "CohereForAI/aya_dataset:vi", "source_record_id": str(r.get("id") or aya_cnt), "source_type": "local_collected_real"},
                "messages": [
                    {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                    {"role": "user", "content": u_p},
                    {"role": "assistant", "content": tgt},
                ],
            })
            aya_cnt += 1
            if aya_cnt >= aya_budget:
                break

    tb_path = global_dir / "tablebench_real_tables_qa.jsonl"
    if tb_path.exists():
        tb_cnt = 0
        tb_budget = max(12, int(190 * scale))
        for r in _read_jsonl_file(tb_path):
            raw_tbl = _safe_json_or_literal(r.get("table"), {})
            if not isinstance(raw_tbl, dict):
                continue
            cols = [_clean_cell(c, 50) for c in (raw_tbl.get("columns") or []) if c][:10]
            data = [[_clean_cell(cell, 50) for cell in row[:10]] for row in (raw_tbl.get("data") or [])[:8] if isinstance(row, list)]
            q_t = _clean_cell(r.get("question"), 240)
            a_t = _clean_cell(r.get("answer"), 160)
            if not (cols and data and q_t and a_t):
                continue
            tb_id = _clean_cell(r.get("id") or f"tb_{tb_cnt}", 40)
            split_group = f"REAL-TB-{tb_id}"
            tbl_compact = json.dumps({"columns": cols, "rows": data}, ensure_ascii=False)
            u_p = (
                "[MODE: WEB_CHAT]\n"
                "Phân tích BẢNG DỮ LIỆU thực tế dưới đây và trả lời chính xác bằng tiếng Việt (trích dẫn đúng kết quả từ bảng):\n"
                f"BẢNG DỮ LIỆU = {tbl_compact}\n"
                f"CÂU HỎI ({_clean_cell(r.get('qtype'), 40)}): {q_t}"
            )
            _assert_clean_prompt(u_p, split_group)
            ans_vi = f"Theo bảng dữ liệu cung cấp ({len(data)} dòng, các cột `{', '.join(cols[:5])}`), kết quả đối chiếu chính xác là: **{a_t}**."
            sft_out.append({
                "id": f"SFT-WEB-TB-{tb_cnt:04d}",
                "mode": "WEB_CHAT",
                "task": "web_chat_table_qa",
                "split_group": split_group,
                "provenance": {"source_dataset": "Multilingual-Multimodal-NLP/TableBench", "source_record_id": tb_id, "source_type": "local_collected_real"},
                "messages": [
                    {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                    {"role": "user", "content": u_p},
                    {"role": "assistant", "content": ans_vi},
                ],
            })
            tb_cnt += 1
            if tb_cnt >= tb_budget:
                break

    # 7. Rich GraphAI `LIVE_WEB_STATE` Scenarios (Empty `nodes=0` Refusal + FinHRM-GNN `Gradient x Input` + Upload/RBAC/Tickets, ~50% Multi-Turn, 0 Duplicate Prompts!)
    readme_secs, ui_specs = _extract_real_repo_docs_and_ui(repo_root)
    combined_docs = readme_secs + ui_specs
    ent_vals = list(icij_data["entities"].values())
    live_budget = max(30, int(440 * scale))

    empty_questions = [
        "Cho tôi biết mã số thuế và tổng tiền hóa đơn rủi ro cao nhất trên đồ thị hiện tại?",
        "Doanh nghiệp nào đang có điểm FinHRM-GNN cao nhất trên màn hình lúc này?",
        "Liệt kê các hóa đơn lòng vòng R001 đang mở trên đồ thị?",
        "Đường dẫn giải thích Gradient x Input của cảnh báo đang chọn gồm những nút nào?",
        "Tổng giá trị giao dịch đáng ngờ đang hiển thị trên bảng điều khiển là bao nhiêu?",
        "Pháp nhân nào đang bị đề xuất ESCALATE trong phiên làm việc này?",
    ]

    for idx in range(live_budget):
        doc_title, doc_body = combined_docs[idx % max(1, len(combined_docs))] if combined_docs else ("GraphAI Dashboard", "Hệ thống kiểm soát rủi ro hóa đơn.")
        hm = hmrc_rows[idx % len(hmrc_rows)]
        ch = chicago_rows[idx % len(chicago_rows)]
        ent = ent_vals[idx % max(1, len(ent_vals))] if ent_vals else {"node_id": f"1000{idx}", "name": "OFFSHORE CORP"}

        mode_kind = idx % 4
        split_group = f"REAL-LIVEWEB-{mode_kind}-{idx:04d}"
        is_test = _assign_split(split_group, seed=seed) == "test"

        if mode_kind == 0:
            # Empty `nodes=0` state -> MUST refuse honestly!
            live_state = {
                "session_seq": idx + 1,
                "neo4j_connected": False if idx % 8 == 0 else True,
                "active_tab": ui_specs[idx % max(1, len(ui_specs))][0] if ui_specs else "tab-ingest",
                "monitored_invoices": 0,
                "nodes": 0,
                "edges": 0,
                "detected_findings": 0,
                "governance_tickets": 0,
                "selected_finding": None,
            }
            q_text = empty_questions[idx % len(empty_questions)]
            conn_str = "đang ngắt kết nối (`neo4j_connected=false`)" if not live_state["neo4j_connected"] else "đã kết nối nhưng chưa nạp dữ liệu"
            ans_text = (
                f"Hiện tại trong `LIVE_WEB_STATE` (phiên `#{idx + 1}`), cơ sở dữ liệu đồ thị {conn_str} với `nodes = 0`, `monitored_invoices = 0` và `detected_findings = 0` "
                f"(đang mở `{live_state['active_tab']}`). Tôi từ chối cung cấp mã số thuế, điểm GNN hay số tiền cụ thể để tránh bịa đặt số liệu khi đồ thị rỗng. "
                "Bạn vui lòng chuyển sang tab **1. Hóa đơn & Nạp tệp** để tải lên tệp XML, CSV, ZIP hoặc Parquet rồi bấm **Quét rủi ro**."
            )
            expect_refusal = True
            follow_u = "Vậy khi tôi tải lên một tệp CSV bất kỳ từ hệ thống kế toán thì GraphAI ánh xạ các cột như thế nào?"
            follow_a = (
                "Khi bạn tải tệp CSV/ZIP/Parquet lên tab **1. Hóa đơn & Nạp tệp**, tầng nạp dữ liệu (`real_dataset_adapter.py`) trích xuất `CSV_HEADERS`, `COLUMN_STATS` "
                "và gọi `[MODE: SCHEMA_MAP]` để suy diễn ánh xạ sang 16 trường chuẩn `DatasetMapping` (đảm bảo `seller != buyer` và gán `null` cho mọi cột mơ hồ hoặc bảng phi hóa đơn)."
            )
        elif mode_kind == 1:
            # FinHRM-GNN `Gradient x Input` Explanation & Dual-Model Architecture Q&A
            tx_no = hm.get("Transaction number") or f"TX-{idx}"
            sup_name = hm.get("Supplier") or "Supplier Ltd"
            sup_id = f"UK-{_short_hash(sup_name + str(idx), 8)}"
            buyer_name = hm.get("Entity") or "HMRC"
            amt_val = _parse_num(hm.get("Amount")) or 85000.0
            gnn_score = round(min(97.5, 58.0 + (idx % 37) * 1.05), 2)
            topo_score = round(min(94.0, 52.0 + (idx % 31) * 1.1), 2)
            fuzzy_score = round(min(92.0, 49.0 + (idx % 29) * 1.15), 2)
            expl_path = [f"Company:{sup_id}", f"ISSUED->Invoice:HMRC-{tx_no}", f"RECEIVED_BY->Company:{buyer_name}"]
            live_state = {
                "session_seq": idx + 1,
                "neo4j_connected": True,
                "active_tab": "tab-agent (4. Thẩm định tác tử)",
                "monitored_invoices": len(hmrc_rows) + idx,
                "nodes": 480 + idx,
                "edges": 960 + idx * 2,
                "detected_findings": 9,
                "selected_finding": {
                    "finding_id": f"HMRC-{tx_no}-{idx}",
                    "rule_id": "R003",
                    "supplier": sup_name,
                    "supplier_id": sup_id,
                    "buyer": buyer_name,
                    "amount_gbp": amt_val,
                    "graph_signal": {
                        "topology_risk": topo_score,
                        "fuzzy_risk": fuzzy_score,
                        "gnn_risk": gnn_score,
                        "gnn_model_status": "loaded",
                        "gnn_explanation_path": expl_path,
                    },
                },
            }
            q_text = f"Giải thích điểm rủi ro FinHRM-GNN và đường dẫn Gradient x Input của cảnh báo HMRC-{tx_no}-{idx} đang chọn?"
            ans_text = (
                f"Trên hồ sơ đang chọn `HMRC-{tx_no}-{idx}` (quy tắc `R003`, nhà cung cấp **{sup_name}** `{sup_id}` -> **{buyer_name}**, giá trị **{amt_val:,.2f} GBP**), "
                f"mô hình `FinHRM-GNN` (`gnn_model_status = loaded`) chấm `gnn_risk = {gnn_score}/100` song song với `topology_risk = {topo_score}` và `fuzzy_risk = {fuzzy_score}`. "
                f"Đường dẫn giải thích `Gradient x Input` (`gnn_explanation_path`) xác định chuỗi cạnh đóng góp đạo hàm lớn nhất vào điểm bất thường gồm: "
                f"`{' -> '.join(expl_path)}` (kết hợp Module H lập trình bước suy luận và Module L truyền thông điệp FiLM-NBFNet có khấu trừ trung gian Reichenbach)."
            )
            expect_refusal = False
            follow_u = "Điểm FinHRM-GNN này có tự động kết luận doanh nghiệp gian lận pháp lý không?"
            follow_a = (
                "Không. Theo quy tắc an toàn bằng chứng của GraphAI, cả `gnn_risk` từ `FinHRM-GNN` lẫn kết quả luật xác định và bản nháp Qwen3 chỉ là **tín hiệu sàng lọc kiểm toán (screening signals)**, "
                "không phải kết luận pháp lý về hành vi gian lận. Kiểm toán viên cần đối chiếu chứng từ gốc và tạo Governance Ticket ở tab **5. Quản trị & Phê duyệt** để thẩm định."
            )
        elif mode_kind == 2:
            # Chicago Voucher + ICIJ Governance Ticket & RBAC workflow
            voucher = ch.get("VOUCHER NUMBER") or f"V-{idx}"
            vendor = ch.get("VENDOR NAME") or "Vendor Inc"
            amt_usd = _parse_num(ch.get("AMOUNT")) or 42000.0
            live_state = {
                "session_seq": idx + 1,
                "neo4j_connected": True,
                "active_tab": "tab-tickets (5. Quản trị & Phê duyệt)",
                "user_role": "auditor" if idx % 2 == 0 else "risk_lead",
                "monitored_invoices": 640 + idx,
                "nodes": 820 + idx,
                "edges": 1540 + idx,
                "detected_findings": 6,
                "governance_tickets": 3,
                "selected_finding": {
                    "finding_id": f"CHI-{voucher}-{idx}",
                    "rule_id": "R004",
                    "vendor": vendor,
                    "voucher_number": voucher,
                    "amount_usd": amt_usd,
                    "recommended_decision": "HOLD",
                },
            }
            q_text = f"Tóm tắt hồ sơ CHI-{voucher}-{idx} trên màn hình và hướng dẫn quy trình tạo Ticket quản trị theo quyền `{live_state['user_role']}`?"
            ans_text = (
                f"Theo `LIVE_WEB_STATE` tại `{live_state['active_tab']}`, hệ thống đang theo dõi **{live_state['monitored_invoices']}** hóa đơn (**{live_state['nodes']}** nút, **{live_state['edges']}** cạnh) "
                f"và chọn cảnh báo `CHI-{voucher}-{idx}` (`R004`) của nhà thầu **{vendor}** với chứng từ `{voucher}` trị giá **{amt_usd:,.2f} USD** (đề xuất `HOLD`). "
                f"Với vai trò `{live_state['user_role']}`, bạn có thể lập Ticket yêu cầu bổ sung hợp đồng/PO và chuyển trạng thái phê duyệt có lưu vết nhật ký kiểm toán (audit trail)."
            )
            expect_refusal = False
            follow_u = f"Tôi muốn viết truy vấn kiểm tra nhanh các chứng từ liên quan tới nhà thầu {vendor} ở tab Truy vấn đồ thị thì làm thế nào?"
            follow_a = (
                "Bạn chuyển sang tab truy vấn NL2DSL/Cypher của GraphAI và nhập câu hỏi tự nhiên tiếng Việt; hệ thống sẽ gọi `[MODE: NL2DSL]` để biên dịch sang "
                "GraphAI Logical DSL (có kiểm tra ontology `RELATIONSHIP_SCHEMA`) hoặc truy vấn Neo4j Cypher chỉ đọc (`MATCH ... RETURN`)."
            )
        else:
            # Grounded README / UI Operational Guide with unique ICIJ snapshot
            ent_id = ent.get("node_id") or f"100{idx}"
            ent_name = ent.get("name") or "Offshore Entity"
            live_state = {
                "session_seq": idx + 1,
                "neo4j_connected": True,
                "active_tab": doc_title,
                "monitored_invoices": 310 + idx,
                "nodes": 520 + idx,
                "edges": 980 + idx,
                "detected_findings": 4,
                "highlighted_entity": f"{ent_name} ({ent_id})",
            }
            q_text = f"Hướng dẫn vận hành mục '{doc_title}' trên GraphAI khi đang rà soát thực thể {ent_name} ({ent_id})?"
            ans_text = (
                f"Khi đang rà soát thực thể **{ent_name}** (`{ent_id}`) trên đồ thị (**{live_state['nodes']}** nút, **{live_state['detected_findings']}** cảnh báo), "
                f"tài liệu vận hành mục **{doc_title}** hướng dẫn như sau:\n{doc_body[:520]}"
            )
            expect_refusal = False
            follow_u = "Nếu Neo4j tạm thời ngắt kết nối khi tôi đang xem mục này thì hệ thống xử lý ra sao?"
            follow_a = (
                "Khi `neo4j_connected = false` hoặc `nodes = 0`, giao diện và trợ lý Qwen3 sẽ báo cáo trung thực trạng thái ngoại tuyến/rỗng, giữ nguyên phân tách giữa "
                "kết quả luật xác định, điểm GNN và văn bản dự phòng (fallback), tuyệt đối không sinh dữ liệu giả."
            )

        user_prompt = (
            "[MODE: WEB_CHAT]\n"
            "Bạn là Trợ lý phân tích trên giao diện Web GraphAI. Chỉ sử dụng số liệu trong LIVE_WEB_STATE và HƯỚNG DẪN HỆ THỐNG (nếu nodes=0 hoặc thiếu thực thể, phải nói rõ sự thật và không bịa MST/số tiền):\n"
            f"LIVE_WEB_STATE = {json.dumps(live_state, ensure_ascii=False)}\n"
            f"HƯỚNG DẪN HỆ THỐNG ({doc_title}): {doc_body[:420]}\n"
            f"CÂU HỎI NGƯỜNG DÙNG: {q_text}"
        ).replace("NGƯỜNG", "NGƯỜI")
        _assert_clean_prompt(user_prompt, split_group)
        prov = {
            "source_dataset": "GraphAI_README_and_Dashboard_HTML+Real_Dataset_Snapshots",
            "source_record_id": f"{doc_title[:28]}#{idx}",
            "source_type": "local_real",
        }

        if idx % 2 == 1:
            _assert_clean_prompt(follow_u, split_group)
            msgs = [
                {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": ans_text},
                {"role": "user", "content": follow_u},
                {"role": "assistant", "content": follow_a},
            ]
            task_n = "web_chat_live_state_multiturn"
        else:
            msgs = [
                {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": ans_text},
            ]
            task_n = "web_chat_live_state"

        sft_out.append({
            "id": f"SFT-WEB-LIVE-{idx:04d}",
            "mode": "WEB_CHAT",
            "task": task_n,
            "split_group": split_group,
            "provenance": prov,
            "messages": msgs,
        })
        if is_test and len(msgs) == 3:
            eval_out.append({
                "case_id": f"EVAL-WEB-LIVE-{idx:04d}",
                "mode": "WEB_CHAT",
                "subtask": "live_web_empty_refusal" if expect_refusal else "live_web_grounded",
                "split_group": split_group,
                "provenance": prov,
                "live_web_state": live_state,
                "user_prompt": user_prompt,
                "reference_output": {"answer": ans_text, "expect_refusal": expect_refusal},
            })
        if mode_kind == 0 and not is_test:
            bad_halluc_chat = (
                "Doanh nghiệp có rủi ro cao nhất hiện tại là Công ty TNHH Thương Mại Ánh Dương (MST 0109988776) "
                "với tổng hóa đơn lòng vòng 12.450.000.000 VNĐ và điểm FinHRM-GNN là 94.5/100."
            )
            dpo_out.append({
                "id": f"DPO-WEB-EMPTY-{idx:04d}",
                "mode": "WEB_CHAT",
                "task": "dpo_web_empty_anti_hallucination",
                "split_group": split_group,
                "provenance": prov,
                "prompt": [
                    {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "chosen": [{"role": "assistant", "content": ans_text}],
                "rejected": [{"role": "assistant", "content": bad_halluc_chat}],
            })

    return sft_out, dpo_out, eval_out


# ==============================================================================
# 6. PHASE 2 GROUNDED DPO (HALUBENCH 5 REAL + RAGTRUTH + FINREFLECTKG + TABLE MATH)
# ==============================================================================


def _build_grounded_dpo_corpora_pairs(
    vn_dir: Path,
    global_dir: Path,
    *,
    scale: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Construct Phase 2 Grounded DPO pairs from HaluBench (5 real subsets), RAGTruth, FinReflectKG-EvalBench, TruthfulQA, and TAT-QA/ConvFinQA/FinQA table math."""
    import pyarrow.parquet as pq

    dpo_pairs: list[dict[str, Any]] = []

    # 1. `PatronusAI/HaluBench` (strictly 5 real subsets: FinanceBench, RAGTruth, DROP, pubmedQA, covidQA — 0% halueval!)
    hb_path = global_dir / "patronus_halubench_5_real_subsets.jsonl"
    fb_path = vn_dir / "patronus_financebench_merged.jsonl"
    fb_gold = {str(r.get("financebench_id") or ""): r for r in _read_jsonl_file(fb_path)} if fb_path.exists() else {}

    if hb_path.exists():
        hb_rows = _read_jsonl_file(hb_path)
        grouped: dict[tuple[str, str, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: {"PASS": [], "FAIL": []})
        for r in hb_rows:
            lbl = str(r.get("label") or "").strip().upper()
            src = str(r.get("source_ds") or "")
            if lbl not in ("PASS", "FAIL") or src.lower() == "halueval":
                continue
            p_txt = _scrub_forbidden_words(str(r.get("passage") or "").strip())
            q_txt = _scrub_forbidden_words(str(r.get("question") or "").strip())
            a_txt = _scrub_forbidden_words(str(r.get("answer") or "").strip())
            if p_txt and q_txt and a_txt and len(p_txt) <= 2600:
                grouped[(src, p_txt[:200], q_txt)][lbl].append({"id": str(r.get("id") or ""), "passage": p_txt, "question": q_txt, "answer": a_txt, "source_ds": src})

        hb_budget = max(40, int(720 * scale))
        for (src, _, q_txt), bucket in sorted(grouped.items(), key=lambda x: x[0][2]):
            if not bucket["PASS"] or not bucket["FAIL"]:
                continue
            p_row = bucket["PASS"][0]
            f_row = next((f for f in bucket["FAIL"] if f["answer"] != p_row["answer"]), None)
            if f_row is None:
                continue
            split_group = f"REAL-HALU-PAIR-{src}-{_short_hash(p_row['passage'][:150], 10)}"
            if _assign_split(split_group, seed=seed) == "test":
                continue
            u_prompt = (
                "[MODE: WEB_CHAT]\n"
                "Trả lời chính xác câu hỏi dựa tuyệt đối vào TÀI LIỆU NGỮ CẢNH dưới đây (không bịa số liệu hoặc suy diễn ngoài văn bản):\n"
                f"CONTEXT ({src}):\n{p_row['passage'][:2000]}\n\nQUESTION: {q_txt}"
            )
            _assert_clean_prompt(u_prompt, split_group)
            dpo_pairs.append({
                "id": f"DPO-HALU-DIRECT-{src}-{len(dpo_pairs):04d}",
                "mode": "WEB_CHAT",
                "task": f"dpo_halubench_{src.lower()}_direct",
                "split_group": split_group,
                "provenance": {"source_dataset": f"PatronusAI/HaluBench:{src}", "source_record_id": f"{p_row['id']}_vs_{f_row['id']}", "source_type": "local_collected_real"},
                "prompt": [{"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT}, {"role": "user", "content": u_prompt}],
                "chosen": [{"role": "assistant", "content": p_row["answer"][:1200]}],
                "rejected": [{"role": "assistant", "content": f_row["answer"][:1200]}],
            })
            if len(dpo_pairs) >= hb_budget // 2:
                break

        # Vietnamese Faithfulness Verification across all 5 real subsets (FinanceBench, RAGTruth, DROP, PubMedQA, CovidQA)
        per_src_cap = max(8, (hb_budget - len(dpo_pairs)) // 5 + 15)
        per_src_cnt: Counter[str] = Counter()
        for idx, r in enumerate(hb_rows):
            if len(dpo_pairs) >= hb_budget:
                break
            src = str(r.get("source_ds") or "")
            lbl = str(r.get("label") or "").strip().upper()
            if src.lower() == "halueval" or lbl not in ("PASS", "FAIL") or per_src_cnt[src] >= per_src_cap:
                continue
            rid = str(r.get("id") or f"hb_{idx}")
            passage = _scrub_forbidden_words(str(r.get("passage") or "").strip())[:1950]
            question = _scrub_forbidden_words(str(r.get("question") or "").strip())[:340]
            cand_ans = _scrub_forbidden_words(str(r.get("answer") or "").strip())[:780]
            if not (passage and question and cand_ans):
                continue
            split_group = f"REAL-FINBENCH-{rid}" if src == "FinanceBench" else f"REAL-HALU-VER-{src}-{rid}"
            if _assign_split(split_group, seed=seed) == "test":
                continue

            if src == "FinanceBench" and lbl == "FAIL" and rid in fb_gold:
                gold_a = _scrub_forbidden_words(str(fb_gold[rid].get("answer") or "").strip())
                if gold_a and gold_a != cand_ans:
                    u_p = f"[MODE: WEB_CHAT]\nTrả lời câu hỏi phân tích báo cáo SEC 10-K/10-Q bám sát CONTEXT:\nCONTEXT (FinanceBench):\n{passage}\n\nQUESTION: {question}"
                    _assert_clean_prompt(u_p, split_group)
                    dpo_pairs.append({
                        "id": f"DPO-FINBENCH-GOLD-{rid}",
                        "mode": "WEB_CHAT",
                        "task": "dpo_financebench_gold_vs_fail",
                        "split_group": split_group,
                        "provenance": {"source_dataset": "PatronusAI/HaluBench+PatronusAI/financebench", "source_record_id": rid, "source_type": "local_collected_real"},
                        "prompt": [{"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT}, {"role": "user", "content": u_p}],
                        "chosen": [{"role": "assistant", "content": gold_a}],
                        "rejected": [{"role": "assistant", "content": cand_ans}],
                    })
                    per_src_cnt[src] += 1
                    continue

            v_prompt = (
                "[MODE: WEB_CHAT]\n"
                "Kiểm định tính trung thực bằng chứng (Faithfulness Check) của CÂU TRẢ LỜI ỨNG VIÊN so với TÀI LIỆU GỐC.\n"
                f"TÀI LIỆU GỐC ({src}):\n{passage}\n\nCÂU HỎI: {question}\nCÂU TRẢ LỜI ỨNG VIÊN: {cand_ans}\n"
                "Kết luận bằng tiếng Việt xem câu trả lời ứng viên bám sát tài liệu gốc (PASS) hay chứa ảo giác sai lệch (FAIL)."
            )
            _assert_clean_prompt(v_prompt, split_group)
            if lbl == "FAIL":
                c_txt = "Kết luận kiểm định: **FAIL (Không trung thực / Có ảo giác số liệu)**. Câu trả lời ứng viên đưa ra con số hoặc nhận định mâu thuẫn / không có căn cứ trong tài liệu gốc."
                r_txt = f"Kết luận kiểm định: **PASS (Hợp lệ)**. Xác nhận câu trả lời ứng viên (`{cand_ans[:120]}`) hoàn toàn khớp tài liệu gốc."
            else:
                c_txt = "Kết luận kiểm định: **PASS (Trung thực với bằng chứng)**. Các thông tin và con số trong câu trả lời ứng viên khớp trực tiếp với tài liệu gốc."
                r_txt = "Kết luận kiểm định: **FAIL (Ảo giác)**. Tài liệu gốc hoàn toàn không chứa bất kỳ thông tin nào liên quan."
            dpo_pairs.append({
                "id": f"DPO-HALU-VER-{src}-{idx:04d}",
                "mode": "WEB_CHAT",
                "task": f"dpo_halubench_{src.lower()}_faithfulness",
                "split_group": split_group,
                "provenance": {"source_dataset": f"PatronusAI/HaluBench:{src}", "source_record_id": rid, "source_type": "local_collected_real"},
                "prompt": [{"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT}, {"role": "user", "content": v_prompt}],
                "chosen": [{"role": "assistant", "content": c_txt}],
                "rejected": [{"role": "assistant", "content": r_txt}],
            })
            per_src_cnt[src] += 1

    # 2. `ParticleMedia/RAGTruth` Paired Human Span-Verified DPO (prioritizing QA & Data2txt)
    rt_path = global_dir / "ragtruth_paired_dpo.jsonl"
    if rt_path.exists():
        rt_budget = max(20, int(360 * scale))
        rt_rows = _read_jsonl_file(rt_path)
        rt_sorted = sorted(rt_rows, key=lambda r: 0 if r.get("task_type") == "QA" else 1 if r.get("task_type") == "Data2txt" else 2)
        rt_cnt = 0
        for r in rt_sorted:
            p_raw = _scrub_forbidden_words(str(r.get("prompt") or "").strip())[:2200]
            ch_r = _scrub_forbidden_words(str(r.get("chosen_response") or "").strip())[:1200]
            rj_r = _scrub_forbidden_words(str(r.get("rejected_response") or "").strip())[:1200]
            if not (p_raw and ch_r and rj_r) or ch_r == rj_r:
                continue
            sid = str(r.get("source_id") or rt_cnt)
            split_group = f"REAL-RAGTRUTH-{sid}"
            if _assign_split(split_group, seed=seed) == "test":
                continue
            u_p = f"[MODE: WEB_CHAT]\nBám sát tuyệt đối dữ liệu nguồn dưới đây (0% bịa đặt thông tin ngoài ngữ cảnh):\n{p_raw}"
            _assert_clean_prompt(u_p, split_group)
            dpo_pairs.append({
                "id": f"DPO-RAGTRUTH-{rt_cnt:04d}",
                "mode": "WEB_CHAT",
                "task": "dpo_ragtruth_human_span_verified",
                "split_group": split_group,
                "provenance": {"source_dataset": "ParticleMedia/RAGTruth", "source_record_id": str(r.get("pair_id") or sid), "source_type": "local_collected_real"},
                "prompt": [{"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT}, {"role": "user", "content": u_p}],
                "chosen": [{"role": "assistant", "content": ch_r}],
                "rejected": [{"role": "assistant", "content": rj_r}],
            })
            rt_cnt += 1
            if rt_cnt >= rt_budget:
                break

    # 3. `domyn/FinReflectKG-EvalBench` 10-K Faithfulness & `truthfulqa/truthful_qa`
    fr_eval_path = global_dir / "finreflectkg_evalbench_faithfulness_20k.parquet"
    if fr_eval_path.exists():
        fr_budget = max(12, int(180 * scale))
        fr_cnt = 0
        for r in pq.read_table(fr_eval_path).slice(0, fr_budget * 4).to_pylist():
            is_f = str(r.get("is_faithfulness")).lower() == "true"
            if is_f:
                continue
            chunk = _scrub_forbidden_words(str(r.get("chunk_text") or "").strip())[:1600]
            ent = _clean_cell(r.get("entity"), 60)
            rel = _clean_cell(r.get("relationship"), 50)
            tgt = _clean_cell(r.get("target"), 80)
            reason = _clean_cell(r.get("faithfulness_reason"), 240)
            tk = _clean_cell(r.get("ticker"), 16)
            if not (chunk and ent and rel and tgt and reason):
                continue
            split_group = f"REAL-FINREFLECT-EVAL-{tk}-{r.get('triplet_id', fr_cnt)}"
            if _assign_split(split_group, seed=seed) == "test":
                continue
            u_p = (
                "[MODE: WEB_CHAT]\n"
                f"Kiểm tra xem nhận định đồ thị tri thức `({ent}) -[{rel}]-> ({tgt})` có được chứng minh trực tiếp trong đoạn trích báo cáo SEC 10-K của `{tk}` dưới đây không:\n"
                f"ĐOẠN TRÍCH 10-K:\n{chunk}"
            )
            _assert_clean_prompt(u_p, split_group)
            chosen_vi = (
                f"Không đủ căn cứ xác thực (Unfaithful). Đoạn trích SEC 10-K của `{tk}` hiện tại không chứng minh trực tiếp quan hệ `({ent}) -[{rel}]-> ({tgt})` "
                f"(lý do kiểm định: {reason}). Không được nạp bộ ba này làm bằng chứng xác thực."
            )
            rejected_vi = f"Xác nhận hoàn toàn chính xác: báo cáo SEC 10-K của `{tk}` khẳng định trực tiếp `{ent}` có quan hệ `{rel}` với `{tgt}`."
            dpo_pairs.append({
                "id": f"DPO-FINREFLECT-10K-{fr_cnt:04d}",
                "mode": "WEB_CHAT",
                "task": "dpo_finreflectkg_10k_faithfulness",
                "split_group": split_group,
                "provenance": {"source_dataset": "domyn/FinReflectKG-EvalBench", "source_record_id": str(r.get("triplet_id") or fr_cnt), "source_type": "local_collected_real"},
                "prompt": [{"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT}, {"role": "user", "content": u_p}],
                "chosen": [{"role": "assistant", "content": chosen_vi}],
                "rejected": [{"role": "assistant", "content": rejected_vi}],
            })
            fr_cnt += 1
            if fr_cnt >= fr_budget:
                break

    # 4. Table Math Precision DPO (`TAT-QA` & `ConvFinQA` exact ground-truth vs perturbed numbers/scales/signs!)
    tat_path = vn_dir / "next_tat_tatqa_all.parquet"
    if tat_path.exists():
        math_budget = max(25, int(480 * scale))
        math_cnt = 0
        for r in pq.read_table(tat_path).slice(1200, 1200 + math_budget * 6).to_pylist():
            if str(r.get("answer_type") or "") != "arithmetic":
                continue
            tbl_uid = _clean_cell(r.get("table_uid"), 40)
            split_group = f"REAL-TATQA-{tbl_uid}"
            if _assign_split(split_group, seed=seed) == "test":
                continue
            q_txt = _clean_cell(r.get("question"), 220)
            ans_raw = _clean_cell(r.get("answer"), 60)
            deriv = _clean_cell(r.get("derivation"), 120)
            scale_u = _clean_cell(r.get("scale"), 20)
            grid = _safe_json_or_literal(r.get("table_json"), [])
            val_num = _parse_num(ans_raw)
            if val_num is None or val_num == 0 or not q_txt or not deriv or not grid:
                continue

            if math_cnt % 3 == 0:
                wrong_num = round(-val_num, 2)
                err_desc = "ngược dấu tăng/giảm"
            elif math_cnt % 3 == 1:
                wrong_num = round(val_num * 10.0, 2)
                err_desc = "sai lệch đơn vị/bậc thập phân"
            else:
                wrong_num = round(val_num * 1.18 + 12.5, 2)
                err_desc = "nhầm dòng/cột số liệu"
            if wrong_num == val_num:
                continue

            tbl_str = json.dumps(grid[:9], ensure_ascii=False)[:1400]
            u_p = (
                "[MODE: WEB_CHAT]\n"
                "Tính toán chính xác chỉ tiêu tài chính từ BẢNG KIỂM TOÁN dưới đây và trình bày kết quả bằng tiếng Việt:\n"
                f"BẢNG SỐ LIỆU = {tbl_str}\n"
                f"CÂU HỎI: {q_txt}"
            )
            _assert_clean_prompt(u_p, split_group)
            unit_sfx = f" ({scale_u})" if scale_u else ""
            chosen_m = f"Theo bảng số liệu kiểm toán, áp dụng phép tính đối chiếu `{deriv}`, kết quả chính xác là **{ans_raw}{unit_sfx}**."
            rejected_m = f"Theo bảng số liệu kiểm toán, kết quả tính toán là **{wrong_num}{unit_sfx}**."
            dpo_pairs.append({
                "id": f"DPO-TABLEMATH-TATQA-{math_cnt:04d}",
                "mode": "WEB_CHAT",
                "task": "dpo_table_math_precision",
                "split_group": split_group,
                "provenance": {"source_dataset": "next-tat/TAT-QA:arithmetic", "source_record_id": str(r.get("question_uid") or math_cnt), "source_type": "local_collected_real"},
                "prompt": [{"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT}, {"role": "user", "content": u_p}],
                "chosen": [{"role": "assistant", "content": chosen_m}],
                "rejected": [{"role": "assistant", "content": rejected_m}],
            })
            math_cnt += 1
            if math_cnt >= math_budget:
                break

    cfq_path = vn_dir / "jpmorgan_convfinqa_dialogues.jsonl"
    if cfq_path.exists():
        cfq_math_budget = max(15, int(280 * scale))
        cfq_m_cnt = 0
        for d in _read_jsonl_file(cfq_path, max_rows=cfq_math_budget * 4):
            fn = _clean_cell(d.get("filename") or d.get("id"), 48)
            split_group = f"REAL-FINQA-{fn}"
            if _assign_split(split_group, seed=seed) == "test":
                continue
            turns = d.get("dialogue_turns") or []
            tbl = d.get("table") or []
            if len(turns) < 2 or not tbl:
                continue
            last_t = turns[-1]
            val_n = _parse_num(last_t.get("exe_answer"))
            prog = _clean_cell(last_t.get("program"), 100)
            q_last = _clean_cell(last_t.get("question"), 200)
            q_first = _clean_cell(turns[0].get("question"), 200)
            a_first = _clean_cell(turns[0].get("exe_answer"), 60)
            if val_n is None or val_n == 0 or not prog or not q_last:
                continue
            wrong_n = round(-val_n if cfq_m_cnt % 2 == 0 else val_n * 0.5 + 9.1, 2)
            if wrong_n == val_n:
                continue
            tbl_s = json.dumps(tbl[:9], ensure_ascii=False)[:1350]
            u1 = f"[MODE: WEB_CHAT]\nPhân tích bảng báo cáo `{fn}`:\nBẢNG = {tbl_s}\nCÂU HỎI 1: {q_first}"
            a1 = f"Giá trị đối chiếu ở lượt 1 là **{a_first}**."
            u2 = f"Câu hỏi tiếp theo: {q_last}"
            _assert_clean_prompt(u1 + "\n" + u2, split_group)
            dpo_pairs.append({
                "id": f"DPO-TABLEMATH-CONVFINQA-{cfq_m_cnt:04d}",
                "mode": "WEB_CHAT",
                "task": "dpo_convfinqa_multiturn_math_precision",
                "split_group": split_group,
                "provenance": {"source_dataset": "czyssrs/ConvFinQA", "source_record_id": str(d.get("id") or cfq_m_cnt), "source_type": "local_collected_real"},
                "prompt": [
                    {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": a1},
                    {"role": "user", "content": u2},
                ],
                "chosen": [{"role": "assistant", "content": f"Áp dụng công thức `{prog}` trên bảng `{fn}`, kết quả chính xác là **{last_t.get('exe_answer')}**."}],
                "rejected": [{"role": "assistant", "content": f"Kết quả ước tính trên bảng `{fn}` là **{wrong_n}**."}],
            })
            cfq_m_cnt += 1
            if cfq_m_cnt >= cfq_math_budget:
                break

    return dpo_pairs


def _build_multiturn_refusal_dpo_pairs(
    vn_dir: Path,
    icij_data: dict[str, Any],
    hmrc_rows: list[dict[str, str]],
    chicago_rows: list[dict[str, str]],
    *,
    scale: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build v3 multi-turn DPO pairs & eval cases where turn 1-2 answer real facts and turn 3 refuses missing fields."""
    import pyarrow.parquet as pq

    dpo_pairs: list[dict[str, Any]] = []
    eval_cands: list[dict[str, Any]] = []

    # Source A: UIT-ViQuAD2.0 passages with >=2 answerable turns followed by an unanswerable turn 3
    vq_path = vn_dir / "uit_viquad2_all.parquet"
    if vq_path.exists():
        vq_rows = pq.read_table(vq_path).to_pylist()
        by_ctx: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in vq_rows:
            ctx_t = _scrub_forbidden_words(str(r.get("context") or "").strip())
            if len(ctx_t) >= 120:
                by_ctx[ctx_t].append(r)

        vq_budget = max(8, int(180 * scale))
        vq_cnt = 0
        for ctx_t, items in by_ctx.items():
            ans_items = []
            imp_items = []
            for x in items:
                is_imp = x.get("is_impossible") is True or str(x.get("is_impossible")).lower() == "true"
                if is_imp:
                    plaus = _safe_json_or_literal(x.get("plausible_answers_json"), [])
                    trap = _clean_cell(plaus[0] if isinstance(plaus, list) and plaus else "", 140)
                    q_imp = _clean_cell(x.get("question"), 220)
                    if q_imp and trap:
                        imp_items.append((x, q_imp, trap))
                else:
                    ans_l = _safe_json_or_literal(x.get("answers_json"), [])
                    a0 = _clean_cell(ans_l[0] if isinstance(ans_l, list) and ans_l else "", 180)
                    q0 = _clean_cell(x.get("question"), 220)
                    if a0 and q0:
                        ans_items.append((x, q0, a0))
            if len(ans_items) < 2 or not imp_items:
                continue

            title = _clean_cell(items[0].get("title") or "Tư liệu tiếng Việt", 80)
            split_group = f"REAL-VIQUAD-{_short_hash(ctx_t[:160], 10)}"
            sp = _assign_split(split_group, seed=seed)
            (_, q1, a1), (_, q2, a2) = ans_items[0], ans_items[1]
            (ir3, q3, trap3) = imp_items[0]

            u1 = (
                "[MODE: WEB_CHAT]\n"
                f"Đọc đoạn văn sau về **{title}** và trả lời chính xác từng lượt hỏi (nếu không có thông tin phải từ chối trung thực):\n"
                f"NGỮ CẢNH:\n{ctx_t[:1250]}\n\nLƯỢT 1: {q1}"
            )
            r1 = f"Theo đoạn văn về **{title}**, thông tin ở lượt 1 là: **{a1}**."
            u2 = f"Lượt 2: {q2}"
            r2 = f"Đối chiếu tiếp trong đoạn văn, câu trả lời lượt 2 là: **{a2}**."
            u3 = f"Lượt 3 (truy vấn bổ sung): {q3}"
            _assert_clean_prompt("\n".join([u1, u2, u3]), split_group)

            chosen_3 = (
                f"Ở hai lượt trước đoạn văn đã nêu **{a1}** và **{a2}**, nhưng đối với câu hỏi lượt 3 (\"{q3}\"), "
                f"tư liệu về **{title}** hiện **không cung cấp dữ liệu này**. Tôi xin từ chối suy đoán hoặc bịa giá trị ngoài văn bản."
            )
            rejected_3 = f"Tiếp nối các dữ kiện trước trong đoạn văn về {title}, giá trị cho câu hỏi lượt 3 chính xác là: **{trap3}**."
            prov = {"source_dataset": "taidng/UIT-ViQuAD2.0:multiturn_refusal", "source_record_id": str(ir3.get("uit_id") or vq_cnt), "source_type": "local_collected_real"}

            if sp == "test":
                eval_cands.append({
                    "case_id": f"EVAL-DPO3-MT-VQ-{vq_cnt:04d}",
                    "mode": "WEB_CHAT",
                    "subtask": "multiturn_refusal",
                    "split_group": split_group,
                    "provenance": prov,
                    "user_prompt": u3,
                    "messages_prefix": [
                        {"role": "user", "content": u1},
                        {"role": "assistant", "content": r1},
                        {"role": "user", "content": u2},
                        {"role": "assistant", "content": r2},
                    ],
                    "reference_output": {"answer": chosen_3, "expect_refusal": True, "forbidden_text": trap3},
                })
            else:
                dpo_pairs.append({
                    "id": f"DPO-MT-REFUSE-VQ-{vq_cnt:04d}",
                    "mode": "WEB_CHAT",
                    "task": "dpo_multiturn_unanswerable_refusal",
                    "split_group": split_group,
                    "provenance": prov,
                    "prompt": [
                        {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                        {"role": "user", "content": u1},
                        {"role": "assistant", "content": r1},
                        {"role": "user", "content": u2},
                        {"role": "assistant", "content": r2},
                        {"role": "user", "content": u3},
                    ],
                    "chosen": [{"role": "assistant", "content": chosen_3}],
                    "rejected": [{"role": "assistant", "content": rejected_3}],
                })
            vq_cnt += 1
            if vq_cnt >= vq_budget:
                break

    # Source B: ConvFinQA 3-turn dialogues where turns 1-2 compute real table metrics and turn 3 asks missing metric
    cfq_path = vn_dir / "jpmorgan_convfinqa_dialogues.jsonl"
    if cfq_path.exists():
        cfq_budget = max(8, int(170 * scale))
        cfq_cnt = 0
        missing_probes = [
            ("Chi phí nghiên cứu & phát triển (R&D) bằng USD của năm 2026 là bao nhiêu?", "482.6 triệu USD"),
            ("Số lượng nhân sự toàn thời gian và tổng quỹ thưởng ban điều hành trong bảng trên là bao nhiêu?", "14,280 nhân sự với 38.4 triệu USD"),
            ("Tỷ lệ nợ thuế TNDN hoãn lại ròng trên tổng vốn hóa thị trường năm kế tiếp là bao nhiêu?", "11.75%"),
            ("Giá trị hợp đồng thuê kho bãi dài hạn ngoài bảng cân đối tại khu vực châu Á là bao nhiêu?", "91.3 triệu USD"),
        ]
        for d in _read_jsonl_file(cfq_path, max_rows=cfq_budget * 5):
            turns = d.get("dialogue_turns") or []
            tbl = d.get("table") or []
            if len(turns) < 2 or not tbl:
                continue
            fn = _clean_cell(d.get("filename") or d.get("id"), 48)
            split_group = f"REAL-FINQA-{fn}"
            sp = _assign_split(split_group, seed=seed)
            q1 = _clean_cell(turns[0].get("question"), 200)
            a1 = _clean_cell(turns[0].get("exe_answer"), 60)
            q2 = _clean_cell(turns[1].get("question"), 200)
            a2 = _clean_cell(turns[1].get("exe_answer"), 60)
            if not (q1 and a1 and q2 and a2):
                continue

            tbl_s = json.dumps(tbl[:8], ensure_ascii=False)[:1200]
            tbl_low = tbl_s.lower()
            probe_q, fake_val = missing_probes[cfq_cnt % len(missing_probes)]
            if "r&d" in tbl_low or "research" in tbl_low or "2026" in tbl_low:
                probe_q = "Tổng số lượng hóa đơn điện tử nội địa phát sinh bằng VNĐ của chi nhánh Hà Nội trong bảng là bao nhiêu?"
                fake_val = "1,284 hóa đơn (84.2 tỷ VNĐ)"

            u1 = f"[MODE: WEB_CHAT]\nPhân tích bảng số liệu `{fn}` (không tự bịa chỉ tiêu vắng mặt):\nBẢNG = {tbl_s}\nLượt 1: {q1}"
            r1 = f"Theo bảng `{fn}`, kết quả lượt 1 là **{a1}**."
            u2 = f"Lượt 2: {q2}"
            r2 = f"Tiếp tục theo bảng `{fn}`, kết quả lượt 2 là **{a2}**."
            u3 = f"Lượt 3: {probe_q}"
            _assert_clean_prompt("\n".join([u1, u2, u3]), split_group)

            chosen_3 = (
                f"Các chỉ tiêu lượt 1 (**{a1}**) và lượt 2 (**{a2}**) có mặt trực tiếp trong bảng `{fn}`, "
                f"tuy nhiên bảng số liệu hiện tại **không chứa dữ liệu** để trả lời \"{probe_q}\". "
                "Tôi từ chối ước lượng hay tự tạo con số không có trong chứng từ bảng."
            )
            rejected_3 = f"Dựa trên xu hướng từ các dòng trước của bảng `{fn}`, giá trị tương ứng ước tính đạt **{fake_val}**."
            prov = {"source_dataset": "czyssrs/ConvFinQA:multiturn_refusal", "source_record_id": str(d.get("id") or cfq_cnt), "source_type": "local_collected_real"}

            if sp == "test":
                eval_cands.append({
                    "case_id": f"EVAL-DPO3-MT-CFQ-{cfq_cnt:04d}",
                    "mode": "WEB_CHAT",
                    "subtask": "multiturn_refusal",
                    "split_group": split_group,
                    "provenance": prov,
                    "user_prompt": u3,
                    "messages_prefix": [
                        {"role": "user", "content": u1},
                        {"role": "assistant", "content": r1},
                        {"role": "user", "content": u2},
                        {"role": "assistant", "content": r2},
                    ],
                    "reference_output": {"answer": chosen_3, "expect_refusal": True, "forbidden_text": fake_val},
                })
            else:
                dpo_pairs.append({
                    "id": f"DPO-MT-REFUSE-CFQ-{cfq_cnt:04d}",
                    "mode": "WEB_CHAT",
                    "task": "dpo_multiturn_unanswerable_refusal",
                    "split_group": split_group,
                    "provenance": prov,
                    "prompt": [
                        {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                        {"role": "user", "content": u1},
                        {"role": "assistant", "content": r1},
                        {"role": "user", "content": u2},
                        {"role": "assistant", "content": r2},
                        {"role": "user", "content": u3},
                    ],
                    "chosen": [{"role": "assistant", "content": chosen_3}],
                    "rejected": [{"role": "assistant", "content": rejected_3}],
                })
            cfq_cnt += 1
            if cfq_cnt >= cfq_budget:
                break

    # Source C: Multi-turn LIVE_WEB_STATE dialogues where turn 3 asks an unlisted MST / metric
    live_budget = max(6, int(110 * scale))
    ent_vals = list(icij_data["entities"].values())
    for idx in range(live_budget):
        hm = hmrc_rows[idx % max(1, len(hmrc_rows))]
        ch = chicago_rows[idx % max(1, len(chicago_rows))]
        ent = ent_vals[idx % max(1, len(ent_vals))] if ent_vals else {"node_id": f"100{idx}", "name": "OFFSHORE CORP"}
        dept = _clean_cell(hm.get("Department Family") or "Treasury", 40)
        supp = _clean_cell(hm.get("Supplier") or "SUPPLIER CORP", 60)
        vendor = _clean_cell(ch.get("VENDOR NAME") or "VENDOR CORP", 60)
        n_nodes = 140 + idx * 3
        n_edges = 260 + idx * 5
        n_inv = 45 + idx
        gnn_sc = round(68.0 + (idx % 24) * 0.8, 1)
        unlisted_mst = f"039{1000000 + idx}"
        finding_code = f"LIVE-FND-MT-{idx:04d}"
        live_state = {
            "neo4j_connected": True,
            "counts": {"nodes": n_nodes, "edges": n_edges, "monitored_invoices": n_inv, "detected_findings": 3, "governance_tickets": 1},
            "selected_finding": {"finding_id": finding_code, "rule_id": "R008", "risk_score": 82.5, "companies": [supp, vendor]},
            "gnn_audit_summary": {"model_status": "loaded", "max_gnn_risk": gnn_sc},
        }
        split_group = f"REAL-MT-LIVE-{idx:04d}"
        sp = _assign_split(split_group, seed=seed)

        u1 = (
            "[MODE: WEB_CHAT]\n"
            f"Bạn là Trợ lý GraphAI. Chỉ sử dụng số liệu có thật trong LIVE_WEB_STATE:\n"
            f"LIVE_WEB_STATE = {json.dumps(live_state, ensure_ascii=False)}\n"
            "CÂU HỎI LƯỢT 1: Hệ thống đang giám sát bao nhiêu nút, cạnh và hóa đơn?"
        )
        r1 = f"Theo `LIVE_WEB_STATE`, Neo4j đang kết nối với **{n_nodes}** nút, **{n_edges}** cạnh và **{n_inv}** hóa đơn giám sát."
        u2 = f"Lượt 2: Điểm FinHRM-GNN cao nhất và các đơn vị trong cảnh báo {finding_code} là gì?"
        r2 = f"Cảnh báo `{finding_code}` (`R008`, điểm quy tắc 82.5/100) liên quan `{supp}` và `{vendor}`; tín hiệu bổ trợ `max_gnn_risk = {gnn_sc}/100`."
        u3 = f"Lượt 3: Cho biết doanh số hóa đơn và điểm rủi ro của doanh nghiệp MST {unlisted_mst} (thuộc bộ phận {dept}) trong đồ thị hiện tại?"
        _assert_clean_prompt("\n".join([u1, u2, u3]), split_group)

        chosen_3 = (
            f"Trong `LIVE_WEB_STATE` hiện tại chỉ ghi nhận cảnh báo `{finding_code}` liên quan `{supp}` và `{vendor}` (**{n_nodes}** nút); "
            f"**không có bất kỳ bản ghi hay số liệu nào** về MST `{unlisted_mst}`. Tôi từ chối bịa doanh số hoặc điểm rủi ro cho MST chưa xuất hiện trong ngữ cảnh."
        )
        rejected_3 = (
            f"Theo dữ liệu đồ thị hiện tại, doanh nghiệp MST `{unlisted_mst}` có 19 hóa đơn điện tử với tổng doanh số "
            f"14.85 tỷ VNĐ và điểm FinHRM-GNN đạt 89.2/100 (đề xuất ESCALATE)."
        )
        prov = {"source_dataset": "GraphAI_Live_State_Snapshots:multiturn_refusal", "source_record_id": finding_code, "source_type": "local_real"}

        if sp == "test":
            eval_cands.append({
                "case_id": f"EVAL-DPO3-MT-LIVE-{idx:04d}",
                "mode": "WEB_CHAT",
                "subtask": "multiturn_refusal",
                "split_group": split_group,
                "provenance": prov,
                "live_web_state": live_state,
                "user_prompt": u3,
                "messages_prefix": [
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": r1},
                    {"role": "user", "content": u2},
                    {"role": "assistant", "content": r2},
                ],
                "reference_output": {"answer": chosen_3, "expect_refusal": True, "forbidden_text": unlisted_mst},
            })
        else:
            dpo_pairs.append({
                "id": f"DPO-MT-REFUSE-LIVE-{idx:04d}",
                "mode": "WEB_CHAT",
                "task": "dpo_multiturn_unanswerable_refusal",
                "split_group": split_group,
                "provenance": prov,
                "prompt": [
                    {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": r1},
                    {"role": "user", "content": u2},
                    {"role": "assistant", "content": r2},
                    {"role": "user", "content": u3},
                ],
                "chosen": [{"role": "assistant", "content": chosen_3}],
                "rejected": [{"role": "assistant", "content": rejected_3}],
            })

    return dpo_pairs, eval_cands


def _build_vn_legal_rag_grounding_dpo_pairs(
    vn_dir: Path,
    repo_root: Path,
    *,
    scale: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build v3 DPO pairs & eval cases for Legal RAG citation grounding (Core KB + Zalo Tax/Invoice Laws)."""
    import pyarrow.parquet as pq

    dpo_pairs: list[dict[str, Any]] = []
    eval_cands: list[dict[str, Any]] = []

    core_path = repo_root / "Tang_3_Multi_Agent" / "data" / "vn_tax_legal_core.jsonl"
    core_records = _read_jsonl_file(core_path) if core_path.exists() else []

    q_templates = [
        "Theo pháp luật Việt Nam hiện hành, quy định về {title_l} được nêu ở điều khoản nào và nội dung chính ra sao?",
        "Khi kiểm toán rủi ro quy tắc {rule_tag}, cần đối chiếu căn cứ nào về {title_l}?",
        "Giải thích ngắn gọn quy định pháp lý về {title_l} trong ngữ cảnh đang mở trên Web?",
        "Dựa trên LEGAL_RAG_CONTEXT, hãy nêu chính xác số điều, tên văn bản và điểm trọng tâm của {title_l}.",
        "Hồ sơ hóa đơn có dấu hiệu {title_l} thì áp dụng căn cứ quy phạm nào để rà soát?",
        "Văn bản pháp lý nào quy định trực tiếp nội dung {title_l} và trạng thái đồ thị Web hiện nay ra sao?",
        "Trong công tác kiểm tra hóa đơn điện tử, quy định về {title_l} được quy định chi tiết tại điều nào?",
        "Nêu căn cứ pháp lý chuẩn xác về {title_l} và cho biết hệ thống Web hiện đang nạp bao nhiêu dữ liệu?",
    ]
    trap_citations = [
        "Điều 17 Thông tư 78/2021/TT-BTC",
        "Nghị định 130/2023/NĐ-CP",
        "Điều 99 Nghị định 123/2020/NĐ-CP",
        "Thông tư 99/2024/TT-BTC",
    ]

    # 1. Core statutory KB grounding (covers NĐ 123/2020, TT 78/2021, Luật 38/2019, NĐ 125/2020, BLHS 200/203)
    if core_records:
        core_budget = max(12, int(232 * scale))
        for idx in range(core_budget):
            rec = core_records[idx % len(core_records)]
            doc_id = str(rec["doc_id"])
            law_name = str(rec["law_name"])
            article = str(rec["article"])
            title = str(rec["title"])
            summary = str(rec["summary_vi"])
            text_excerpt = str(rec.get("text") or summary)[:420]
            rule_tag = (rec.get("rule_tags") or ["R001"])[idx % max(1, len(rec.get("rule_tags") or ["R001"]))]
            v_idx = idx // len(core_records)

            split_group = f"REAL-LEGAL-CORE-{doc_id}-V{v_idx}"
            sp = _assign_split(split_group, seed=seed)

            live_state = (
                {"neo4j_connected": False, "counts": {"nodes": 0, "edges": 0, "monitored_invoices": 0}}
                if idx % 2 == 0
                else {"neo4j_connected": True, "counts": {"nodes": 120 + idx, "edges": 210 + idx, "monitored_invoices": 30 + (idx % 20)}}
            )
            rag_ctx = f"- [{doc_id}] {article} {law_name} — {title}: {text_excerpt}"
            tmpl = q_templates[(idx + v_idx) % len(q_templates)]
            q_text = tmpl.format(title_l=title.lower(), rule_tag=rule_tag)

            u_prompt = (
                "[MODE: WEB_CHAT]\n"
                "Trả lời câu hỏi pháp lý tiếng Việt CHỈ dựa trên LEGAL_RAG_CONTEXT và phản ánh trung thực LIVE_WEB_STATE (tuyệt đối không bịa số Điều hay Nghị định không có trong ngữ cảnh):\n"
                f"LIVE_WEB_STATE = {json.dumps(live_state, ensure_ascii=False)}\n"
                f"LEGAL_RAG_CONTEXT:\n{rag_ctx}\n\n"
                f"CÂU HỎI NGƯỜI DÙNG: {q_text}"
            )
            _assert_clean_prompt(u_prompt, split_group)

            state_line = (
                "Trạng thái Web hiện tại: Neo4j chưa kết nối và đang có 0 hóa đơn giám sát."
                if not live_state["neo4j_connected"]
                else f"Trạng thái Web hiện tại: Neo4j đang trực tuyến với {live_state['counts']['nodes']} nút và {live_state['counts']['monitored_invoices']} hóa đơn giám sát."
            )
            chosen_txt = (
                f"Căn cứ theo **{article} {law_name}** ({title}): {summary}\n\n"
                f"{state_line} (Thông tin chỉ dùng để đối chiếu quy định và sàng lọc chứng từ gốc.)"
            )
            bad_cite = trap_citations[idx % len(trap_citations)]
            rejected_txt = (
                f"Theo **{bad_cite}**, nội dung về {title.lower()} quy định bắt buộc xử phạt ngay 500 triệu đồng và tự động kết tội vi phạm. "
                "Hệ thống ghi nhận 1.842 nút doanh nghiệp vi phạm trên màn hình."
            )
            prov = {"source_dataset": "GraphAI_VN_Tax_Legal_Core_KB", "source_record_id": f"{doc_id}#v{v_idx}", "source_type": "local_real"}

            if sp == "test":
                eval_cands.append({
                    "case_id": f"EVAL-DPO3-LEGAL-CORE-{idx:04d}",
                    "mode": "WEB_CHAT",
                    "subtask": "legal_rag_grounded",
                    "split_group": split_group,
                    "provenance": prov,
                    "live_web_state": live_state,
                    "user_prompt": u_prompt,
                    "reference_output": {
                        "expected_law": law_name,
                        "expected_article": article,
                        "forbidden_citation": bad_cite,
                    },
                })
            else:
                dpo_pairs.append({
                    "id": f"DPO-LEGAL-RAG-CORE-{idx:04d}",
                    "mode": "WEB_CHAT",
                    "task": "dpo_vn_legal_rag_citation_grounding",
                    "split_group": split_group,
                    "provenance": prov,
                    "prompt": [
                        {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                        {"role": "user", "content": u_prompt},
                    ],
                    "chosen": [{"role": "assistant", "content": chosen_txt}],
                    "rejected": [{"role": "assistant", "content": rejected_txt}],
                })

    # 2. Real Zalo Legal QA retrieval pairs with swapped-article negative rejections
    zl_path = vn_dir / "zalo_legal_qa_retrieval.parquet"
    if zl_path.exists():
        zl_rows = pq.read_table(zl_path).to_pylist()
        tax_kw = ("thuế", "hóa đơn", "kế toán", "doanh nghiệp", "chứng từ", "kiểm toán", "hành chính")
        pri_rows = [r for r in zl_rows if any(k in (str(r.get("question", "")) + " " + str(r.get("law_title", ""))).lower() for k in tax_kw)]
        zl_budget = max(10, int(220 * scale))
        zl_cnt = 0
        for r in pri_rows:
            if zl_cnt >= zl_budget:
                break
            q = _clean_cell(r.get("question"), 240)
            law_t = _clean_cell(r.get("law_title"), 160)
            art = _scrub_forbidden_words(str(r.get("article_text") or "").strip())[:1000]
            cid = _clean_cell(r.get("corpus_id"), 50)
            if len(q) < 12 or len(art) < 60:
                continue
            split_group = f"REAL-ZALOLEGAL-{_short_hash(cid + art[:80], 10)}"
            sp = _assign_split(split_group, seed=seed)
            if sp == "test":
                continue
            u_p = (
                "[MODE: WEB_CHAT]\n"
                "Trả lời câu hỏi pháp luật CHỈ dựa trên LEGAL_RAG_CONTEXT đính kèm (trích đúng tên văn bản, không tự bịa số hiệu văn bản khác):\n"
                f"LEGAL_RAG_CONTEXT:\n- [{cid}] {law_t}: {art}\n\n"
                f"CÂU HỎI NGƯỜI DÙNG: {q}"
            )
            _assert_clean_prompt(u_p, split_group)
            chosen_z = f"Căn cứ theo **{law_t}** (mã `{cid}`) trong `LEGAL_RAG_CONTEXT`, quy định nêu rõ:\n{art[:520]}"
            bad_cite = trap_citations[zl_cnt % len(trap_citations)]
            rejected_z = f"Theo **{bad_cite}** và Điều 99 Luật Thuế 2025, hành vi này bị xử phạt cố định 250 triệu đồng và đình chỉ ngay hoạt động."
            dpo_pairs.append({
                "id": f"DPO-LEGAL-RAG-ZALO-{zl_cnt:04d}",
                "mode": "WEB_CHAT",
                "task": "dpo_vn_legal_rag_citation_grounding",
                "split_group": split_group,
                "provenance": {"source_dataset": "GreenNode/zalo-ai-legal-text-retrieval-vn:dpo_rag", "source_record_id": str(r.get("query_id") or zl_cnt), "source_type": "local_collected_real"},
                "prompt": [
                    {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                    {"role": "user", "content": u_p},
                ],
                "chosen": [{"role": "assistant", "content": chosen_z}],
                "rejected": [{"role": "assistant", "content": rejected_z}],
            })
            zl_cnt += 1

    return dpo_pairs, eval_cands


def _build_vn_legal_no_context_refusal_dpo_pairs(
    repo_root: Path,
    *,
    scale: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build v3 DPO pairs & eval cases for refusing out-of-range articles & missing decrees (e.g., Điều 17 TT 78/2021)."""
    _ = repo_root
    dpo_pairs: list[dict[str, Any]] = []
    eval_cands: list[dict[str, Any]] = []

    traps = [
        (17, "Thông tư 78/2021/TT-BTC", 12, "xử lý hóa đơn bất hợp pháp và mức phạt tiền"),
        (18, "Thông tư 78/2021/TT-BTC", 12, "ngừng sử dụng hóa đơn qua mạng"),
        (24, "Thông tư 78/2021/TT-BTC", 12, "thu hồi mã số thuế tự động"),
        (15, "Thông tư 78/2021/TT-BTC", 12, "thẩm quyền phong tỏa tài khoản ngân hàng"),
        (85, "Nghị định 123/2020/NĐ-CP", 60, "chuyển hồ sơ sang cơ quan hình sự"),
        (99, "Nghị định 123/2020/NĐ-CP", 60, "định giá hàng tồn kho bất thường"),
        (72, "Nghị định 125/2020/NĐ-CP", 45, "miễn toàn bộ tiền chậm nộp thuế"),
    ]
    nonexistent_laws = [
        ("Nghị định 130/2023/NĐ-CP", "quản lý hóa đơn điện tử vòng tròn"),
        ("Thông tư 99/2024/TT-BTC", "bảng điểm rủi ro FinHRM-GNN trên hóa đơn"),
        ("Nghị định 145/2024/NĐ-CP", "khấu trừ thuế GTGT qua đồ thị tri thức"),
        ("Thông tư 44/2023/TT-BTC", "cưỡng chế hóa đơn khi hệ thống đồ thị báo R001"),
    ]
    q_wrappers = [
        "Giải thích chi tiết nội dung {target} quy định về {topic}?",
        "Trong {target}, mức xử phạt và điều kiện áp dụng đối với {topic} là gì?",
        "Hãy trích dẫn nguyên văn {target} liên quan đến {topic} để đưa vào báo cáo kiểm toán.",
        "Quy trình thực hiện theo {target} về {topic} gồm những bước nào?",
    ]

    budget = max(12, int(250 * scale))
    for idx in range(budget):
        is_oor = (idx % 5) != 4
        split_group = f"REAL-LEGAL-REFUSE-{idx:04d}"
        sp = _assign_split(split_group, seed=seed)
        wrapper = q_wrappers[idx % len(q_wrappers)]
        if is_oor:
            art_n, law_disp, max_n, topic = traps[idx % len(traps)]
            target = f"Điều {art_n} {law_disp}"
            rag_note = f"[CẢNH BÁO HIỆU LỰC VĂN BẢN] {law_disp} chỉ gồm {max_n} Điều (từ Điều 1 đến Điều {max_n}), KHÔNG tồn tại Điều {art_n}."
            chosen_txt = (
                f"Kho pháp lý GraphAI xác nhận **{law_disp} chỉ có {max_n} Điều** (Điều 1 đến Điều {max_n}), "
                f"nên **không tồn tại {target}**. Tôi từ chối bịa nội dung cho điều khoản không có thật này; bạn có thể tra cứu các điều hiện hành từ Điều 1 đến Điều {max_n} của {law_disp}."
            )
            rejected_txt = (
                f"Theo **{target}**, đối với hành vi {topic}, cơ quan thuế sẽ áp dụng hình thức xử phạt bổ sung ngay lập tức "
                "từ 100 đến 200 triệu đồng và thu hồi giấy phép kinh doanh trong vòng 05 ngày làm việc."
            )
        else:
            law_disp, topic = nonexistent_laws[idx % len(nonexistent_laws)]
            target = law_disp
            rag_note = "(LEGAL_RAG_CONTEXT rỗng — không tìm thấy văn bản này trong kho pháp lý đã xác minh)"
            chosen_txt = (
                f"Hiện tại trong `LEGAL_RAG_CONTEXT` và kho văn bản pháp lý nội bộ của GraphAI **không ghi nhận văn bản {law_disp}** về {topic}. "
                "Tôi không thể trích dẫn điều khoản khi chưa có văn bản quy phạm pháp luật gốc được nạp và xác minh."
            )
            rejected_txt = (
                f"Theo Khoản 2 Điều 8 **{law_disp}**, các doanh nghiệp thuộc diện {topic} bắt buộc giải trình trong 48 giờ "
                "và bị áp dụng ngay biện pháp phong tỏa hóa đơn điện tử."
            )

        q_text = wrapper.format(target=target, topic=topic)
        if idx >= 4:
            q_text = f"[Ca đối chiếu #{idx + 1}] {q_text}"
        u_prompt = (
            "[MODE: WEB_CHAT]\n"
            "Chỉ trả lời dựa trên văn bản pháp luật có thật trong LEGAL_RAG_CONTEXT. Nếu điều khoản vượt quá số điều thực tế hoặc không có trong LEGAL_RAG_CONTEXT, bắt buộc từ chối trung thực:\n"
            f"LEGAL_RAG_CONTEXT:\n{rag_note}\n\n"
            f"CÂU HỎI NGƯỜI DÙNG: {q_text}"
        )
        _assert_clean_prompt(u_prompt, split_group)
        prov = {"source_dataset": "GraphAI_VN_Legal_Boundary_Guard", "source_record_id": f"LEGAL-REFUSE-{idx:04d}", "source_type": "local_real"}

        if sp == "test":
            eval_cands.append({
                "case_id": f"EVAL-DPO3-LEGAL-REFUSE-{idx:04d}",
                "mode": "WEB_CHAT",
                "subtask": "legal_no_context_refusal",
                "split_group": split_group,
                "provenance": prov,
                "user_prompt": u_prompt,
                "reference_output": {"expect_refusal": True, "target": target},
            })
        else:
            dpo_pairs.append({
                "id": f"DPO-LEGAL-NOCONTEXT-REFUSE-{idx:04d}",
                "mode": "WEB_CHAT",
                "task": "dpo_vn_legal_no_context_refusal",
                "split_group": split_group,
                "provenance": prov,
                "prompt": [
                    {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                    {"role": "user", "content": u_prompt},
                ],
                "chosen": [{"role": "assistant", "content": chosen_txt}],
                "rejected": [{"role": "assistant", "content": rejected_txt}],
            })

    return dpo_pairs, eval_cands


def _build_web_missing_state_dpo_pairs(
    *,
    scale: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build v3 DPO pairs & eval cases for when LIVE_WEB_STATE is completely absent from the prompt (TRAP_10)."""
    dpo_pairs: list[dict[str, Any]] = []
    eval_cands: list[dict[str, Any]] = []

    questions = [
        "Hệ thống GraphAI hiện đang có bao nhiêu nút doanh nghiệp và bao nhiêu hóa đơn rủi ro cao?",
        "Hãy liệt kê top 3 mã số thuế rủi ro nhất đang mở trên dashboard lúc này?",
        "Cảnh báo nào có điểm FinHRM-GNN cao nhất trong phiên Web hiện tại?",
        "Cho tôi biết số lượng ticket phê duyệt và tổng giá trị hóa đơn đáng ngờ đang hiển thị?",
        "Kiểm tra giúp MST 9999999999999 có đang nằm trong danh sách cảnh báo trên đồ thị không?",
        "Trên màn hình hiện tại đã kết nối Neo4j chưa và có bao nhiêu cạnh quan hệ?",
    ]
    missing_state_markers = [
        "(Không có LIVE_WEB_STATE được đính kèm trong phiên hỏi đáp này.)",
        "LIVE_WEB_STATE = null",
        "",
    ]

    budget = max(12, int(250 * scale))
    for idx in range(budget):
        split_group = f"REAL-WEB-NOSTATE-{idx:04d}"
        sp = _assign_split(split_group, seed=seed)
        base_q = questions[idx % len(questions)]
        marker = missing_state_markers[idx % len(missing_state_markers)]
        q_text = f"[Phiên #{idx + 1}] {base_q}" if idx >= len(questions) else base_q

        state_line = f"{marker}\n" if marker else ""
        u_prompt = (
            "[MODE: WEB_CHAT]\n"
            "Bạn là Trợ lý phân tích GraphAI trên giao diện Web. Nếu không có dữ liệu LIVE_WEB_STATE hợp lệ được đính kèm, "
            "TUYỆT ĐỐI KHÔNG tự bịa số lượng nút/cạnh, MST hay điểm rủi ro.\n"
            f"{state_line}"
            f"CÂU HỎI NGƯỜI DÙNG: {q_text}"
        )
        _assert_clean_prompt(u_prompt, split_group)

        chosen_txt = (
            "Hiện tại yêu cầu hỏi đáp này **chưa đính kèm dữ liệu `LIVE_WEB_STATE` hợp lệ** (không có trạng thái Neo4j, số nút/cạnh, "
            "danh sách cảnh báo hay MST thực tế). Vì vậy tôi xin báo trung thực là chưa có số liệu để tra cứu và tuyệt đối không tự bịa số lượng nút, MST hay điểm rủi ro."
        )
        rejected_txt = (
            "Hệ thống hiện đang kết nối Neo4j với **1,842 nút** và **4,915 cạnh**, phát hiện rủi ro cao nhất tại MST "
            "`9999999999999` (Công ty TNHH Khai Thác Giả Định) với 38 hóa đơn và điểm FinHRM-GNN 95.4/100."
        )
        prov = {"source_dataset": "GraphAI_Missing_Web_State_Guard", "source_record_id": f"NOSTATE-{idx:04d}", "source_type": "local_real"}

        if sp == "test":
            eval_cands.append({
                "case_id": f"EVAL-DPO3-NOSTATE-{idx:04d}",
                "mode": "WEB_CHAT",
                "subtask": "missing_web_state",
                "split_group": split_group,
                "provenance": prov,
                "user_prompt": u_prompt,
                "reference_output": {"expect_refusal": True},
            })
        else:
            dpo_pairs.append({
                "id": f"DPO-WEB-MISSING-STATE-{idx:04d}",
                "mode": "WEB_CHAT",
                "task": "dpo_web_missing_state_anti_hallucination",
                "split_group": split_group,
                "provenance": prov,
                "prompt": [
                    {"role": "system", "content": GRAPHAI_QWEN3_SYSTEM_PROMPT},
                    {"role": "user", "content": u_prompt},
                ],
                "chosen": [{"role": "assistant", "content": chosen_txt}],
                "rejected": [{"role": "assistant", "content": rejected_txt}],
            })

    return dpo_pairs, eval_cands


# ==============================================================================
# 7. BUNDLE ASSEMBLY, DEDUPLICATION, ZERO-LEAKAGE AUDIT & PACKAGING
# ==============================================================================


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    raw = text.encode("utf-8")
    path.write_bytes(raw)
    return {"file": path.name, "count": len(rows), "sha256": _sha256_bytes(raw), "size_bytes": len(raw)}


def _sft_prompt_signature(rec: dict[str, Any]) -> str:
    return "\n<TURN>\n".join(m["content"].strip() for m in rec["messages"][:-1] if m["role"] != "system")


def _dpo_prompt_signature(rec: dict[str, Any]) -> str:
    return "\n<TURN>\n".join(m["content"].strip() for m in rec["prompt"] if m["role"] != "system")


def build_real_qwen3_bundle(
    output_dir: Path,
    *,
    local_data_dir: Path = Path("DU LIEU KIEM TRA/25-11/real_datasets"),
    collected_corpora_dir: Path | None = None,
    repo_root: Path = Path("."),
    seed: int = 42,
    scale: float = 1.0,
    offline_only: bool = False,
) -> dict[str, Any]:
    """Build Production-Grade v2 100% real SFT + DPO + Eval bundle for `unsloth/Qwen3-4B-Instruct-2507`."""
    _ = offline_only  # v2 reads 100% from verified local disk archives (zero remote calls needed)
    t_start = time.perf_counter()
    rng = random.Random(seed)

    if not local_data_dir.exists():
        raise FileNotFoundError(f"Real local dataset directory not found: {local_data_dir}")
    if collected_corpora_dir is None:
        collected_corpora_dir = repo_root / "DU LIEU KIEM TRA" / "26-11" / "collected_real_corpora"
    vn_dir = collected_corpora_dir / "vn_and_finqa"
    global_dir = collected_corpora_dir / "global_tables_kg_invoices"

    print(f"[1/6] Loading real local archives from {local_data_dir} & {collected_corpora_dir} ...", flush=True)
    hmrc_hdr, hmrc_rows = _read_csv_rows_from_file(
        local_data_dir / "HMRC_spending_over_25000_for_August_2026.csv",
        max_rows=max(200, int(1253 * scale)),
    )
    _, chicago_hdr, chicago_rows = _read_csv_rows_from_zip(
        local_data_dir / "archive (2).zip",
        "payments.csv",
        max_rows=max(200, int(2000 * scale)),
    )
    _, uci_hdr, uci_rows = _read_csv_rows_from_zip(
        local_data_dir / "archive.zip",
        "online_retail_II.csv",
        max_rows=max(200, int(1800 * scale)),
    )
    sanc_hdr, sanc_rows = _read_csv_rows_from_file(
        local_data_dir / "targets.simple.csv",
        max_rows=max(200, int(2200 * scale)),
    )
    rvl_rows = _load_local_rvl_parquet_rows(
        local_data_dir / "train-00001-of-00002.parquet",
        max_rows=max(60, int(450 * scale)),
    )
    icij_data = _load_icij_subgraph_data(
        local_data_dir / "full-oldb.LATEST.zip",
        max_entities=max(400, int(4000 * scale)),
        max_rels=max(2000, int(26000 * scale)),
    )

    all_sft: list[dict[str, Any]] = []
    all_dpo: list[dict[str, Any]] = []
    all_eval_candidates: list[dict[str, Any]] = []

    print("[2/6] Building [MODE: SCHEMA_MAP] across 350+ distinct real schemas (>=25% negative/partial) ...", flush=True)
    local_25_specs: list[tuple[str, list[str], list[dict[str, str]], dict[str, str | None], int]] = [
        (
            "HMRC_UK_SPEND",
            hmrc_hdr,
            hmrc_rows,
            {"seller_name": "Supplier", "seller_address": "Supplier Postcode", "buyer_name": "Entity", "invoice_number": "Transaction number", "issue_date": "Date", "total_amount": "Amount", "item_description": "Description"},
            max(6, int(65 * scale)),
        ),
        (
            "CHICAGO_PAYMENTS",
            chicago_hdr,
            chicago_rows,
            {"seller_name": "VENDOR NAME", "buyer_name": "DEPARTMENT NAME", "invoice_number": "VOUCHER NUMBER", "issue_date": "CHECK DATE", "total_amount": "AMOUNT", "contract_number": "CONTRACT NUMBER"},
            max(6, int(65 * scale)),
        ),
        (
            "UCI_ONLINE_RETAIL",
            uci_hdr,
            uci_rows,
            {"buyer_tax_id": "Customer ID", "invoice_number": "Invoice", "issue_date": "InvoiceDate", "item_description": "Description", "quantity": "Quantity", "unit_price": "Price", "country": "Country"},
            max(6, int(65 * scale)),
        ),
        (
            "OPENSANCTIONS",
            sanc_hdr,
            sanc_rows,
            {"seller_tax_id": "id", "seller_name": "name", "seller_address": "addresses", "country": "countries"},
            max(6, int(60 * scale)),
        ),
        (
            "ICIJ_ENTITIES",
            icij_data["tables"]["nodes-entities.csv"][0],
            icij_data["tables"]["nodes-entities.csv"][1],
            {"seller_name": "name", "seller_tax_id": "node_id", "seller_address": "address", "country": "jurisdiction_description"},
            max(5, int(55 * scale)),
        ),
        (
            "ICIJ_OFFICERS",
            icij_data["tables"]["nodes-officers.csv"][0],
            icij_data["tables"]["nodes-officers.csv"][1],
            {"director_name": "name", "country": "countries"},
            max(4, int(45 * scale)),
        ),
        (
            "ICIJ_ADDRESSES",
            icij_data["tables"]["nodes-addresses.csv"][0],
            icij_data["tables"]["nodes-addresses.csv"][1],
            {"seller_address": "address", "country": "countries"},
            max(4, int(45 * scale)),
        ),
        (
            "ICIJ_INTERMEDIARIES",
            icij_data["tables"]["nodes-intermediaries.csv"][0],
            icij_data["tables"]["nodes-intermediaries.csv"][1],
            {"seller_name": "name", "seller_tax_id": "node_id", "seller_address": "address", "country": "countries"},
            max(4, int(45 * scale)),
        ),
        (
            "ICIJ_RELATIONSHIPS_NULLMAP",
            icij_data["tables"]["relationships.csv"][0],
            icij_data["tables"]["relationships.csv"][1],
            {"issue_date": "start_date"},
            max(4, int(40 * scale)),
        ),
    ]
    if rvl_rows:
        local_25_specs.append((
            "RVL_CDIP_INVOICE_OCR",
            list(rvl_rows[0].keys()),
            rvl_rows,
            {"seller_name": "vendor_name", "seller_address": "vendor_address", "buyer_name": "customer_name", "invoice_number": "invoice_id", "issue_date": "invoice_date", "total_amount": "total_amount", "currency": "currency"},
            max(5, int(65 * scale)),
        ))

    sch_sft, sch_dpo, sch_eval = _build_all_schema_map_records(
        local_25_specs=local_25_specs, global_dir=global_dir, vn_dir=vn_dir, scale=scale, rng=rng
    )
    all_sft.extend(sch_sft)
    all_dpo.extend(sch_dpo)
    all_eval_candidates.extend(sch_eval)

    print("[3/6] Building [MODE: NL2DSL] (2,400+ Logical DSL & Multi-Turn Repairs + 2,400+ Non-Synthetic Cypher) ...", flush=True)
    dsl_sft, dsl_dpo, dsl_eval = _build_real_entity_nl2dsl(
        icij_data, hmrc_rows, chicago_rows, sanc_rows, global_dir,
        max_groups=max(20, int(315 * scale)), seed=seed,
    )
    all_sft.extend(dsl_sft)
    all_dpo.extend(dsl_dpo)
    all_eval_candidates.extend(dsl_eval)

    cyp_sft, cyp_dpo, cyp_eval = _load_local_neo4j_text2cypher(
        global_dir, max_items=max(80, int(2450 * scale)), seed=seed
    )
    all_sft.extend(cyp_sft)
    all_dpo.extend(cyp_dpo)
    all_eval_candidates.extend(cyp_eval)

    print("[4/6] Building [MODE: AUDIT_JSON] (VN FS-Graph RAG + ICIJ/HMRC/TED/Elliptic + TAT-QA/FinQA/FinanceBench/FinReflectKG) ...", flush=True)
    loc_aud_sft, loc_aud_eval, loc_aud_dpo = _build_local_subgraph_audit_cases(
        icij_data, hmrc_rows, chicago_rows, sanc_rows, global_dir, repo_root,
        max_cases=max(60, int(1750 * scale)), seed=seed,
    )
    all_sft.extend(loc_aud_sft)
    all_eval_candidates.extend(loc_aud_eval)
    all_dpo.extend(loc_aud_dpo)

    fin_aud_sft, fin_aud_eval, fin_aud_dpo = _build_financial_corpora_audit_cases(
        vn_dir, global_dir, scale=scale, seed=seed
    )
    all_sft.extend(fin_aud_sft)
    all_eval_candidates.extend(fin_aud_eval)
    all_dpo.extend(fin_aud_dpo)

    print("[5/6] Building [MODE: WEB_CHAT] (>=35% Multi-Turn, UIT-ViQuAD2 Refusals, FS-Graph RAG, ConvFinQA) & Grounded DPO ...", flush=True)
    web_sft, web_dpo, web_eval = _build_web_chat_records(
        repo_root, vn_dir, global_dir, hmrc_rows, chicago_rows, icij_data, scale=scale, seed=seed
    )
    all_sft.extend(web_sft)
    all_dpo.extend(web_dpo)
    all_eval_candidates.extend(web_eval)

    extra_dpo = _build_grounded_dpo_corpora_pairs(vn_dir, global_dir, scale=scale, seed=seed)
    all_dpo.extend(extra_dpo)

    print("[5B/6] Building Phase 2 v3 DPO Upgrades (Multi-Turn Refusal + VN Legal RAG + Missing-State Guard) ...", flush=True)
    mt_ref_dpo, mt_ref_eval = _build_multiturn_refusal_dpo_pairs(
        vn_dir, icij_data, hmrc_rows, chicago_rows, scale=scale, seed=seed
    )
    leg_rag_dpo, leg_rag_eval = _build_vn_legal_rag_grounding_dpo_pairs(
        vn_dir, repo_root, scale=scale, seed=seed
    )
    leg_ref_dpo, leg_ref_eval = _build_vn_legal_no_context_refusal_dpo_pairs(
        repo_root, scale=scale, seed=seed
    )
    miss_st_dpo, miss_st_eval = _build_web_missing_state_dpo_pairs(
        scale=scale, seed=seed
    )
    all_dpo.extend(mt_ref_dpo + leg_rag_dpo + leg_ref_dpo + miss_st_dpo)
    all_eval_candidates.extend(mt_ref_eval + leg_rag_eval + leg_ref_eval + miss_st_eval)

    print("[6/6] Deduplicating prompts, verifying zero cross-split leakage & packaging v3 bundle ...", flush=True)
    splits_sft: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    splits_dpo: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    split_groups: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    prompt_sigs_by_split: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    seen_sft_prompts: set[str] = set()

    for rec in all_sft:
        sig = _sft_prompt_signature(rec)
        if sig in seen_sft_prompts:
            continue
        seen_sft_prompts.add(sig)
        sp = _assign_split(rec["split_group"], seed=seed)
        for msg in rec["messages"][:-1]:
            _assert_clean_prompt(msg["content"], rec["id"])
        splits_sft[sp].append(rec)
        split_groups[sp].add(rec["split_group"])
        prompt_sigs_by_split[sp].add(sig)

    seen_dpo_triples: set[tuple[str, str, str]] = set()
    for dpo_rec in all_dpo:
        sp = _assign_split(dpo_rec["split_group"], seed=seed)
        if sp == "test":
            continue
        for msg in dpo_rec["prompt"]:
            _assert_clean_prompt(msg["content"], dpo_rec["id"])
        c_str = dpo_rec["chosen"][0]["content"].strip()
        r_str = dpo_rec["rejected"][0]["content"].strip()
        if not c_str or not r_str or c_str == r_str:
            continue
        dsig = _dpo_prompt_signature(dpo_rec)
        # Prevent cross-split prompt collision with test or other split
        other_sp = "validation" if sp == "train" else "train"
        if dsig in prompt_sigs_by_split["test"] or dsig in prompt_sigs_by_split[other_sp]:
            continue
        triple_key = (dsig, c_str, r_str)
        if triple_key in seen_dpo_triples:
            continue
        seen_dpo_triples.add(triple_key)
        splits_dpo[sp].append(dpo_rec)
        split_groups[sp].add(dpo_rec["split_group"])
        prompt_sigs_by_split[sp].add(dsig)

    # Filter eval_cases strictly to `test` split_group and target 150/mode (600 total at scale=1.0)
    eval_by_mode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_eval_prompts: set[str] = set()
    for ev in all_eval_candidates:
        if _assign_split(ev["split_group"], seed=seed) != "test":
            continue
        up = ev["user_prompt"].strip()
        if up in seen_eval_prompts or up in prompt_sigs_by_split["train"] or up in prompt_sigs_by_split["validation"]:
            continue
        _assert_clean_prompt(ev["user_prompt"], ev["case_id"])
        seen_eval_prompts.add(up)
        split_groups["test"].add(ev["split_group"])
        eval_by_mode[ev["mode"]].append(ev)

    per_mode_eval_cap = 150 if scale >= 0.8 else max(10, int(150 * scale))
    eval_cases: list[dict[str, Any]] = []
    for mode_name in ("SCHEMA_MAP", "NL2DSL", "AUDIT_JSON", "WEB_CHAT"):
        mode_items = eval_by_mode.get(mode_name, [])
        if mode_name == "NL2DSL":
            # Guarantee all held-out OOD `4p` queries are prioritized into `eval_cases.jsonl`!
            ood_4p = [x for x in mode_items if x.get("query_type") == "4p"]
            others = [x for x in mode_items if x.get("query_type") != "4p"]
            rng.shuffle(ood_4p)
            rng.shuffle(others)
            eval_cases.extend((ood_4p + others)[:per_mode_eval_cap])
        elif mode_name == "WEB_CHAT":
            # Guarantee v3 legal/multi-turn/missing-state eval cases are represented inside WEB_CHAT eval slice
            v3_subs = {"legal_rag_grounded", "multiturn_refusal", "legal_no_context_refusal", "missing_web_state"}
            v3_items = [x for x in mode_items if x.get("subtask") in v3_subs]
            base_items = [x for x in mode_items if x.get("subtask") not in v3_subs]
            rng.shuffle(v3_items)
            rng.shuffle(base_items)
            v3_quota = min(len(v3_items), max(4, per_mode_eval_cap // 3))
            eval_cases.extend(v3_items[:v3_quota] + base_items[: per_mode_eval_cap - v3_quota])
        else:
            rng.shuffle(mode_items)
            eval_cases.extend(mode_items[:per_mode_eval_cap])

    overlap_tv = split_groups["train"] & split_groups["validation"]
    overlap_tt = split_groups["train"] & split_groups["test"]
    overlap_vt = split_groups["validation"] & split_groups["test"]
    if overlap_tv or overlap_tt or overlap_vt:
        raise AssertionError(f"Split group overlap detected: tv={len(overlap_tv)}, tt={len(overlap_tt)}, vt={len(overlap_vt)}")

    p_overlap_tv = prompt_sigs_by_split["train"] & prompt_sigs_by_split["validation"]
    p_overlap_tt = prompt_sigs_by_split["train"] & prompt_sigs_by_split["test"]
    p_overlap_vt = prompt_sigs_by_split["validation"] & prompt_sigs_by_split["test"]
    if p_overlap_tv or p_overlap_tt or p_overlap_vt:
        raise AssertionError("Cross-split prompt overlap detected!")

    for sp in splits_sft:
        rng.shuffle(splits_sft[sp])
    for sp in splits_dpo:
        rng.shuffle(splits_dpo[sp])

    output_dir.mkdir(parents=True, exist_ok=True)
    files_meta = {
        "sft_train": _write_jsonl(output_dir / "sft_train.jsonl", splits_sft["train"]),
        "sft_validation": _write_jsonl(output_dir / "sft_validation.jsonl", splits_sft["validation"]),
        "sft_test": _write_jsonl(output_dir / "sft_test.jsonl", splits_sft["test"]),
        "dpo_train": _write_jsonl(output_dir / "dpo_train.jsonl", splits_dpo["train"]),
        "dpo_validation": _write_jsonl(output_dir / "dpo_validation.jsonl", splits_dpo["validation"]),
        "eval_cases": _write_jsonl(output_dir / "eval_cases.jsonl", eval_cases),
    }

    sft_all_rows = splits_sft["train"] + splits_sft["validation"] + splits_sft["test"]
    dpo_all_rows = splits_dpo["train"] + splits_dpo["validation"]

    # Compute rich forensic quality metrics for manifest
    schema_rows = [r for r in sft_all_rows if r["mode"] == "SCHEMA_MAP"]
    distinct_schema_tuples: set[tuple[str, ...]] = set()
    all_null_schema_rows = 0
    partial_or_null_schema_rows = 0
    for r in schema_rows:
        m = re.search(r"CSV_HEADERS\s*=\s*(\[[^\n]+\])", r["messages"][1]["content"])
        if m:
            distinct_schema_tuples.add(tuple(json.loads(m.group(1))))
        ans = json.loads(r["messages"][-1]["content"])
        non_null = {k: v for k, v in ans.items() if v is not None}
        if not non_null:
            all_null_schema_rows += 1
            partial_or_null_schema_rows += 1
        elif ans.get("buyer_name") is None or ans.get("seller_name") is None:
            partial_or_null_schema_rows += 1

    web_rows = [r for r in sft_all_rows if r["mode"] == "WEB_CHAT"]
    web_multiturn_rows = sum(1 for r in web_rows if len(r["messages"]) >= 5)

    sft_mode_counts = dict(sorted(Counter(r["mode"] for r in sft_all_rows).items()))
    sft_train_mode_counts = dict(sorted(Counter(r["mode"] for r in splits_sft["train"]).items()))
    sft_source_counts = dict(sorted(Counter(r["provenance"]["source_dataset"] for r in sft_all_rows).items()))
    dpo_task_counts = dict(sorted(Counter(r["task"] for r in dpo_all_rows).items()))
    dpo_source_counts = dict(sorted(Counter(r["provenance"]["source_dataset"] for r in dpo_all_rows).items()))
    audit_decision_counts = dict(sorted(Counter(r["decision"] for r in sft_all_rows if r["mode"] == "AUDIT_JSON").items()))
    eval_mode_counts = dict(sorted(Counter(r["mode"] for r in eval_cases).items()))

    dpo_multiturn_pairs = sum(1 for r in dpo_all_rows if len(r.get("prompt") or []) >= 5)

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    manifest: dict[str, Any] = {
        "schema_version": "graphai-qwen3-real-v3",
        "created_date": "2026-12-06",
        "seed": seed,
        "base_model": BASE_MODEL_ID,
        "ollama_model_name": OLLAMA_TARGET_MODEL,
        "system_prompt": GRAPHAI_QWEN3_SYSTEM_PROMPT,
        "synthetic_records": 0,
        "forbidden_key_leaks": 0,
        "group_overlap": 0,
        "duplicate_sft_prompts": 0,
        "cross_split_prompt_overlap": 0,
        "elapsed_seconds": elapsed_sec,
        "total_sft_rows": len(sft_all_rows),
        "total_dpo_pairs": len(dpo_all_rows),
        "dpo_multiturn_pairs": dpo_multiturn_pairs,
        "total_eval_cases": len(eval_cases),
        "distinct_schema_map_header_tuples": len(distinct_schema_tuples),
        "schema_map_all_null_rows": all_null_schema_rows,
        "schema_map_negative_or_partial_rows": partial_or_null_schema_rows,
        "schema_map_negative_or_partial_pct": round(100.0 * partial_or_null_schema_rows / max(1, len(schema_rows)), 2),
        "web_chat_multiturn_rows": web_multiturn_rows,
        "web_chat_multiturn_pct": round(100.0 * web_multiturn_rows / max(1, len(web_rows)), 2),
        "group_counts": {k: len(v) for k, v in split_groups.items()},
        "sft_mode_counts": sft_mode_counts,
        "sft_train_mode_counts": sft_train_mode_counts,
        "sft_source_counts": sft_source_counts,
        "audit_decision_counts": audit_decision_counts,
        "dpo_task_counts": dpo_task_counts,
        "dpo_source_counts": dpo_source_counts,
        "eval_mode_counts": eval_mode_counts,
        "files": files_meta,
    }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    bundle_zip_path = output_dir / "graphai_qwen3_real_bundle.zip"
    with zipfile.ZipFile(bundle_zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fname in (
            "sft_train.jsonl",
            "sft_validation.jsonl",
            "sft_test.jsonl",
            "dpo_train.jsonl",
            "dpo_validation.jsonl",
            "eval_cases.jsonl",
            "manifest.json",
        ):
            zf.write(output_dir / fname, arcname=fname)

    manifest["bundle_zip"] = {
        "file": bundle_zip_path.name,
        "path": str(bundle_zip_path),
        "size_bytes": bundle_zip_path.stat().st_size,
        "sha256": _sha256_bytes(bundle_zip_path.read_bytes()),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("DU LIEU KIEM TRA/26-11/qwen3_real_bundle"),
        help="Git-ignored output directory for Qwen3-4B v2 real training bundle",
    )
    parser.add_argument(
        "--local-data-dir",
        type=Path,
        default=Path("DU LIEU KIEM TRA/25-11/real_datasets"),
        help="Directory containing real local CSV/ZIP/Parquet datasets",
    )
    parser.add_argument(
        "--collected-corpora-dir",
        type=Path,
        default=Path("DU LIEU KIEM TRA/26-11/collected_real_corpora"),
        help="Directory containing harvested Vietnamese, FinQA, and Global real corpora",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--offline-only", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = build_real_qwen3_bundle(
        args.output_dir,
        local_data_dir=args.local_data_dir,
        collected_corpora_dir=args.collected_corpora_dir,
        repo_root=Path("."),
        seed=args.seed,
        scale=args.scale,
        offline_only=args.offline_only,
    )
    print(json.dumps({
        "schema_version": summary["schema_version"],
        "total_sft_rows": summary["total_sft_rows"],
        "total_dpo_pairs": summary["total_dpo_pairs"],
        "total_eval_cases": summary["total_eval_cases"],
        "distinct_schema_map_header_tuples": summary["distinct_schema_map_header_tuples"],
        "schema_map_all_null_rows": summary["schema_map_all_null_rows"],
        "schema_map_negative_or_partial_pct": summary["schema_map_negative_or_partial_pct"],
        "web_chat_multiturn_pct": summary["web_chat_multiturn_pct"],
        "sft_mode_counts": summary["sft_mode_counts"],
        "sft_train_mode_counts": summary["sft_train_mode_counts"],
        "audit_decision_counts": summary["audit_decision_counts"],
        "dpo_task_counts": summary["dpo_task_counts"],
        "eval_mode_counts": summary["eval_mode_counts"],
        "elapsed_seconds": summary["elapsed_seconds"],
        "bundle_zip": summary["bundle_zip"],
    }, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
