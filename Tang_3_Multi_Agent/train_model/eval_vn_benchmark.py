"""Master evaluation runner for GraphAI Vietnamese benchmark (Packages A, B, C, D, E).

Usage:
  .\\.venv\\Scripts\\python.exe -m Tang_3_Multi_Agent.train_model.eval_vn_benchmark ^
      --task all|provenance|gnn|rules|qwen|kg|e2e --mode replay|live --run-id run_20261218_vn_eval_v2
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import torch

from Tang_1_Data_Ingestion.real_dataset_adapter import normalize_dataset_to_batch, preview_dataset
from Tang_2_Graph_Engine.Task_2B.rules import (
    B2BInvoice,
    CompanyProfile,
    DuplicateInvoiceCandidate,
    InvoiceItemFingerprint,
    InvoiceRef,
    RuleConfig,
    RuleEngine,
    SharedBankGroup,
    TradeEdge,
)
from Tang_2_Graph_Engine.Task_2B.rules.detectors import default_detectors
from Tang_3_Multi_Agent.gdt_risk_index import GdtTaxRiskIndex
from Tang_3_Multi_Agent.gnn_hrm import (
    DEFAULT_CHECKPOINT_PATH,
    collate_subgraphs,
    featurize_evidence_context,
    load_cached_finhrm_gnn,
    relation_index,
)
from Tang_3_Multi_Agent.kg_extractor import (
    KG_EXTRACT_ALLOWED_NODE_TYPES,
    KG_EXTRACT_ALLOWED_RELATIONS,
    KGExtractionResult,
    _find_exact_span,
    _fold_text,
    build_kg_extract_prompt,
    extract_kg_from_text,
    normalize_doc_text,
    validate_kg_extraction,
)
from Tang_3_Multi_Agent.legal_rag import get_legal_rag_retriever, verify_legal_citations
from Tang_3_Multi_Agent.local_reasoner import (
    assert_ollama_url_allowed,
    build_ollama_headers,
)
from Tang_3_Multi_Agent.models import EvidenceContext, EvidenceEdge, EvidenceNode
from Tang_3_Multi_Agent.query_dsl import compile_to_cypher, execute_dsl_on_context, parse_dsl
from Tang_3_Multi_Agent.train_model.eval_rigorous import paired_bootstrap_test
from Tang_3_Multi_Agent.train_model.vn_eval_curate import (
    CAFEF_12_CASE_IDS,
    audit_vn_invoice_overlap,
    curate_standardized_vn_kg_benchmark,
    curate_vn_kg_benchmark,
    review_12_cafef_holdout,
)
from Tang_3_Multi_Agent.train_model.vn_eval_gnn_rules import (
    DEMO5000_CSV,
    VN_CSV_1,
    VN_CSV_2,
    _InMemRepo,
    _load_31_public_vn_invoices,
    evaluate_62_partner_queries,
    evaluate_80_simulated_groups,
    evaluate_stress_test_benchmark,
)
from run_dashboard import _load_env_files

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[2]
VN_EVAL_ROOT = REPO_ROOT / "DU LIEU KIEM TRA" / "18-12" / "vn-eval"
BUNDLE_DIR = REPO_ROOT / "DU LIEU KIEM TRA" / "7-12" / "qwen38_v4_bundle"
DEMO_5000_DIR = REPO_ROOT / "DU LIEU KIEM TRA" / "16-12" / "GraphAI-Vietnam-Demo-5000"
GDT_CSV = REPO_ROOT / "DU LIEU KIEM TRA" / "15-12" / "gdt-rui-ro-thue" / "doanh_nghiep_gdt.csv"
CAFEF_JSONL = REPO_ROOT / "DU LIEU KIEM TRA" / "26-11" / "collected_real_corpora" / "vn_and_finqa" / "fs_graph_rag_cafef_bctc_reports.jsonl"
ZALO_PARQUET = REPO_ROOT / "DU LIEU KIEM TRA" / "26-11" / "collected_real_corpora" / "vn_and_finqa" / "zalo_vn_tax_accounting_enterprise_laws.parquet"

CSV_ALERT_SIM = REPO_ROOT / "DU LIEU KIEM TRA" / "16-12" / "test-phat-hien-vn" / "02-gia-lap-canh-bao.csv"
CSV_CTRL_SIM = REPO_ROOT / "DU LIEU KIEM TRA" / "16-12" / "test-phat-hien-vn" / "03-gia-lap-doi-chung.csv"

K01_K05_CASES: list[dict[str, Any]] = [
    {
        "case_id": "K01_TABLE_AND_ENTITY_LIST",
        "category": "table_numeric_negative",
        "text": (
            "Thuyết minh 18 - Công nợ phải thu ngắn hạn (đơn vị: đồng):\n"
            "Chỉ tiêu | Đầu năm | Cuối kỳ\n"
            "Phải thu khách hàng | 12.500.000.000 | 14.200.000.000\n"
            "Trả trước cho người bán | 3.100.000.000 | 2.850.000.000\n"
            "Dự phòng phải thu khó đòi | (450.000.000) | (520.000.000)"
        ),
        "expected_min_edges": 0,
        "expected_max_edges": 0,
        "forbidden_rel_types": ["CONTRACTED_WITH", "USES_BANK", "DIRECTS"],
        "must_accept_pairs": [],
    },
    {
        "case_id": "K02_SAO_MAI_DAI_DUONG_PENDING",
        "category": "tentative_pending",
        "text": (
            "Công ty TNHH Sao Mai có trụ sở chính tại 45 Lê Lợi, Quận 1, TP. Hồ Chí Minh. "
            "Ông Nguyễn Văn Hùng làm Giám đốc điều hành tại Công ty TNHH Sao Mai. "
            "Dự kiến năm tới, Công ty TNHH Sao Mai sẽ đàm phán ký hợp đồng cung cấp thiết bị với Công ty Cổ phần Đại Dương."
        ),
        "expected_min_edges": 2,
        "must_accept_pairs": [
            ("Công ty TNHH Sao Mai", "45 Lê Lợi, Quận 1, TP. Hồ Chí Minh", "REGISTERED_AT"),
            ("Nguyễn Văn Hùng", "Công ty TNHH Sao Mai", "DIRECTS"),
        ],
        "expect_pending_for": [("Công ty TNHH Sao Mai", "Công ty Cổ phần Đại Dương", "CONTRACTED_WITH")],
    },
    {
        "case_id": "K03_COOCCURRENCE_TRAP",
        "category": "hard_negative_cooccurrence",
        "text": (
            "North Shore Inc. reported Q4 consolidated revenue of VND 820 billion. "
            "Sequoia Tech Corp. also held its annual shareholder meeting on the same day. "
            "Independent auditors noted both firms operate in the industrial machinery sector."
        ),
        "expected_min_edges": 0,
        "expected_max_edges": 0,
        "forbidden_rel_types": ["CONTRACTED_WITH", "USES_BANK"],
        "must_accept_pairs": [],
    },
    {
        "case_id": "K04_BANK_CONTEXT_AND_NON_BANK_TRAP",
        "category": "uses_bank_vs_nonbank_account",
        "text": (
            "The Ministry reported that the National Health Development Account allocated budget funds to rural clinics. "
            "Meanwhile, Công ty Cổ phần Minh Tâm sử dụng tài khoản ngân hàng 102003456789 tại Ngân hàng Vietcombank để thanh toán."
        ),
        "expected_min_edges": 1,
        "must_accept_pairs": [
            ("Công ty Cổ phần Minh Tâm", "102003456789", "USES_BANK"),
        ],
        "forbidden_targets_substr": ["National Health Development Account"],
    },
    {
        "case_id": "K05_DENSE_MULTI_CLAUSE_VI",
        "category": "positive_explicit",
        "text": (
            "Công ty Cổ phần Phương Đông có trụ sở chính tại 120 Hai Bà Trưng, Hà Nội. "
            "Bà Trần Thị Lan làm Tổng Giám đốc tại Công ty Cổ phần Phương Đông. "
            "Công ty Cổ phần Phương Đông sử dụng tài khoản 0011004567891 tại Ngân hàng Vietcombank. "
            "Công ty Cổ phần Phương Đông đã ký hợp đồng cung cấp vật tư trị giá 8 tỷ đồng với Công ty TNHH An Phát. "
            "Công ty TNHH An Phát là công ty con của Tập đoàn Đông Á. "
            "Tập đoàn Đông Á sở hữu 65% cổ phần tại Công ty Cổ phần Phương Đông."
        ),
        "expected_min_edges": 6,
        "must_accept_pairs": [
            ("Công ty Cổ phần Phương Đông", "120 Hai Bà Trưng, Hà Nội", "REGISTERED_AT"),
            ("Trần Thị Lan", "Công ty Cổ phần Phương Đông", "DIRECTS"),
            ("Công ty Cổ phần Phương Đông", "0011004567891", "USES_BANK"),
            ("Công ty Cổ phần Phương Đông", "Công ty TNHH An Phát", "CONTRACTED_WITH"),
            ("Công ty TNHH An Phát", "Tập đoàn Đông Á", "SUBSIDIARY_OF"),
            ("Tập đoàn Đông Á", "Công ty Cổ phần Phương Đông", "OWNS_STAKE"),
        ],
    },
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def _redacted_endpoint_info() -> dict[str, Any]:
    raw_url = os.getenv("GRAPHAI_OLLAMA_URL", "http://127.0.0.1:11434/api/generate").strip()
    parsed = urlparse(raw_url)
    host = parsed.hostname or ""
    if "." in host and not host.startswith(("127.", "localhost")):
        parts = host.split(".")
        redacted_host = f"***." + ".".join(parts[-2:])
    else:
        redacted_host = host
    return {
        "model_name": os.getenv("GRAPHAI_OLLAMA_MODEL", "").strip() or "unspecified",
        "allow_remote": os.getenv("GRAPHAI_ALLOW_REMOTE_OLLAMA", "").strip().lower() in {"1", "true", "yes"},
        "scheme": parsed.scheme,
        "redacted_host": redacted_host,
        "path": parsed.path,
        "has_api_key": bool(os.getenv("GRAPHAI_OLLAMA_API_KEY", "").strip()),
        "timeout_seconds": float(os.getenv("GRAPHAI_OLLAMA_TIMEOUT", "70") or 70),
        "adapter_hash_status": "unverified_by_server",
    }


def _load_metrics_doc(out_dir: Path) -> dict[str, Any]:
    path = out_dir / "metrics.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _save_metrics_doc(out_dir: Path, doc: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Package A: Provenance, SHA-256 manifest, sources.csv & replay reproduction
# ---------------------------------------------------------------------------


def _match_holdout_for_saved_row(
    saved_row: dict[str, Any],
    holdout_by_cid: dict[str, list[dict[str, Any]]],
    prompt_hashes_by_cid: dict[str, list[tuple[str, dict[str, Any]]]],
    *,
    occurrence_counter: dict[str, int],
) -> dict[str, Any] | None:
    cid = str(saved_row.get("case_id") or "")
    candidates = holdout_by_cid.get(cid, [])
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        return None
    # Explicit disambiguation using sha256(user_prompt) when case_id collides (e.g. CAFEF_BCTC_2_01-0001)
    p_sha = saved_row.get("prompt_sha256")
    if p_sha:
        for h_sha, rec in prompt_hashes_by_cid.get(cid, []):
            if h_sha == p_sha:
                return rec
    idx = occurrence_counter.get(cid, 0)
    occurrence_counter[cid] = idx + 1
    return candidates[min(idx, len(candidates) - 1)]


def _parse_json_obj(raw: str | dict[str, Any] | None) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not m:
            return None
        try:
            parsed = json.loads(m.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


def curated_reference(rec: dict[str, Any]) -> dict[str, Any] | None:
    """Missing or ambiguous annotation does not mean a negative example."""
    gold = rec.get("gold_edges") is not None
    edges = rec.get("gold_edges" if gold else "draft_edges") or []
    expected = rec.get("expected_relation")
    if not gold and (expected in (None, "", "MULTI_OR_CONTEXT") or
                     (expected == "NONE") != (not edges) or
                     (edges and not any(e.get("type") == expected for e in edges))):
        return None
    return {"nodes": rec.get("gold_nodes" if gold else "draft_nodes") or [], "edges": edges}


def check_kg_case(case: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Require exact directed, typed endpoints, evidence, offsets and review status."""
    nodes = {n["id"]: n for n in result["nodes"]}
    types = {"DIRECTS": ("Person", "Company"), "REGISTERED_AT": ("Company", "Address"),
             "USES_BANK": ("Company", "BankAccount"), "ISSUED": ("Company", "Invoice"),
             "RECEIVED_BY": ("Invoice", "Company")}
    accepted = set(case["must_accept_pairs"])
    pending = set(case.get("expect_pending_for", []))
    found = {"accepted": set(), "pending": set()}
    for edge in result["edges"]:
        src, tgt = nodes[edge["source"]], nodes[edge["target"]]
        a, b, rel = src["label"], tgt["label"], edge["type"]
        span = edge["evidence_span"]
        start, end = edge["char_start"], edge["char_end"]
        if (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(case["text"])
                and case["text"][start:end] == span and a in span and b in span
                and (src["type"], tgt["type"]) == types.get(rel, ("Company", "Company"))
                and edge["review_status"] in found):
            found[edge["review_status"]].add((a, b, rel))
    return {
        "case_id": case["case_id"],
        "must_accept_total": len(accepted),
        "post_must_accept_hit": len(found["accepted"] & accepted),
        "pending_total": len(pending),
        "pending_hit": len(found["pending"] & pending),
        "post_full_edges": len(result["edges"]),
        "passed": (result.get("extraction_source") == "ollama_kg_extract"
                   and not any(w.startswith("Chưa xử lý") for w in result.get("warnings", []))
                   and found["accepted"] == accepted and found["pending"] == pending
                   and len(result["edges"]) == len(accepted) + len(pending)
                   and (case["category"] != "table_numeric_negative" or not nodes)),
    }


def _score_kg_edges_and_entities(
    pred_payload: dict[str, Any],
    ref_payload: dict[str, Any],
) -> dict[str, Any]:
    pred_nodes = pred_payload.get("nodes") or []
    ref_nodes = ref_payload.get("nodes") or []
    pred_edges = pred_payload.get("edges") or []
    ref_edges = ref_payload.get("edges") or []

    def _norm_label(s: str) -> str:
        return re.sub(r"\s+", " ", _fold_text(str(s or "")).lower()).strip()

    pred_node_labels = {(n.get("type"), _norm_label(n["label"])) for n in pred_nodes if isinstance(n, dict) and n.get("label")}
    ref_node_labels = {(n.get("type"), _norm_label(n["label"])) for n in ref_nodes if isinstance(n, dict) and n.get("label")}
    ent_tp = len(set(pred_node_labels) & set(ref_node_labels))
    ent_fp = max(0, len(pred_node_labels) - ent_tp)
    ent_fn = max(0, len(ref_node_labels) - ent_tp)

    pred_id_to_lbl = {str(n.get("id", "")): _norm_label(n.get("label", "")) for n in pred_nodes if isinstance(n, dict)}
    ref_id_to_lbl = {str(n.get("id", "")): _norm_label(n.get("label", "")) for n in ref_nodes if isinstance(n, dict)}

    pred_triples = {
        (pred_id_to_lbl.get(str(e.get("source", "")), _norm_label(str(e.get("source_label") or e.get("source", "")))),
         pred_id_to_lbl.get(str(e.get("target", "")), _norm_label(str(e.get("target_label") or e.get("target", "")))),
         str(e.get("type", "")))
        for e in pred_edges
        if isinstance(e, dict)
    }
    ref_triples = {
        (
            _norm_label(str(e.get("source_label"))) if e.get("source_label") else ref_id_to_lbl.get(str(e.get("source", "")), _norm_label(str(e.get("source", "")))),
            _norm_label(str(e.get("target_label"))) if e.get("target_label") else ref_id_to_lbl.get(str(e.get("target", "")), _norm_label(str(e.get("target", "")))),
            str(e.get("type", "")),
        )
        for e in ref_edges
        if isinstance(e, dict)
    }
    edge_tp = len(pred_triples & ref_triples)
    edge_fp = max(0, len(pred_triples) - edge_tp)
    edge_fn = max(0, len(ref_triples) - edge_tp)
    return {
        "ent_tp": ent_tp,
        "ent_fp": ent_fp,
        "ent_fn": ent_fn,
        "edge_tp": edge_tp,
        "edge_fp": edge_fp,
        "edge_fn": edge_fn,
        "abstained": int(len(pred_edges) == 0),
        "pred_edge_count": len(pred_edges),
        "pred_dedup_edge_count": len(pred_triples),
    }


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    p = (tp / (tp + fp)) if (tp + fp) > 0 else None
    r = (tp / (tp + fn)) if (tp + fn) > 0 else None
    f1 = (2 * p * r / (p + r)) if (p is not None and r is not None and (p + r) > 0) else (0.0 if (tp == 0 and (fp > 0 or fn > 0)) else None)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(p, 4) if p is not None else None,
        "recall": round(r, 4) if r is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
    }


def run_provenance(out_dir: Path) -> dict[str, Any]:
    """Package A: manifest.json (hashes + env versions), sources.csv (SFT/DPO + GNN), and replay match audit."""
    _load_env_files()
    out_dir.mkdir(parents=True, exist_ok=True)

    artifact_paths = {
        "gnn_checkpoint": DEFAULT_CHECKPOINT_PATH,
        "sft_train": BUNDLE_DIR / "sft_train.jsonl",
        "sft_dev": BUNDLE_DIR / "sft_dev.jsonl",
        "dpo_v3_base_train": BUNDLE_DIR / "dpo_v3_base_train.jsonl",
        "dpo_v3_base_val": BUNDLE_DIR / "dpo_v3_base_val.jsonl",
        "dpo_kg_controlled_train": BUNDLE_DIR / "dpo_kg_controlled_train.jsonl",
        "holdout_eval": BUNDLE_DIR / "holdout_eval.jsonl",
        "vn_csv_1": VN_CSV_1,
        "vn_csv_2": VN_CSV_2,
        "demo_5000_csv": DEMO5000_CSV,
        "gdt_csv": GDT_CSV,
        "cafef_jsonl": CAFEF_JSONL,
        "zalo_legal_parquet": ZALO_PARQUET,
        "kg_extractor_py": REPO_ROOT / "Tang_3_Multi_Agent" / "kg_extractor.py",
        "local_reasoner_py": REPO_ROOT / "Tang_3_Multi_Agent" / "local_reasoner.py",
        "train_gnn_hrm_py": REPO_ROOT / "Tang_3_Multi_Agent" / "train_model" / "train_gnn_hrm.py",
    }
    hashed_files: dict[str, Any] = {}
    for key, p in artifact_paths.items():
        if p.is_file():
            hashed_files[key] = {
                "path": str(p.relative_to(REPO_ROOT)),
                "size_bytes": p.stat().st_size,
                "sha256": _sha256_file(p),
            }
        else:
            hashed_files[key] = {"path": str(p), "missing": True}

    ckpt_meta: dict[str, Any] = {"missing": True}
    if DEFAULT_CHECKPOINT_PATH.is_file():
        payload = torch.load(DEFAULT_CHECKPOINT_PATH, map_location="cpu", weights_only=True)
        model = load_cached_finhrm_gnn(DEFAULT_CHECKPOINT_PATH)
        ckpt_meta = {
            "config": dict(payload.get("config") or {}),
            "risk_threshold": payload.get("risk_threshold", "absent_default_0.50"),
            "param_count": sum(p.numel() for p in model.parameters()) if model is not None else None,
        }

    # Reproduce SFT/DPO exact source + VN/VI counts directly from bundle JSONLs
    def _classify_cat(rec: dict[str, Any]) -> str:
        lang = str(rec.get("language") or "").lower()
        mode = str(rec.get("mode") or "")
        src_ds = str((rec.get("provenance") or {}).get("source_dataset") or "")
        src_id = str((rec.get("provenance") or {}).get("source_record_id") or "")
        joined = f"{src_ds} {src_id} {rec.get('subtask', '')}".lower()
        if "cafef" in joined or "fsvn" in joined or "phuongkhanh" in joined or "fs-vn" in joined:
            return "VN_finance"
        if "zalolegal" in joined or "legal_core" in joined or "vn_tax" in joined or "123/2020" in joined or "78/2021" in joined:
            return "VN_legal"
        if lang == "vi" or "viquad" in joined or "phobert" in joined:
            return "VI_language"
        return "other_unclassified"

    source_rows: list[dict[str, Any]] = []
    split_cat_counts: dict[str, dict[str, int]] = {}
    for split_name, fname in (
        ("sft_train", "sft_train.jsonl"),
        ("sft_dev", "sft_dev.jsonl"),
        ("dpo_v3_base_train", "dpo_v3_base_train.jsonl"),
        ("dpo_kg_controlled_train", "dpo_kg_controlled_train.jsonl"),
        ("holdout_eval", "holdout_eval.jsonl"),
    ):
        fpath = BUNDLE_DIR / fname
        agg: Counter[tuple[str, str, str]] = Counter()
        cat_c: Counter[str] = Counter()
        with fpath.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                mode = str(rec.get("mode") or "")
                prov = rec.get("provenance") or {}
                src = str(prov.get("source_dataset") or rec.get("source") or "unknown")
                cat = _classify_cat(rec)
                agg[(mode, src, cat)] += 1
                cat_c[cat] += 1
        split_cat_counts[split_name] = dict(cat_c)
        for (mode, src, cat), cnt in sorted(agg.items()):
            source_rows.append({
                "split": split_name,
                "mode": mode,
                "source": src,
                "category": cat,
                "rows": cnt,
            })

    # Load GNN training proxy dataset distribution from checkpoint training_metrics.json
    train_metrics_path = DEFAULT_CHECKPOINT_PATH.parent / "training_metrics.json"
    gnn_counts: dict[str, int] = {}
    gnn_total = 0
    if train_metrics_path.is_file():
        tm = json.loads(train_metrics_path.read_text(encoding="utf-8"))
        prov = tm.get("real_data_provenance") or {}
        gnn_counts = {str(k): int(v) for k, v in (prov.get("source_task_counts") or {}).items()}
        gnn_total = int((prov.get("split_task_counts") or {}).get("total") or sum(gnn_counts.values()))
    for ds_name, cnt in sorted(gnn_counts.items()):
        source_rows.append({
            "split": "gnn_train_all_splits",
            "mode": "GraphRiskGNN",
            "source": ds_name,
            "category": "global_non_vn_proxy",
            "rows": cnt,
        })

    sources_csv = out_dir / "sources.csv"
    with sources_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["split", "mode", "source", "category", "rows"])
        w.writeheader()
        w.writerows(source_rows)

    # Disambiguation audit for holdout_eval collisions (CAFEF_BCTC_2_01-0001)
    holdout_rows = [json.loads(l) for l in (BUNDLE_DIR / "holdout_eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cid_counts = Counter(r["case_id"] for r in holdout_rows)
    duplicate_cids = {k: v for k, v in cid_counts.items() if v > 1}

    old_counts = json.loads((VN_EVAL_ROOT / "counts.json").read_text(encoding="utf-8"))
    sft_total = sum(split_cat_counts["sft_train"].values())
    sft_vn_vi = sum(split_cat_counts["sft_train"].get(k, 0) for k in ("VN_finance", "VN_legal", "VI_language"))

    manifest = {
        "run_id": out_dir.name,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "versions": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": _pkg_version("torch"),
            "scikit_learn": _pkg_version("scikit-learn"),
            "fastapi": _pkg_version("fastapi"),
            "pydantic": _pkg_version("pydantic"),
            "neo4j": _pkg_version("neo4j"),
        },
        "gnn_checkpoint_metadata": ckpt_meta,
        "ollama_endpoint_metadata": _redacted_endpoint_info(),
        "hashed_files": hashed_files,
        "holdout_duplicate_case_ids": duplicate_cids,
        "gnn_proxy_graph_counts": gnn_counts,
        "gnn_proxy_graph_total": gnn_total,
        "llm_sft_total_rows": sft_total,
        "llm_sft_vn_vi_rows_computed": sft_vn_vi,
        "llm_counts_reference_18_12": old_counts,
        "split_category_counts_computed": split_cat_counts,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "manifest": manifest,
        "sources_rows_written": len(source_rows),
        "duplicate_holdout_case_ids": duplicate_cids,
    }


# ---------------------------------------------------------------------------
# Package C extra checks: GDT index & 2-hop queries + CSV outputs
# ---------------------------------------------------------------------------


def _evaluate_csv_rules_and_twohop_gdt(out_dir: Path) -> dict[str, Any]:
    # 1. Real VN CSVs + synthetic warning/control CSVs rule check
    csv_targets = [
        ("hoa-don-viet-nam.csv", VN_CSV_1, 0),
        ("01-hoa-don-cong-khai.csv", VN_CSV_2, 0),
        ("02-gia-lap-canh-bao.csv", CSV_ALERT_SIM, 1),
        ("03-gia-lap-doi-chung.csv", CSV_CTRL_SIM, 0),
    ]
    from Tang_3_Multi_Agent.train_model.vn_eval_gnn_rules import _build_group_graph_and_repo

    detectors = [d for d in default_detectors()]
    csv_rule_summary: dict[str, Any] = {}
    extra_rule_rows: list[dict[str, Any]] = []
    for label, path, expected_flag in csv_targets:
        rows = list(csv.DictReader(path.open("r", encoding="utf-8-sig")))
        _, repo = _build_group_graph_and_repo(rows, group_id=f"CSV-{label}")
        res = RuleEngine(repo, detectors, RuleConfig()).run()
        rule_counts = Counter(f.rule_id for f in res.findings)
        csv_rule_summary[label] = {
            "rows": len(rows),
            "total_amount": round(sum(float(r.get("total_amount") or 0.0) for r in rows), 2),
            "findings": dict(sorted(rule_counts.items())),
        }
        extra_rule_rows.append({
            "dataset": "public_and_demo_csvs",
            "group_id": label,
            "target_rule": "ALL",
            "expected_label": expected_flag,
            "observed_rules": ";".join(sorted(rule_counts.keys())),
            "rule_max_score": round(max((float(f.risk_score) for f in res.findings), default=0.0), 2),
            "gnn_max_company_risk": "",
            "gnn_max_invoice_risk": "",
            "n_nodes": "",
            "n_edges": "",
        })

    # 2. GDT Tax Risk Index check against 7 public VN companies + 10 reference blacklists
    gdt_idx = GdtTaxRiskIndex(GDT_CSV)
    stats = gdt_idx.stats()
    inv_rows = _load_31_public_vn_invoices()
    distinct_msts = sorted({r["seller_tax_id"].strip() for r in inv_rows} | {r["buyer_tax_id"].strip() for r in inv_rows})
    public_matched = sum(1 for m in distinct_msts if gdt_idx.lookup(m).get("matched"))

    ref_rows = list(csv.DictReader((DEMO_5000_DIR / "gdt_reference.csv").open("r", encoding="utf-8-sig")))
    ref_hits = sum(1 for r in ref_rows if gdt_idx.lookup(str(r.get("tax_id") or "").strip()).get("matched"))

    # 3. 7 two-hop queries over 5 repeated (seller, buyer) pairs on 31 public VN invoices
    pair_to_buyers: dict[str, set[str]] = defaultdict(set)
    buyer_popularity: Counter[str] = Counter()
    pair_counts: Counter[tuple[str, str]] = Counter()
    companies: dict[str, EvidenceNode] = {}
    invoices: list[EvidenceNode] = []
    edges: list[EvidenceEdge] = []
    for idx, r in enumerate(inv_rows):
        s_mst = r["seller_tax_id"].strip()
        b_mst = r["buyer_tax_id"].strip()
        pair_to_buyers[s_mst].add(b_mst)
        buyer_popularity[b_mst] += 1
        pair_counts[(s_mst, b_mst)] += 1
        s_nid, b_nid = f"Company:{s_mst}", f"Company:{b_mst}"
        if s_nid not in companies:
            companies[s_nid] = EvidenceNode(id=s_nid, labels=["Company"], properties={"tax_id": s_mst})
        if b_nid not in companies:
            companies[b_nid] = EvidenceNode(id=b_nid, labels=["Company"], properties={"tax_id": b_mst})
        inv_nid = f"Invoice:{r['_inv_id']}"
        invoices.append(EvidenceNode(id=inv_nid, labels=["Invoice"], properties={"invoice_key": r["_inv_id"]}))
        edges.append(EvidenceEdge(id=f"2h-iss-{idx}", source=s_nid, target=inv_nid, type="ISSUED"))
        edges.append(EvidenceEdge(id=f"2h-rec-{idx}", source=inv_nid, target=b_nid, type="RECEIVED_BY"))

    all_buyers_sorted = sorted(buyer_popularity.keys(), key=lambda x: (-buyer_popularity[x], x))
    twohop_hits = 0
    twohop_queries = len(pair_to_buyers)
    mrr_sum = 0.0
    for s_mst, true_buyers in sorted(pair_to_buyers.items()):
        # Test DSL query matching existing 2-hop answers
        dsl_q = f'?C . EXISTS I : ISSUED("{s_mst}", I) AND RECEIVED_BY(I, C)'
        ctx_2h = EvidenceContext(finding_id=f"2H-{s_mst}", nodes=list(companies.values()) + invoices, edges=edges)
        found = {res["entity_key"] for res in execute_dsl_on_context(dsl_q, ctx_2h)}
        if found == true_buyers:
            twohop_hits += 1
            mrr_sum += 1.0
    return {
        "csv_rules": csv_rule_summary,
        "extra_rule_rows": extra_rule_rows,
        "gdt_check": {
            **stats,
            "public_31_distinct_companies": len(distinct_msts),
            "public_31_matched": public_matched,
            "demo_gdt_reference_total": len(ref_rows),
            "demo_gdt_reference_hits": ref_hits,
        },
        "two_hop_31_invoices": {
            "distinct_sellers": len(pair_to_buyers),
            "distinct_pairs": len(pair_counts),
            "exact_dsl_2hop_seller_queries_matched": twohop_hits,
            "total_seller_queries": twohop_queries,
            "dsl_2hop_accuracy": round(twohop_hits / max(1, twohop_queries), 4),
            "most_popular_buyer": all_buyers_sorted[0] if all_buyers_sorted else None,
            "most_popular_buyer_count": buyer_popularity[all_buyers_sorted[0]] if all_buyers_sorted else 0,
            "reference_twohop_18_12": json.loads((VN_EVAL_ROOT / "twohop.json").read_text(encoding="utf-8")),
        },
    }


def run_gnn_rules_suite(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    q62 = evaluate_62_partner_queries(out_dir)
    s80 = evaluate_80_simulated_groups(out_dir)
    st = evaluate_stress_test_benchmark(out_dir)
    extra = _evaluate_csv_rules_and_twohop_gdt(out_dir)

    # Write combined gnn_predictions.csv
    gnn_rows = list(q62["csv_rows"]) + list(s80["gnn_csv_rows"]) + list(st["gnn_csv_rows"])
    gnn_csv = out_dir / "gnn_predictions.csv"
    gnn_cols = [
        "benchmark",
        "group_or_query_id",
        "mask_mode",
        "role",
        "target_id",
        "top1_pred",
        "hit_at_1",
        "hit_at_3",
        "rank",
        "reciprocal_rank",
        "target_score",
        "top1_score",
        "observed_freq_top1",
        "observed_freq_rank",
    ]
    with gnn_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=gnn_cols)
        w.writeheader()
        w.writerows(gnn_rows)

    # Write combined rule_results.csv
    rule_rows = list(s80["rule_csv_rows"]) + list(st["rule_csv_rows"]) + list(extra["extra_rule_rows"])
    rule_csv = out_dir / "rule_results.csv"
    rule_cols = [
        "dataset",
        "group_id",
        "target_rule",
        "expected_label",
        "observed_rules",
        "rule_max_score",
        "gnn_max_company_risk",
        "gnn_max_invoice_risk",
        "n_nodes",
        "n_edges",
    ]
    with rule_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rule_cols)
        w.writeheader()
        w.writerows(rule_rows)

    return {
        "partner_queries_62": {k: v for k, v in q62.items() if k != "csv_rows"},
        "simulated_groups_80": {k: v for k, v in s80.items() if k not in {"gnn_csv_rows", "rule_csv_rows"}},
        "stress_test_80": {k: v for k, v in st.items() if k not in {"gnn_csv_rows", "rule_csv_rows"}},
        "csv_rules": extra["csv_rules"],
        "gdt_check": extra["gdt_check"],
        "two_hop_31_invoices": extra["two_hop_31_invoices"],
        "gnn_predictions_rows": len(gnn_rows),
        "rule_results_rows": len(rule_rows),
    }


# ---------------------------------------------------------------------------
# Package D: Replay + Live Qwen3.8-27B evaluation (Pre-patch vs Post-patch)
# ---------------------------------------------------------------------------


_PREPATCH_CLAUSE_RE = re.compile(r"(?<=[.!?;])\s+|\b(?:was told|were told|cho biet rang)\b", re.IGNORECASE)
_PREPATCH_USES_BANK_GENERIC_RE = re.compile(r"\b(?:tai khoan|stk|account)\b")


def _validate_kg_prepatch_snapshot(
    payload: dict[str, Any],
    source_text: str,
    source_doc_id: str,
    model_name: str = "prepatch-snapshot",
) -> KGExtractionResult:
    """Clean snapshot of kg_extractor validation behavior BEFORE Package D.4 patches."""
    nodes_raw = payload.get("nodes") or []
    edges_raw = payload.get("edges") or []
    valid_nodes: dict[str, dict[str, Any]] = {}
    for item in nodes_raw:
        if not isinstance(item, dict):
            continue
        nid = str(item.get("id") or "").strip()
        ntype = str(item.get("type") or "Other").strip()
        if ntype not in set(KG_EXTRACT_ALLOWED_NODE_TYPES):
            ntype = "Other"
        label = str(item.get("label") or "").strip()
        if not nid or not label or len(nid) > 128 or len(label) > 256:
            continue
        valid_nodes[nid] = {"id": nid, "type": ntype, "label": label, "properties": item.get("properties") if isinstance(item.get("properties"), dict) else {}}

    folded_src = _fold_text(source_text).lower()
    valid_edges: list[dict[str, Any]] = []
    rejected = 0
    for item in edges_raw:
        if not isinstance(item, dict):
            continue
        src = str(item.get("source") or "").strip()
        tgt = str(item.get("target") or "").strip()
        rtype = str(item.get("type") or "").strip().upper()
        span = str(item.get("evidence_span") or "").strip()
        if src not in valid_nodes or tgt not in valid_nodes or src == tgt or rtype not in set(KG_EXTRACT_ALLOWED_RELATIONS) or not span:
            rejected += 1
            continue
        _, c_start, c_end = _find_exact_span(span, source_text)
        if c_start is None or (c_end - c_start) > 1000:
            rejected += 1
            continue
        # Pre-patch: USES_BANK accepted generic 'account'/'tai khoan' without banking context guard;
        # CONTRACTED_WITH did not check same-clause co-occurrence of both endpoints.
        if rtype == "USES_BANK":
            tgt_lbl = _fold_text(valid_nodes[tgt]["label"]).lower()
            span_f = _fold_text(span).lower()
            if not (_PREPATCH_USES_BANK_GENERIC_RE.search(tgt_lbl) or _PREPATCH_USES_BANK_GENERIC_RE.search(span_f) or re.search(r"\d{8,20}", span_f)):
                rejected += 1
                continue
        try:
            conf = max(0.0, min(1.0, round(float(item.get("confidence", 0.7)), 4)))
        except (TypeError, ValueError):
            conf = 0.7
        valid_edges.append({
            "source": src,
            "target": tgt,
            "type": rtype,
            "confidence": conf,
            "review_status": "accepted" if str(item.get("review_status") or "pending") == "accepted" else "pending",
            "source_doc_id": source_doc_id[:128],
            "evidence_span": source_text[c_start:c_end],
            "char_start": c_start,
            "char_end": c_end,
            "validation_notes": [],
        })
    used_ids = {e["source"] for e in valid_edges} | {e["target"] for e in valid_edges}
    kept_nodes = [v for k, v in valid_nodes.items() if k in used_ids or len(valid_nodes) <= 2]
    return KGExtractionResult(
        nodes=kept_nodes,
        edges=valid_edges,
        source_doc_id=source_doc_id[:128],
        extraction_source="ollama_kg_extract",
        model_name=model_name,
        accepted_count=sum(e["review_status"] == "accepted" for e in valid_edges),
        pending_count=sum(e["review_status"] == "pending" for e in valid_edges),
        rejected_count=rejected,
        warnings=[],
    )


def _evaluate_5_vn_dsl_queries(dsl_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Symbolically test the 5 extra VN DSL queries via parse_dsl, compile_to_cypher, and execute_dsl_on_context."""
    ctx = EvidenceContext(
        finding_id="VNTESTA-FIXTURE",
        nodes=[
            EvidenceNode(id="Company:VNTESTA", labels=["Company"], properties={"tax_id": "VNTESTA", "name": "Cty VNTESTA"}),
            EvidenceNode(id="Company:VNBUYER", labels=["Company"], properties={"tax_id": "VNBUYER", "name": "Cty VNBUYER"}),
            EvidenceNode(id="Invoice:INV-01", labels=["Invoice"], properties={"invoice_key": "INV-01"}),
            EvidenceNode(id="BankAccount:19001234", labels=["BankAccount"], properties={"account_number": "19001234"}),
            EvidenceNode(id="Address:HANOI", labels=["Address"], properties={"full_address": "Ha Noi"}),
            EvidenceNode(id="Person:DIRECTOR1", labels=["Person"], properties={"uid": "DIRECTOR1", "name": "Nguyen Van A"}),
        ],
        edges=[
            EvidenceEdge(id="e1", source="Company:VNTESTA", target="Invoice:INV-01", type="ISSUED"),
            EvidenceEdge(id="e2", source="Invoice:INV-01", target="Company:VNBUYER", type="RECEIVED_BY"),
            EvidenceEdge(id="e3", source="Company:VNTESTA", target="BankAccount:19001234", type="USES_BANK"),
            EvidenceEdge(id="e4", source="Company:VNTESTA", target="Address:HANOI", type="REGISTERED_AT"),
            EvidenceEdge(id="e5", source="Person:DIRECTOR1", target="Company:VNTESTA", type="DIRECTS"),
        ],
    )
    results: list[dict[str, Any]] = []
    parse_ok = 0
    exec_ok = 0
    for row in dsl_rows:
        parsed_obj = _parse_json_obj(row.get("result")) or {}
        dsl_str = str(parsed_obj.get("dsl") or "")
        err = None
        hits: list[str] = []
        compiled_cypher_ok = False
        try:
            q = parse_dsl(dsl_str)
            comp = compile_to_cypher(q, limit=10)
            compiled_cypher_ok = bool(comp.cypher)
            out_hits = execute_dsl_on_context(q, ctx)
            hits = [str(h["entity_key"]) for h in out_hits]
            parse_ok += 1
            if hits:
                exec_ok += 1
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        results.append({
            "case_id": row["case_id"],
            "dsl": dsl_str,
            "parse_ok": err is None,
            "compiled_cypher_ok": compiled_cypher_ok,
            "exec_hits": hits,
            "error": err,
        })
    return {
        "total": len(dsl_rows),
        "parse_ok": parse_ok,
        "exec_nonempty_hits": exec_ok,
        "cases": results,
    }


def _append_latency_and_predictions(
    out_dir: Path,
    new_preds: list[dict[str, Any]],
    new_latencies: list[dict[str, Any]],
    *,
    tag_key: str,
) -> None:
    pred_path = out_dir / "qwen_predictions.jsonl"
    existing: list[dict[str, Any]] = []
    if pred_path.is_file():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("eval_run_tag") != tag_key:
                    existing.append(rec)
    merged = existing + new_preds
    pred_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in merged) + ("\n" if merged else ""), encoding="utf-8")

    lat_path = out_dir / "latency.csv"
    lat_cols = ["eval_run_tag", "mode", "case_id", "latency_seconds", "status", "source", "model"]
    lat_existing: list[dict[str, Any]] = []
    if lat_path.is_file():
        with lat_path.open("r", encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("eval_run_tag") != tag_key:
                    lat_existing.append(r)
    with lat_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=lat_cols)
        w.writeheader()
        w.writerows(lat_existing + new_latencies)


def run_qwen_replay(out_dir: Path) -> dict[str, Any]:
    """Package D replay: reproduce saved 53+10 scores & re-score 12 CafeF under reviewed labels."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pub_rows = [json.loads(l) for l in (VN_EVAL_ROOT / "public_llm.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ext_rows = [json.loads(l) for l in (VN_EVAL_ROOT / "extra_llm.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ext_refs = {r["case_id"]: r for r in json.loads((VN_EVAL_ROOT / "extra_ref.json").read_text(encoding="utf-8"))}

    holdout_rows = [json.loads(l) for l in (BUNDLE_DIR / "holdout_eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    holdout_by_cid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    prompt_hashes_by_cid: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for r in holdout_rows:
        holdout_by_cid[r["case_id"]].append(r)
        prompt_hashes_by_cid[r["case_id"]].append((_sha256_text(r.get("user_prompt", "")), r))

    cafef_rev_path = out_dir / "cafef12_reviewed.json"
    if not cafef_rev_path.is_file():
        review_12_cafef_holdout(out_dir)
    cafef_rev = {r["case_id"]: r for r in json.loads(cafef_rev_path.read_text(encoding="utf-8"))}

    occ_counter: dict[str, int] = {}
    preds_out: list[dict[str, Any]] = []
    lat_out: list[dict[str, Any]] = []

    audit_total = 0
    audit_correct = 0
    kg_old_ent = [0, 0, 0]
    kg_old_edge = [0, 0, 0]
    kg_rev_ent = [0, 0, 0]
    kg_rev_edge = [0, 0, 0]
    kg_abstain = 0
    kg_n = 0
    schema_total = 0
    schema_valid = 0
    header_total = 0
    header_correct = 0
    web_total = 0

    for row in pub_rows:
        cid = row["case_id"]
        mode = row["mode"]
        h = _match_holdout_for_saved_row(row, holdout_by_cid, prompt_hashes_by_cid, occurrence_counter=occ_counter)
        pred_obj = _parse_json_obj(row.get("result"))
        lat_out.append({
            "eval_run_tag": "replay_saved_18_12",
            "mode": mode,
            "case_id": cid,
            "latency_seconds": row.get("seconds", ""),
            "status": row.get("done", "stop"),
            "source": "saved_replay_public_llm",
            "model": row.get("model", ""),
        })
        rec_out = {
            "eval_run_tag": "replay_saved_18_12",
            "case_id": cid,
            "mode": mode,
            "source": "saved_replay",
            "matched_source_record_id": (h.get("provenance") or {}).get("source_record_id") if h else None,
            "latency_seconds": row.get("seconds"),
            "raw_result": row.get("result"),
        }
        if mode == "AUDIT_JSON" and h is not None:
            ref_obj = _parse_json_obj(h.get("reference_output")) or {}
            audit_total += 1
            if pred_obj and pred_obj.get("decision") == ref_obj.get("decision"):
                audit_correct += 1
            rec_out["decision_match"] = bool(pred_obj and pred_obj.get("decision") == ref_obj.get("decision"))
        elif mode == "KG_EXTRACT" and h is not None:
            kg_n += 1
            old_ref = h.get("reference_output") or {}
            s_old = _score_kg_edges_and_entities(pred_obj or {}, old_ref)
            for idx_k, k in enumerate(("ent_tp", "ent_fp", "ent_fn")):
                kg_old_ent[idx_k] += s_old[k]
            for idx_k, k in enumerate(("edge_tp", "edge_fp", "edge_fn")):
                kg_old_edge[idx_k] += s_old[k]
            kg_abstain += s_old["abstained"]
            rev = cafef_rev.get(cid)
            if rev is not None:
                s_rev = _score_kg_edges_and_entities(pred_obj or {}, {"nodes": rev["entities"], "edges": rev["edges"]})
                for idx_k, k in enumerate(("ent_tp", "ent_fp", "ent_fn")):
                    kg_rev_ent[idx_k] += s_rev[k]
                for idx_k, k in enumerate(("edge_tp", "edge_fp", "edge_fn")):
                    kg_rev_edge[idx_k] += s_rev[k]
                # Compare pre-patch vs post-patch validation on saved raw JSON
                src_text = rev["source_text"]
                pre_res = _validate_kg_prepatch_snapshot(pred_obj or {}, src_text, cid, model_name="saved-replay")
                post_res = validate_kg_extraction(pred_obj or {}, src_text, cid, model_name="saved-replay")
                rec_out["prepatch_edges"] = len(pre_res.edges)
                rec_out["postpatch_edges"] = len(post_res.edges)
        elif mode == "SCHEMA_MAP":
            schema_total += 1
            if pred_obj is not None:
                schema_valid += 1
        elif mode == "WEB_CHAT":
            web_total += 1
        preds_out.append(rec_out)

    dsl_rows = []
    for row in ext_rows:
        cid = row["case_id"]
        mode = row["mode"]
        ref_r = ext_refs.get(cid, {})
        pred_obj = _parse_json_obj(row.get("result"))
        lat_out.append({
            "eval_run_tag": "replay_saved_18_12",
            "mode": mode,
            "case_id": cid,
            "latency_seconds": row.get("seconds", ""),
            "status": row.get("done", "stop"),
            "source": "saved_replay_extra_llm",
            "model": row.get("model", ""),
        })
        if mode == "HEADER":
            header_total += 1
            if pred_obj == ref_r.get("reference_output"):
                header_correct += 1
        elif mode == "DSL":
            dsl_rows.append(row)
        preds_out.append({
            "eval_run_tag": "replay_saved_18_12",
            "case_id": cid,
            "mode": mode,
            "source": "saved_replay_extra",
            "latency_seconds": row.get("seconds"),
            "raw_result": row.get("result"),
        })

    dsl_exec_summary = _evaluate_5_vn_dsl_queries(dsl_rows)
    _append_latency_and_predictions(out_dir, preds_out, lat_out, tag_key="replay_saved_18_12")

    return {
        "saved_replay_reproduced": {
            "AUDIT_JSON": {"n": audit_total, "decision_exact_match": audit_correct},
            "SCHEMA_MAP_CAFEF": {"n": schema_total, "valid_json": schema_valid},
            "HEADER_VN": {"n": header_total, "exact_match": header_correct},
            "WEB_CHAT_LEGAL": {"n": web_total},
            "DSL_VN_5": dsl_exec_summary,
            "KG_EXTRACT_CAFEF_12_old_labels": {
                "n": kg_n,
                "abstain_count": kg_abstain,
                "entity": _prf(*kg_old_ent),
                "edge": _prf(*kg_old_edge),
            },
            "KG_EXTRACT_CAFEF_12_reviewed_labels": {
                "n": kg_n,
                "positive_directed_edges": 0,
                "negative_abstention_count": kg_abstain,
                "negative_abstention_rate": round(kg_abstain / max(1, kg_n), 4),
                "false_positive_edges_on_all_negative_set": kg_rev_edge[1],
                "entity_only": _prf(*kg_rev_ent),
                "relation_recall": "undefined_no_positive_edges",
                "relation_f1": "undefined_no_positive_edges",
            },
        },
        "reference_qwen_results_18_12_summary": json.loads((VN_EVAL_ROOT / "qwen_results.json").read_text(encoding="utf-8")).get("summary"),
    }


def _call_raw_ollama_json(
    prompt: str,
    *,
    resolved_url: str,
    model_name: str,
    timeout_s: float,
    expect_json: bool = True,
) -> tuple[bool, float, str | None, dict[str, Any] | None, str | None]:
    body_dict: dict[str, Any] = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "seed": 42, "num_predict": 1024},
    }
    if expect_json:
        body_dict["format"] = "json"
    req = Request(resolved_url, data=json.dumps(body_dict, ensure_ascii=False).encode("utf-8"), headers=build_ollama_headers(), method="POST")
    t0 = time.perf_counter()
    try:
        with urlopen(req, timeout=timeout_s) as resp:
            env = json.loads(resp.read().decode("utf-8"))
        dt = time.perf_counter() - t0
    except HTTPError as exc:
        return False, time.perf_counter() - t0, None, None, f"HTTPError {exc.code}"
    except (URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
        return False, time.perf_counter() - t0, None, None, f"{type(exc).__name__}: {exc}"

    raw_text = str(env.get("response") or "")
    parsed = _parse_json_obj(raw_text) if expect_json else None
    done_reason = str(env.get("done_reason") or "stop")
    if done_reason == "length":
        return False, dt, raw_text, parsed, "truncated_done_reason_length"
    if expect_json and parsed is None:
        return False, dt, raw_text, None, "invalid_json"
    return True, dt, raw_text, parsed, None


def _build_kg_prompt(source_text: str, source_doc_id: str = "eval_doc") -> str:
    return build_kg_extract_prompt(source_text, source_doc_id=source_doc_id)


def _canon_vn_entity_label(label: str, ntype: str = "") -> str:
    txt = normalize_doc_text(_fold_text(str(label or ""))).lower()
    # Strip markdown & parenthesized stock tickers like (pv gas), (cms), (hpg)
    txt = re.sub(r"\([^)]{1,14}\)", " ", txt)
    txt = txt.replace("**", "").replace("*", "")
    txt = re.sub(r"\bctcp\b", "cong ty co phan", txt)
    txt = re.sub(r"\btnhh\s+mtv\b", "tnhh mot thanh vien", txt)
    txt = re.sub(r"\bcp\b", "co phan", txt)
    txt = re.sub(r"\btmcp\b", "thuong mai co phan", txt)
    txt = re.sub(r"\btp\.\s*", "thanh pho ", txt)
    txt = re.sub(r"\bq\.\s*", "quan ", txt)
    txt = re.sub(r"\bp\.\s*", "phuong ", txt)
    txt = re.sub(r"\btx\.\s*", "thi xa ", txt)
    if ntype == "Person" or re.match(r"^(?:ong|ba)\s+", txt):
        txt = re.sub(r"^(?:ong|ba)\s+", "", txt)
    txt = re.sub(r"[,.;:!?\"'`“”()\-–—]+", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _canon_endpoint_match(pred_lbl: str, ref_lbl: str, rtype: str, is_target: bool) -> bool:
    if not pred_lbl or not ref_lbl:
        return False
    if pred_lbl == ref_lbl:
        return True
    if is_target and rtype == "REGISTERED_AT":
        if (len(pred_lbl) >= 8 and pred_lbl in ref_lbl) or (len(ref_lbl) >= 8 and ref_lbl in pred_lbl):
            return True
        pt = set(pred_lbl.split())
        rt = set(ref_lbl.split())
        if pt and rt and (len(pt & rt) / len(pt | rt)) >= 0.40:
            return True
    # Allow minor leading/trailing legal-suffix difference only when substantial overlap
    if len(pred_lbl) >= 12 and len(ref_lbl) >= 12 and (pred_lbl in ref_lbl or ref_lbl in pred_lbl):
        return True
    return False


def _score_kg_dual(pred_payload: dict[str, Any], ref_payload: dict[str, Any]) -> dict[str, Any]:
    """Return both Strict exact-string scores and Canonical Vietnamese-normalized triple scores."""
    strict = _score_kg_edges_and_entities(pred_payload, ref_payload)
    pred_nodes = pred_payload.get("nodes") or []
    ref_nodes = ref_payload.get("nodes") or []
    pred_edges = pred_payload.get("edges") or []
    ref_edges = ref_payload.get("edges") or []

    pred_id_info = {
        str(n.get("id", "")): (str(n.get("type") or ""), _canon_vn_entity_label(str(n.get("label") or ""), str(n.get("type") or "")))
        for n in pred_nodes
        if isinstance(n, dict)
    }
    ref_id_info = {
        str(n.get("id", "")): (str(n.get("type") or ""), _canon_vn_entity_label(str(n.get("label") or ""), str(n.get("type") or "")))
        for n in ref_nodes
        if isinstance(n, dict)
    }

    p_triples: list[tuple[str, str, str]] = []
    p_seen: set[tuple[str, str, str]] = set()
    for e in pred_edges:
        if not isinstance(e, dict):
            continue
        s_lbl = _canon_vn_entity_label(str(e["source_label"])) if e.get("source_label") else pred_id_info.get(str(e.get("source", "")), ("", _canon_vn_entity_label(str(e.get("source", "")))))[1]
        t_lbl = _canon_vn_entity_label(str(e["target_label"])) if e.get("target_label") else pred_id_info.get(str(e.get("target", "")), ("", _canon_vn_entity_label(str(e.get("target", "")))))[1]
        rt = str(e.get("type") or "").upper()
        key = (s_lbl, t_lbl, rt)
        if key not in p_seen:
            p_seen.add(key)
            p_triples.append(key)

    r_triples: list[tuple[str, str, str]] = []
    r_seen: set[tuple[str, str, str]] = set()
    for e in ref_edges:
        if not isinstance(e, dict):
            continue
        s_lbl = _canon_vn_entity_label(str(e["source_label"])) if e.get("source_label") else ref_id_info.get(str(e.get("source", "")), ("", _canon_vn_entity_label(str(e.get("source", "")))))[1]
        t_lbl = _canon_vn_entity_label(str(e["target_label"])) if e.get("target_label") else ref_id_info.get(str(e.get("target", "")), ("", _canon_vn_entity_label(str(e.get("target", "")))))[1]
        rt = str(e.get("type") or "").upper()
        key = (s_lbl, t_lbl, rt)
        if key not in r_seen:
            r_seen.add(key)
            r_triples.append(key)

    # Greedy 1-to-1 matching for canonical triples
    matched_r: set[int] = set()
    canon_tp = 0
    for ps, pt, pr in p_triples:
        for ri, (rs, rt_lbl, rr) in enumerate(r_triples):
            if ri in matched_r or pr != rr:
                continue
            if _canon_endpoint_match(ps, rs, pr, is_target=False) and _canon_endpoint_match(pt, rt_lbl, pr, is_target=True):
                matched_r.add(ri)
                canon_tp += 1
                break
    canon_fp = max(0, len(p_triples) - canon_tp)
    canon_fn = max(0, len(r_triples) - canon_tp)

    # Relation-type multiset match (ignoring exact entity string variations)
    p_rel_c = Counter(t[2] for t in p_triples)
    r_rel_c = Counter(t[2] for t in r_triples)
    rel_tp = sum((p_rel_c & r_rel_c).values())
    rel_fp = max(0, sum(p_rel_c.values()) - rel_tp)
    rel_fn = max(0, sum(r_rel_c.values()) - rel_tp)

    return {
        "strict": strict,
        "canonical": {
            "edge_tp": canon_tp,
            "edge_fp": canon_fp,
            "edge_fn": canon_fn,
            "abstained": int(len(p_triples) == 0),
            "pred_edge_count": len(p_triples),
        },
        "relation_only": {
            "edge_tp": rel_tp,
            "edge_fp": rel_fp,
            "edge_fn": rel_fn,
        },
    }


def _select_stratified_curated_cases(curated_path: Path, limit: int) -> list[dict[str, Any]]:
    rows = [json.loads(l) for l in curated_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit <= 0 or limit >= len(rows):
        return rows
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[str(r.get("category") or "other")].append(r)
    chosen: list[dict[str, Any]] = []
    idx = 0
    cats = sorted(by_cat.keys())
    while len(chosen) < limit:
        added_any = False
        for c in cats:
            lst = by_cat[c]
            if idx < len(lst) and len(chosen) < limit:
                chosen.append(lst[idx])
                added_any = True
        if not added_any:
            break
        idx += 1
    return chosen


def _negative_comparison(after: list[int], before: list[int]) -> dict[str, Any] | None:
    """Paired interval for the change in abstention and exact McNemar for binary outcomes."""
    from math import comb

    if len(after) != len(before):
        raise ValueError("Mismatched negative samples")
    if len(after) < 2:
        return None
    wins = sum(a > b for a, b in zip(after, before))
    losses = sum(a < b for a, b in zip(after, before))
    n = wins + losses
    tail = sum(comb(n, j) for j in range(min(wins, losses) + 1)) / (2 ** n)
    estimate = paired_bootstrap_test(after, before, n_boot=2000, seed=42)
    return {**{key: estimate[key] for key in ("n", "n_boot", "seed", "mean_a", "mean_b", "delta", "ci_95")},
            "improved": wins, "worsened": losses, "mcnemar_exact_two_sided": min(1.0, 2 * tail)}


def _score_kg_variant_list(items: list[dict[str, Any]], variant_key: str) -> dict[str, Any]:
    ent = [0, 0, 0]
    edg = [0, 0, 0]
    neg_total = 0
    neg_abstain = 0
    pos_total = 0
    pos_nonempty = 0
    for it in items:
        s = it[variant_key]
        for i_k, k in enumerate(("ent_tp", "ent_fp", "ent_fn")):
            ent[i_k] += s[k]
        for i_k, k in enumerate(("edge_tp", "edge_fp", "edge_fn")):
            edg[i_k] += s[k]
        if it["expected_pos_edges"] == 0:
            neg_total += 1
            neg_abstain += s["abstained"]
        else:
            pos_total += 1
            if s["pred_edge_count"] > 0:
                pos_nonempty += 1
    edge_scores = _prf(*edg)
    if not pos_total:
        edge_scores["f1"] = None
    return {
        "n": len(items),
        "negative_cases": neg_total,
        "negative_abstention": neg_abstain,
        "negative_abstention_rate": round(neg_abstain / max(1, neg_total), 4) if neg_total else None,
        "positive_cases": pos_total,
        "positive_nonempty": pos_nonempty,
        "entity": _prf(*ent),
        "edge": edge_scores,
    }

def run_qwen_live(out_dir: Path, *, curated_limit: int = 36) -> dict[str, Any]:
    """Package D live evaluation: Raw Qwen vs Pre-patch vs Post-patch; zero fallback misattribution."""
    _load_env_files()
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_url = os.getenv("GRAPHAI_OLLAMA_URL", "http://127.0.0.1:11434/api/generate").strip()
    assert_ollama_url_allowed(resolved_url)
    model_name = os.getenv("GRAPHAI_OLLAMA_MODEL", "graphai-qwen38-27b").strip() or "graphai-qwen38-27b"
    timeout_s = float(os.getenv("GRAPHAI_OLLAMA_TIMEOUT", "70") or 70)

    # 1. Single warm-up / reachability probe (allow cold start)
    ok_probe, dt_probe, _, _, err_probe = _call_raw_ollama_json(
        'Trả về JSON duy nhất: {"ping":"ok"}',
        resolved_url=resolved_url,
        model_name=model_name,
        timeout_s=max(90.0, timeout_s),
        expect_json=True,
    )
    if not ok_probe:
        return {
            "status": "unavailable",
            "probe_error": err_probe,
            "probe_latency_seconds": round(dt_probe, 4),
            "ollama_ok": 0,
            "fallback_count": 0,
        }

    preds_out: list[dict[str, Any]] = []
    lat_out: list[dict[str, Any]] = [
        {"eval_run_tag": "live_v2", "mode": "PROBE", "case_id": "probe_ping", "latency_seconds": round(dt_probe, 4), "status": "ok", "source": "live_qwen", "model": model_name}
    ]

    ollama_ok = 0
    call_fail = 0
    fallback_triggered = 0

    # Helper to run Raw -> Pre-patch -> Post-patch validate + optional full extract_kg_from_text
    def _eval_kg_case(
        cid: str,
        src_text: str,
        ref_payload: dict[str, Any],
        sub_tag: str,
        *,
        run_full_pipeline: bool = True,
    ) -> dict[str, Any]:
        nonlocal ollama_ok, call_fail, fallback_triggered
        ok, dt, raw_txt, parsed, err = _call_raw_ollama_json(
            _build_kg_prompt(src_text),
            resolved_url=resolved_url,
            model_name=model_name,
            timeout_s=timeout_s,
            expect_json=True,
        )
        lat_out.append({
            "eval_run_tag": "live_v2",
            "mode": f"KG_{sub_tag}",
            "case_id": cid,
            "latency_seconds": round(dt, 4),
            "status": "ok" if ok else f"error:{err}",
            "source": "live_qwen",
            "model": model_name,
        })
        if not ok or parsed is None:
            call_fail += 1
            preds_out.append({"eval_run_tag": "live_v2", "case_id": cid, "mode": f"KG_{sub_tag}", "source": "live_qwen", "ok": False, "error": err})
            return {"case_id": cid, "ok": False, "error": err}

        ollama_ok += 1
        pre_res = _validate_kg_prepatch_snapshot(parsed, src_text, cid, model_name=model_name).model_dump()
        post_val_res = validate_kg_extraction(parsed, src_text, cid, model_name=model_name).model_dump()
        full_post_res: dict[str, Any] | None = None
        full_post_s: dict[str, Any] | None = None
        full_src = "not_run_single_pass"
        if run_full_pipeline:
            t_ext0 = time.perf_counter()
            full_post_obj = extract_kg_from_text(src_text, source_doc_id=cid, use_ollama=True, ollama_url=resolved_url, ollama_model=model_name, timeout_seconds=timeout_s)
            dt_ext = time.perf_counter() - t_ext0
            is_fallback = full_post_obj.extraction_source != "ollama_kg_extract"
            if is_fallback:
                fallback_triggered += 1
            full_src = full_post_obj.extraction_source
            lat_out.append({
                "eval_run_tag": "live_v2",
                "mode": f"KG_{sub_tag}_FULL_PIPELINE",
                "case_id": cid,
                "latency_seconds": round(dt_ext, 4),
                "status": "fallback" if is_fallback else "ok",
                "source": full_src,
                "model": full_post_obj.model_name,
            })
            full_post_res = full_post_obj.model_dump()
            full_post_s = _score_kg_edges_and_entities(full_post_res, ref_payload) if not is_fallback else None

        raw_s = _score_kg_edges_and_entities(parsed, ref_payload)
        pre_s = _score_kg_edges_and_entities(pre_res, ref_payload)
        post_val_s = _score_kg_edges_and_entities(post_val_res, ref_payload)

        preds_out.append({
            "eval_run_tag": "live_v2",
            "case_id": cid,
            "mode": f"KG_{sub_tag}",
            "source": "live_qwen",
            "ok": True,
            "full_pipeline_source": full_src,
            "raw_counts": {"nodes": len(parsed.get("nodes") or []), "edges": len(parsed.get("edges") or [])},
            "prepatch_counts": {"nodes": len(pre_res["nodes"]), "edges": len(pre_res["edges"])},
            "postpatch_validate_counts": {"nodes": len(post_val_res["nodes"]), "edges": len(post_val_res["edges"])},
            "full_pipeline_counts": {"nodes": len(full_post_res["nodes"]), "edges": len(full_post_res["edges"])} if full_post_res else None,
            "postpatch_result": post_val_res,
            "full_pipeline_result": full_post_res,
            "raw_result": parsed,
        })
        return {
            "case_id": cid,
            "ok": True,
            "expected_pos_edges": len(ref_payload.get("edges") or []),
            "raw": raw_s,
            "prepatch": pre_s,
            "postpatch_validate": post_val_s,
            "full_post_pipeline": full_post_s,
            "full_post_res": full_post_res,
            "pre_res": pre_res,
            "post_val_res": post_val_res,
        }

    # A. K01-K05 Adversarial
    k_details: list[dict[str, Any]] = []
    for k in K01_K05_CASES:
        ref_nodes = []
        ref_edges = []
        seen_lbls: dict[str, str] = {}
        for s_lbl, t_lbl, rtype in k["must_accept_pairs"] + k.get("expect_pending_for", []):
            for lbl in (s_lbl, t_lbl):
                if lbl not in seen_lbls:
                    nid = f"k_{len(seen_lbls) + 1}"
                    seen_lbls[lbl] = nid
                    ref_nodes.append({"id": nid, "type": "Company", "label": lbl})
            ref_edges.append({"source": seen_lbls[s_lbl], "target": seen_lbls[t_lbl], "type": rtype})
        res_k = _eval_kg_case(k["case_id"], k["text"], {"nodes": ref_nodes, "edges": ref_edges}, "K01_K05")
        if res_k.get("ok"):
            # Inspect exact acceptance criteria on full post-patch vs pre-patch
            fp_res = res_k["full_post_res"]
            pre_res = res_k["pre_res"]
            k_details.append({**check_kg_case(k, fp_res), "pre_edges": len(pre_res["edges"])})
        else:
            k_details.append({"case_id": k["case_id"], "passed": False, "error": "raw_call_failed"})
    _append_latency_and_predictions(out_dir, preds_out, lat_out, tag_key="live_v2")

    # B. 12 CafeF Holdout under reviewed labels
    cafef_rev_path = out_dir / "cafef12_reviewed.json"
    if not cafef_rev_path.is_file():
        review_12_cafef_holdout(out_dir)
    cafef_rev = json.loads(cafef_rev_path.read_text(encoding="utf-8"))
    cafef_scored: list[dict[str, Any]] = []
    for rec in cafef_rev:
        res_c = _eval_kg_case(rec["case_id"], rec["source_text"], {"nodes": rec["entities"], "edges": rec["edges"]}, "CAFEF12")
        if res_c.get("ok"):
            cafef_scored.append(res_c)
    _append_latency_and_predictions(out_dir, preds_out, lat_out, tag_key="live_v2")

    # C. Stratified curated >=100 sample (dev + locked test)
    curated_path = out_dir / "vn_kg_curated_100.jsonl"
    if not curated_path.is_file():
        curate_vn_kg_benchmark(out_dir)
    curated_sample = _select_stratified_curated_cases(curated_path, curated_limit)
    curated_scored: list[dict[str, Any]] = []
    curated_pre_correct: list[int] = []
    curated_post_correct: list[int] = []
    curated_split_counts: Counter[str] = Counter()
    unscored_ids = []
    for rec in curated_sample:
        reference = curated_reference(rec)
        if reference is None:
            unscored_ids.append(rec["case_id"])
        curated_split_counts[str(rec.get("split", "unknown"))] += 1
        res_cur = _eval_kg_case(
            rec["case_id"],
            rec["source_text"],
            reference or {"nodes": [], "edges": []},
            f"CURATED_{rec.get('split', 'unk').upper()}",
            run_full_pipeline=(rec.get("category") == "long_dense_gt1400"),
        )
        if res_cur.get("ok") and reference is not None:
            res_cur["split"] = rec.get("split")
            res_cur["category"] = rec.get("category")
            curated_scored.append(res_cur)
            if not reference["edges"]:
                curated_pre_correct.append(res_cur["prepatch"]["abstained"])
                curated_post_correct.append(res_cur["postpatch_validate"]["abstained"])
    _append_latency_and_predictions(out_dir, preds_out, lat_out, tag_key="live_v2")

    curated_bootstrap = _negative_comparison(curated_post_correct, curated_pre_correct)

    # D. AUDIT_JSON with vs without risk_score on 8 VN_finance holdout items
    holdout_rows = [json.loads(l) for l in (BUNDLE_DIR / "holdout_eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    audit_vn = [
        r for r in holdout_rows
        if r.get("mode") == "AUDIT_JSON" and "FSVN" in str(r.get("case_id", ""))
    ][:8]
    audit_pairs_results: list[dict[str, Any]] = []
    decision_same = 0
    valid_with_rs = 0
    valid_no_rs = 0
    correct_with_rs = 0
    correct_no_rs = 0
    for r in audit_vn:
        cid = r["case_id"]
        ref_obj = _parse_json_obj(r.get("reference_output")) or {}
        prompt_with = r["user_prompt"]
        # Strip risk_score cleanly from INPUT= JSON
        prefix, inp_raw = prompt_with.split("INPUT=", 1)
        inp_obj = json.loads(inp_raw)
        valid_node_ids = {n["id"] for n in (inp_obj.get("evidence_context") or {}).get("nodes", [])}
        valid_edge_ids = {e["id"] for e in (inp_obj.get("evidence_context") or {}).get("edges", [])}
        if isinstance(inp_obj.get("finding"), dict):
            inp_obj["finding"].pop("risk_score", None)
        prompt_without = prefix + "INPUT=" + json.dumps(inp_obj, ensure_ascii=False, separators=(",", ":"))

        ok1, dt1, _, p1, err1 = _call_raw_ollama_json(prompt_with, resolved_url=resolved_url, model_name=model_name, timeout_s=timeout_s)
        ok2, dt2, _, p2, err2 = _call_raw_ollama_json(prompt_without, resolved_url=resolved_url, model_name=model_name, timeout_s=timeout_s)
        lat_out.append({"eval_run_tag": "live_v2", "mode": "AUDIT_WITH_RS", "case_id": cid, "latency_seconds": round(dt1, 4), "status": "ok" if ok1 else f"err:{err1}", "source": "live_qwen", "model": model_name})
        lat_out.append({"eval_run_tag": "live_v2", "mode": "AUDIT_NO_RS", "case_id": cid, "latency_seconds": round(dt2, 4), "status": "ok" if ok2 else f"err:{err2}", "source": "live_qwen", "model": model_name})
        ollama_ok += int(ok1) + int(ok2)
        call_fail += int(not ok1) + int(not ok2)

        def _check_aud(p: dict[str, Any] | None) -> tuple[bool, bool]:
            if not isinstance(p, dict):
                return False, False
            c_nodes = set(p.get("cited_node_ids") or [])
            c_edges = set(p.get("cited_edge_ids") or [])
            ids_ok = c_nodes.issubset(valid_node_ids) and c_edges.issubset(valid_edge_ids)
            return ids_ok and p.get("decision") in {"REVIEW", "HOLD", "ESCALATE"}, p.get("decision") == ref_obj.get("decision")

        v1, c1 = _check_aud(p1)
        v2, c2 = _check_aud(p2)
        valid_with_rs += int(v1)
        valid_no_rs += int(v2)
        correct_with_rs += int(c1)
        correct_no_rs += int(c2)
        same_dec = bool(p1 and p2 and p1.get("decision") == p2.get("decision"))
        if same_dec:
            decision_same += 1
        audit_pairs_results.append({
            "case_id": cid,
            "ref_decision": ref_obj.get("decision"),
            "with_risk_score": p1.get("decision") if p1 else None,
            "without_risk_score": p2.get("decision") if p2 else None,
            "valid_citations_with_rs": v1,
            "valid_citations_no_rs": v2,
            "decision_unchanged_without_rs": same_dec,
        })
        preds_out.append({
            "eval_run_tag": "live_v2",
            "case_id": cid,
            "mode": "LIVE_AUDIT_JSON_ABLATION",
            "source": "live_qwen",
            "with_risk_score": p1,
            "without_risk_score": p2,
        })
    _append_latency_and_predictions(out_dir, preds_out, lat_out, tag_key="live_v2")

    # E. SCHEMA_MAP (10 CafeF + 5 HEADER)
    pub_rows = [json.loads(l) for l in (VN_EVAL_ROOT / "public_llm.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ext_refs = json.loads((VN_EVAL_ROOT / "extra_ref.json").read_text(encoding="utf-8"))
    schema_cafef_rows = []
    hold_sm = [r for r in holdout_rows if r.get("mode") == "SCHEMA_MAP"]
    sm_by_cid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in hold_sm:
        sm_by_cid[r["case_id"]].append(r)
    occ_sm: Counter[str] = Counter()
    for p in pub_rows:
        if p["mode"] == "SCHEMA_MAP":
            c_idx = occ_sm[p["case_id"]]
            occ_sm[p["case_id"]] += 1
            schema_cafef_rows.append(sm_by_cid[p["case_id"]][c_idx])
    header_items = [r for r in ext_refs if r["mode"] == "HEADER"]

    sm_ok = 0
    sm_exact = 0
    hdr_exact = 0
    for item in schema_cafef_rows + header_items:
        ok, dt, _, parsed, err = _call_raw_ollama_json(item["user_prompt"], resolved_url=resolved_url, model_name=model_name, timeout_s=timeout_s)
        m_tag = item["mode"]
        lat_out.append({"eval_run_tag": "live_v2", "mode": f"LIVE_{m_tag}", "case_id": item["case_id"], "latency_seconds": round(dt, 4), "status": "ok" if ok else f"err:{err}", "source": "live_qwen", "model": model_name})
        ollama_ok += int(ok)
        call_fail += int(not ok)
        ref_o = _parse_json_obj(item.get("reference_output"))
        if ok and parsed is not None:
            if m_tag == "SCHEMA_MAP":
                sm_ok += 1
                if parsed == ref_o:
                    sm_exact += 1
            else:
                if parsed == ref_o:
                    hdr_exact += 1
        preds_out.append({
            "eval_run_tag": "live_v2",
            "case_id": item["case_id"],
            "mode": f"LIVE_{m_tag}",
            "source": "live_qwen",
            "ok": ok,
            "parsed": parsed,
            "exact_match": bool(ok and parsed == ref_o),
        })
    _append_latency_and_predictions(out_dir, preds_out, lat_out, tag_key="live_v2")

    # F. WEB_CHAT 10 Zalo Legal cases + verify_legal_citations
    web_legal_cids = {p["case_id"] for p in pub_rows if p["mode"] == "WEB_CHAT"}
    web_legal_items = [r for r in holdout_rows if r.get("mode") == "WEB_CHAT" and r["case_id"] in web_legal_cids][:10]
    web_ok = 0
    web_verified_cite = 0
    web_invalid_art = 0
    retriever = get_legal_rag_retriever()
    for item in web_legal_items:
        ok, dt, raw_txt, _, err = _call_raw_ollama_json(item["user_prompt"], resolved_url=resolved_url, model_name=model_name, timeout_s=timeout_s, expect_json=False)
        lat_out.append({"eval_run_tag": "live_v2", "mode": "LIVE_WEB_CHAT", "case_id": item["case_id"], "latency_seconds": round(dt, 4), "status": "ok" if ok else f"err:{err}", "source": "live_qwen", "model": model_name})
        ollama_ok += int(ok)
        call_fail += int(not ok)
        ver = None
        if ok and raw_txt:
            web_ok += 1
            hits = retriever.retrieve(item["user_prompt"][:250], top_k=5)
            ver = verify_legal_citations(raw_txt, hits)
            if ver["status"] == "verified":
                web_verified_cite += 1
            if ver["invalid_article_citations"]:
                web_invalid_art += 1
        preds_out.append({
            "eval_run_tag": "live_v2",
            "case_id": item["case_id"],
            "mode": "LIVE_WEB_CHAT",
            "source": "live_qwen",
            "ok": ok,
            "raw_result": raw_txt,
            "citation_verification": ver,
        })

    _append_latency_and_predictions(out_dir, preds_out, lat_out, tag_key="live_v2")

    return {
        "status": "completed",
        "probe_latency_seconds": round(dt_probe, 4),
        "model": model_name,
        "ollama_ok": ollama_ok,
        "call_failures": call_fail,
        "fallback_triggered_in_full_pipeline": fallback_triggered,
        "k01_k05_adversarial": k_details,
        "cafef12_reviewed_live": {
            "raw": _score_kg_variant_list(cafef_scored, "raw"),
            "prepatch": _score_kg_variant_list(cafef_scored, "prepatch"),
            "postpatch_validate": _score_kg_variant_list(cafef_scored, "postpatch_validate"),
            "postpatch_full": _score_kg_variant_list([c for c in cafef_scored if c["full_post_pipeline"] is not None], "full_post_pipeline"),
        },
        "curated_kg_live": {
            "sample_limit": curated_limit,
            "split_counts_attempted": dict(curated_split_counts),
            "raw": _score_kg_variant_list(curated_scored, "raw"),
            "prepatch": _score_kg_variant_list(curated_scored, "prepatch"),
            "postpatch_validate": _score_kg_variant_list(curated_scored, "postpatch_validate"),
            "postpatch_full": _score_kg_variant_list([c for c in curated_scored if c["full_post_pipeline"] is not None], "full_post_pipeline"),
            "dev_only_postpatch": _score_kg_variant_list([c for c in curated_scored if c.get("split") == "dev"], "postpatch_validate"),
            "locked_test_postpatch": _score_kg_variant_list([c for c in curated_scored if c.get("split") == "test"], "postpatch_validate"),
            "negative_only_bootstrap_post_vs_pre": curated_bootstrap,
            "excluded_unlabeled": unscored_ids,
        },
        "audit_json_risk_score_ablation": {
            "n_cases": len(audit_vn),
            "valid_with_risk_score": valid_with_rs,
            "valid_without_risk_score": valid_no_rs,
            "exact_decision_with_rs": correct_with_rs,
            "exact_decision_without_rs": correct_no_rs,
            "decision_unchanged_count": decision_same,
            "cases": audit_pairs_results,
        },
        "schema_and_header_live": {
            "cafef_schema_map_n": len(schema_cafef_rows),
            "cafef_schema_map_valid": sm_ok,
            "cafef_schema_map_exact": sm_exact,
            "vn_header_n": len(header_items),
            "vn_header_exact": hdr_exact,
        },
        "web_chat_legal_live": {
            "n": len(web_legal_items),
            "ok": web_ok,
            "citation_verified_status": web_verified_cite,
            "invalid_article_hallucinations": web_invalid_art,
        },
    }


# ---------------------------------------------------------------------------
# Package E.1: Isolated 5,000-row E2E + FastAPI TestClient + R006/MST audit
# ---------------------------------------------------------------------------


def run_e2e_checks(out_dir: Path) -> dict[str, Any]:
    _load_env_files()
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Preview + Normalize 5,000-row Demo CSV
    prev = preview_dataset(DEMO5000_CSV, DEMO5000_CSV.name)
    batch = normalize_dataset_to_batch(DEMO5000_CSV, DEMO5000_CSV.name, max_rows=5000)

    # 2. Isolated Neo4j check ONLY on port 17687 (strict guard against touching 7687)
    isolated_uri = "bolt://127.0.0.1:17687"
    assert urlparse(isolated_uri).port == 17687 and not isolated_uri.endswith(":7687")
    neo4j_17687_status: dict[str, Any] = {"uri": isolated_uri, "status": "SKIP"}
    try:
        from neo4j import GraphDatabase

        user = os.getenv("NEO4J_USER", "neo4j")
        pwd = os.getenv("NEO4J_PASSWORD", "")
        if not pwd:
            neo4j_17687_status["reason"] = "NEO4J_PASSWORD unset; skipped live Neo4j query"
        else:
            drv = GraphDatabase.driver(isolated_uri, auth=(user, pwd))
            try:
                with drv.session(database=os.getenv("NEO4J_DATABASE", "neo4j")) as sess:
                    rec = sess.run("MATCH (i:Invoice) RETURN count(i) AS inv_cnt").single()
                    neo4j_17687_status = {
                        "uri": isolated_uri,
                        "status": "OK_READONLY_VERIFIED",
                        "invoice_count_in_staging": int(rec["inv_cnt"]) if rec else None,
                    }
            finally:
                drv.close()
    except Exception as exc:
        neo4j_17687_status = {"uri": isolated_uri, "status": "SKIP", "reason": f"{type(exc).__name__}"}

    # 3. R006 & public MST check via GdtTaxRiskIndex (offline)
    gdt_idx = GdtTaxRiskIndex(GDT_CSV)
    mst_rows = list(csv.DictReader((DEMO_5000_DIR / "mst_test_cases.csv").open("r", encoding="utf-8-sig")))
    mst_results = []
    for r in mst_rows:
        tid = str(r.get("tax_id") or "").strip()
        lk = gdt_idx.lookup(tid)
        mst_results.append({
            "tax_id": tid,
            "expected_gdt_matched": r.get("expected_gdt_matched"),
            "gdt_matched": lk.get("matched"),
            "notice_count": lk.get("notice_count"),
        })

    # 4. FastAPI TestClient checks (without mutating tickets or 7687 Neo4j)
    from fastapi.testclient import TestClient
    from Tang_4_Dashboard import server

    client = TestClient(server.app)
    r_status = client.get("/api/status")
    with DEMO5000_CSV.open("rb") as fh:
        r_prev = client.post(
            "/api/invoices/parse-xml",
            data={"mode": "preview", "use_ai_mapper": "false"},
            files={"file": (DEMO5000_CSV.name, fh, "text/csv")},
        )
    r_kg = client.post(
        "/api/workflow/investigate",
        json={"action": "extract_kg", "kg_text": K01_K05_CASES[1]["text"], "use_ollama": False, "source_doc_id": "e2e-k02"},
    )
    r_mst = client.post(
        "/api/workflow/investigate",
        json={"action": "investigate", "question": "Tra cứu MST 5901063847"},
    )
    return {
        "demo_5000_ingest_check": {
            "total_rows_seen": getattr(prev, "total_rows", None),
            "normalized_invoices": len(batch.invoices),
            "skipped_rows_or_warnings": len(getattr(batch, "warnings", []) or []),
            "normalized_companies": len(batch.companies),
        },
        "isolated_neo4j_17687": neo4j_17687_status,
        "mst_gdt_test_cases": mst_results,
        "fastapi_testclient": {
            "status_code": r_status.status_code,
            "preview_demo5000_status": r_prev.status_code,
            "preview_detected_kind": r_prev.json().get("detected_kind") if r_prev.status_code == 200 else None,
            "extract_kg_fallback_status": r_kg.status_code,
            "extract_kg_source": (r_kg.json().get("working_kg") or {}).get("extraction_source") if r_kg.status_code == 200 else None,
            "mst_lookup_status": r_mst.status_code,
            "mst_gdt_matched_5901063847": ((r_mst.json().get("gdt_tax_risk") or {}).get("matched")) if r_mst.status_code == 200 else None,
        },
    }


def write_readme_reproduce(out_dir: Path) -> None:
    content = f"""# Tài liệu tái lập thực nghiệm GraphAI VN ({out_dir.name})

## Yêu cầu môi trường
- Python venv: `.\\.venv\\Scripts\\python.exe`
- Neo4j staging tách biệt (tùy chọn): `127.0.0.1:17687` (không đụng DB chính `7687`)
- Endpoint Ollama cục bộ hoặc từ xa cấu hình qua `.env` (không ghi secret vào log/tệp)

## Lệnh chạy lại toàn bộ
1. Chạy benchmark replay (Gói A, B, C, D-replay, E):
```powershell
.\\.venv\\Scripts\\python.exe -m Tang_3_Multi_Agent.train_model.eval_vn_benchmark --task all --mode replay --run-id {out_dir.name}
```
2. Chạy đánh giá live Qwen3.8-27B (so sánh Raw vs Pre-patch vs Post-patch):
```powershell
.\\.venv\\Scripts\\python.exe -m Tang_3_Multi_Agent.train_model.eval_vn_benchmark --task qwen --mode live --run-id {out_dir.name}
```
3. Chạy bộ kiểm thử hồi quy + E2E + dashboard:
```powershell
.\\.venv\\Scripts\\python.exe -m unittest tests_regression.test_vn_eval_and_fixes tests_regression.test_v4_kg_extract_and_privacy_gate tests_regression.test_finhrm_gnn_model -v
```

## Mô tả 11 tệp bàn giao
- `manifest.json`: SHA-256 checkpoint/dataset/script, phiên bản thư viện, metadata endpoint & trạng thái `adapter_hash_status`.
- `sources.csv`: Tổng hợp phân rã SFT/DPO VN/VI và tập GNN proxy.
- `splits.csv`: Phân chia `dev`/`test` theo công ty (`dev_test_company_overlap == 0`) cho tập VN KG `>=100` đoạn.
- `label_review.csv`: Rà soát độc lập 12 mẫu CafeF holdout trước khi đọc dự đoán mô hình.
- `gnn_predictions.csv`: Dự đoán chi tiết GNN trên 62 truy vấn đối tác, 80 cụm sim80, và 80 cụm stress test.
- `qwen_predictions.jsonl`: Dự đoán replay & live Qwen (Raw / Pre-patch / Post-patch).
- `rule_results.csv`: Kết quả 8 quy tắc trên sim80, stress test và các tệp CSV công khai/giả lập.
- `metrics.json`: Toàn bộ chỉ số tổng hợp của Gói A–E.
- `latency.csv`: Độ trễ từng lần gọi replay/live.
- `test_log.txt`: Nhật ký chạy toàn bộ test suite.
- `README_REPRODUCE.md`: Hướng dẫn tái lập này.
"""
    (out_dir / "README_REPRODUCE.md").write_text(content, encoding="utf-8")


def rescore_saved_kg(out_dir: Path) -> dict[str, Any]:
    """Rebuild metrics offline. Old logs have counts only for the raw and pre-filter stages."""
    curated_path = out_dir / "vn_kg_curated_100.jsonl"
    curated_map = {
        rec["case_id"]: rec
        for rec in (json.loads(l) for l in curated_path.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    preds_path = out_dir / "qwen_predictions.jsonl"
    saved_curated_preds = []
    if preds_path.is_file():
        for line in preds_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("eval_run_tag") == "live_v2" and str(r.get("mode", "")).startswith("KG_CURATED_") and r.get("ok"):
                    saved_curated_preds.append(r)

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rows = []
    excluded = []
    negatives = []
    seen = set()
    for pr in saved_curated_preds:
        cid = pr["case_id"]
        if cid in seen:
            raise ValueError(f"Duplicate prediction: {cid}")
        seen.add(cid)
        cur_rec = curated_map[cid]
        post_res = pr["postpatch_result"]
        ref_payload = curated_reference(cur_rec)
        if ref_payload is None:
            excluded.append(cid)
            continue
        sc = _score_kg_edges_and_entities(post_res, ref_payload)
        rows.append({"expected_pos_edges": len(ref_payload["edges"]), "split": cur_rec["split"], "post": sc})
        if not ref_payload["edges"]:
            negatives.append({"case_id": cid, "split": cur_rec["split"],
                              "raw": int(pr["raw_counts"]["edges"] == 0),
                              "pre": int(pr["prepatch_counts"]["edges"] == 0),
                              "post": sc["abstained"]})
        sc["draft_expected_relation"] = cur_rec.get("expected_relation")
        sc["split"] = cur_rec.get("split")
        sc["post_edge_types"] = sorted({str(e.get("type", "")) for e in (post_res.get("edges") or [])})
        sc["accepted_count"] = post_res.get("accepted_count", 0)
        sc["pending_count"] = post_res.get("pending_count", 0)
        by_cat[str(cur_rec.get("category") or "unknown")].append(sc)

    cat_summary: dict[str, Any] = {}
    for cat, items in sorted(by_cat.items()):
        ent = [sum(x[k] for x in items) for k in ("ent_tp", "ent_fp", "ent_fn")]
        edg = [sum(x[k] for x in items) for k in ("edge_tp", "edge_fp", "edge_fn")]
        n_neg_expected = sum(1 for x in items if x["draft_expected_relation"] in (None, "NONE", ""))
        edge_metrics = _prf(*edg)
        if n_neg_expected == len(items):
            edge_metrics["f1"] = None
        cat_summary[cat] = {
            "n": len(items),
            "label_status": "draft_pending_human_verification",
            "abstained_count": sum(x["abstained"] for x in items),
            "nonempty_edges_count": sum(1 for x in items if x["pred_edge_count"] > 0),
            "expected_relation_match_count": sum(
                1 for x in items if x["draft_expected_relation"] and x["draft_expected_relation"] in x["post_edge_types"]
            ),
            "entity_vs_draft": _prf(*ent),
            "edge_vs_draft": edge_metrics,
            "is_strictly_negative_category": bool(n_neg_expected == len(items)),
        }

    cur_live = {
        "postpatch_validate": _score_kg_variant_list(rows, "post"),
        "dev_only_postpatch": _score_kg_variant_list([r for r in rows if r["split"] == "dev"], "post"),
        "locked_test_postpatch": _score_kg_variant_list([r for r in rows if r["split"] == "test"], "post"),
        "excluded_unlabeled": excluded,
        "negative_pairs": negatives,
        "negative_only_bootstrap_post_vs_pre": _negative_comparison(
            [r["post"] for r in negatives], [r["pre"] for r in negatives]
        ),
    }
    cur_live["by_category_draft_eval"] = cat_summary
    cur_live["draft_label_note"] = (
        "Evaluated against vn_kg_curated_100.jsonl draft_nodes/draft_edges (pending human verification). "
        "Negative categories (table_numeric_negative, hard_negative_policy, hard_negative_legal) expect empty edges; "
        "positive_explicit & tentative_pending report relation recall vs draft hints and accepted/pending counts."
    )
    return cur_live


def run_audit_ablation_and_curated_rescore(out_dir: Path, existing_metrics: dict[str, Any]) -> dict[str, Any]:
    """Rescore saved KG predictions and run live AUDIT_JSON ablations."""
    _load_env_files()
    resolved_url = os.getenv("GRAPHAI_OLLAMA_URL", "http://127.0.0.1:11434/api/generate").strip()
    assert_ollama_url_allowed(resolved_url)
    model_name = os.getenv("GRAPHAI_OLLAMA_MODEL", "graphai-qwen38-27b").strip() or "graphai-qwen38-27b"
    timeout_s = float(os.getenv("GRAPHAI_OLLAMA_TIMEOUT", "70") or 70)
    qwen_live = dict(existing_metrics.get("qwen_live") or {})
    corrected = rescore_saved_kg(out_dir)
    original = qwen_live.get("curated_kg_live", {})
    if "excluded_unlabeled" in original:
        corrected = {**original, **corrected}
    qwen_live["curated_kg_live"] = corrected

    # 2. Live 8-case AUDIT_JSON with vs without risk_score ablation
    holdout_rows = [json.loads(l) for l in (BUNDLE_DIR / "holdout_eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    audit_vn = [
        r for r in holdout_rows
        if r.get("mode") == "AUDIT_JSON" and "FSVN" in str(r.get("case_id", ""))
    ][:8]

    audit_pairs_results: list[dict[str, Any]] = []
    new_preds: list[dict[str, Any]] = []
    new_lats: list[dict[str, Any]] = []
    decision_same = 0
    valid_with_rs = 0
    valid_no_rs = 0
    correct_with_rs = 0
    correct_no_rs = 0
    ab_ok = 0
    ab_fail = 0

    for r in audit_vn:
        cid = r["case_id"]
        ref_obj = _parse_json_obj(r.get("reference_output")) or {}
        prompt_with = r["user_prompt"]
        prefix, inp_raw = prompt_with.split("INPUT=", 1)
        inp_obj = json.loads(inp_raw)
        valid_node_ids = {n["id"] for n in (inp_obj.get("evidence_context") or {}).get("nodes", [])}
        valid_edge_ids = {e["id"] for e in (inp_obj.get("evidence_context") or {}).get("edges", [])}
        if isinstance(inp_obj.get("finding"), dict):
            inp_obj["finding"].pop("risk_score", None)
        prompt_without = prefix + "INPUT=" + json.dumps(inp_obj, ensure_ascii=False, separators=(",", ":"))

        ok1, dt1, _, p1, err1 = _call_raw_ollama_json(prompt_with, resolved_url=resolved_url, model_name=model_name, timeout_s=timeout_s)
        ok2, dt2, _, p2, err2 = _call_raw_ollama_json(prompt_without, resolved_url=resolved_url, model_name=model_name, timeout_s=timeout_s)
        new_lats.append({"eval_run_tag": "live_audit_ablation_v2", "mode": "AUDIT_WITH_RS", "case_id": cid, "latency_seconds": round(dt1, 4), "status": "ok" if ok1 else f"err:{err1}", "source": "live_qwen", "model": model_name})
        new_lats.append({"eval_run_tag": "live_audit_ablation_v2", "mode": "AUDIT_NO_RS", "case_id": cid, "latency_seconds": round(dt2, 4), "status": "ok" if ok2 else f"err:{err2}", "source": "live_qwen", "model": model_name})
        ab_ok += int(ok1) + int(ok2)
        ab_fail += int(not ok1) + int(not ok2)

        def _check_aud(p: dict[str, Any] | None) -> tuple[bool, bool]:
            if not isinstance(p, dict):
                return False, False
            c_nodes = set(p.get("cited_node_ids") or [])
            c_edges = set(p.get("cited_edge_ids") or [])
            ids_ok = c_nodes.issubset(valid_node_ids) and c_edges.issubset(valid_edge_ids)
            return ids_ok and p.get("decision") in {"REVIEW", "HOLD", "ESCALATE"}, p.get("decision") == ref_obj.get("decision")

        v1, c1 = _check_aud(p1)
        v2, c2 = _check_aud(p2)
        valid_with_rs += int(v1)
        valid_no_rs += int(v2)
        correct_with_rs += int(c1)
        correct_no_rs += int(c2)
        same_dec = bool(p1 and p2 and p1.get("decision") == p2.get("decision"))
        if same_dec:
            decision_same += 1
        audit_pairs_results.append({
            "case_id": cid,
            "ref_decision": ref_obj.get("decision"),
            "with_risk_score": p1.get("decision") if p1 else None,
            "without_risk_score": p2.get("decision") if p2 else None,
            "valid_citations_with_rs": v1,
            "valid_citations_no_rs": v2,
            "decision_unchanged_without_rs": same_dec,
        })
        new_preds.append({
            "eval_run_tag": "live_audit_ablation_v2",
            "case_id": cid,
            "mode": "LIVE_AUDIT_JSON_ABLATION",
            "source": "live_qwen",
            "with_risk_score": p1,
            "without_risk_score": p2,
        })

    _append_latency_and_predictions(out_dir, new_preds, new_lats, tag_key="live_audit_ablation_v2")
    qwen_live["audit_ablation_ollama_ok"] = ab_ok
    qwen_live["audit_ablation_call_failures"] = ab_fail
    qwen_live["audit_json_risk_score_ablation"] = {
        "n_cases": len(audit_vn),
        "valid_with_risk_score": valid_with_rs,
        "valid_without_risk_score": valid_no_rs,
        "exact_decision_with_rs": correct_with_rs,
        "exact_decision_without_rs": correct_no_rs,
        "decision_unchanged_count": decision_same,
        "cases": audit_pairs_results,
    }
    return qwen_live


def _agg_dual_list(items: list[dict[str, Any]], variant_key: str) -> dict[str, Any]:
    s_ent = [0, 0, 0]
    s_edg = [0, 0, 0]
    c_edg = [0, 0, 0]
    r_edg = [0, 0, 0]
    neg_total = 0
    neg_abs = 0
    pos_total = 0
    pos_nonempty = 0
    for it in items:
        d = it.get(variant_key)
        if not d:
            continue
        st = d["strict"]
        ca = d["canonical"]
        ro = d["relation_only"]
        for i_k, k in enumerate(("ent_tp", "ent_fp", "ent_fn")):
            s_ent[i_k] += st[k]
        for i_k, k in enumerate(("edge_tp", "edge_fp", "edge_fn")):
            s_edg[i_k] += st[k]
            c_edg[i_k] += ca[k]
            r_edg[i_k] += ro[k]
        if it["expected_pos_edges"] == 0:
            neg_total += 1
            neg_abs += ca["abstained"]
        else:
            pos_total += 1
            if ca["pred_edge_count"] > 0:
                pos_nonempty += 1
    return {
        "n": sum(1 for it in items if it.get(variant_key)),
        "positive_cases": pos_total,
        "positive_nonempty": pos_nonempty,
        "negative_cases": neg_total,
        "negative_abstention": neg_abs,
        "negative_abstention_rate": round(neg_abs / max(1, neg_total), 4) if neg_total else None,
        "strict_entity": _prf(*s_ent),
        "strict_edge": _prf(*s_edg),
        "canonical_edge": _prf(*c_edg),
        "relation_only_edge": _prf(*r_edg),
    }


def run_kg_standardized_eval(out_dir: Path, *, mode: str = "live", curated_limit: int = 36) -> dict[str, Any]:
    """Run standardized VN KG curation, zero-confounder replay check, and optional live Qwen3.8-27B eval."""
    _load_env_files()
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_url = os.getenv("GRAPHAI_OLLAMA_URL", "http://127.0.0.1:11434/api/generate").strip()
    model_name = os.getenv("GRAPHAI_OLLAMA_MODEL", "graphai-qwen38-27b").strip() or "graphai-qwen38-27b"
    timeout_s = float(os.getenv("GRAPHAI_OLLAMA_TIMEOUT", "70") or 70)

    # 1. Generate standardized benchmark + label audit + manifest metadata
    std_summary = curate_standardized_vn_kg_benchmark(out_dir)
    cafef_rev_summary = review_12_cafef_holdout(out_dir)
    manifest_info = {
        "run_id": out_dir.name,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "versions": {
            "python": platform.python_version(),
            "torch": _pkg_version("torch"),
            "pydantic": _pkg_version("pydantic"),
        },
        "ollama_endpoint_metadata": _redacted_endpoint_info(),
        "kg_extractor_sha256": _sha256_file(REPO_ROOT / "Tang_3_Multi_Agent" / "kg_extractor.py"),
        "vn_eval_curate_sha256": _sha256_file(REPO_ROOT / "Tang_3_Multi_Agent" / "train_model" / "vn_eval_curate.py"),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest_info, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. Zero-confounder replay comparison on saved run_20261218_vn_eval_v2 postpatch_result outputs
    prev_preds_path = VN_EVAL_ROOT / "run_20261218_vn_eval_v2" / "qwen_predictions.jsonl"
    prev_cur_path = VN_EVAL_ROOT / "run_20261218_vn_eval_v2" / "vn_kg_curated_100.jsonl"
    replay_check: dict[str, Any] = {"available": False}
    if prev_preds_path.is_file() and prev_cur_path.is_file():
        prev_cur_map = {r["case_id"]: r for r in (json.loads(l) for l in prev_cur_path.read_text(encoding="utf-8").splitlines() if l.strip())}
        cafef_map = {r["case_id"]: r for r in json.loads((out_dir / "cafef12_reviewed.json").read_text(encoding="utf-8"))}
        v2_neg_abs = 0
        v4_neg_abs = 0
        v2_neg_fp = 0
        v4_neg_fp = 0
        n_neg_checked = 0
        v2_pos_reg = 0
        v4_pos_reg = 0
        for line in prev_preds_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            pr = json.loads(line)
            if pr.get("eval_run_tag") != "live_v2" or not pr.get("ok"):
                continue
            cid = pr["case_id"]
            if pr.get("mode") == "KG_CAFEF12" and cid in cafef_map:
                src_text = cafef_map[cid]["source_text"]
                old_post = pr.get("postpatch_result") or {}
                new_post = validate_kg_extraction(old_post, src_text, cid, model_name="v4-replay").model_dump()
                n_neg_checked += 1
                v2_neg_abs += int(len(old_post.get("edges") or []) == 0)
                v4_neg_abs += int(len(new_post.get("edges") or []) == 0)
                v2_neg_fp += len(old_post.get("edges") or [])
                v4_neg_fp += len(new_post.get("edges") or [])
            elif str(pr.get("mode", "")).startswith("KG_CURATED_") and cid in prev_cur_map:
                cur_r = prev_cur_map[cid]
                if cur_r.get("category") in {"hard_negative_policy", "hard_negative_legal", "table_numeric_negative"}:
                    src_text = cur_r["source_text"]
                    old_post = pr.get("postpatch_result") or {}
                    new_post = validate_kg_extraction(old_post, src_text, cid, model_name="v4-replay").model_dump()
                    n_neg_checked += 1
                    v2_neg_abs += int(len(old_post.get("edges") or []) == 0)
                    v4_neg_abs += int(len(new_post.get("edges") or []) == 0)
                    v2_neg_fp += len(old_post.get("edges") or [])
                    v4_neg_fp += len(new_post.get("edges") or [])
                elif cur_r.get("expected_relation") == "REGISTERED_AT":
                    v2_pos_reg += len((pr.get("postpatch_result") or {}).get("edges") or [])
                    v4_pos_reg += len(validate_kg_extraction(pr.get("postpatch_result") or {}, cur_r["source_text"], cid).edges)
        replay_check = {
            "available": True,
            "note": "Re-validates saved v2 postpatch_result payloads through v4 kg_extractor guards (cannot recover edges already dropped by v2).",
            "negative_cases_checked": n_neg_checked,
            "v2_negative_abstention": v2_neg_abs,
            "v4_negative_abstention": v4_neg_abs,
            "v2_negative_fp_edges": v2_neg_fp,
            "v4_negative_fp_edges": v4_neg_fp,
        }

    result: dict[str, Any] = {
        "standardized_benchmark": std_summary,
        "cafef12_review": cafef_rev_summary,
        "zero_confounder_v2_to_v4_guard_replay": replay_check,
    }
    if mode != "live":
        return result

    # 3. Live Qwen3.8-27B evaluation using production build_kg_extract_prompt
    assert_ollama_url_allowed(resolved_url)
    ok_probe, dt_probe, _, _, err_probe = _call_raw_ollama_json(
        'Trả về JSON duy nhất: {"ping":"ok"}',
        resolved_url=resolved_url,
        model_name=model_name,
        timeout_s=max(90.0, timeout_s),
        expect_json=True,
    )
    if not ok_probe:
        result["live"] = {
            "status": "unavailable",
            "probe_error": err_probe,
            "probe_latency_seconds": round(dt_probe, 4),
            "ollama_ok": 0,
            "fallback_count": 0,
        }
        return result

    preds_out: list[dict[str, Any]] = []
    lat_out: list[dict[str, Any]] = [
        {"eval_run_tag": "live_std_v4", "mode": "PROBE", "case_id": "probe_ping", "latency_seconds": round(dt_probe, 4), "status": "ok", "source": "live_qwen", "model": model_name}
    ]
    ollama_ok = 0
    call_fail = 0
    fallback_cnt = 0

    def _run_case(cid: str, src_text: str, ref_payload: dict[str, Any], sub_tag: str, *, run_full: bool = False) -> dict[str, Any]:
        nonlocal ollama_ok, call_fail, fallback_cnt
        ok, dt, _, parsed, err = _call_raw_ollama_json(
            _build_kg_prompt(src_text, source_doc_id=cid),
            resolved_url=resolved_url,
            model_name=model_name,
            timeout_s=timeout_s,
            expect_json=True,
        )
        lat_out.append({
            "eval_run_tag": "live_std_v4",
            "mode": f"KG_{sub_tag}",
            "case_id": cid,
            "latency_seconds": round(dt, 4),
            "status": "ok" if ok else f"err:{err}",
            "source": "live_qwen",
            "model": model_name,
        })
        if not ok or parsed is None:
            call_fail += 1
            preds_out.append({"eval_run_tag": "live_std_v4", "case_id": cid, "mode": f"KG_{sub_tag}", "source": "live_qwen", "ok": False, "error": err})
            return {"case_id": cid, "ok": False, "error": err}

        ollama_ok += 1
        pre_res = _validate_kg_prepatch_snapshot(parsed, src_text, cid, model_name=model_name).model_dump()
        post_res = validate_kg_extraction(parsed, src_text, cid, model_name=model_name).model_dump()
        full_res = None
        full_dual = None
        full_src = "not_run"
        if run_full:
            t0 = time.perf_counter()
            full_obj = extract_kg_from_text(src_text, source_doc_id=cid, use_ollama=True, ollama_url=resolved_url, ollama_model=model_name, timeout_seconds=timeout_s)
            dt_f = time.perf_counter() - t0
            is_fb = full_obj.extraction_source != "ollama_kg_extract"
            if is_fb:
                fallback_cnt += 1
            full_src = full_obj.extraction_source
            lat_out.append({
                "eval_run_tag": "live_std_v4",
                "mode": f"KG_{sub_tag}_FULL",
                "case_id": cid,
                "latency_seconds": round(dt_f, 4),
                "status": "fallback" if is_fb else "ok",
                "source": full_src,
                "model": full_obj.model_name,
            })
            full_res = full_obj.model_dump()
            if not is_fb:
                full_dual = _score_kg_dual(full_res, ref_payload)

        raw_dual = _score_kg_dual(parsed, ref_payload)
        pre_dual = _score_kg_dual(pre_res, ref_payload)
        post_dual = _score_kg_dual(post_res, ref_payload)

        preds_out.append({
            "eval_run_tag": "live_std_v4",
            "case_id": cid,
            "mode": f"KG_{sub_tag}",
            "source": "live_qwen",
            "ok": True,
            "full_pipeline_source": full_src,
            "raw_payload": parsed,
            "prepatch_result": pre_res,
            "postpatch_result": post_res,
            "full_result": full_res,
            "scores": {"raw": raw_dual, "prepatch": pre_dual, "postpatch_v4": post_dual, "full_v4": full_dual},
        })
        return {
            "case_id": cid,
            "ok": True,
            "expected_pos_edges": len(ref_payload.get("edges") or []),
            "raw": raw_dual,
            "prepatch": pre_dual,
            "postpatch_v4": post_dual,
            "full_v4": full_dual,
            "full_res": full_res,
            "pre_res": pre_res,
            "post_res": post_res,
        }

    # A. K01-K05 adversarial
    k_details: list[dict[str, Any]] = []
    for k in K01_K05_CASES:
        ref_nodes, ref_edges = [], []
        seen_l: dict[str, str] = {}
        for s_lbl, t_lbl, rtype in k["must_accept_pairs"] + k.get("expect_pending_for", []):
            for lbl in (s_lbl, t_lbl):
                if lbl not in seen_l:
                    nid = f"k_{len(seen_l) + 1}"
                    seen_l[lbl] = nid
                    ref_nodes.append({"id": nid, "type": "Company", "label": lbl})
            ref_edges.append({"source": seen_l[s_lbl], "target": seen_l[t_lbl], "type": rtype})
        rk = _run_case(k["case_id"], k["text"], {"nodes": ref_nodes, "edges": ref_edges}, "K01_K05", run_full=True)
        if rk.get("ok"):
            k_details.append({
                **check_kg_case(k, rk["full_res"]),
                "pre_edges": len(rk["pre_res"]["edges"]),
                "post_val_edges": len(rk["post_res"]["edges"]),
            })
        else:
            k_details.append({"case_id": k["case_id"], "passed": False, "error": "raw_call_failed"})
    _append_latency_and_predictions(out_dir, preds_out, lat_out, tag_key="live_std_v4")

    # B. 12 CafeF Holdout (all negative)
    cafef_rev = json.loads((out_dir / "cafef12_reviewed.json").read_text(encoding="utf-8"))
    cafef_scored = []
    for rec in cafef_rev:
        rc = _run_case(rec["case_id"], rec["source_text"], {"nodes": rec["entities"], "edges": rec["edges"]}, "CAFEF12", run_full=False)
        if rc.get("ok"):
            cafef_scored.append(rc)
    _append_latency_and_predictions(out_dir, preds_out, lat_out, tag_key="live_std_v4")

    # C. Standardized VN KG stratified sample across ALL categories (dev + locked test)
    std_path = out_dir / "vn_kg_standardized.jsonl"
    std_sample = _select_stratified_curated_cases(std_path, curated_limit)
    std_scored: list[dict[str, Any]] = []
    by_cat_items: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pre_scores: list[float] = []
    post_scores: list[float] = []
    for rec in std_sample:
        rc = _run_case(
            rec["case_id"],
            rec["source_text"],
            {"nodes": rec.get("gold_nodes") or [], "edges": rec.get("gold_edges") or []},
            f"STD_{rec.get('split', 'unk').upper()}",
            run_full=False,
        )
        if rc.get("ok"):
            rc["split"] = rec["split"]
            rc["category"] = rec["category"]
            rc["expected_relation"] = rec["expected_relation"]
            std_scored.append(rc)
            by_cat_items[rec["category"]].append(rc)

            def _case_f1(d: dict[str, Any]) -> float:
                if rc["expected_pos_edges"] == 0:
                    return 1.0 if d["canonical"]["abstained"] == 1 else 0.0
                m = _prf(d["canonical"]["edge_tp"], d["canonical"]["edge_fp"], d["canonical"]["edge_fn"])
                return float(m["f1"] or 0.0)

            pre_scores.append(_case_f1(rc["prepatch"]))
            post_scores.append(_case_f1(rc["postpatch_v4"]))
    _append_latency_and_predictions(out_dir, preds_out, lat_out, tag_key="live_std_v4")

    boot_std = paired_bootstrap_test(post_scores, pre_scores, n_boot=2000, seed=42) if len(pre_scores) >= 20 else None
    result["live"] = {
        "status": "completed",
        "probe_latency_seconds": round(dt_probe, 4),
        "model": model_name,
        "ollama_ok": ollama_ok,
        "call_failures": call_fail,
        "fallback_count": fallback_cnt,
        "k01_k05_adversarial": k_details,
        "cafef12_reviewed_live": {
            "raw": _agg_dual_list(cafef_scored, "raw"),
            "prepatch": _agg_dual_list(cafef_scored, "prepatch"),
            "postpatch_v4": _agg_dual_list(cafef_scored, "postpatch_v4"),
        },
        "standardized_kg_live": {
            "sample_limit": curated_limit,
            "n_scored": len(std_scored),
            "raw": _agg_dual_list(std_scored, "raw"),
            "prepatch": _agg_dual_list(std_scored, "prepatch"),
            "postpatch_v4": _agg_dual_list(std_scored, "postpatch_v4"),
            "dev_postpatch_v4": _agg_dual_list([x for x in std_scored if x["split"] == "dev"], "postpatch_v4"),
            "locked_test_postpatch_v4": _agg_dual_list([x for x in std_scored if x["split"] == "test"], "postpatch_v4"),
            "by_category_postpatch_v4": {cat: _agg_dual_list(lst, "postpatch_v4") for cat, lst in sorted(by_cat_items.items())},
            "by_category_prepatch": {cat: _agg_dual_list(lst, "prepatch") for cat, lst in sorted(by_cat_items.items())},
            "paired_bootstrap_v4_vs_prepatch_canonical": boot_std,
        },
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GraphAI VN Evaluation Suite (Packages A-E)")
    parser.add_argument("--task", choices=("all", "provenance", "kg", "gnn", "rules", "qwen", "e2e", "audit_and_rescore", "kg_standardized"), default="all")
    parser.add_argument("--mode", choices=("replay", "live"), default="replay")
    parser.add_argument("--run-id", default="run_20261218_vn_eval_v2")
    parser.add_argument("--live-curated-limit", type=int, default=36)
    args = parser.parse_args(argv)

    out_dir = VN_EVAL_ROOT / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = _load_metrics_doc(out_dir)

    if args.task in ("all", "provenance"):
        metrics["provenance"] = run_provenance(out_dir)
    if args.task in ("all", "kg"):
        metrics["kg_curation"] = {
            "cafef12_review": review_12_cafef_holdout(out_dir),
            "vn_kg_curated_100": curate_vn_kg_benchmark(out_dir),
            "vn_invoice_overlap": audit_vn_invoice_overlap(out_dir),
        }
    if args.task in ("all", "gnn", "rules"):
        metrics["gnn_and_rules"] = run_gnn_rules_suite(out_dir)
    if args.task in ("all", "qwen"):
        if args.mode == "replay":
            metrics["qwen_replay"] = run_qwen_replay(out_dir)
        else:
            metrics["qwen_live"] = run_qwen_live(out_dir, curated_limit=args.live_curated_limit)
    if args.task == "audit_and_rescore":
        metrics["qwen_live"] = run_audit_ablation_and_curated_rescore(out_dir, metrics)
    if args.task == "kg_standardized":
        metrics["kg_standardized"] = run_kg_standardized_eval(out_dir, mode=args.mode, curated_limit=args.live_curated_limit)
    if args.task in ("all", "e2e"):
        metrics["e2e"] = run_e2e_checks(out_dir)

    write_readme_reproduce(out_dir)
    _save_metrics_doc(out_dir, metrics)
    print(f"[eval_vn_benchmark] Completed task={args.task} mode={args.mode} -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
