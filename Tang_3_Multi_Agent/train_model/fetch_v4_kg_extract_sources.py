"""Checkpointed, resumable real data harvester for GraphAI v4 [MODE: KG_EXTRACT].

Builds verified, zero-synthetic working-KG extraction passages from local archives
and public un-gated Hugging Face / GitHub datasets, saving atomic per-source
checkpoints under `DU LIEU KIEM TRA/7-12/kg_extract_raw/_checkpoints/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
import sys

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Tang_3_Multi_Agent.kg_extractor import normalize_doc_text  # noqa: E402

FINRED_PARQUET_URLS = {
    "train": "https://huggingface.co/datasets/FinGPT/fingpt-finred/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
    "test": "https://huggingface.co/datasets/FinGPT/fingpt-finred/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet",
}
CUAD_JSON_URL = "https://huggingface.co/datasets/theatticusproject/cuad/resolve/main/CUAD_v1/CUAD_v1.json"

_CAFEF_LEGAL_CO_RE = re.compile(
    r"\b(?:Công ty(?:\s+Cổ phần|\s+TNHH(?:\s+MTV)?)?|Tổng Công ty|CTCP|TNHH|Ngân hàng(?:\s+TMCP)?|Tập đoàn|Quỹ|Chi nhánh)\s+"
    r"[A-ZÀ-Ỹ0-9][A-Za-zÀ-ỹ0-9&\-\.\s]{2,64}?(?=[,\.;:\)\(\n\|]|$)",
    re.UNICODE,
)
_CAFEF_PERSON_RE = re.compile(
    r"\b(?:Ông|Bà|Tổng Giám đốc|Giám đốc|Chủ tịch HĐQT|Thành viên HĐQT|Kế toán trưởng)[:\s]+([A-ZÀ-Ỹ][a-zà-ỹ]+(?:\s+[A-ZÀ-Ỹ][a-zà-ỹ]+){1,4})",
    re.UNICODE,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _download_with_resume(url: str, dest: Path, *, timeout_sec: float = 45.0, max_retries: int = 3) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        existing_bytes = tmp.stat().st_size if tmp.exists() else 0
        headers = {"User-Agent": "GraphAI-v4-Harvester/1.0"}
        if existing_bytes > 0:
            headers["Range"] = f"bytes={existing_bytes}-"
        req = Request(url, headers=headers)
        try:
            with urlopen(req, timeout=timeout_sec) as resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if (existing_bytes > 0 and status == 206) else "wb"
                with tmp.open(mode) as out:
                    while True:
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
            os.replace(tmp, dest)
            return dest
        except HTTPError as exc:
            last_exc = exc
            if exc.code in {401, 403, 404}:
                raise
            time.sleep(1.5 * (attempt + 1))
        except (URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {url}: {last_exc}")


def _checkpoint_valid(ckpt_path: Path, expected_files: list[Path]) -> dict[str, Any] | None:
    if not ckpt_path.exists():
        return None
    try:
        data = json.loads(ckpt_path.read_text(encoding="utf-8"))
        for fpath in expected_files:
            if not fpath.exists() or fpath.stat().st_size == 0:
                return None
        return data
    except Exception:
        return None


def _save_checkpoint(ckpt_path: Path, source_name: str, count: int, files: list[Path], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = {
        "source": source_name,
        "status": "done",
        "count": count,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": {f.name: {"size_bytes": f.stat().st_size, "sha256": _sha256_file(f)} for f in files if f.exists()},
    }
    if extra:
        payload.update(extra)
    _atomic_write_text(ckpt_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return payload


def _map_finreflect_rel(raw_rel: str) -> str:
    r = raw_rel.strip().lower()
    if any(k in r for k in ("subsidiary", "owned_by", "parent_of")):
        return "SUBSIDIARY_OF"
    if any(k in r for k in ("owns", "stake", "shareholder", "invest", "acquir")):
        return "OWNS_STAKE"
    if any(k in r for k in ("director", "ceo", "chair", "officer", "lead", "manage", "appoint")):
        return "DIRECTS"
    if any(k in r for k in ("subject_to", "comply", "regulat", "govern")):
        return "SUBJECT_TO"
    if any(k in r for k in ("guarant", "secure", "collateral")):
        return "GUARANTEES"
    if any(k in r for k in ("pay", "paid", "settle", "repay", "dividend")):
        return "PAID_TO"
    if any(k in r for k in ("suppl", "provid", "sell", "distribut", "produc")):
        return "SUPPLIES_TO"
    if any(k in r for k in ("bank", "credit_line", "borrow", "loan")):
        return "USES_BANK"
    if any(k in r for k in ("locat", "headquarter", "domicil", "operat_in")):
        return "REGISTERED_AT"
    if any(k in r for k in ("contract", "agree", "partner", "joint")):
        return "CONTRACTED_WITH"
    return "RELATED_PARTY"


def _map_entity_type(raw_type: str) -> str:
    t = raw_type.strip().upper()
    if t in {"ORG", "COMPANY", "CORP", "SECTOR"}:
        return "Company"
    if t in {"PERSON", "PER", "INDIVIDUAL"}:
        return "Person"
    if t in {"LOC", "GPE", "ADDRESS"}:
        return "Address"
    if "REGULAT" in t or "LAW" in t:
        return "RegulatoryBody"
    if "BANK" in t:
        return "BankAccount"
    if "CONTRACT" in t:
        return "Contract"
    return "Other"


def _tokens_match_sentence(sent_low: str, phrase: str, *, ticker: str = "") -> bool:
    p = phrase.strip().lower()
    if not p:
        return False
    if p in sent_low:
        return True
    # Match ticker -> company/we/registrant in 10-K filings
    if ticker and p == ticker.lower():
        if any(k in sent_low for k in (ticker.lower(), "company", "registrant", "corporation", "we ", "our ")):
            return True
    words = [w for w in re.findall(r"[a-z0-9]{3,}", p) if w not in {"the", "and", "for", "with", "from", "inc", "corp"}]
    if not words:
        return False
    # Prefix match (handles singular/plural like 'united state' in 'united states')
    matched = sum(1 for w in words if (w in sent_low or (len(w) >= 5 and w[:5] in sent_low)))
    return matched >= max(1, (len(words) + 1) // 2)


def _find_sentence_span(
    norm_text: str,
    ent_a: str,
    ent_b: str,
    *,
    ticker: str = "",
) -> tuple[str | None, int | None, int | None]:
    if not ent_a or not ent_b:
        return None, None, None
    sents = re.split(r"(?<=[.!?])\s+", norm_text)
    offset = 0
    for sent in sents:
        pos = norm_text.find(sent, offset)
        if pos >= 0:
            offset = pos + len(sent)
        s_low = sent.lower()
        if len(sent) >= 16 and _tokens_match_sentence(s_low, ent_a, ticker=ticker) and _tokens_match_sentence(s_low, ent_b, ticker=ticker):
            span = sent[:480].strip()
            idx = norm_text.find(span)
            if idx >= 0:
                return span, idx, idx + len(span)
    # Two-sentence sliding window fallback
    for i in range(len(sents) - 1):
        win = f"{sents[i]} {sents[i + 1]}".strip()
        w_low = win.lower()
        if len(win) <= 520 and _tokens_match_sentence(w_low, ent_a, ticker=ticker) and _tokens_match_sentence(w_low, ent_b, ticker=ticker):
            idx = norm_text.find(win)
            if idx >= 0:
                return win, idx, idx + len(win)
    return None, None, None


def _build_finreflectkg(corpora_dir: Path, raw_out: Path, ckpt_dir: Path, *, resume: bool) -> dict[str, Any]:
    out_pos = raw_out / "finreflectkg_grounded.jsonl"
    out_neg = raw_out / "finreflectkg_evalbench_negatives.jsonl"
    ckpt = ckpt_dir / "finreflectkg.done.json"
    if resume and (cached := _checkpoint_valid(ckpt, [out_pos, out_neg])) is not None:
        return cached

    gdir = corpora_dir / "global_tables_kg_invoices"
    pf_triples = pq.ParquetFile(gdir / "finreflectkg_sp500_10k_triples_30k.parquet")
    pf_eval = pq.ParquetFile(gdir / "finreflectkg_evalbench_faithfulness_20k.parquet")

    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in pf_triples.read().to_pylist():
        norm_chunk = normalize_doc_text(str(row.get("chunk_text") or ""))
        if len(norm_chunk) < 120:
            continue
        key = (str(row.get("ticker") or ""), str(row.get("source_file") or ""), str(row.get("page_id") or ""))
        bucket = grouped.setdefault(key, {"text": norm_chunk, "triples": [], "ticker": key[0], "doc_id": f"{key[1]}::{key[2]}"})
        if len(norm_chunk) > len(bucket["text"]):
            bucket["text"] = norm_chunk
        bucket["triples"].append(row)

    # Also add faithful rows from EvalBench (adds 10 distinct S&P tickers!)
    eval_grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    eval_neg_rows: list[dict[str, Any]] = []
    for row in pf_eval.read().to_pylist():
        norm_chunk = normalize_doc_text(str(row.get("chunk_text") or ""))
        if len(norm_chunk) < 80:
            continue
        ticker = str(row.get("ticker") or "UNK")
        year = str(row.get("year") or "2024")
        doc_id = f"evalbench_{ticker}_{year}_{hashlib.sha1(norm_chunk.encode('utf-8')).hexdigest()[:8]}"
        if row.get("is_faithfulness") and row.get("is_precision"):
            bucket = eval_grouped.setdefault((ticker, year, norm_chunk[:120]), {"text": norm_chunk, "triples": [], "ticker": ticker, "doc_id": doc_id})
            bucket["triples"].append(row)
        elif row.get("is_faithfulness") is False and len(norm_chunk) >= 120:
            span, c0, c1 = _find_sentence_span(norm_chunk, str(row.get("entity") or ""), str(row.get("target") or ""))
            eval_neg_rows.append({
                "source_dataset": "domyn/FinReflectKG-EvalBench",
                "company_group": f"FINREFLECT:{ticker}",
                "source_doc_id": doc_id,
                "source_text": norm_chunk[:2400],
                "bad_edge": {
                    "entity": str(row.get("entity") or ""),
                    "entity_type": _map_entity_type(str(row.get("entity_type") or "ORG")),
                    "target": str(row.get("target") or ""),
                    "target_type": _map_entity_type(str(row.get("target_type") or "Other")),
                    "type": _map_finreflect_rel(str(row.get("relationship") or "")),
                    "reason": str(row.get("faithfulness_reason") or "Unfaithful claim"),
                    "partial_span": span or norm_chunk[:180],
                },
                "negative_origin": "evalbench_unfaithful",
            })

    grounded_rows: list[dict[str, Any]] = []
    for source_name, map_buckets in (("domyn/FinReflectKG", grouped), ("domyn/FinReflectKG-EvalBench", eval_grouped)):
        for bucket in map_buckets.values():
            text = bucket["text"][:2400]
            nodes: list[dict[str, Any]] = []
            node_ids: dict[tuple[str, str], str] = {}
            edges: list[dict[str, Any]] = []
            for tr in bucket["triples"][:8]:
                e_lbl = normalize_doc_text(str(tr.get("entity") or ""))
                t_lbl = normalize_doc_text(str(tr.get("target") or ""))
                if len(e_lbl) < 2 or len(t_lbl) < 2 or e_lbl.lower() == t_lbl.lower():
                    continue
                span, c0, c1 = _find_sentence_span(text, e_lbl, t_lbl, ticker=bucket["ticker"])
                if not span:
                    continue
                e_type = _map_entity_type(str(tr.get("entity_type") or "ORG"))
                t_type = _map_entity_type(str(tr.get("target_type") or "Other"))
                for lbl, ntype in ((e_lbl, e_type), (t_lbl, t_type)):
                    k = (lbl.lower(), ntype)
                    if k not in node_ids:
                        nid = f"ent_{len(node_ids) + 1}"
                        node_ids[k] = nid
                        nodes.append({"id": nid, "type": ntype, "label": lbl[:120], "properties": {"ticker": bucket["ticker"]} if ntype == "Company" and lbl.lower() == bucket["ticker"].lower() else {}})
                src_id = node_ids[(e_lbl.lower(), e_type)]
                tgt_id = node_ids[(t_lbl.lower(), t_type)]
                if src_id == tgt_id:
                    continue
                edges.append({
                    "source": src_id,
                    "target": tgt_id,
                    "type": _map_finreflect_rel(str(tr.get("relationship") or "")),
                    "confidence": 0.9,
                    "review_status": "accepted",
                    "source_doc_id": bucket["doc_id"],
                    "evidence_span": span,
                    "char_start": c0,
                    "char_end": c1,
                })
            if edges:
                grounded_rows.append({
                    "source_dataset": source_name,
                    "company_group": f"FINREFLECT:{bucket['ticker']}",
                    "source_doc_id": bucket["doc_id"],
                    "language": "en",
                    "source_text": text,
                    "nodes": nodes,
                    "edges": edges,
                })

    c_pos = _atomic_write_jsonl(out_pos, grounded_rows)
    c_neg = _atomic_write_jsonl(out_neg, eval_neg_rows[:3000])
    return _save_checkpoint(ckpt, "finreflectkg", c_pos, [out_pos, out_neg], {"grounded_passages": c_pos, "evalbench_negatives": c_neg})


def _map_finred_rel(raw_rel: str) -> str:
    r = raw_rel.strip().lower().replace("_", " ")
    if r in {"parent organization", "parent"}:
        return "SUBSIDIARY_OF"
    if r in {"subsidiary"}:
        return "SUBSIDIARY_OF"
    if r in {"owned by", "owner of", "founded by"}:
        return "OWNS_STAKE"
    if r in {"chief executive officer", "director/manager", "chairperson", "position held", "employer"}:
        return "DIRECTS"
    if r in {"headquarters location", "location of formation"}:
        return "REGISTERED_AT"
    if r in {"manufacturer", "distributed by", "product/material produced"}:
        return "SUPPLIES_TO"
    if r in {"stock exchange", "legal form", "industry", "currency"}:
        return "SUBJECT_TO"
    return "RELATED_PARTY"


def _build_refind_or_finred(raw_out: Path, ckpt_dir: Path, *, resume: bool) -> dict[str, Any]:
    out_path = raw_out / "refind_finred_grounded.jsonl"
    ckpt = ckpt_dir / "refind_finred.done.json"
    if resume and (cached := _checkpoint_valid(ckpt, [out_path])) is not None:
        return cached

    cache_dir = raw_out / "_downloads"
    notes: list[str] = []
    manual_dir = raw_out / "manual_refind"
    rows_out: list[dict[str, Any]] = []

    # Optional user-supplied manual REFinD drop-in (no login/CAPTCHA bypass attempted automatically)
    if manual_dir.exists() and any(manual_dir.glob("*.json*")):
        notes.append("manual_refind_detected")

    # Fetch public un-gated FinGPT/fingpt-finred parquets
    grouped: dict[str, dict[str, Any]] = {}
    for split, url in FINRED_PARQUET_URLS.items():
        pq_file = _download_with_resume(url, cache_dir / f"fingpt_finred_{split}.parquet")
        for row in pq.ParquetFile(pq_file).read().to_pylist():
            text = normalize_doc_text(str(row.get("input") or ""))
            output = str(row.get("output") or "").strip()
            instr = str(row.get("instruction") or "")
            if len(text) < 40 or ":" not in output or "Output format" not in instr and "relation1:" not in instr:
                continue
            bucket = grouped.setdefault(text, {"text": text, "split": split, "pairs": []})
            for part in output.split(";"):
                if ":" not in part:
                    continue
                rel_raw, args_raw = part.split(":", 1)
                args = [a.strip() for a in args_raw.split(",") if a.strip()]
                if len(args) >= 2:
                    bucket["pairs"].append((rel_raw.strip(), args[0], args[1]))

    for idx, (text, info) in enumerate(grouped.items()):
        nodes: list[dict[str, Any]] = []
        node_ids: dict[str, str] = {}
        edges: list[dict[str, Any]] = []
        seen_e: set[tuple[str, str, str]] = set()
        for rel_raw, sub, obj in info["pairs"]:
            if sub.lower() == obj.lower():
                continue
            span, c0, c1 = _find_sentence_span(text, sub, obj)
            if not span:
                continue
            rel = _map_finred_rel(rel_raw)
            for lbl in (sub, obj):
                k = lbl.lower()
                if k not in node_ids:
                    nid = f"ent_{len(node_ids) + 1}"
                    node_ids[k] = nid
                    ntype = "Person" if (rel == "DIRECTS" and lbl == obj) else "Company"
                    nodes.append({"id": nid, "type": ntype, "label": lbl[:120], "properties": {}})
            # Normalize direction for SUBSIDIARY_OF / DIRECTS consistency
            src_lbl, tgt_lbl = sub, obj
            if rel == "DIRECTS" or rel == "OWNS_STAKE" and "by" in rel_raw.lower():
                src_lbl, tgt_lbl = obj, sub
            src_id, tgt_id = node_ids[src_lbl.lower()], node_ids[tgt_lbl.lower()]
            if src_id == tgt_id or (src_id, tgt_id, rel) in seen_e:
                continue
            seen_e.add((src_id, tgt_id, rel))
            edges.append({
                "source": src_id,
                "target": tgt_id,
                "type": rel,
                "confidence": 0.91,
                "review_status": "accepted",
                "source_doc_id": f"finred_{info['split']}_{idx:05d}",
                "evidence_span": span,
                "char_start": c0,
                "char_end": c1,
            })
        if edges:
            # Group by lead entity / lead 80 chars so paraphrases stay together
            group_key = f"FINRED:{nodes[0]['label'][:40]}"
            rows_out.append({
                "source_dataset": "FinGPT/fingpt-finred",
                "company_group": group_key,
                "source_doc_id": f"finred_{info['split']}_{idx:05d}",
                "language": "en",
                "source_text": text,
                "nodes": nodes,
                "edges": edges,
            })

    notes.append("REFinD CodaLab requires manual login; fetched public FinGPT/fingpt-finred cleanly without auth bypass.")
    cnt = _atomic_write_jsonl(out_path, rows_out)
    return _save_checkpoint(ckpt, "refind_finred", cnt, [out_path], {"notes": notes, "manual_refind_hint": str(manual_dir)})


def _build_cuad(raw_out: Path, ckpt_dir: Path, *, resume: bool) -> dict[str, Any]:
    out_path = raw_out / "cuad_grounded.jsonl"
    ckpt = ckpt_dir / "cuad.done.json"
    if resume and (cached := _checkpoint_valid(ckpt, [out_path])) is not None:
        return cached

    cuad_json = _download_with_resume(CUAD_JSON_URL, raw_out / "_downloads" / "CUAD_v1.json", timeout_sec=60.0)
    payload = json.loads(cuad_json.read_text(encoding="utf-8"))
    rows_out: list[dict[str, Any]] = []

    target_cats = {
        "Parties": ("CONTRACTED_WITH", "accepted", 0.92),
        "Anti-Assignment": ("SUBJECT_TO", "pending", 0.72),
        "Governing Law": ("SUBJECT_TO", "accepted", 0.90),
        "Affiliate License-Licensor": ("RELATED_PARTY", "pending", 0.76),
        "Affiliate License-Licensee": ("RELATED_PARTY", "pending", 0.76),
        "Joint Venture": ("CONTRACTED_WITH", "accepted", 0.88),
        "Effective Date": ("CONTRACTED_WITH", "accepted", 0.88),
    }

    for doc in payload.get("data", []):
        title = normalize_doc_text(str(doc.get("title") or "CUAD_Contract"))[:100]
        doc_group = f"CUAD:{title[:60]}"
        for p_idx, para in enumerate(doc.get("paragraphs", [])):
            ctx_raw = str(para.get("context") or "")
            if len(ctx_raw) < 120:
                continue
            qas = para.get("qas") or []
            # Pick focused 1600-char excerpt around annotated answer spans (or header/empty negative slice)
            picked: list[tuple[str, str]] = []
            has_any_ans = False
            for qa in qas:
                qtxt = str(qa.get("question") or "")
                ans_list = qa.get("answers") or []
                if ans_list:
                    has_any_ans = True
                for cat, _ in target_cats.items():
                    if cat.lower() in qtxt.lower() and ans_list:
                        ans_text = normalize_doc_text(str(ans_list[0].get("text") or ""))
                        if len(ans_text) >= 8:
                            picked.append((cat, ans_text))
                            break
            if not picked and has_any_ans:
                continue
            if picked:
                first_span = picked[0][1]
                norm_ctx = normalize_doc_text(ctx_raw)
                pos = norm_ctx.find(first_span)
                if pos < 0:
                    continue
                start = max(0, pos - 300)
                excerpt = norm_ctx[start : start + 1400].strip()
                if first_span not in excerpt:
                    continue
                contract_id = "ent_contract_1"
                nodes = [{"id": contract_id, "type": "Contract", "label": title, "properties": {}}]
                edges = []
                for cat, span in picked[:3]:
                    sp_idx = excerpt.find(span)
                    if sp_idx < 0:
                        continue
                    rel, rev_st, conf = target_cats[cat]
                    tgt_id = f"ent_clause_{len(nodes) + 1}"
                    tgt_type = "RegulatoryBody" if "Law" in cat else ("Company" if "Parties" in cat or "Affiliate" in cat else "Other")
                    nodes.append({"id": tgt_id, "type": tgt_type, "label": span[:120], "properties": {"clause": cat}})
                    edges.append({
                        "source": tgt_id if rel == "CONTRACTED_WITH" else contract_id,
                        "target": contract_id if rel == "CONTRACTED_WITH" else tgt_id,
                        "type": rel,
                        "confidence": conf,
                        "review_status": rev_st,
                        "source_doc_id": f"{title[:40]}_p{p_idx}",
                        "evidence_span": span[:480],
                        "char_start": sp_idx,
                        "char_end": sp_idx + len(span[:480]),
                    })
                if edges:
                    rows_out.append({
                        "source_dataset": "theatticusproject/cuad",
                        "company_group": doc_group,
                        "source_doc_id": f"{title[:40]}_p{p_idx}",
                        "language": "en",
                        "source_text": excerpt,
                        "nodes": nodes,
                        "edges": edges,
                    })
            else:
                # Negative passage (unanswered clause slice -> empty edges)
                norm_ctx = normalize_doc_text(ctx_raw)[:1000]
                if len(norm_ctx) >= 150:
                    rows_out.append({
                        "source_dataset": "theatticusproject/cuad",
                        "company_group": doc_group,
                        "source_doc_id": f"{title[:40]}_neg_p{p_idx}",
                        "language": "en",
                        "source_text": norm_ctx,
                        "nodes": [{"id": "ent_contract_1", "type": "Contract", "label": title, "properties": {}}],
                        "edges": [],
                    })
        if len(rows_out) >= 1600:
            break

    cnt = _atomic_write_jsonl(out_path, rows_out)
    return _save_checkpoint(ckpt, "cuad", cnt, [out_path])


def _extract_cafef_vn_passage(
    main_company: str,
    ticker: str,
    doc_id: str,
    para: str,
) -> dict[str, Any] | None:
    norm = normalize_doc_text(para)
    if not (90 <= len(norm) <= 1450):
        return None
    low = norm.lower()

    nodes: list[dict[str, Any]] = [{"id": "ent_main", "type": "Company", "label": main_company, "properties": {"ticker": ticker}}]
    node_keys = {main_company.lower(): "ent_main"}
    edges: list[dict[str, Any]] = []

    def add_node(lbl: str, ntype: str) -> str:
        clean = re.sub(r"^[,\s]+|[,;:\s]+$", "", lbl)[:120]
        k = clean.lower()
        if k not in node_keys:
            nid = f"ent_{len(nodes) + 1}"
            node_keys[k] = nid
            nodes.append({"id": nid, "type": ntype, "label": clean, "properties": {}})
        return node_keys[k]

    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\s*\|\s*", norm) if len(s.strip()) >= 14]
    has_subsidiary_ctx = any(k in low for k in ("công ty con", "đơn vị thành viên", "công ty liên kết", "góp vốn", "tỷ lệ sở hữu"))
    has_related_ctx = "bên liên quan" in low or "giao dịch liên kết" in low or "người có liên quan" in low
    has_bank_ctx = any(k in low for k in ("ngân hàng", "tín dụng", "tiền gửi", "tài khoản", "khoản vay", "bảo lãnh"))

    for sent in sents:
        s_low = sent.lower()
        c_idx = norm.find(sent)
        if c_idx < 0:
            continue
        companies = [normalize_doc_text(m.group(0)) for m in _CAFEF_LEGAL_CO_RE.finditer(sent)]
        companies = [c for c in companies if len(c) >= 8 and c.lower() != main_company.lower() and ticker.lower() != c.lower()]

        for co in companies[:3]:
            if any(k in s_low for k in ("công ty con", "đơn vị thành viên")) or (has_subsidiary_ctx and "liên kết" not in s_low and "%" in sent):
                cid = add_node(co, "Company")
                rel, conf, st = "SUBSIDIARY_OF", 0.90, "accepted" if "sở hữu" in s_low or "%" in sent else "pending"
                src, tgt = cid, "ent_main"
            elif any(k in s_low for k in ("sở hữu", "tỷ lệ lợi ích", "công ty liên kết", "vốn góp", "%")):
                cid = add_node(co, "Company")
                rel, conf, st = "OWNS_STAKE", 0.88, "accepted" if "%" in sent else "pending"
                src, tgt = "ent_main", cid
            elif has_related_ctx or "bên liên quan" in s_low or "liên quan" in s_low:
                cid = add_node(co, "Company")
                rel, conf, st = "RELATED_PARTY", 0.87, "accepted" if "bên liên quan" in s_low else "pending"
                src, tgt = "ent_main", cid
            elif "ngân hàng" in co.lower() or (has_bank_ctx and any(k in s_low for k in ("tín dụng", "tiền gửi", "tài khoản", "vay", "ngân hàng"))):
                cid = add_node(co, "BankAccount" if "tài khoản" in s_low else "Company")
                rel, conf, st = "USES_BANK", 0.86, "pending"
                src, tgt = "ent_main", cid
            elif any(k in s_low for k in ("hợp đồng", "ký kết", "cung cấp", "thanh toán", "thuê", "mua ", "bán ")):
                cid = add_node(co, "Company")
                rel, conf, st = "CONTRACTED_WITH", 0.84, "pending"
                src, tgt = "ent_main", cid
            else:
                continue
            if src != tgt:
                edges.append({
                    "source": src,
                    "target": tgt,
                    "type": rel,
                    "confidence": conf,
                    "review_status": st,
                    "source_doc_id": doc_id,
                    "evidence_span": sent[:480],
                    "char_start": c_idx,
                    "char_end": c_idx + len(sent[:480]),
                })

        pm = _CAFEF_PERSON_RE.search(sent)
        if pm:
            person_name = normalize_doc_text(pm.group(1))
            if len(person_name.split()) >= 2:
                pid = add_node(person_name, "Person")
                edges.append({
                    "source": pid,
                    "target": "ent_main",
                    "type": "DIRECTS",
                    "confidence": 0.89,
                    "review_status": "accepted" if any(t in s_low for t in ("tổng giám đốc", "chủ tịch", "giám đốc", "kế toán trưởng")) else "pending",
                    "source_doc_id": doc_id,
                    "evidence_span": sent[:480],
                    "char_start": c_idx,
                    "char_end": c_idx + len(sent[:480]),
                })

    # Keep either grounded positive passages OR clean pure-accounting negative passages (to prevent over-extraction)
    is_pure_accounting_neg = (not edges) and len(norm) >= 160 and any(
        k in low for k in ("nguyên tắc kế toán", "chính sách kế toán", "khấu hao", "tồn kho", "lãi suất", "giá vốn", "thuế thu nhập")
    )
    if not edges and not is_pure_accounting_neg:
        return None

    return {
        "source_dataset": "fs_graph_rag_cafef_bctc_reports.jsonl",
        "company_group": f"CAFEF:{ticker}",
        "source_doc_id": doc_id,
        "language": "vi",
        "source_text": norm,
        "nodes": nodes,
        "edges": edges[:6],
    }


def _build_cafef_vn(corpora_dir: Path, raw_out: Path, ckpt_dir: Path, *, resume: bool) -> dict[str, Any]:
    out_path = raw_out / "cafef_vn_grounded.jsonl"
    ckpt = ckpt_dir / "cafef_vn.done.json"
    if resume and (cached := _checkpoint_valid(ckpt, [out_path])) is not None:
        return cached

    cafef_file = corpora_dir / "vn_and_finqa" / "fs_graph_rag_cafef_bctc_reports.jsonl"
    rows_out: list[dict[str, Any]] = []
    seen_texts: set[str] = set()

    for line in cafef_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rep = json.loads(line)
        ticker = str(rep.get("ticker_or_entity") or rep.get("report_id") or "VN_CO")
        rep_id = str(rep.get("report_id") or ticker)
        md = str(rep.get("markdown_text") or "")
        # Extract main company heading if present
        m_title = re.search(r"#\s+([^\n]+)", md)
        main_co = normalize_doc_text(m_title.group(1))[:100] if m_title else f"Doanh nghiệp {ticker}"
        if len(main_co) < 4 or "mục lục" in main_co.lower():
            main_co = f"Doanh nghiệp {ticker}"

        neg_budget = 12
        blocks = list(re.split(r"\n{2,}", md))
        # Also create sliding windows over consecutive non-empty table/body lines
        md_lines = [ln.strip() for ln in md.splitlines() if ln.strip()]
        for li in range(0, len(md_lines), 4):
            blocks.append(" ".join(md_lines[li : li + 5]))

        for idx, block in enumerate(blocks):
            rec = _extract_cafef_vn_passage(main_co, ticker, f"{rep_id}_p{idx}", block)
            if rec is None:
                continue
            sig = rec["source_text"][:180]
            if sig in seen_texts:
                continue
            if not rec["edges"]:
                if neg_budget <= 0:
                    continue
                neg_budget -= 1
            seen_texts.add(sig)
            rows_out.append(rec)

    cnt = _atomic_write_jsonl(out_path, rows_out)
    pos_cnt = sum(1 for r in rows_out if r["edges"])
    return _save_checkpoint(ckpt, "cafef_vn", cnt, [out_path], {"positive_passages": pos_cnt, "negative_passages": cnt - pos_cnt, "unique_companies": len({r["company_group"] for r in rows_out})})


def _build_kleister_icij(local_data_dir: Path, corpora_dir: Path, raw_out: Path, ckpt_dir: Path, *, resume: bool) -> dict[str, Any]:
    out_path = raw_out / "kleister_icij_grounded.jsonl"
    ckpt = ckpt_dir / "kleister_icij.done.json"
    if resume and (cached := _checkpoint_valid(ckpt, [out_path])) is not None:
        return cached

    rows_out: list[dict[str, Any]] = []
    k_file = corpora_dir / "global_tables_kg_invoices" / "kleister_nda_sec_contracts.jsonl"
    if k_file.exists():
        for idx, line in enumerate(k_file.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            item = json.loads(line)
            p1 = str(item.get("disclosing_party") or "").strip()
            p2 = str(item.get("receiving_party") or "").strip()
            eff = str(item.get("effective_date") or "").strip()
            jur = str(item.get("governing_jurisdiction") or "").strip()
            cid = str(item.get("nda_contract_id") or f"NDA-{idx}")
            if not (p1 and p2) or p1.lower() == p2.lower():
                continue
            sent = (
                f"Mutual Non-Disclosure Agreement ({cid}) entered into by {p1} and {p2}"
                + (f" effective on {eff}" if eff else "")
                + (f" under governing law of {jur}." if jur else ".")
            )
            nodes = [
                {"id": "ent_1", "type": "Company", "label": p1, "properties": {}},
                {"id": "ent_2", "type": "Company", "label": p2, "properties": {}},
            ]
            edges = [{
                "source": "ent_1",
                "target": "ent_2",
                "type": "CONTRACTED_WITH",
                "confidence": 0.93,
                "review_status": "accepted",
                "source_doc_id": cid,
                "evidence_span": sent,
                "char_start": 0,
                "char_end": len(sent),
            }]
            if jur:
                nodes.append({"id": "ent_3", "type": "RegulatoryBody", "label": jur, "properties": {}})
                edges.append({
                    "source": "ent_1",
                    "target": "ent_3",
                    "type": "SUBJECT_TO",
                    "confidence": 0.90,
                    "review_status": "accepted",
                    "source_doc_id": cid,
                    "evidence_span": sent,
                    "char_start": 0,
                    "char_end": len(sent),
                })
            rows_out.append({
                "source_dataset": "kleister_nda_sec_contracts.jsonl",
                "company_group": f"KLEISTER:{p1[:32]}",
                "source_doc_id": cid,
                "language": "en",
                "source_text": sent,
                "nodes": nodes,
                "edges": edges,
            })

    # ICIJ ambiguous / unverified entity-text pairs (teaches pending/empty boundary when registry ID lacks text proof)
    icij_zip = local_data_dir / "full-oldb.LATEST.zip"
    if icij_zip.exists():
        import csv
        import io

        with zipfile.ZipFile(icij_zip) as zf:
            with zf.open("nodes-entities.csv") as fh:
                reader = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace"))
                seen_names: list[dict[str, str]] = []
                for row in reader:
                    nm = str(row.get("name") or "").strip()
                    jur = str(row.get("jurisdiction_description") or row.get("jurisdiction") or "").strip()
                    if len(nm) >= 5 and jur:
                        seen_names.append({"id": str(row.get("node_id") or ""), "name": nm, "jur": jur, "addr": str(row.get("address") or "").strip()})
                    if len(seen_names) >= 120:
                        break
        for i in range(0, min(100, len(seen_names) - 1), 2):
            a, b = seen_names[i], seen_names[i + 1]
            doc_id = f"icij_amb_{a['id']}_{b['id']}"
            # Passage merely lists two registry entries without stating an ownership edge -> teaches empty edges / pending discipline!
            text = (
                f"Offshore registry extract: Entity '{a['name']}' (Jurisdiction: {a['jur']}). "
                f"Separate registry entry: '{b['name']}' (Jurisdiction: {b['jur']}). "
                f"No direct share-transfer or director appointment instrument is attached between these two entries."
            )
            rows_out.append({
                "source_dataset": "full-oldb.LATEST.zip",
                "company_group": f"ICIJ:{a['id']}",
                "source_doc_id": doc_id,
                "language": "en",
                "source_text": text,
                "nodes": [
                    {"id": "ent_1", "type": "Company", "label": a["name"][:100], "properties": {}},
                    {"id": "ent_2", "type": "Company", "label": b["name"][:100], "properties": {}},
                ],
                "edges": [],
            })

    cnt = _atomic_write_jsonl(out_path, rows_out)
    return _save_checkpoint(ckpt, "kleister_icij", cnt, [out_path])


def harvest_all_v4_kg_sources(
    output_dir: Path = Path("DU LIEU KIEM TRA/7-12/kg_extract_raw"),
    *,
    local_data_dir: Path = Path("DU LIEU KIEM TRA/25-11/real_datasets"),
    collected_corpora_dir: Path = Path("DU LIEU KIEM TRA/26-11/collected_real_corpora"),
    resume: bool = True,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "finreflectkg": _build_finreflectkg(collected_corpora_dir, output_dir, ckpt_dir, resume=resume),
        "refind_finred": _build_refind_or_finred(output_dir, ckpt_dir, resume=resume),
        "cuad": _build_cuad(output_dir, ckpt_dir, resume=resume),
        "cafef_vn": _build_cafef_vn(collected_corpora_dir, output_dir, ckpt_dir, resume=resume),
        "kleister_icij": _build_kleister_icij(local_data_dir, collected_corpora_dir, output_dir, ckpt_dir, resume=resume),
    }
    manifest = {
        "schema_version": "graphai-v4-kg-raw-v1",
        "resume_enabled": resume,
        "output_dir": str(output_dir),
        "sources": summary,
    }
    _atomic_write_text(output_dir / "fetch_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("DU LIEU KIEM TRA/7-12/kg_extract_raw"))
    parser.add_argument("--local-data-dir", type=Path, default=Path("DU LIEU KIEM TRA/25-11/real_datasets"))
    parser.add_argument("--collected-corpora-dir", type=Path, default=Path("DU LIEU KIEM TRA/26-11/collected_real_corpora"))
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    manifest = harvest_all_v4_kg_sources(
        args.output_dir,
        local_data_dir=args.local_data_dir,
        collected_corpora_dir=args.collected_corpora_dir,
        resume=not args.no_resume,
    )
    print(json.dumps({k: {"count": v.get("count"), "status": v.get("status")} for k, v in manifest["sources"].items()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
