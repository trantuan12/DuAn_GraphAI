"""Calibrated Hybrid Graph-Tabular Risk Ensemble scorer (LightGBM + XGBoost + FinHRM-GNN v2).

Scores both Company and Invoice entities inside an EvidenceContext using
zero-leakage graph/financial features (`risk_features.py`), safe native
non-pickle model serialization (`.txt` / `.json`), Platt calibration, and
native LightGBM TreeSHAP feature attribution in Vietnamese.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from .models import EvidenceContext
from .risk_features import (
    FEATURE_NAMES,
    LABEL_TO_IDX,
    _strip_forbidden_props,
    extract_subgraph_node_features,
    feature_label_vi,
)

DEFAULT_RISK_ENSEMBLE_DIR: Path = (
    Path(__file__).resolve().parent
    / "train_model"
    / "result"
    / "risk_ensemble"
)

_ENSEMBLE_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


def clear_risk_ensemble_cache() -> None:
    """Clear cached LightGBM/XGBoost ensemble models from memory."""
    _ENSEMBLE_CACHE.clear()


def _resolve_model_dir(model_dir: Path | str | None = None) -> Path:
    if model_dir is not None:
        return Path(model_dir)
    env_override = os.getenv("GRAPHAI_RISK_ENSEMBLE_DIR", "").strip()
    return Path(env_override) if env_override else DEFAULT_RISK_ENSEMBLE_DIR


def _safe_logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    clipped = np.clip(p, eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def load_cached_risk_ensemble(model_dir: Path | str | None = None) -> dict[str, Any] | None:
    """Load non-pickle LightGBM + XGBoost + ensemble metadata bundle safely."""
    resolved_dir = _resolve_model_dir(model_dir)
    meta_path = resolved_dir / "ensemble_meta.json"
    if not meta_path.is_file():
        return None

    mtime_ns = meta_path.stat().st_mtime_ns
    cache_key = (str(resolved_dir.resolve()), mtime_ns)
    cached = _ENSEMBLE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        import lightgbm as lgb
        import xgboost as xgb
    except ImportError:
        return None

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    comp_meta = meta.get("company_model") or {}
    inv_meta = meta.get("invoice_model") or {}

    comp_lgb_path = resolved_dir / str(comp_meta.get("lgbm_file") or "lgbm_company.txt")
    comp_xgb_path = resolved_dir / str(comp_meta.get("xgb_file") or "xgb_company.json")
    inv_lgb_path = resolved_dir / str(inv_meta.get("lgbm_file") or "lgbm_invoice.txt")
    inv_xgb_path = resolved_dir / str(inv_meta.get("xgb_file") or "xgb_invoice.json")

    if not comp_lgb_path.is_file() or not comp_xgb_path.is_file():
        return None

    comp_lgb = lgb.Booster(model_file=str(comp_lgb_path))
    comp_xgb = xgb.Booster()
    comp_xgb.load_model(str(comp_xgb_path))

    inv_lgb = lgb.Booster(model_file=str(inv_lgb_path)) if inv_lgb_path.is_file() else None
    inv_xgb = None
    if inv_xgb_path.is_file():
        inv_xgb = xgb.Booster()
        inv_xgb.load_model(str(inv_xgb_path))

    bundle = {
        "meta": meta,
        "xgb": xgb,
        "comp_lgb": comp_lgb,
        "comp_xgb": comp_xgb,
        "inv_lgb": inv_lgb,
        "inv_xgb": inv_xgb,
    }
    _ENSEMBLE_CACHE[cache_key] = bundle
    return bundle


def _build_model_matrix(
    X_base: np.ndarray,
    indices: list[int],
    gbdt_feature_names: list[str],
    gnn_probs_full: np.ndarray | None,
    gnn_ranks_full: np.ndarray | None,
) -> np.ndarray:
    name_to_idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
    rows = len(indices)
    cols = len(gbdt_feature_names)
    mat = np.zeros((rows, cols), dtype=np.float32)
    idx_arr = np.asarray(indices, dtype=np.int64)
    for col_j, fname in enumerate(gbdt_feature_names):
        if fname in name_to_idx:
            mat[:, col_j] = X_base[idx_arr, name_to_idx[fname]]
        elif fname == "gnn_prob" and gnn_probs_full is not None:
            mat[:, col_j] = gnn_probs_full[idx_arr]
        elif fname == "gnn_rank_pct" and gnn_ranks_full is not None:
            mat[:, col_j] = gnn_ranks_full[idx_arr]
    return mat


def _rank_percentiles_simple(vals: np.ndarray) -> np.ndarray:
    n = len(vals)
    if n <= 1:
        return np.zeros((n,), dtype=np.float32)
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty((n,), dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    return (ranks / float(n - 1)).astype(np.float32)


def _blend_and_calibrate(
    p_lgb: np.ndarray,
    p_xgb: np.ndarray,
    p_gnn: np.ndarray | None,
    head_meta: dict[str, Any],
) -> np.ndarray:
    weights = head_meta.get("blend_weights") or {}
    w_lgb = float(weights.get("lgb", 0.5))
    w_xgb = float(weights.get("xgb", 0.5))
    w_gnn = float(weights.get("gnn", 0.0)) if p_gnn is not None else 0.0
    tot_w = w_lgb + w_xgb + w_gnn
    if tot_w <= 0.0:
        w_lgb, w_xgb, w_gnn = 0.5, 0.5, 0.0
        tot_w = 1.0
    w_lgb /= tot_w
    w_xgb /= tot_w
    w_gnn /= tot_w

    blended_logit = w_lgb * _safe_logit(p_lgb) + w_xgb * _safe_logit(p_xgb)
    if p_gnn is not None and w_gnn > 0.0:
        blended_logit = blended_logit + w_gnn * _safe_logit(p_gnn)

    platt = head_meta.get("platt_calibration") or {}
    coef = float(platt.get("coef", 1.0))
    intercept = float(platt.get("intercept", 0.0))
    return _sigmoid(coef * blended_logit + intercept).astype(np.float32)


def _unavailable_payload(latency_ms: float = 0.0) -> dict[str, Any]:
    return {
        "model_status": "unavailable",
        "scorer_name": "Hybrid_GraphTabular_RiskEnsemble",
        "company_scores": {},
        "invoice_scores": {},
        "node_scores": {},
        "max_risk_score": 0.0,
        "max_company_risk": 0.0,
        "max_invoice_risk": 0.0,
        "component_breakdown": {
            "lightgbm": 0.0,
            "xgboost": 0.0,
            "finhrm_gnn": 0.0,
            "weights": {},
        },
        "top_risk_factors": [],
        "latency_ms": round(float(latency_ms), 3),
    }


def score_evidence_context_risk_ensemble(
    context: EvidenceContext | dict[str, Any],
    finding: dict[str, Any] | None = None,
    *,
    gnn_result: dict[str, Any] | None = None,
    model_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Score Companies and Invoices using the calibrated LightGBM + XGBoost + FinHRM-GNN ensemble."""
    t0 = time.perf_counter()
    bundle = load_cached_risk_ensemble(model_dir=model_dir)
    if bundle is None:
        return _unavailable_payload((time.perf_counter() - t0) * 1000.0)

    ctx = context if isinstance(context, EvidenceContext) else EvidenceContext.model_validate(context)
    if not ctx.nodes:
        out = _unavailable_payload((time.perf_counter() - t0) * 1000.0)
        out["model_status"] = "loaded"
        return out

    X_base, feat_meta = extract_subgraph_node_features(ctx, finding=finding)
    node_ids: list[str] = feat_meta["node_ids"]
    safe_props: list[dict[str, Any]] = feat_meta["safe_node_props"]
    company_indices: list[int] = feat_meta["company_indices"]
    invoice_indices: list[int] = feat_meta["invoice_indices"]
    v_cnt = len(node_ids)

    # Resolve optional FinHRM-GNN v2 node scores (0..1) if loaded
    gnn_probs_full: np.ndarray | None = None
    gnn_ranks_full: np.ndarray | None = None
    if gnn_result is None:
        try:
            from .gnn_hrm import score_evidence_context_gnn

            gnn_result = score_evidence_context_gnn(ctx, finding=finding)
        except Exception:
            gnn_result = None

    if isinstance(gnn_result, dict) and gnn_result.get("model_status") == "loaded":
        gnn_node_map = gnn_result.get("node_scores") or {}
        if gnn_node_map:
            gnn_probs_full = np.array(
                [max(0.0, min(1.0, float(gnn_node_map.get(nid, 0.0)) / 100.0)) for nid in node_ids],
                dtype=np.float32,
            )
            gnn_ranks_full = _rank_percentiles_simple(gnn_probs_full)

    meta = bundle["meta"]
    xgb = bundle["xgb"]
    node_scores: dict[str, float] = {nid: round(float(gnn_probs_full[i] * 100.0), 2) if gnn_probs_full is not None else 0.0 for i, nid in enumerate(node_ids)}
    company_scores: dict[str, float] = {}
    invoice_scores: dict[str, float] = {}

    best_entity_lgb = 0.0
    best_entity_xgb = 0.0
    best_entity_gnn = 0.0
    best_overall_prob = -1.0
    top_risk_factors: list[dict[str, Any]] = []

    def _run_head(
        head_key: str,
        indices: list[int],
        lgb_booster: Any,
        xgb_booster: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray] | None:
        if not indices or lgb_booster is None or xgb_booster is None:
            return None
        hmeta = meta.get(head_key) or {}
        fnames = list(hmeta.get("gbdt_feature_names") or FEATURE_NAMES)
        mat = _build_model_matrix(X_base, indices, fnames, gnn_probs_full, gnn_ranks_full)
        p_lgb = np.asarray(lgb_booster.predict(mat), dtype=np.float32).reshape(-1)
        p_xgb = np.asarray(xgb_booster.predict(xgb.DMatrix(mat)), dtype=np.float32).reshape(-1)
        p_gnn_sub = gnn_probs_full[np.asarray(indices, dtype=np.int64)] if gnn_probs_full is not None else None
        p_ens = _blend_and_calibrate(p_lgb, p_xgb, p_gnn_sub, hmeta)
        return p_ens, p_lgb, p_xgb, fnames, mat

    def _extract_shap_factors(
        booster: Any,
        mat: np.ndarray,
        row_pos: int,
        fnames: list[str],
        entity_nid: str,
    ) -> list[dict[str, Any]]:
        factors: list[dict[str, Any]] = []
        try:
            shap_row = np.asarray(
                booster.predict(mat[row_pos : row_pos + 1], pred_contrib=True),
                dtype=np.float64,
            )[0, :-1]
            for f_j in np.argsort(-np.abs(shap_row)):
                fname = fnames[int(f_j)]
                if fname.startswith("lbl_") or fname in {"gnn_prob", "gnn_rank_pct"}:
                    continue
                contrib = float(shap_row[int(f_j)])
                if abs(contrib) < 1e-4:
                    continue
                factors.append(
                    {
                        "feature": fname,
                        "label_vi": feature_label_vi(fname),
                        "shap_contribution": round(contrib, 4),
                        "direction": "Tăng rủi ro" if contrib > 0 else "Giảm rủi ro",
                        "value": round(float(mat[row_pos, int(f_j)]), 4),
                        "entity_id": entity_nid,
                    }
                )
                if len(factors) >= 5:
                    break
        except Exception:
            pass
        return factors

    company_risk_factors: list[dict[str, Any]] = []
    invoice_risk_factors: list[dict[str, Any]] = []
    comp_weights = (meta.get("company_model") or {}).get("blend_weights") or {}
    inv_weights = (meta.get("invoice_model") or {}).get("blend_weights") or {}
    dominant_head = "company"

    # 1. Score Companies
    comp_out = _run_head("company_model", company_indices, bundle["comp_lgb"], bundle["comp_xgb"])
    if comp_out is not None:
        c_ens, c_lgb, c_xgb, c_fnames, c_mat = comp_out
        top_c_pos = int(np.argmax(c_ens))
        for local_k, v_i in enumerate(company_indices):
            sc = round(float(c_ens[local_k] * 100.0), 2)
            nid = node_ids[v_i]
            node_scores[nid] = sc
            sprops = safe_props[v_i]
            tax_key = str(sprops.get("tax_id") or "")
            if not tax_key and nid.startswith("Company:"):
                tax_key = nid.split(":", 1)[1]
            tax_key = tax_key or nid
            company_scores[tax_key] = max(company_scores.get(tax_key, 0.0), sc)

        if float(c_ens[top_c_pos]) > best_overall_prob:
            best_overall_prob = float(c_ens[top_c_pos])
            dominant_head = "company"
            best_entity_lgb = round(float(c_lgb[top_c_pos] * 100.0), 2)
            best_entity_xgb = round(float(c_xgb[top_c_pos] * 100.0), 2)
            if gnn_probs_full is not None:
                best_entity_gnn = round(float(gnn_probs_full[company_indices[top_c_pos]] * 100.0), 2)

        company_risk_factors = _extract_shap_factors(
            bundle["comp_lgb"],
            c_mat,
            top_c_pos,
            c_fnames,
            node_ids[company_indices[top_c_pos]],
        )

    # 2. Score Invoices
    inv_out = _run_head("invoice_model", invoice_indices, bundle["inv_lgb"], bundle["inv_xgb"])
    if inv_out is not None:
        i_ens, i_lgb, i_xgb, i_fnames, i_mat = inv_out
        top_i_pos = int(np.argmax(i_ens))
        for local_k, v_i in enumerate(invoice_indices):
            sc = round(float(i_ens[local_k] * 100.0), 2)
            nid = node_ids[v_i]
            node_scores[nid] = sc
            sprops = safe_props[v_i]
            inv_key = str(sprops.get("invoice_key") or sprops.get("invoice_number") or "")
            if not inv_key and nid.startswith("Invoice:"):
                inv_key = nid.split(":", 1)[1]
            inv_key = inv_key or nid
            invoice_scores[inv_key] = max(invoice_scores.get(inv_key, 0.0), sc)

        if float(i_ens[top_i_pos]) > best_overall_prob:
            best_overall_prob = float(i_ens[top_i_pos])
            dominant_head = "invoice"
            best_entity_lgb = round(float(i_lgb[top_i_pos] * 100.0), 2)
            best_entity_xgb = round(float(i_xgb[top_i_pos] * 100.0), 2)
            # Only report GNN component score when the dominant head actually blends GNN
            inv_w_gnn = float(inv_weights.get("gnn", 0.0))
            if gnn_probs_full is not None and inv_w_gnn > 0.0:
                best_entity_gnn = round(float(gnn_probs_full[invoice_indices[top_i_pos]] * 100.0), 2)
            else:
                best_entity_gnn = 0.0

        invoice_risk_factors = _extract_shap_factors(
            bundle["inv_lgb"],
            i_mat,
            top_i_pos,
            i_fnames,
            node_ids[invoice_indices[top_i_pos]],
        )

    max_company_risk = round(max(company_scores.values(), default=0.0), 2)
    max_invoice_risk = round(max(invoice_scores.values(), default=0.0), 2)
    if company_scores or invoice_scores:
        max_risk_score = round(max(max_company_risk, max_invoice_risk), 2)
    else:
        max_risk_score = round(max(node_scores.values(), default=0.0), 2)

    if invoice_scores and max_invoice_risk > max_company_risk:
        dominant_head = "invoice"
    dom_weights_raw = inv_weights if dominant_head == "invoice" else comp_weights
    finhrm_gnn_weight = round(float(dom_weights_raw.get("gnn", 0.0)), 4)
    finhrm_gnn_applied = bool(finhrm_gnn_weight > 0.0 and gnn_probs_full is not None)
    if not finhrm_gnn_applied:
        best_entity_gnn = 0.0

    if dominant_head == "invoice":
        top_risk_factors = invoice_risk_factors or company_risk_factors
    else:
        top_risk_factors = company_risk_factors or invoice_risk_factors

    return {
        "model_status": "loaded",
        "scorer_name": "Hybrid_GraphTabular_RiskEnsemble",
        "company_scores": company_scores,
        "invoice_scores": invoice_scores,
        "node_scores": node_scores,
        "max_risk_score": max_risk_score,
        "max_company_risk": max_company_risk,
        "max_invoice_risk": max_invoice_risk,
        "component_breakdown": {
            "lightgbm": best_entity_lgb,
            "xgboost": best_entity_xgb,
            "finhrm_gnn": best_entity_gnn,
            "dominant_entity_type": dominant_head,
            "finhrm_gnn_weight": finhrm_gnn_weight,
            "finhrm_gnn_applied": finhrm_gnn_applied,
            "weights": {k: round(float(v), 4) for k, v in dom_weights_raw.items()},
            "company_weights": {k: round(float(v), 4) for k, v in comp_weights.items()},
            "invoice_weights": {k: round(float(v), 4) for k, v in inv_weights.items()},
        },
        "top_risk_factors": top_risk_factors,
        "company_risk_factors": company_risk_factors,
        "invoice_risk_factors": invoice_risk_factors,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
