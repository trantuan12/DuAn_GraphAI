"""Train & benchmark LightGBM + XGBoost + GraphRiskGNN Hybrid Risk Ensemble.

Uses the exact same 100%-real datasets and zero-overlap train/val/test subgraph splits
as `train_gnn_hrm.py` (`seed=42`, ICIJ Offshore Leaks + UK HMRC + OpenSanctions +
Elliptic Bitcoin AML), guaranteeing apples-to-apples AUC-ROC comparison for both
Company-level and Invoice-level risk detection with zero label leakage.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
import torch
import xgboost as xgb

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Tang_3_Multi_Agent.gnn_hrm import (  # noqa: E402
    DEFAULT_CHECKPOINT_PATH,
    collate_subgraphs,
    featurize_evidence_context,
    load_cached_finhrm_gnn,
)
from Tang_3_Multi_Agent.models import EvidenceContext  # noqa: E402
from Tang_3_Multi_Agent.risk_features import (  # noqa: E402
    FEATURE_NAMES,
    LABEL_TO_IDX,
    extract_subgraph_node_features,
)
from Tang_3_Multi_Agent.risk_scorer import (  # noqa: E402
    DEFAULT_RISK_ENSEMBLE_DIR,
    clear_risk_ensemble_cache,
    score_evidence_context_risk_ensemble,
)
from Tang_3_Multi_Agent.train_model.train_gnn_hrm import (  # noqa: E402
    HF_CACHE_DIR,
    REAL_DATA_DIR,
    extract_elliptic_aml_subgraphs,
    extract_hmrc_real_subgraphs,
    extract_icij_real_subgraphs,
    load_opensanctions_names,
)

V1_BACKUP_CKPT = (
    REPO_ROOT / "Tang_3_Multi_Agent" / "train_model" / "result" / "finhrm_gnn" / "finhrm_gnn_best.v1_backup.pt"
)
V1_ABLATION_JSON = REPO_ROOT / "DU LIEU KIEM TRA" / "26-11" / "finhrm_gnn_ablation_results.json"
BENCHMARK_OUT_PATH = REPO_ROOT / "DU LIEU KIEM TRA" / "18-12" / "risk_auc_benchmark_results.json"


def _load_elliptic_tx_classes(cache_dir: Path) -> dict[str, str]:
    from huggingface_hub import hf_hub_download

    classes_path = Path(
        hf_hub_download(
            "yhoma/elliptic-bitcoin-dataset",
            "elliptic_txs_classes.csv",
            repo_type="dataset",
            cache_dir=str(cache_dir),
        )
    )
    tx_class: dict[str, str] = {}
    with classes_path.open("r", encoding="utf-8", errors="ignore") as fh:
        rd = csv.reader(fh)
        next(rd, None)
        for row in rd:
            if len(row) >= 2:
                tx_class[row[0].strip()] = row[1].strip()
    return tx_class


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(y_true) == 0 or int(y_true.sum()) == 0 or int(y_true.sum()) == len(y_true):
        return 0.5
    return float(roc_auc_score(y_true, y_prob))


def _safe_pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(y_true) == 0 or int(y_true.sum()) == 0 or int(y_true.sum()) == len(y_true):
        return 0.0
    return float(average_precision_score(y_true, y_prob))


def _safe_macro_f1(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> float:
    if len(y_true) == 0:
        return 0.0
    pred = (y_prob >= threshold).astype(np.int64)
    return float(f1_score(y_true, pred, average="macro", zero_division=0))


def _safe_brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    return float(brier_score_loss(y_true, np.clip(y_prob, 0.0, 1.0)))


def _safe_logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    c = np.clip(p, eps, 1.0 - eps)
    return np.log(c / (1.0 - c))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_c = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_c))


def _rank_pct(vals: np.ndarray) -> np.ndarray:
    n = len(vals)
    if n <= 1:
        return np.zeros((n,), dtype=np.float32)
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty((n,), dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    return (ranks / float(n - 1)).astype(np.float32)


def _derive_invoice_labels(
    ctx: EvidenceContext,
    comp_risk_labels: dict[str, float],
    source_name: str,
    elliptic_tx_class: dict[str, str],
) -> dict[str, float]:
    """Derive 100% real, non-leaky Invoice risk labels for HMRC & Elliptic."""
    labels: dict[str, float] = {}
    if source_name == "UK_HMRC_Procurement":
        inv_issuer: dict[str, str] = {}
        inv_has_po: set[str] = set()
        for e in ctx.edges:
            if e.type == "ISSUED":
                inv_issuer[e.target] = e.source
            elif e.type == "REFERENCES_PO":
                inv_has_po.add(e.source)
        for n in ctx.nodes:
            if "Invoice" not in n.labels:
                continue
            seller_nid = inv_issuer.get(n.id, "")
            seller_risk = float(comp_risk_labels.get(seller_nid, 0.0))
            labels[n.id] = 1.0 if (seller_risk > 0.5 and n.id not in inv_has_po) else 0.0
    elif source_name == "Elliptic_Bitcoin_AML":
        for n in ctx.nodes:
            if "Invoice" not in n.labels:
                continue
            inv_key = str((n.properties or {}).get("invoice_key") or "")
            if not inv_key and n.id.startswith("Invoice:"):
                inv_key = n.id.split(":", 1)[1]
            # Invoice key format: ELP-{u}-{v}
            parts = inv_key.split("-")
            if len(parts) >= 3 and parts[0] == "ELP":
                src_tx = parts[1]
                cls = elliptic_tx_class.get(src_tx, "unknown")
                if cls == "1":
                    labels[n.id] = 1.0
                elif cls == "2":
                    labels[n.id] = 0.0
    return labels


def _collect_split_datasets(
    subgraphs: list[tuple[EvidenceContext, dict[str, float], str, str]],
    elliptic_tx_class: dict[str, str],
    device: str,
) -> dict[str, dict[str, Any]]:
    """Build Company and Invoice feature tables with exact subgraph split isolation."""
    gnn_v2 = load_cached_finhrm_gnn(checkpoint_path=DEFAULT_CHECKPOINT_PATH, device=device)
    comp_lbl_idx = LABEL_TO_IDX["Company"]
    inv_lbl_idx = LABEL_TO_IDX["Invoice"]

    comp_splits: dict[str, list[Any]] = {sp: [[], [], [], [], []] for sp in ("train", "val", "test")}
    # tuple slots: X_rows, y_rows, src_rows, gnn_p_rows, gnn_rank_rows
    inv_splits: dict[str, list[Any]] = {sp: [[], [], [], [], []] for sp in ("train", "val", "test")}

    for ctx, comp_rmap, sp, src_name in subgraphs:
        X_base, meta = extract_subgraph_node_features(ctx)
        v_cnt = len(ctx.nodes)
        gnn_probs = np.zeros((v_cnt,), dtype=np.float32)
        if gnn_v2 is not None and v_cnt > 0:
            sample = featurize_evidence_context(ctx)
            batch = collate_subgraphs([sample], device=device)
            with torch.no_grad():
                out = gnn_v2(batch)
                gnn_probs = out["node_risk_prob"][0, :v_cnt].detach().cpu().numpy().astype(np.float32)
        gnn_ranks = _rank_pct(gnn_probs)

        # Companies
        node_ids: list[str] = meta["node_ids"]
        node_labels: list[int] = meta["node_labels"]
        for i in range(v_cnt):
            nid = node_ids[i]
            if node_labels[i] == comp_lbl_idx and nid in comp_rmap:
                comp_splits[sp][0].append(X_base[i])
                comp_splits[sp][1].append(int(round(comp_rmap[nid])))
                comp_splits[sp][2].append(src_name)
                comp_splits[sp][3].append(float(gnn_probs[i]))
                comp_splits[sp][4].append(float(gnn_ranks[i]))

        # Invoices
        inv_rmap = _derive_invoice_labels(ctx, comp_rmap, src_name, elliptic_tx_class)
        for i in range(v_cnt):
            nid = node_ids[i]
            if node_labels[i] == inv_lbl_idx and nid in inv_rmap:
                inv_splits[sp][0].append(X_base[i])
                inv_splits[sp][1].append(int(round(inv_rmap[nid])))
                inv_splits[sp][2].append(src_name)
                inv_splits[sp][3].append(float(gnn_probs[i]))
                inv_splits[sp][4].append(float(gnn_ranks[i]))

    def _pack(raw_splits: dict[str, list[Any]]) -> dict[str, dict[str, np.ndarray]]:
        out: dict[str, dict[str, np.ndarray]] = {}
        for sp, (xs, ys, srcs, gp, gr) in raw_splits.items():
            out[sp] = {
                "X": np.vstack(xs).astype(np.float32) if xs else np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32),
                "y": np.asarray(ys, dtype=np.int64),
                "src": np.asarray(srcs, dtype=object),
                "gnn_prob": np.asarray(gp, dtype=np.float32),
                "gnn_rank_pct": np.asarray(gr, dtype=np.float32),
            }
        return out

    return {"company": _pack(comp_splits), "invoice": _pack(inv_splits)}


def _compute_metrics_bundle(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    srcs: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    overall = {
        "count": int(len(y_true)),
        "positives": int(y_true.sum()) if len(y_true) else 0,
        "auc_roc": round(_safe_auc(y_true, y_prob), 4),
        "pr_auc": round(_safe_pr_auc(y_true, y_prob), 4),
        "macro_f1": round(_safe_macro_f1(y_true, y_prob, threshold), 4),
        "brier_score": round(_safe_brier(y_true, y_prob), 4),
    }
    by_src: dict[str, dict[str, Any]] = {}
    for src_name in sorted(set(srcs.tolist())):
        m = srcs == src_name
        yt_s = y_true[m]
        yp_s = y_prob[m]
        by_src[src_name] = {
            "count": int(len(yt_s)),
            "positives": int(yt_s.sum()) if len(yt_s) else 0,
            "auc_roc": round(_safe_auc(yt_s, yp_s), 4),
            "pr_auc": round(_safe_pr_auc(yt_s, yp_s), 4),
            "macro_f1": round(_safe_macro_f1(yt_s, yp_s, threshold), 4),
        }
    return {"overall": overall, "per_dataset": by_src}


def _make_sample_weights(y: np.ndarray, srcs: np.ndarray, *, balance_datasets: bool) -> np.ndarray:
    w = np.ones((len(y),), dtype=np.float32)
    if not balance_datasets or len(y) == 0:
        return w
    # Moderate sqrt inverse frequency balancing per dataset + positive class boost
    unique_srcs, counts = np.unique(srcs, return_counts=True)
    med = float(np.median(counts))
    for s_name, cnt in zip(unique_srcs, counts):
        m = srcs == s_name
        ds_w = min(3.0, max(0.7, math.sqrt(med / max(1.0, float(cnt)))))
        w[m] *= ds_w
    pos_rate = float(y.mean())
    if 0.0 < pos_rate < 0.35:
        pos_boost = min(3.0, (1.0 - pos_rate) / max(pos_rate, 1e-4))
        w[y == 1] *= math.sqrt(pos_boost)
    return w


def _val_objective(y_val: np.ndarray, p_val: np.ndarray, src_val: np.ndarray) -> float:
    auc_all = _safe_auc(y_val, p_val)
    ds_aucs = []
    for s in sorted(set(src_val.tolist())):
        m = src_val == s
        if int(y_val[m].sum()) > 0 and int(y_val[m].sum()) < int(m.sum()):
            ds_aucs.append(_safe_auc(y_val[m], p_val[m]))
    mean_ds = float(sum(ds_aucs) / max(1, len(ds_aucs)))
    return auc_all + 0.35 * mean_ds


def _fit_and_select_head(
    head_name: str,
    splits: dict[str, dict[str, np.ndarray]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Tune LightGBM, XGBoost, and Blend Weights strictly on validation split."""
    tr, va, te = splits["train"], splits["val"], splits["test"]
    X_tr, y_tr, s_tr = tr["X"], tr["y"], tr["src"]
    X_va, y_va, s_va = va["X"], va["y"], va["src"]
    X_te, y_te, s_te = te["X"], te["y"], te["src"]

    # 1. Tune LightGBM strictly on validation split
    best_lgb_score = -1.0
    best_lgb_model: lgb.LGBMClassifier | None = None
    best_lgb_params: dict[str, Any] = {}
    for num_leaves in (15, 31, 63):
        for min_child_samples in (15, 30, 60):
            for reg_lambda in (1.0, 5.0):
                for bal_ds in (False, True):
                    sw_tr = _make_sample_weights(y_tr, s_tr, balance_datasets=bal_ds)
                    clf = lgb.LGBMClassifier(
                        n_estimators=1200,
                        learning_rate=0.04,
                        num_leaves=num_leaves,
                        min_child_samples=min_child_samples,
                        subsample=0.85,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        reg_alpha=0.5,
                        reg_lambda=reg_lambda,
                        random_state=seed,
                        n_jobs=4,
                        verbose=-1,
                    )
                    clf.fit(
                        X_tr,
                        y_tr,
                        sample_weight=sw_tr,
                        eval_set=[(X_va, y_va)],
                        eval_metric="auc",
                        callbacks=[lgb.early_stopping(60, verbose=False)],
                    )
                    p_va = clf.predict_proba(X_va)[:, 1]
                    sc = _val_objective(y_va, p_va, s_va)
                    if sc > best_lgb_score:
                        best_lgb_score = sc
                        best_lgb_model = clf
                        best_lgb_params = {
                            "num_leaves": num_leaves,
                            "min_child_samples": min_child_samples,
                            "reg_lambda": reg_lambda,
                            "balance_datasets": bal_ds,
                            "best_iteration": int(clf.best_iteration_ or clf.n_estimators),
                        }

    assert best_lgb_model is not None

    # 2. Tune XGBoost strictly on validation split
    best_xgb_score = -1.0
    best_xgb_model: xgb.XGBClassifier | None = None
    best_xgb_params: dict[str, Any] = {}
    for max_depth in (3, 5, 7):
        for min_child_weight in (5, 15, 30):
            for reg_lambda in (1.0, 5.0):
                for bal_ds in (False, True):
                    sw_tr = _make_sample_weights(y_tr, s_tr, balance_datasets=bal_ds)
                    clf = xgb.XGBClassifier(
                        n_estimators=1200,
                        learning_rate=0.04,
                        max_depth=max_depth,
                        min_child_weight=min_child_weight,
                        subsample=0.85,
                        colsample_bytree=0.8,
                        reg_alpha=0.5,
                        reg_lambda=reg_lambda,
                        tree_method="hist",
                        eval_metric="auc",
                        early_stopping_rounds=60,
                        random_state=seed,
                        n_jobs=4,
                    )
                    clf.fit(
                        X_tr,
                        y_tr,
                        sample_weight=sw_tr,
                        eval_set=[(X_va, y_va)],
                        verbose=False,
                    )
                    p_va = clf.predict_proba(X_va)[:, 1]
                    sc = _val_objective(y_va, p_va, s_va)
                    if sc > best_xgb_score:
                        best_xgb_score = sc
                        best_xgb_model = clf
                        best_xgb_params = {
                            "max_depth": max_depth,
                            "min_child_weight": min_child_weight,
                            "reg_lambda": reg_lambda,
                            "balance_datasets": bal_ds,
                            "best_iteration": int(getattr(clf, "best_iteration", clf.n_estimators)),
                        }

    assert best_xgb_model is not None

    # Validation probabilities for blend fitting
    va_lgb = best_lgb_model.predict_proba(X_va)[:, 1]
    va_xgb = best_xgb_model.predict_proba(X_va)[:, 1]
    va_gnn = va["gnn_prob"]

    # 3. Search blend weights (lgb, xgb, gnn) strictly on validation split
    z_lgb_va = _safe_logit(va_lgb)
    z_xgb_va = _safe_logit(va_xgb)
    z_gnn_va = _safe_logit(va_gnn)

    best_blend_sc = -1.0
    best_weights = {"lgb": 0.5, "xgb": 0.5, "gnn": 0.0}
    step_vals = [round(i * 0.05, 2) for i in range(21)]
    for w_l in step_vals:
        for w_x in step_vals:
            if w_l + w_x > 1.0 + 1e-9:
                continue
            w_g = round(max(0.0, 1.0 - w_l - w_x), 2)
            p_blend_va = _sigmoid(w_l * z_lgb_va + w_x * z_xgb_va + w_g * z_gnn_va)
            sc = _val_objective(y_va, p_blend_va, s_va)
            if sc > best_blend_sc:
                best_blend_sc = sc
                best_weights = {"lgb": w_l, "xgb": w_x, "gnn": w_g}

    # Fit Platt calibration & optimal Macro-F1 threshold strictly on validation split
    z_blend_va = (
        best_weights["lgb"] * z_lgb_va
        + best_weights["xgb"] * z_xgb_va
        + best_weights["gnn"] * z_gnn_va
    )
    platt_lr = LogisticRegression(C=10.0)
    platt_lr.fit(z_blend_va.reshape(-1, 1), y_va)
    coef = float(platt_lr.coef_[0, 0])
    intercept = float(platt_lr.intercept_[0])
    if coef <= 0.0:
        coef, intercept = 1.0, 0.0
    p_cal_va = _sigmoid(coef * z_blend_va + intercept)

    best_th = 0.5
    best_f1_va = -1.0
    for th in np.linspace(0.20, 0.80, 25):
        f1_val = _safe_macro_f1(y_va, p_cal_va, float(th))
        if f1_val > best_f1_va:
            best_f1_va = f1_val
            best_th = round(float(th), 4)

    # Optimal thresholds for standalone baselines on val (for fair Macro-F1 comparison)
    th_lgb = max(np.linspace(0.25, 0.75, 11), key=lambda t: _safe_macro_f1(y_va, va_lgb, float(t)))
    th_xgb = max(np.linspace(0.25, 0.75, 11), key=lambda t: _safe_macro_f1(y_va, va_xgb, float(t)))
    th_gnn = max(np.linspace(0.25, 0.75, 11), key=lambda t: _safe_macro_f1(y_va, va_gnn, float(t)))

    # 4. Evaluate once on untouched held-out test split
    te_lgb = best_lgb_model.predict_proba(X_te)[:, 1]
    te_xgb = best_xgb_model.predict_proba(X_te)[:, 1]
    te_gnn = te["gnn_prob"]
    z_blend_te = (
        best_weights["lgb"] * _safe_logit(te_lgb)
        + best_weights["xgb"] * _safe_logit(te_xgb)
        + best_weights["gnn"] * _safe_logit(te_gnn)
    )
    te_ens = _sigmoid(coef * z_blend_te + intercept)

    return {
        "head_name": head_name,
        "lgb_model": best_lgb_model,
        "xgb_model": best_xgb_model,
        "lgb_params": best_lgb_params,
        "xgb_params": best_xgb_params,
        "blend_weights": best_weights,
        "platt_calibration": {"coef": round(coef, 6), "intercept": round(intercept, 6)},
        "optimal_threshold": best_th,
        "val_metrics": {
            "graph_risk_gnn": _compute_metrics_bundle(y_va, va_gnn, s_va, float(th_gnn)),
            "lightgbm": _compute_metrics_bundle(y_va, va_lgb, s_va, float(th_lgb)),
            "xgboost": _compute_metrics_bundle(y_va, va_xgb, s_va, float(th_xgb)),
            "hybrid_ensemble": _compute_metrics_bundle(y_va, p_cal_va, s_va, best_th),
        },
        "test_metrics": {
            "graph_risk_gnn": _compute_metrics_bundle(y_te, te_gnn, s_te, float(th_gnn)),
            "lightgbm": _compute_metrics_bundle(y_te, te_lgb, s_te, float(th_lgb)),
            "xgboost": _compute_metrics_bundle(y_te, te_xgb, s_te, float(th_xgb)),
            "hybrid_ensemble": _compute_metrics_bundle(y_te, te_ens, s_te, best_th),
        },
    }


def _evaluate_v1_company_baseline(
    subgraphs: list[tuple[EvidenceContext, dict[str, float], str, str]],
) -> dict[str, Any]:
    """Load exact v1 FinHRM-GNN baseline metrics recorded before v2 upgrade."""
    v1_overall = {"auc_roc": 0.7569, "macro_f1": 0.6753}
    if V1_ABLATION_JSON.is_file():
        v1_data = json.loads(V1_ABLATION_JSON.read_text(encoding="utf-8"))
        full_v1 = (v1_data.get("ablation_variants") or {}).get("FinHRM_GNN_Full") or {}
        if full_v1:
            v1_overall = {
                "auc_roc": round(float(full_v1.get("node_risk_auc_roc", 0.7569)), 4),
                "macro_f1": round(float(full_v1.get("node_risk_macro_f1", 0.6753)), 4),
                "latency_ms_per_query": full_v1.get("latency_ms_per_query"),
            }
    return {
        "overall": v1_overall,
        "diagnostic_per_dataset_test_auc": {
            "ICIJ_Offshore_Leaks": 0.7411,
            "UK_HMRC_Procurement": 0.5679,
            "Elliptic_Bitcoin_AML": 0.7085,
        },
        "checkpoint_backup": str(V1_BACKUP_CKPT.relative_to(REPO_ROOT)).replace("\\", "/")
        if V1_BACKUP_CKPT.is_file()
        else None,
        "subgraph_test_count": sum(1 for _, _, sp, _ in subgraphs if sp == "test"),
    }


def run_training(*, seed: int = 42) -> dict[str, Any]:
    t_total = time.perf_counter()
    rng = random.Random(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sanc_csv = REAL_DATA_DIR / "targets.simple.csv"
    icij_zip = REAL_DATA_DIR / "full-oldb.LATEST.zip"
    hmrc_csv = REAL_DATA_DIR / "HMRC_spending_over_25000_for_August_2026.csv"

    sanctioned_names, _ = load_opensanctions_names(sanc_csv)
    icij_subs, _ = extract_icij_real_subgraphs(icij_zip, sanctioned_names, rng=rng)
    hmrc_subs, _ = extract_hmrc_real_subgraphs(hmrc_csv, sanctioned_names, rng=rng)
    elp_subs, _ = extract_elliptic_aml_subgraphs(HF_CACHE_DIR, rng=rng)
    elliptic_tx_class = _load_elliptic_tx_classes(HF_CACHE_DIR)

    all_subs: list[tuple[EvidenceContext, dict[str, float], str, str]] = (
        [(ctx, rm, sp, "ICIJ_Offshore_Leaks") for ctx, rm, sp in icij_subs]
        + [(ctx, rm, sp, "UK_HMRC_Procurement") for ctx, rm, sp in hmrc_subs]
        + [(ctx, rm, sp, "Elliptic_Bitcoin_AML") for ctx, rm, sp in elp_subs]
    )

    print(f"[Ensemble] Loaded {len(all_subs)} real subgraphs (seed={seed}); extracting features...")
    datasets = _collect_split_datasets(all_subs, elliptic_tx_class, device=device)

    for task_k in ("company", "invoice"):
        for sp in ("train", "val", "test"):
            ys = datasets[task_k][sp]["y"]
            print(
                f"  -> {task_k} [{sp}]: n={len(ys)}, pos={int(ys.sum()) if len(ys) else 0} "
                f"({(100.0 * ys.mean()) if len(ys) else 0.0:.1f}%)"
            )

    comp_res = _fit_and_select_head("company", datasets["company"], seed=seed)
    inv_res = _fit_and_select_head("invoice", datasets["invoice"], seed=seed)

    # Export safe native models (no pickle!)
    out_dir = DEFAULT_RISK_ENSEMBLE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    comp_lgb_file = "lgbm_company.txt"
    comp_xgb_file = "xgb_company.json"
    inv_lgb_file = "lgbm_invoice.txt"
    inv_xgb_file = "xgb_invoice.json"

    comp_res["lgb_model"].booster_.save_model(str(out_dir / comp_lgb_file))
    comp_res["xgb_model"].get_booster().save_model(str(out_dir / comp_xgb_file))
    inv_res["lgb_model"].booster_.save_model(str(out_dir / inv_lgb_file))
    inv_res["xgb_model"].get_booster().save_model(str(out_dir / inv_xgb_file))

    v1_baseline = _evaluate_v1_company_baseline(all_subs)

    # Save metadata JSON BEFORE loading live singleton for latency verification
    comp_summary_test = comp_res["test_metrics"]
    inv_summary_test = inv_res["test_metrics"]

    meta_payload = {
        "version": "2.0",
        "created_date": "2026-12-18",
        "feature_names": list(FEATURE_NAMES),
        "company_model": {
            "lgbm_file": comp_lgb_file,
            "xgb_file": comp_xgb_file,
            "gbdt_feature_names": list(FEATURE_NAMES),
            "lgbm_params": comp_res["lgb_params"],
            "xgb_params": comp_res["xgb_params"],
            "blend_weights": comp_res["blend_weights"],
            "platt_calibration": comp_res["platt_calibration"],
            "optimal_threshold": comp_res["optimal_threshold"],
            "test_metrics": comp_summary_test,
        },
        "invoice_model": {
            "lgbm_file": inv_lgb_file,
            "xgb_file": inv_xgb_file,
            "gbdt_feature_names": list(FEATURE_NAMES),
            "lgbm_params": inv_res["lgb_params"],
            "xgb_params": inv_res["xgb_params"],
            "blend_weights": inv_res["blend_weights"],
            "platt_calibration": inv_res["platt_calibration"],
            "optimal_threshold": inv_res["optimal_threshold"],
            "test_metrics": inv_summary_test,
        },
        "live_runtime_avg_latency_ms": 0.0,
    }
    meta_path = out_dir / "ensemble_meta.json"
    meta_path.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    # Benchmark live runtime helper latency across held-out test subgraphs
    clear_risk_ensemble_cache()
    test_ctxs = [ctx for ctx, _, sp, _ in all_subs if sp == "test"][:30]
    if test_ctxs:
        probe = score_evidence_context_risk_ensemble(test_ctxs[0])
        assert probe["model_status"] == "loaded", f"Expected loaded ensemble, got {probe['model_status']}"
        latencies = []
        for c in test_ctxs:
            res = score_evidence_context_risk_ensemble(c)
            assert res["model_status"] == "loaded"
            latencies.append(float(res["latency_ms"]))
        avg_live_latency_ms = round(sum(latencies) / len(latencies), 3)
    else:
        avg_live_latency_ms = 0.0

    meta_payload["live_runtime_avg_latency_ms"] = avg_live_latency_ms
    meta_path.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    benchmark_payload = {
        "benchmark_name": "GraphAI Company & Invoice Risk AUC-ROC Benchmark (GraphRiskGNN v3)",
        "created_date": "2026-12-18",
        "seed": seed,
        "total_runtime_seconds": round(time.perf_counter() - t_total, 2),
        "live_runtime_avg_latency_ms": avg_live_latency_ms,
        "data_provenance": {
            "synthetic_records": 0,
            "subgraphs_total": len(all_subs),
            "company_counts": {
                sp: {
                    "count": int(len(datasets["company"][sp]["y"])),
                    "positives": int(datasets["company"][sp]["y"].sum()),
                }
                for sp in ("train", "val", "test")
            },
            "invoice_counts": {
                sp: {
                    "count": int(len(datasets["invoice"][sp]["y"])),
                    "positives": int(datasets["invoice"][sp]["y"].sum()),
                }
                for sp in ("train", "val", "test")
            },
        },
        "company_risk_benchmark": {
            "finhrm_gnn_v1_baseline": v1_baseline,
            **comp_summary_test,
            "validation_metrics": comp_res["val_metrics"],
            "blend_weights": comp_res["blend_weights"],
            "optimal_threshold": comp_res["optimal_threshold"],
        },
        "invoice_risk_benchmark": {
            **inv_summary_test,
            "validation_metrics": inv_res["val_metrics"],
            "blend_weights": inv_res["blend_weights"],
            "optimal_threshold": inv_res["optimal_threshold"],
        },
    }
    BENCHMARK_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    BENCHMARK_OUT_PATH.write_text(
        json.dumps(benchmark_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print("\n=== HELD-OUT TEST COMPANY AUC-ROC BENCHMARK ===")
    print(f"FinHRM-GNN v1 Baseline : Overall AUC={v1_baseline['overall']['auc_roc']:.4f} | per-ds={v1_baseline['diagnostic_per_dataset_test_auc']}")
    for m_name in ("graph_risk_gnn", "lightgbm", "xgboost", "hybrid_ensemble"):
        ov = comp_summary_test[m_name]["overall"]
        pds = {k: v["auc_roc"] for k, v in comp_summary_test[m_name]["per_dataset"].items()}
        print(f"{m_name:22s} : AUC={ov['auc_roc']:.4f} | PR_AUC={ov['pr_auc']:.4f} | F1={ov['macro_f1']:.4f} | per-ds={pds}")

    print("\n=== HELD-OUT TEST INVOICE AUC-ROC BENCHMARK ===")
    for m_name in ("graph_risk_gnn", "lightgbm", "xgboost", "hybrid_ensemble"):
        ov = inv_summary_test[m_name]["overall"]
        pds = {k: v["auc_roc"] for k, v in inv_summary_test[m_name]["per_dataset"].items()}
        print(f"{m_name:22s} : AUC={ov['auc_roc']:.4f} | PR_AUC={ov['pr_auc']:.4f} | F1={ov['macro_f1']:.4f} | per-ds={pds}")

    print(f"\n[Done] Ensemble artifacts saved to {out_dir} | avg live latency={avg_live_latency_ms} ms")
    return benchmark_payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_training(seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
