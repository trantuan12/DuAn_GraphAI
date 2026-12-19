"""Rigorous evaluation utilities for Tier 3 QLoRA / local reasoning models.

Provides:
- ``temporal_split``: chronological train/val/test splitting to prevent future-case leakage.
- ``decompose_errors``: mutually exclusive root-cause bucketing (schema vs citation vs retrieval vs reasoning).
- ``paired_bootstrap_test``: deterministic paired bootstrap significance test with 95% CI and p-value.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Sequence


DEFAULT_DATE_FIELDS = ("issue_date", "created_at", "timestamp", "date")


def _extract_sort_date(record: dict[str, Any], date_fields: Sequence[str] = DEFAULT_DATE_FIELDS) -> str:
    for field in date_fields:
        val = record.get(field)
        if isinstance(val, str) and val.strip():
            return val.strip()
    for nested_key in ("finding", "metadata", "evidence_context"):
        nested = record.get(nested_key)
        if isinstance(nested, dict):
            for field in date_fields:
                val = nested.get(field)
                if isinstance(val, str) and val.strip():
                    return val.strip()
    return ""


def temporal_split(
    records: Sequence[dict[str, Any]],
    *,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    date_fields: Sequence[str] = DEFAULT_DATE_FIELDS,
) -> dict[str, Any]:
    """Split records chronologically into train / val / test without future leakage."""
    if not (0.0 <= val_ratio < 1.0 and 0.0 <= test_ratio < 1.0 and val_ratio + test_ratio < 1.0):
        raise ValueError(f"Invalid split ratios: val_ratio={val_ratio}, test_ratio={test_ratio}")

    indexed = [
        (_extract_sort_date(rec, date_fields), idx, rec)
        for idx, rec in enumerate(records)
    ]
    dated_count = sum(1 for dt, _, _ in indexed if dt)
    # Sort chronologically; undated records go first deterministically by original index.
    indexed.sort(key=lambda item: (item[0] != "", item[0], item[1]))
    ordered_records = [item[2] for item in indexed]
    ordered_dates = [item[0] for item in indexed]

    n = len(ordered_records)
    n_test = int(round(n * test_ratio))
    n_val = int(round(n * val_ratio))
    if n >= 3:
        if test_ratio > 0 and n_test == 0:
            n_test = 1
        if val_ratio > 0 and n_val == 0:
            n_val = 1
    n_train = max(0, n - n_val - n_test)

    train = ordered_records[:n_train]
    val = ordered_records[n_train : n_train + n_val]
    test = ordered_records[n_train + n_val :]

    return {
        "train": train,
        "val": val,
        "test": test,
        "meta": {
            "total": n,
            "dated_count": dated_count,
            "train_count": len(train),
            "val_count": len(val),
            "test_count": len(test),
            "cutoff_val": ordered_dates[n_train] if n_train < n else "",
            "cutoff_test": ordered_dates[n_train + n_val] if (n_train + n_val) < n else "",
        },
    }


def _has_missing_evidence(record: dict[str, Any] | None) -> bool:
    if not isinstance(record, dict):
        return False
    if record.get("missing_evidence") is True:
        return True
    ctx = record.get("evidence_context")
    if isinstance(ctx, dict):
        nodes = ctx.get("nodes") or []
        edges = ctx.get("edges") or []
        if len(nodes) == 0 and len(edges) == 0:
            return True
    return False


def decompose_errors(
    details: Sequence[dict[str, Any]],
    records_by_id: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Bucket evaluation outcomes into mutually exclusive root-cause categories."""
    buckets: dict[str, list[str]] = {
        "correct": [],
        "schema_error": [],
        "citation_error": [],
        "retrieval_missing_evidence": [],
        "reasoning_decision_error": [],
    }
    records_by_id = records_by_id or {}

    for idx, item in enumerate(details):
        case_id = str(item.get("case_id") or item.get("finding_id") or f"case_{idx}")
        json_ok = bool(item.get("json_valid", True))
        schema_ok = bool(item.get("schema_valid", True))
        citation_ok = bool(item.get("citation_valid", True))
        decision_ok = bool(item.get("decision_match", False))

        if not json_ok or not schema_ok:
            buckets["schema_error"].append(case_id)
        elif not citation_ok:
            buckets["citation_error"].append(case_id)
        elif decision_ok:
            buckets["correct"].append(case_id)
        else:
            rec = records_by_id.get(case_id)
            if item.get("missing_evidence") is True or _has_missing_evidence(rec):
                buckets["retrieval_missing_evidence"].append(case_id)
            else:
                buckets["reasoning_decision_error"].append(case_id)

    total = len(details)
    summary = {
        key: {
            "count": len(ids),
            "rate": round((len(ids) / total) if total else 0.0, 4),
            "case_ids": ids,
        }
        for key, ids in buckets.items()
    }
    return {
        "total": total,
        "buckets": summary,
    }


def paired_bootstrap_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap test comparing system A against baseline B (H1: mean(A) > mean(B))."""
    if len(scores_a) != len(scores_b):
        raise ValueError(f"Mismatched sample sizes: {len(scores_a)} vs {len(scores_b)}")
    n = len(scores_a)
    if n == 0:
        raise ValueError("Cannot run paired bootstrap test on empty score sequences")
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")

    diffs = [float(a) - float(b) for a, b in zip(scores_a, scores_b)]
    obs_delta = sum(diffs) / n
    mean_a = sum(float(a) for a in scores_a) / n
    mean_b = sum(float(b) for b in scores_b) / n

    rng = random.Random(seed)
    boot_deltas: list[float] = []
    le_zero = 0
    ge_zero = 0
    for _ in range(n_boot):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += diffs[rng.randrange(n)]
        d = sample_sum / n
        boot_deltas.append(d)
        if d <= 0.0:
            le_zero += 1
        if d >= 0.0:
            ge_zero += 1

    boot_deltas.sort()
    ci_low = boot_deltas[int(0.025 * n_boot)]
    ci_high = boot_deltas[min(n_boot - 1, int(0.975 * n_boot))]
    p_one_sided = (le_zero + 1) / (n_boot + 1)
    p_two_sided = min(1.0, 2.0 * min((le_zero + 1) / (n_boot + 1), (ge_zero + 1) / (n_boot + 1)))

    return {
        "n": n,
        "n_boot": n_boot,
        "seed": seed,
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "delta": round(obs_delta, 6),
        "ci_95": [round(ci_low, 6), round(ci_high, 6)],
        "p_value_one_sided": round(p_one_sided, 6),
        "p_value_two_sided": round(p_two_sided, 6),
        "significant_at_0_05": bool(ci_low > 0.0 and p_one_sided < 0.05),
    }


def _case_score(item: dict[str, Any]) -> float:
    ok = (
        bool(item.get("json_valid", True))
        and bool(item.get("schema_valid", True))
        and bool(item.get("citation_valid", True))
        and bool(item.get("decision_match", False))
    )
    return 1.0 if ok else 0.0


def evaluate_by_depth(
    details: Sequence[dict[str, Any]],
    *,
    train_max_depth: int = 3,
) -> dict[str, Any]:
    """Measure reasoning accuracy broken down by query/path depth and RQ3 OOD generalization."""
    by_depth: dict[str, list[float]] = {}
    in_dist: list[float] = []
    ood: list[float] = []

    for item in details:
        depth = int(item.get("depth", 1))
        bucket = f"depth_{depth}" if depth <= 3 else "depth_4_plus"
        score = _case_score(item)
        by_depth.setdefault(bucket, []).append(score)
        if depth <= train_max_depth:
            in_dist.append(score)
        else:
            ood.append(score)

    depth_summary = {
        k: {
            "count": len(vals),
            "accuracy": round(sum(vals) / len(vals), 4) if vals else 0.0,
        }
        for k, vals in sorted(by_depth.items())
    }
    in_rate = round(sum(in_dist) / len(in_dist), 4) if in_dist else 0.0
    ood_rate = round(sum(ood) / len(ood), 4) if ood else 0.0
    return {
        "train_max_depth": train_max_depth,
        "by_depth": depth_summary,
        "in_distribution_count": len(in_dist),
        "in_distribution_rate": in_rate,
        "ood_depth_count": len(ood),
        "ood_depth_rate": ood_rate,
        "generalization_gap": round(in_rate - ood_rate, 4),
    }


def format_ablation_markdown(rows: Sequence[dict[str, Any]]) -> str:
    """Render an ablation / comparison table in Markdown for reports and thesis chapters."""
    lines = [
        "| Variant | Exact Match | F1 | Jaccard | Depth<=3 Acc | Depth=4 OOD Acc |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.get('variant', '')} | "
            f"{float(r.get('exact_match', 0.0)):.4f} | "
            f"{float(r.get('f1', 0.0)):.4f} | "
            f"{float(r.get('jaccard', 0.0)):.4f} | "
            f"{float(r.get('depth_le_3_acc', 0.0)):.4f} | "
            f"{float(r.get('depth_4_ood_acc', 0.0)):.4f} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rigorous evaluation for GraphAI Tier 3 models")
    parser.add_argument("--eval-json", required=True, help="Path to evaluation JSON containing 'details'")
    parser.add_argument("--baseline-json", help="Optional baseline evaluation JSON for paired bootstrap")
    parser.add_argument("--dataset-jsonl", help="Optional JSONL dataset for retrieval-error check & temporal split summary")
    parser.add_argument("--output-json", help="Optional path to save aggregated JSON report")
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    eval_data = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
    details = eval_data.get("details", [])

    records_by_id: dict[str, dict[str, Any]] = {}
    split_meta: dict[str, Any] | None = None
    if args.dataset_jsonl:
        records = [
            json.loads(line)
            for line in Path(args.dataset_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for idx, rec in enumerate(records):
            cid = str(rec.get("case_id") or rec.get("finding_id") or f"case_{idx}")
            records_by_id[cid] = rec
        split_meta = temporal_split(records)["meta"]

    report: dict[str, Any] = {
        "error_decomposition": decompose_errors(details, records_by_id=records_by_id),
    }
    if split_meta is not None:
        report["temporal_split_summary"] = split_meta

    if args.baseline_json:
        base_data = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))
        base_by_id = {
            str(item.get("case_id") or item.get("finding_id") or f"case_{idx}"): item
            for idx, item in enumerate(base_data.get("details", []))
        }
        scores_a: list[float] = []
        scores_b: list[float] = []
        for idx, item in enumerate(details):
            cid = str(item.get("case_id") or item.get("finding_id") or f"case_{idx}")
            if cid in base_by_id:
                scores_a.append(_case_score(item))
                scores_b.append(_case_score(base_by_id[cid]))
        if scores_a:
            report["paired_bootstrap"] = paired_bootstrap_test(
                scores_a, scores_b, n_boot=args.n_boot, seed=args.seed
            )

    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output_json:
        Path(args.output_json).write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
