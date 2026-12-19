"""Rank invoice groups for investigation, independently of approval and ticket decisions."""
from collections import defaultdict
from dataclasses import replace
from graphlib import CycleError, TopologicalSorter
import hashlib
import json
from types import SimpleNamespace

from .chief_risk import ChiefRiskAgent
from .evidence_retrieval import EvidenceSubgraphRetriever
from .graph_audit import GraphAuditAgent

# Experimental operating point on synthetic VN validation groups, not a fraud probability.
DISCOVERY_MIN = 87.5


def _batches(trades):
    """Connected trade components, bounded to fit the evidence retriever (<=72 nodes)."""
    adjacent = defaultdict(list)
    for t in sorted(trades, key=lambda t: (t.seller_tax_id, t.buyer_tax_id)):
        adjacent[t.seller_tax_id].append(t)
        if t.seller_tax_id != t.buyer_tax_id:
            adjacent[t.buyer_tax_id].append(t)
    visited = set()
    for seed in sorted(adjacent):
        if seed in visited:
            continue
        todo, batch = [seed], []
        while todo:
            key = todo.pop()
            if key in visited:
                continue
            visited.add(key)
            for t in adjacent[key]:
                if t.seller_tax_id == key:
                    for inv in sorted(t.invoices, key=lambda x: x.invoice_key):
                        batch.append(replace(t, invoices=(inv,)))
                        if len(batch) == 24:
                            yield batch
                            batch = []
                todo.append(t.buyer_tax_id if key == t.seller_tax_id else t.seller_tax_id)
        if batch:
            yield batch


def _structure(batch):
    """Reject open chains and isolated pairs even when GNN confidence is high."""
    suppliers = defaultdict(set)
    for trade in batch:
        if trade.seller_tax_id != trade.buyer_tax_id:
            suppliers[trade.buyer_tax_id].add(trade.seller_tax_id)
    try:
        TopologicalSorter(suppliers).prepare()
    except CycleError:
        return "directed_cycle"
    if any(len(sellers) >= 3 for sellers in suppliers.values()):
        return "supplier_hub"
    return None


def _valid_path(ctx, path):
    edges = {e.id: {e.source, e.target} for e in ctx.edges}
    return (isinstance(path, list) and len(path) >= 3 and len(path) % 2 == 1
            and all(isinstance(x, str) for x in path)
            and all(edges.get(path[i]) == {path[i-1], path[i+1]} for i in range(1, len(path), 2)))


def prioritize(trades, findings, scorer, budget=23):
    """Score even groups with zero findings. Keep raw rule scores and unmatched alerts intact."""
    by_invoice, by_tax = defaultdict(set), defaultdict(set)
    for i, f in enumerate(findings):
        for key in f.get("invoices") or []:
            by_invoice[key].add(i)
        if not f.get("invoices"):
            for key in f.get("companies") or []:
                by_tax[key].add(i)
    ranked, candidates, used = [], [], set()
    failed = total = skipped = 0
    chief = ChiefRiskAgent(use_fuzzy_tnorm=True)
    for batch in _batches(trades):
        total += 1
        companies = sorted({tax for t in batch for tax in (t.seller_tax_id, t.buyer_tax_id)})
        invoices = sorted(t.invoices[0].invoice_key for t in batch)
        matches = set().union(*(by_invoice[k] for k in invoices), *(by_tax[k] for k in companies))
        ids = sorted(matches - used, key=lambda i: findings[i]["finding_id"])
        if matches and not ids:
            skipped += 1
            continue
        digest = hashlib.sha256(json.dumps([companies, invoices]).encode()).hexdigest()[:20]
        seed = dict(finding_id="GNN:"+digest, companies=companies, invoices=invoices)
        repo = SimpleNamespace(trade_edges=lambda: batch)
        ctx = EvidenceSubgraphRetriever(repository=repo).retrieve(seed)
        if not ctx.paths or "SUBGRAPH_TRUNCATED" in ctx.missing_evidence:
            failed += 1
            continue
        try:
            audit = scorer(ctx)
        except (RuntimeError, TimeoutError, OSError):
            failed += 1
            continue
        if not isinstance(audit, dict) or not isinstance(audit.get("company_scores"), dict):
            failed += 1
            continue
        score = audit.get("max_gnn_risk")
        path = audit.get("top_explanation_path")
        if (audit.get("model_status") != "loaded" or type(score) not in (float, int)
                or not 0 <= score <= 100 or not _valid_path(ctx, path)
                or not any(audit.get("company_scores", {}).get(c) == score for c in companies)):
            failed += 1
            continue
        meta = dict(priority_group=digest, priority_gnn=score, priority_path=path,
                    priority_checkpoint=audit.get("checkpoint_sha256"))
        if not ids:
            structure = _structure(batch)
            if score >= DISCOVERY_MIN and structure:
                pattern = "vòng giao dịch" if structure == "directed_cycle" else "cụm có ít nhất ba nhà cung cấp"
                candidates.append(dict(**seed, **meta, rule_id="GNN", risk_type="GNN_DISCOVERY",
                    priority="REVIEW", risk_score=score, severity="MEDIUM", data_source="gnn_projection",
                    live_verified=False, evidence={"gnn_path": path, "threshold": DISCOVERY_MIN, "structure": structure},
                    explanation=f"GNN đề xuất kiểm tra {pattern} chưa có cảnh báo quy tắc. Cần xác minh chứng từ."))
            continue
        used.update(ids)
        rows = []
        for i in ids:
            f = findings[i]
            graph = ctx.model_copy(update={"finding_id": f["finding_id"]})
            signals = GraphAuditAgent(gnn_scorer=lambda *a, **kw: audit).analyze(repo, [graph], findings=[f])
            base = chief.assess([f], [], signals, [graph])[0]
            rows.append(dict(f, **meta, priority_base=base.risk_score,
                             priority_score=round(.70 * base.risk_score + .30 * score, 2)))
        rows.sort(key=lambda r: (-r["priority_score"], r["finding_id"]))
        ranked.append(rows)

    ranked.sort(key=lambda rows: (-rows[0]["priority_score"], rows[0]["priority_group"]))
    result = []
    for rank, rows in enumerate(ranked, 1):
        priority = "ESCALATE" if rank <= budget else "HOLD"
        for row in rows:
            result.append(dict(row, priority=priority, priority_rank=rank))
    result.extend(f for i, f in enumerate(findings) if i not in used)
    result.extend(sorted(candidates, key=lambda f: (-f["priority_gnn"], f["finding_id"])))
    status = "partial" if failed or skipped or len(used) < len(findings) else "ok"
    if failed and failed == total:
        status = "unavailable"
    return result, dict(status=status, batches=total, skipped=skipped, failed=failed, ranked=len(ranked), budget=budget,
                        independent=len(candidates), unmatched=len(findings)-len(used))
