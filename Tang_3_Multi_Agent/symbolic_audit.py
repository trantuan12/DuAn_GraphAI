"""Symbolic indirect-link derivation (derived=True) and AI-vs-deterministic consistency audit.

Lessons applied from FinHRM-KG empirical ablations:
- Forward-chained links must be type-constrained (Company <-> Company) and explicitly tagged
  with derived=True so they never mix with raw invoice/payment provenance.
- Domain consistency checks catch contradictions between neural/LLM drafts and deterministic
  Tier 2B / ChiefRiskAgent verdicts, as well as invalid or missing evidence citations.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .models import EvidenceContext, EvidenceEdge, LocalReasoningDraft, RiskAssessment

_SHARED_IDENTITY_RULES: tuple[tuple[str, str, str, str], ...] = (
    ("USES_BANK", "BankAccount", "SHARED_BANK_LINK", "R_DERIVED_SHARED_BANK"),
    ("REGISTERED_AT", "Address", "SHARED_ADDRESS_LINK", "R_DERIVED_SHARED_ADDRESS"),
    ("DIRECTS", "Person", "SHARED_DIRECTOR_LINK", "R_DERIVED_SHARED_DIRECTOR"),
)


class ConsistencyReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_consistent: bool
    violation_count: int = 0
    violations: list[str] = Field(default_factory=list)
    structural_contradictions: list[str] = Field(default_factory=list)
    derived_link_count: int = 0
    ai_status: str = "ok"
    faithfulness_score: float | None = None
    gnn_llm_path_overlap: float | None = None
    neural_divergence_alerts: list[str] = Field(default_factory=list)


class FaithfulnessItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entity_id: str
    kind: str
    label: str
    delta_risk: float = Field(ge=0.0)
    is_cited: bool = False


class FaithfulnessReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    finding_id: str
    baseline_score: float
    combined_drop: float = Field(ge=0.0)
    faithfulness_score: float = Field(ge=0.0, le=1.0)
    is_faithful: bool = True
    top_bottlenecks: list[FaithfulnessItem] = Field(default_factory=list)


def derive_indirect_links(
    context: EvidenceContext,
    *,
    fixed_point: bool = False,
    max_depth: int = 3,
) -> list[EvidenceEdge]:
    """Derive type-safe Company <-> Company indirect links without mutating Neo4j schema.

    When fixed_point=True, iteratively runs fixed-point forward chaining up to max_depth
    for TRANSITIVE_TRADE_CHAIN and SYNDICATE_LINK while keeping depth-1 links intact.
    Every derived edge carries properties['derived'] = True and 'derivation_rule'.
    """
    nodes = {node.id: node for node in context.nodes}
    derived: list[EvidenceEdge] = []
    seen_keys: set[tuple[str, str, str, str]] = set()

    # 1. Shared identity rules: BankAccount, Address, Person -> symmetric Company <-> Company link.
    for rel_type, target_label, derived_type, rule_id in _SHARED_IDENTITY_RULES:
        by_identity: dict[str, set[str]] = defaultdict(set)
        for edge in context.edges:
            if edge.type != rel_type:
                continue
            src = nodes.get(edge.source)
            dst = nodes.get(edge.target)
            if src is None or dst is None:
                continue
            if "Company" in src.labels and target_label in dst.labels:
                by_identity[dst.id].add(src.id)
            elif "Company" in dst.labels and target_label in src.labels:
                by_identity[src.id].add(dst.id)

        for via_id, companies in sorted(by_identity.items()):
            ordered = sorted(companies)
            if len(ordered) < 2:
                continue
            for idx, comp_a in enumerate(ordered):
                for comp_b in ordered[idx + 1:]:
                    key = (comp_a, comp_b, derived_type, via_id)
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    derived.append(EvidenceEdge(
                        id=f"derived:{derived_type}:{comp_a}:{comp_b}:{via_id}",
                        source=comp_a,
                        target=comp_b,
                        type=derived_type,
                        properties={
                            "derived": True,
                            "derivation_rule": rule_id,
                            "derivation_depth": 1,
                            "via_node_id": via_id,
                            "via_label": target_label,
                        },
                    ))

    # 2. Direct invoice trade projection: Company -[:ISSUED]-> Invoice -[:RECEIVED_BY]-> Company.
    issuer_by_inv: dict[str, set[str]] = defaultdict(set)
    buyer_by_inv: dict[str, set[str]] = defaultdict(set)
    for edge in context.edges:
        src = nodes.get(edge.source)
        dst = nodes.get(edge.target)
        if src is None or dst is None:
            continue
        if edge.type == "ISSUED" and "Company" in src.labels and "Invoice" in dst.labels:
            issuer_by_inv[dst.id].add(src.id)
        elif edge.type == "RECEIVED_BY" and "Invoice" in src.labels and "Company" in dst.labels:
            buyer_by_inv[src.id].add(dst.id)

    for inv_id in sorted(set(issuer_by_inv) & set(buyer_by_inv)):
        for seller in sorted(issuer_by_inv[inv_id]):
            for buyer in sorted(buyer_by_inv[inv_id]):
                if seller == buyer:
                    continue
                key = (seller, buyer, "INDIRECT_TRADE_LINK", inv_id)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                derived.append(EvidenceEdge(
                    id=f"derived:INDIRECT_TRADE_LINK:{seller}:{buyer}:{inv_id}",
                    source=seller,
                    target=buyer,
                    type="INDIRECT_TRADE_LINK",
                    properties={
                        "derived": True,
                        "derivation_rule": "R_DERIVED_INVOICE_TRADE",
                        "derivation_depth": 1,
                        "via_node_id": inv_id,
                        "via_label": "Invoice",
                    },
                ))

    if not fixed_point or max_depth < 2:
        return derived

    # 3. Fixed-point forward chaining (depth 2..max_depth): transitive trade chains & syndicate clusters.
    trade_pairs = {(e.source, e.target) for e in derived if e.type == "INDIRECT_TRADE_LINK"}
    id_pairs: set[tuple[str, str]] = set()
    for e in derived:
        if e.type in {"SHARED_BANK_LINK", "SHARED_ADDRESS_LINK", "SHARED_DIRECTOR_LINK"}:
            a, b = sorted((e.source, e.target))
            id_pairs.add((a, b))

    for depth in range(2, min(max_depth, 3) + 1):
        new_edges: list[EvidenceEdge] = []
        conf = round(0.85 ** depth, 3)

        # 3a. Transitive trade chain: (A -> B) and (B -> C) => TRANSITIVE_TRADE_CHAIN(A -> C via B)
        out_map: dict[str, set[str]] = defaultdict(set)
        for src_id, dst_id in sorted(trade_pairs):
            out_map[src_id].add(dst_id)
        for comp_a in sorted(out_map):
            for comp_b in sorted(out_map[comp_a]):
                for comp_c in sorted(out_map.get(comp_b, ())):
                    if comp_a == comp_c or (comp_a, comp_c) in trade_pairs:
                        continue
                    key = (comp_a, comp_c, "TRANSITIVE_TRADE_CHAIN", comp_b)
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    new_edges.append(EvidenceEdge(
                        id=f"derived:TRANSITIVE_TRADE_CHAIN:{comp_a}:{comp_c}:{comp_b}",
                        source=comp_a,
                        target=comp_c,
                        type="TRANSITIVE_TRADE_CHAIN",
                        properties={
                            "derived": True,
                            "derivation_rule": "R_DERIVED_TRANSITIVE_TRADE",
                            "derivation_depth": depth,
                            "via_node_id": comp_b,
                            "via_label": "Company",
                            "confidence": conf,
                        },
                    ))
                    trade_pairs.add((comp_a, comp_c))

        # 3b. Syndicate link: shared identity triangle completion A <-> B <-> C => SYNDICATE_LINK(A <-> C)
        id_adj: dict[str, set[str]] = defaultdict(set)
        for a, b in sorted(id_pairs):
            id_adj[a].add(b)
            id_adj[b].add(a)
        for comp_a in sorted(id_adj):
            for comp_b in sorted(id_adj[comp_a]):
                for comp_c in sorted(id_adj.get(comp_b, ())):
                    if comp_a >= comp_c:
                        continue
                    pair = (comp_a, comp_c)
                    if pair in id_pairs:
                        continue
                    key = (comp_a, comp_c, "SYNDICATE_LINK", comp_b)
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    new_edges.append(EvidenceEdge(
                        id=f"derived:SYNDICATE_LINK:{comp_a}:{comp_c}:{comp_b}",
                        source=comp_a,
                        target=comp_c,
                        type="SYNDICATE_LINK",
                        properties={
                            "derived": True,
                            "derivation_rule": "R_DERIVED_SYNDICATE_CONTROL",
                            "derivation_depth": depth,
                            "via_node_id": comp_b,
                            "via_label": "Company",
                            "confidence": conf,
                        },
                    ))
                    id_pairs.add(pair)

        if not new_edges:
            break
        derived.extend(new_edges)

    return derived


def detect_structural_contradictions(context: EvidenceContext) -> list[str]:
    """Detect domain/structural graph contradictions (Section 3.2.3 inspired)."""
    contradictions: list[str] = []
    nodes_by_id = {n.id: n for n in context.nodes}

    # S1: Self-invoice (Company issued and received the same Invoice).
    issued_by_inv: dict[str, set[str]] = defaultdict(set)
    received_by_inv: dict[str, set[str]] = defaultdict(set)
    adjust_pairs: set[tuple[str, str]] = set()
    alloc_by_inv: dict[str, float] = defaultdict(float)

    for edge in context.edges:
        if edge.type == "ISSUED":
            issued_by_inv[edge.target].add(edge.source)
        elif edge.type == "RECEIVED_BY":
            received_by_inv[edge.source].add(edge.target)
        elif edge.type == "ADJUSTS":
            adjust_pairs.add((edge.source, edge.target))
            if edge.source == edge.target:
                contradictions.append(
                    f"S2_CYCLIC_ADJUSTMENT: Hóa đơn {edge.source} tự điều chỉnh chính nó."
                )
        elif edge.type == "ALLOCATED_TO":
            amt = edge.properties.get("allocated_amount")
            if amt is None:
                alloc_node = nodes_by_id.get(edge.source)
                if alloc_node is not None:
                    amt = alloc_node.properties.get("allocated_amount")
            try:
                if amt is not None:
                    alloc_by_inv[edge.target] += float(amt)
            except (TypeError, ValueError):
                pass

    for inv_id in sorted(set(issued_by_inv) & set(received_by_inv)):
        overlap = sorted(issued_by_inv[inv_id] & received_by_inv[inv_id])
        if overlap:
            contradictions.append(
                f"S1_SELF_INVOICE: Hóa đơn {inv_id} vừa do {overlap[0]} phát hành vừa do chính đơn vị này nhận."
            )

    seen_adj: set[tuple[str, str]] = set()
    for a, b in sorted(adjust_pairs):
        if a != b and (b, a) in adjust_pairs:
            pair = tuple(sorted((a, b)))
            if pair not in seen_adj:
                seen_adj.add(pair)
                contradictions.append(
                    f"S2_CYCLIC_ADJUSTMENT: Cặp hóa đơn {pair[0]} <-> {pair[1]} điều chỉnh vòng lẫn nhau."
                )

    for inv_id, total_alloc in sorted(alloc_by_inv.items()):
        inv_node = nodes_by_id.get(inv_id)
        if inv_node is None:
            continue
        raw_total = inv_node.properties.get("total_amount")
        try:
            inv_total = float(raw_total) if raw_total is not None else 0.0
        except (TypeError, ValueError):
            inv_total = 0.0
        if inv_total > 0.0 and total_alloc > inv_total * 1.05:
            contradictions.append(
                f"S3_OVER_ALLOCATION: Tổng tiền phân bổ ({total_alloc:,.0f}) vào {inv_id} vượt giá trị hóa đơn ({inv_total:,.0f})."
            )

    return contradictions


def _node_label(node: Any) -> str:
    props = node.properties or {}
    return str(
        props.get("name")
        or props.get("tax_id")
        or props.get("account_number")
        or props.get("invoice_key")
        or props.get("address_key")
        or props.get("uid")
        or node.id
    )


def _context_evidence_score(finding: dict[str, Any], context: EvidenceContext) -> float:
    from .graph_audit import GraphAuditAgent

    base = float(finding.get("risk_score", 50.0))
    if not context.edges:
        return round(0.45 * base, 3)
    fuzzy_map = GraphAuditAgent.propagate_fuzzy_risk([context], [finding], steps=3)
    fuzzy_vals = [score * (1.0 - 0.5 * disc) for score, disc in fuzzy_map.values()]
    max_fuzzy = max(fuzzy_vals, default=0.0)
    derived = derive_indirect_links(context, fixed_point=True, max_depth=3)
    derived_boost = min(25.0, 4.5 * len(derived))
    edge_support = min(15.0, 1.5 * len(context.edges))
    return round(min(100.0, 0.45 * base + 0.35 * max_fuzzy + derived_boost + edge_support), 3)


def evaluate_trace_faithfulness(
    finding: dict[str, Any],
    context: EvidenceContext,
    *,
    cited_node_ids: list[str] | None = None,
    cited_edge_ids: list[str] | None = None,
    gnn_path_ids: list[str] | None = None,
    max_candidates: int = 12,
) -> FaithfulnessReport:
    """Measure counterfactual Delta-Risk by masking cited/evidence and FinHRM-GNN entities."""
    fid = str(finding.get("finding_id") or context.finding_id or "UNIDENTIFIED")
    baseline = _context_evidence_score(finding, context)
    nodes_by_id = {n.id: n for n in context.nodes}
    edges_by_id = {e.id: e for e in context.edges}

    cited_nodes_set = {nid for nid in (cited_node_ids or []) if nid in nodes_by_id}
    cited_edges_set = {eid for eid in (cited_edge_ids or []) if eid in edges_by_id}
    has_explicit_citations = bool(cited_nodes_set or cited_edges_set)

    cand_nodes = sorted(cited_nodes_set)[:max_candidates] if has_explicit_citations else [n.id for n in context.nodes[:max_candidates]]
    cand_edges = sorted(cited_edges_set)[:max_candidates] if has_explicit_citations else []
    for gid in gnn_path_ids or []:
        if gid in nodes_by_id and gid not in cand_nodes and len(cand_nodes) < max_candidates:
            cand_nodes.append(gid)
        elif gid in edges_by_id and gid not in cand_edges and len(cand_edges) < max_candidates:
            cand_edges.append(gid)

    items: list[FaithfulnessItem] = []
    for nid in cand_nodes:
        masked_ctx = EvidenceContext(
            finding_id=context.finding_id,
            nodes=[n for n in context.nodes if n.id != nid],
            edges=[e for e in context.edges if e.source != nid and e.target != nid],
        )
        drop = round(max(0.0, baseline - _context_evidence_score(finding, masked_ctx)), 3)
        items.append(FaithfulnessItem(
            entity_id=nid,
            kind="node",
            label=_node_label(nodes_by_id[nid]),
            delta_risk=drop,
            is_cited=nid in cited_nodes_set,
        ))

    for eid in cand_edges:
        edge = edges_by_id[eid]
        masked_ctx = EvidenceContext(
            finding_id=context.finding_id,
            nodes=context.nodes,
            edges=[e for e in context.edges if e.id != eid],
        )
        drop = round(max(0.0, baseline - _context_evidence_score(finding, masked_ctx)), 3)
        items.append(FaithfulnessItem(
            entity_id=eid,
            kind="edge",
            label=f"{edge.type}: {edge.source} -> {edge.target}",
            delta_risk=drop,
            is_cited=True,
        ))

    if has_explicit_citations:
        all_masked = EvidenceContext(
            finding_id=context.finding_id,
            nodes=[n for n in context.nodes if n.id not in cited_nodes_set],
            edges=[
                e for e in context.edges
                if e.id not in cited_edges_set and e.source not in cited_nodes_set and e.target not in cited_nodes_set
            ],
        )
        combined_drop = round(max(0.0, baseline - _context_evidence_score(finding, all_masked)), 3)
    else:
        combined_drop = max((item.delta_risk for item in items), default=0.0)

    denom = max(5.0, baseline * 0.25)
    faithfulness_score = round(min(1.0, combined_drop / denom), 3) if context.edges else 1.0

    is_faithful = True
    if has_explicit_citations and len(context.edges) >= 2 and combined_drop < 0.05:
        for n in context.nodes[:max_candidates]:
            if n.id in cited_nodes_set:
                continue
            probe_ctx = EvidenceContext(
                finding_id=context.finding_id,
                nodes=[x for x in context.nodes if x.id != n.id],
                edges=[e for e in context.edges if e.source != n.id and e.target != n.id],
            )
            if (baseline - _context_evidence_score(finding, probe_ctx)) >= 1.0:
                is_faithful = False
                break

    items.sort(key=lambda it: (-it.delta_risk, it.entity_id))
    return FaithfulnessReport(
        finding_id=fid,
        baseline_score=baseline,
        combined_drop=round(combined_drop, 3),
        faithfulness_score=faithfulness_score,
        is_faithful=is_faithful,
        top_bottlenecks=items[:8],
    )


def audit_reasoning_consistency(
    assessment: RiskAssessment | dict[str, Any],
    ai_draft: LocalReasoningDraft | dict[str, Any] | None,
    context: EvidenceContext | None,
    *,
    derived_links: list[EvidenceEdge] | None = None,
    faithfulness_score: float | None = None,
    gnn_audit: dict[str, Any] | None = None,
    risk_ensemble: dict[str, Any] | None = None,
) -> ConsistencyReport:
    """Audit 3-way consistency across deterministic CRO, GraphRiskGNN/Ensemble, and LLM drafts."""
    derived_count = len(derived_links) if derived_links is not None else (
        len(derive_indirect_links(context)) if context is not None else 0
    )
    contradictions = detect_structural_contradictions(context) if context is not None else []
    assess_dict = assessment.model_dump(mode="json") if isinstance(assessment, RiskAssessment) else dict(assessment)
    risk_score = float(assess_dict.get("risk_score", 0.0))
    rule_id = str((assess_dict.get("source_finding") or {}).get("rule_id") or "")

    neural_alerts: list[str] = []
    if isinstance(gnn_audit, dict) and gnn_audit.get("model_status") == "loaded":
        gnn_max = float(gnn_audit.get("max_gnn_risk", 0.0))
        diff_gnn = abs(risk_score - gnn_max)
        if diff_gnn >= 40.0:
            scope_note = (
                " (GraphRiskGNN chấm chủ yếu cấp Doanh nghiệp trong khi luật tập trung ở Hóa đơn)"
                if rule_id in {"R003", "R005", "R007"}
                else ""
            )
            neural_alerts.append(
                f"C5_NEURAL_DIVERGENCE_GNN: CRO tất định ({risk_score:.1f}/100) chênh lệch {diff_gnn:.1f} điểm so với GraphRiskGNN ({gnn_max:.1f}/100){scope_note}."
            )
    if isinstance(risk_ensemble, dict) and risk_ensemble.get("model_status") == "loaded":
        ens_max = float(risk_ensemble.get("max_risk_score", 0.0))
        diff_ens = abs(risk_score - ens_max)
        if diff_ens >= 40.0:
            neural_alerts.append(
                f"C5_NEURAL_DIVERGENCE_ENSEMBLE: CRO tất định ({risk_score:.1f}/100) chênh lệch {diff_ens:.1f} điểm so với Hybrid Ensemble ({ens_max:.1f}/100)."
            )

    if ai_draft is None:
        return ConsistencyReport(
            is_consistent=True,
            violation_count=0,
            violations=[],
            structural_contradictions=contradictions,
            derived_link_count=derived_count,
            ai_status="skipped",
            faithfulness_score=faithfulness_score,
            neural_divergence_alerts=neural_alerts,
        )

    draft_dict = ai_draft.model_dump(mode="json") if isinstance(ai_draft, LocalReasoningDraft) else dict(ai_draft)
    ai_status = str(draft_dict.get("status", "ok"))
    if ai_status != "ok":
        return ConsistencyReport(
            is_consistent=True,
            violation_count=0,
            violations=[],
            structural_contradictions=contradictions,
            derived_link_count=derived_count,
            ai_status=ai_status,
            faithfulness_score=faithfulness_score,
            neural_divergence_alerts=neural_alerts,
        )

    det_decision = str(assess_dict.get("decision", "REVIEW"))
    ai_decision = str(draft_dict.get("decision", ""))
    violations: list[str] = []

    # Rule C1: Severe contradiction (deterministic ESCALATE >= 85 downgraded by AI to REVIEW).
    if det_decision == "ESCALATE" and risk_score >= 85.0 and ai_decision == "REVIEW":
        violations.append(
            f"C1_SEVERITY_DOWNGRADE: Quyết định tất định là ESCALATE ({risk_score:.1f}/100) nhưng AI hạ xuống REVIEW."
        )

    # Rule C2: Unjustified escalation (deterministic REVIEW < 65 escalated by AI to ESCALATE).
    if det_decision == "REVIEW" and risk_score < 65.0 and ai_decision == "ESCALATE":
        violations.append(
            f"C2_UNJUSTIFIED_ESCALATION: Điểm tất định thấp ({risk_score:.1f}/100, REVIEW) nhưng AI đề xuất ESCALATE."
        )

    # Rule C3, C4 & C5: Citation grounding against EvidenceContext + GNN path overlap.
    gnn_overlap: float | None = None
    if context is not None:
        valid_nodes = {n.id for n in context.nodes}
        valid_edges = {e.id for e in context.edges}
        cited_nodes = list(draft_dict.get("cited_node_ids") or [])
        cited_edges = list(draft_dict.get("cited_edge_ids") or [])
        unknown_nodes = sorted(set(cited_nodes) - valid_nodes)
        unknown_edges = sorted(set(cited_edges) - valid_edges)
        if unknown_nodes or unknown_edges:
            violations.append(
                f"C3_UNKNOWN_CITATION: AI trích dẫn ID ngoài EvidenceContext (nodes={unknown_nodes}, edges={unknown_edges})."
            )
        if (valid_nodes or valid_edges) and not cited_nodes and not cited_edges:
            violations.append(
                "C4_EMPTY_CITATIONS: EvidenceContext có bằng chứng nhưng AI không trích dẫn nút/cạnh nào."
            )
        if isinstance(gnn_audit, dict) and gnn_audit.get("model_status") == "loaded":
            valid_all = valid_nodes | valid_edges
            gnn_path_set = {
                str(pid)
                for pid in (gnn_audit.get("top_explanation_path") or [])
                if str(pid) in valid_all
            }
            cited_set = (set(cited_nodes) | set(cited_edges)) & valid_all
            if gnn_path_set and cited_set:
                gnn_overlap = round(len(cited_set & gnn_path_set) / len(cited_set), 3)

    return ConsistencyReport(
        is_consistent=len(violations) == 0,
        violation_count=len(violations),
        violations=violations,
        structural_contradictions=contradictions,
        derived_link_count=derived_count,
        ai_status=ai_status,
        faithfulness_score=faithfulness_score,
        gnn_llm_path_overlap=gnn_overlap,
        neural_divergence_alerts=neural_alerts,
    )
