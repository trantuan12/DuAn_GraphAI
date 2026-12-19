"""LangGraph orchestration for Inspector, Graph Audit, Chief Risk and Symbolic Audit agents."""

from __future__ import annotations

import inspect
import math
import time
from typing import Any, Literal, TypedDict

from Tang_2_Graph_Engine.Task_2B.rules.models import RiskFinding
from Tang_2_Graph_Engine.Task_2B.rules.repository import GraphRepository

from .chief_risk import ChiefRiskAgent
from .evidence_retrieval import EvidenceSubgraphRetriever
from .graph_audit import GraphAuditAgent
from .inspector import InspectorAgent, RegistryProvider
from .symbolic_audit import (
    audit_reasoning_consistency,
    derive_indirect_links,
    evaluate_trace_faithfulness,
)

AIGateMode = Literal["always", "gray_zone", "never"]


class InvestigationState(TypedDict, total=False):
    findings: list[dict[str, Any]]
    registry_evidence: list[dict[str, Any]]
    graph_signals: list[dict[str, Any]]
    evidence_contexts: list[dict[str, Any]]
    derived_links: list[dict[str, Any]]
    gnn_audits: dict[str, dict[str, Any]]
    risk_ensembles: dict[str, dict[str, Any]]
    hl_cycle_log: list[dict[str, Any]]
    ai_drafts: list[dict[str, Any]]
    assessments: list[dict[str, Any]]
    consistency_reports: list[dict[str, Any]]
    faithfulness_reports: list[dict[str, Any]]
    reasoning_trace: list[dict[str, Any]]


def _signal_entropy(values: list[float]) -> float:
    positives = [float(v) for v in values if v > 0.0]
    if len(positives) <= 1:
        return 0.0
    total = sum(positives)
    if total <= 0.0:
        return 0.0
    entropy = -sum((v / total) * math.log(v / total) for v in positives)
    return round(entropy / math.log(len(positives)), 4)


class InvestigationWorkflow:
    def __init__(
        self,
        repository: GraphRepository,
        registry_provider: RegistryProvider | None = None,
        *,
        evidence_retriever: EvidenceSubgraphRetriever | None = None,
        local_reasoner: Any = None,
        ai_gate_mode: AIGateMode = "always",
        gray_zone_bounds: tuple[float, float] = (50.0, 85.0),
        enable_hl_loop: bool = False,
        max_hl_cycles: int = 3,
        use_fuzzy_tnorm: bool = False,
        gnn_scorer: Any = None,
    ):
        if ai_gate_mode not in {"always", "gray_zone", "never"}:
            raise ValueError(f"Unsupported ai_gate_mode: {ai_gate_mode!r}")
        if gray_zone_bounds[0] >= gray_zone_bounds[1]:
            raise ValueError(f"Invalid gray_zone_bounds: {gray_zone_bounds!r}")
        if not 1 <= max_hl_cycles <= 3:
            raise ValueError("max_hl_cycles must be between 1 and 3")
        self.repository = repository
        self.inspector = InspectorAgent(registry_provider)
        self.graph_auditor = GraphAuditAgent(gnn_scorer=gnn_scorer)
        self.use_fuzzy_tnorm = use_fuzzy_tnorm
        self.chief = ChiefRiskAgent(use_fuzzy_tnorm=use_fuzzy_tnorm)
        self.evidence_retriever = evidence_retriever or EvidenceSubgraphRetriever.from_repository(repository)
        self.local_reasoner = local_reasoner
        self.ai_gate_mode: AIGateMode = ai_gate_mode
        self.gray_zone_bounds = gray_zone_bounds
        self.enable_hl_loop = enable_hl_loop
        self.max_hl_cycles = max_hl_cycles
        self.graph = self._build_langgraph()

    def _inspect(self, state: InvestigationState) -> InvestigationState:
        t0 = time.perf_counter()
        companies = [tax_id for finding in state["findings"] for tax_id in finding.get("companies", [])]
        evidence = self.inspector.inspect(companies)
        trace = list(state.get("reasoning_trace", []))
        trace.append({
            "step": "inspector",
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "company_count": len(set(companies)),
            "evidence_count": len(evidence),
        })
        return {
            "registry_evidence": [item.model_dump(mode="json") for item in evidence],
            "reasoning_trace": trace,
        }

    @staticmethod
    def _compute_risk_ensembles(
        contexts: list[Any],
        findings: list[dict[str, Any]],
        gnn_audits: dict[str, dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        finding_by_id = {
            str(item.get("finding_id") or "UNIDENTIFIED"): item
            for item in findings
        }
        ensembles: dict[str, dict[str, Any]] = {}
        try:
            from .risk_scorer import score_evidence_context_risk_ensemble
        except Exception:
            return ensembles
        for ctx in contexts:
            fid = ctx.finding_id
            try:
                ensembles[fid] = score_evidence_context_risk_ensemble(
                    ctx,
                    finding=finding_by_id.get(fid),
                    gnn_result=gnn_audits.get(fid),
                )
            except Exception as exc:
                ensembles[fid] = {
                    "model_status": "unavailable",
                    "scorer_name": "Hybrid_GraphTabular_RiskEnsemble",
                    "error": type(exc).__name__,
                    "max_risk_score": 0.0,
                    "max_company_risk": 0.0,
                    "max_invoice_risk": 0.0,
                    "company_scores": {},
                    "invoice_scores": {},
                    "node_scores": {},
                    "component_breakdown": {"lightgbm": 0.0, "xgboost": 0.0, "finhrm_gnn": 0.0, "weights": {}},
                    "top_risk_factors": [],
                    "latency_ms": 0.0,
                }
        return ensembles

    def _audit(self, state: InvestigationState) -> InvestigationState:
        from .models import EvidenceContext, RegistryEvidence

        t0 = time.perf_counter()
        trace = list(state.get("reasoning_trace", []))
        findings = state["findings"]
        hl_cycle_log: list[dict[str, Any]] = []

        if not self.enable_hl_loop:
            contexts = [self.evidence_retriever.retrieve(finding) for finding in findings]
            signals, gnn_audits = self.graph_auditor.analyze_with_details(
                self.repository,
                contexts,
                findings=findings,
            )
            risk_ensembles = self._compute_risk_ensembles(contexts, findings, gnn_audits)
            derived_links: list[dict[str, Any]] = []
            for ctx in contexts:
                for edge in derive_indirect_links(ctx):
                    derived_links.append({
                        "finding_id": ctx.finding_id,
                        **edge.model_dump(mode="json"),
                    })
            trace.append({
                "step": "graph_audit",
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "context_count": len(contexts),
                "signal_count": len(signals),
                "derived_link_count": len(derived_links),
            })
            return {
                "graph_signals": [item.model_dump(mode="json") for item in signals],
                "evidence_contexts": [item.model_dump(mode="json") for item in contexts],
                "derived_links": derived_links,
                "gnn_audits": gnn_audits,
                "risk_ensembles": risk_ensembles,
                "hl_cycle_log": [],
                "reasoning_trace": trace,
            }

        # Hierarchical two-speed H/L loop with ACT early halting (Sections 1.4.2 & 4.3-4.6 inspired).
        registry = [RegistryEvidence.model_validate(item) for item in state.get("registry_evidence", [])]
        hop_schedule = (2, 3, 4)[:self.max_hl_cycles]
        active_indices = list(range(len(findings)))
        contexts_by_idx: dict[int, EvidenceContext] = {}
        prev_edge_counts: dict[int, int] = {}
        signals = []
        gnn_audits: dict[str, dict[str, Any]] = {}

        for cycle_idx, hop in enumerate(hop_schedule, start=1):
            c_t0 = time.perf_counter()
            # Module L (fast graph executor): expand active findings to `hop`.
            for i in active_indices:
                contexts_by_idx[i] = self.evidence_retriever.retrieve(findings[i], hop_limit_override=hop)

            ordered_contexts = [contexts_by_idx[i] for i in range(len(findings)) if i in contexts_by_idx]
            active_contexts = [contexts_by_idx[i] for i in active_indices]
            active_findings = [findings[i] for i in active_indices]
            signals, cycle_gnn = self.graph_auditor.analyze_with_details(
                self.repository,
                active_contexts if cycle_idx > 1 else ordered_contexts,
                findings=active_findings if cycle_idx > 1 else findings,
            )
            gnn_audits.update(cycle_gnn)
            if cycle_idx > 1 and len(ordered_contexts) > len(active_contexts):
                # Keep full signal coverage across already-halted findings too
                signals = self.graph_auditor.analyze(self.repository, ordered_contexts, findings=findings)
            entropy = _signal_entropy([s.topology_risk + s.fuzzy_risk for s in signals])

            # Preliminary deterministic assessment and gray-zone/confidence gating.
            prelim_list = self.chief.assess(findings, registry, signals, ordered_contexts)
            prelim_by_fid = {a.finding_id: a for a in prelim_list}
            decisions: list[dict[str, Any]] = []
            next_active: list[int] = []
            for i in active_indices:
                fid = str(findings[i].get("finding_id") or "UNIDENTIFIED")
                ctx = contexts_by_idx[i]
                edge_cnt = len(ctx.edges)
                prev_cnt = prev_edge_counts.get(i, -1)
                edge_delta = edge_cnt - prev_cnt
                prev_edge_counts[i] = edge_cnt

                prelim = prelim_by_fid.get(fid)
                in_gz = self._in_gray_zone(prelim.model_dump(mode="json")) if prelim is not None else True
                conf = prelim.confidence if prelim is not None else 0.0

                gnn_res = gnn_audits.get(fid) or {}
                gnn_loaded = gnn_res.get("model_status") == "loaded"
                gnn_max = float(gnn_res.get("max_gnn_risk", 0.0))
                gnn_anomaly_expand = gnn_loaded and gnn_max >= 70 and in_gz
                should_halt = (
                    (not in_gz and conf >= 0.68 and len(ctx.paths) > 0)
                    or (cycle_idx > 1 and edge_delta == 0)
                    or (cycle_idx == len(hop_schedule))
                )
                reason = (
                    "clear_high_confidence" if (not in_gz and conf >= 0.68 and len(ctx.paths) > 0)
                    else "edge_saturation" if (cycle_idx > 1 and edge_delta == 0)
                    else "max_cycles_reached" if cycle_idx == len(hop_schedule)
                    else "gnn_anomaly_expand" if gnn_anomaly_expand
                    else "gray_zone_expand"
                )
                action = "HALT" if should_halt else "CONTINUE_EXPAND"
                decisions.append({
                    "finding_id": fid,
                    "action": action,
                    "reason": reason,
                    "confidence": round(conf, 3),
                    "gnn_max_risk": round(gnn_max, 2) if gnn_loaded else None,
                    "edge_count": edge_cnt,
                    "edge_delta": edge_delta,
                })
                if not should_halt:
                    next_active.append(i)

            cycle_ms = round((time.perf_counter() - c_t0) * 1000.0, 2)
            cycle_entry = {
                "cycle": cycle_idx,
                "hop_limit": hop,
                "active_before": len(active_indices),
                "halted_count": len(active_indices) - len(next_active),
                "continued_count": len(next_active),
                "entropy": entropy,
                "duration_ms": cycle_ms,
                "decisions": decisions,
            }
            hl_cycle_log.append(cycle_entry)
            trace.append({
                "step": f"hl_cycle_{cycle_idx}",
                "hop_limit": hop,
                "halted_count": cycle_entry["halted_count"],
                "continued_count": cycle_entry["continued_count"],
                "entropy": entropy,
                "duration_ms": cycle_ms,
            })
            active_indices = next_active
            if not active_indices:
                break

        contexts = [contexts_by_idx[i] for i in range(len(findings))]
        risk_ensembles = self._compute_risk_ensembles(contexts, findings, gnn_audits)
        derived_links = []
        for ctx in contexts:
            for edge in derive_indirect_links(ctx, fixed_point=True, max_depth=3):
                derived_links.append({
                    "finding_id": ctx.finding_id,
                    **edge.model_dump(mode="json"),
                })
        trace.append({
            "step": "graph_audit",
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "context_count": len(contexts),
            "signal_count": len(signals),
            "derived_link_count": len(derived_links),
            "hl_cycles_run": len(hl_cycle_log),
        })
        return {
            "graph_signals": [item.model_dump(mode="json") for item in signals],
            "evidence_contexts": [item.model_dump(mode="json") for item in contexts],
            "derived_links": derived_links,
            "gnn_audits": gnn_audits,
            "risk_ensembles": risk_ensembles,
            "hl_cycle_log": hl_cycle_log,
            "reasoning_trace": trace,
        }

    def _score(self, state: InvestigationState) -> InvestigationState:
        from .models import EvidenceContext, GraphSignal, RegistryEvidence

        t0 = time.perf_counter()
        registry = [RegistryEvidence.model_validate(item) for item in state.get("registry_evidence", [])]
        signals = [GraphSignal.model_validate(item) for item in state.get("graph_signals", [])]
        contexts = [EvidenceContext.model_validate(item) for item in state.get("evidence_contexts", [])]
        assessments = self.chief.assess(
            state["findings"],
            registry,
            signals,
            contexts,
            gnn_audits=state.get("gnn_audits"),
            risk_ensembles=state.get("risk_ensembles"),
        )
        trace = list(state.get("reasoning_trace", []))
        trace.append({
            "step": "chief_risk",
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "assessment_count": len(assessments),
        })
        return {
            "assessments": [item.model_dump(mode="json") for item in assessments],
            "reasoning_trace": trace,
        }

    def _in_gray_zone(self, assessment_dict: dict[str, Any]) -> bool:
        low, high = self.gray_zone_bounds
        score = float(assessment_dict.get("risk_score", 0.0))
        decision = str(assessment_dict.get("decision", "")).upper()
        return (low <= score < high) or (decision in {"REVIEW", "HOLD"})

    def _reason(self, state: InvestigationState) -> InvestigationState:
        from .models import EvidenceContext

        t0 = time.perf_counter()
        trace = list(state.get("reasoning_trace", []))
        if self.local_reasoner is None or self.ai_gate_mode == "never":
            trace.append({
                "step": "local_reasoner",
                "mode": self.ai_gate_mode,
                "invoked_count": 0,
                "skipped_count": len(state.get("findings", [])),
                "error_count": 0,
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            })
            return {"ai_drafts": [], "reasoning_trace": trace}

        contexts = {
            item.finding_id: item
            for item in (EvidenceContext.model_validate(raw) for raw in state.get("evidence_contexts", []))
        }
        assessments_by_id = {
            str(item.get("finding_id") or "UNIDENTIFIED"): item
            for item in state.get("assessments", [])
        }
        drafts: list[dict[str, Any]] = []
        invoked = 0
        skipped = 0
        errors = 0
        for finding in state["findings"]:
            finding_id = str(finding.get("finding_id") or "UNIDENTIFIED")
            if self.ai_gate_mode == "gray_zone":
                assessment_dict = assessments_by_id.get(finding_id)
                if assessment_dict is not None and not self._in_gray_zone(assessment_dict):
                    skipped += 1
                    drafts.append({
                        "finding_id": finding_id,
                        "status": "skipped_by_gate",
                        "gate_mode": "gray_zone",
                        "gate_reason": (
                            f"risk_score={float(assessment_dict.get('risk_score', 0.0)):.1f}, "
                            f"decision={assessment_dict.get('decision', '')}"
                        ),
                    })
                    continue
            invoked += 1
            try:
                gnn_audit = (state.get("gnn_audits") or {}).get(finding_id)
                risk_ensemble = (state.get("risk_ensembles") or {}).get(finding_id)
                reason_fn = self.local_reasoner.reason
                sig = inspect.signature(reason_fn)
                accepts_kwargs = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
                extra_kwargs: dict[str, Any] = {}
                if accepts_kwargs or "gnn_audit" in sig.parameters:
                    extra_kwargs["gnn_audit"] = gnn_audit
                if accepts_kwargs or "risk_ensemble" in sig.parameters:
                    extra_kwargs["risk_ensemble"] = risk_ensemble
                draft = reason_fn(finding, contexts[finding_id], **extra_kwargs)
                drafts.append({"status": "ok", **draft.model_dump(mode="json")})
            except Exception as exc:
                errors += 1
                drafts.append({
                    "finding_id": finding_id,
                    "status": "unavailable",
                    "error_type": type(exc).__name__,
                })
        trace.append({
            "step": "local_reasoner",
            "mode": self.ai_gate_mode,
            "invoked_count": invoked,
            "skipped_count": skipped,
            "error_count": errors,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })
        return {"ai_drafts": drafts, "reasoning_trace": trace}

    def _consistency_audit(self, state: InvestigationState) -> InvestigationState:
        from .models import EvidenceContext, EvidenceEdge, LocalReasoningDraft, RiskAssessment

        t0 = time.perf_counter()
        contexts = {
            item.finding_id: item
            for item in (EvidenceContext.model_validate(raw) for raw in state.get("evidence_contexts", []))
        }
        drafts_by_id = {
            str(item.get("finding_id") or "UNIDENTIFIED"): item
            for item in state.get("ai_drafts", [])
        }
        derived_by_id: dict[str, list[EvidenceEdge]] = {}
        for raw_link in state.get("derived_links", []):
            fid = str(raw_link.get("finding_id") or "UNIDENTIFIED")
            edge_payload = {k: v for k, v in raw_link.items() if k != "finding_id"}
            derived_by_id.setdefault(fid, []).append(EvidenceEdge.model_validate(edge_payload))

        reports: list[dict[str, Any]] = []
        faithfulness_reports: list[dict[str, Any]] = []
        total_violations = 0
        consistent_count = 0
        findings_by_id = {
            str(item.get("finding_id") or "UNIDENTIFIED"): item
            for item in state.get("findings", [])
        }
        gnn_audits = state.get("gnn_audits") or {}
        risk_ensembles = state.get("risk_ensembles") or {}
        for raw_assessment in state.get("assessments", []):
            assessment = RiskAssessment.model_validate(raw_assessment)
            ctx = contexts.get(assessment.finding_id)
            if ctx is None:
                continue
            raw_draft = drafts_by_id.get(assessment.finding_id)
            ai_draft: LocalReasoningDraft | None = None
            cited_nodes: list[str] | None = None
            cited_edges: list[str] | None = None
            if raw_draft and raw_draft.get("status") == "ok":
                draft_payload = {k: v for k, v in raw_draft.items() if k != "status"}
                ai_draft = LocalReasoningDraft.model_validate(draft_payload)
                cited_nodes = ai_draft.cited_node_ids
                cited_edges = ai_draft.cited_edge_ids

            gnn_audit = gnn_audits.get(assessment.finding_id)
            risk_ensemble = risk_ensembles.get(assessment.finding_id)
            finding_obj = findings_by_id.get(assessment.finding_id, assessment.source_finding)
            faith_report = evaluate_trace_faithfulness(
                finding_obj,
                ctx,
                cited_node_ids=cited_nodes,
                cited_edge_ids=cited_edges,
                gnn_path_ids=(gnn_audit or {}).get("top_explanation_path"),
            )
            faithfulness_reports.append(faith_report.model_dump(mode="json"))

            report = audit_reasoning_consistency(
                assessment,
                ai_draft,
                ctx,
                derived_links=derived_by_id.get(assessment.finding_id, []),
                faithfulness_score=faith_report.faithfulness_score,
                gnn_audit=gnn_audit,
                risk_ensemble=risk_ensemble,
            )
            if report.is_consistent:
                consistent_count += 1
            total_violations += len(report.violations)
            reports.append(report.model_dump(mode="json"))

        trace = list(state.get("reasoning_trace", []))
        trace.append({
            "step": "consistency_audit",
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "checked_count": len(reports),
            "consistent_count": consistent_count,
            "violation_count": total_violations,
        })
        return {
            "consistency_reports": reports,
            "faithfulness_reports": faithfulness_reports,
            "reasoning_trace": trace,
        }

    def _build_langgraph(self):
        try:
            from langgraph.graph import END, START, StateGraph
        except ImportError:
            return None
        builder = StateGraph(InvestigationState)
        builder.add_node("inspector", self._inspect)
        builder.add_node("graph_audit", self._audit)
        builder.add_node("chief_risk", self._score)
        builder.add_node("consistency_audit", self._consistency_audit)
        builder.add_edge(START, "inspector")
        builder.add_edge("inspector", "graph_audit")
        if self.local_reasoner is not None and self.ai_gate_mode == "gray_zone":
            builder.add_node("local_reasoner", self._reason)
            builder.add_edge("graph_audit", "chief_risk")
            builder.add_edge("chief_risk", "local_reasoner")
            builder.add_edge("local_reasoner", "consistency_audit")
        elif self.local_reasoner is not None and self.ai_gate_mode == "always":
            builder.add_node("local_reasoner", self._reason)
            builder.add_edge("graph_audit", "local_reasoner")
            builder.add_edge("local_reasoner", "chief_risk")
            builder.add_edge("chief_risk", "consistency_audit")
        else:
            builder.add_edge("graph_audit", "chief_risk")
            builder.add_edge("chief_risk", "consistency_audit")
        builder.add_edge("consistency_audit", END)
        return builder.compile()

    def run(self, findings: list[RiskFinding | dict[str, Any]]) -> InvestigationState:
        state: InvestigationState = {
            "findings": [
                item.model_dump(mode="json") if isinstance(item, RiskFinding) else dict(item)
                for item in findings
            ],
            "reasoning_trace": [],
        }
        if self.graph is not None:
            return self.graph.invoke(state)
        # Dependency-light fallback keeps unit tests and offline review usable.
        state.update(self._inspect(state))
        state.update(self._audit(state))
        if self.local_reasoner is not None and self.ai_gate_mode == "gray_zone":
            state.update(self._score(state))
            state.update(self._reason(state))
        elif self.local_reasoner is not None and self.ai_gate_mode == "always":
            state.update(self._reason(state))
            state.update(self._score(state))
        else:
            state.update(self._score(state))
        state.update(self._consistency_audit(state))
        return state
