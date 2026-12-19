"""Evidence-grounded risk aggregation; never treats an alert as a legal verdict."""

from __future__ import annotations

import hashlib
from typing import Any

from .models import EvidenceContext, GraphSignal, RegistryEvidence, RiskAssessment


class ChiefRiskAgent:
    def __init__(self, *, use_fuzzy_tnorm: bool = False):
        self.use_fuzzy_tnorm = use_fuzzy_tnorm

    def assess(
        self,
        findings: list[dict[str, Any]],
        registry: list[RegistryEvidence],
        graph_signals: list[GraphSignal],
        evidence_contexts: list[EvidenceContext] | None = None,
        *,
        use_fuzzy_tnorm: bool | None = None,
        gnn_audits: dict[str, dict[str, Any]] | None = None,
        risk_ensembles: dict[str, dict[str, Any]] | None = None,
    ) -> list[RiskAssessment]:
        effective_tnorm = self.use_fuzzy_tnorm if use_fuzzy_tnorm is None else use_fuzzy_tnorm
        registry_by_tax = {item.tax_id: item for item in registry}
        signal_by_tax = {item.tax_id: item for item in graph_signals}
        context_by_finding = {item.finding_id: item for item in evidence_contexts or []}
        gnn_by_finding = gnn_audits or {}
        ensemble_by_finding = risk_ensembles or {}
        assessments: list[RiskAssessment] = []
        for finding in findings:
            companies = sorted(set(finding.get("companies") or []))
            registry_items = [registry_by_tax[item] for item in companies if item in registry_by_tax]
            signals = [signal_by_tax[item] for item in companies if item in signal_by_tax]
            base = float(finding.get("risk_score", 0))
            inactive_count = sum(item.status in {"INACTIVE", "NOT_FOUND"} for item in registry_items)
            inactive_boost = 8 * inactive_count
            topology = max((item.topology_risk for item in signals), default=0.0)
            if effective_tnorm:
                fuzzy_max = max((item.fuzzy_risk for item in signals), default=0.0)
                discount = max((item.exclusion_discount for item in signals), default=0.0)
                s_topo = min(1.0, (0.5 * topology + 0.5 * fuzzy_max) / 100.0) * (1.0 - 0.5 * discount)
                s_reg = min(0.4, 0.12 * inactive_count)
                corroboration = 1.0 - (1.0 - s_topo) * (1.0 - s_reg)
                score = min(100.0, 0.72 * base + 28.0 * corroboration)
            else:
                score = min(100.0, 0.82 * base + 0.18 * topology + inactive_boost)
            verified = sum(item.status != "UNAVAILABLE" for item in registry_items)
            confidence = min(1.0, 0.55 + 0.08 * len(finding.get("evidence") or {}) + 0.07 * verified)
            decision = "ESCALATE" if score >= 85 else "HOLD" if score >= 65 else "REVIEW"
            independent = finding.get("rule_id") == "GNN"
            if independent:
                # Do not count the screening score again as deterministic rule evidence.
                score, decision = base, "REVIEW"
            finding_id = str(finding.get("finding_id") or "UNIDENTIFIED")
            assessment_id = "RA-" + hashlib.sha256(finding_id.encode("utf-8")).hexdigest()[:16]

            # Parallel transparent Neuro-Symbolic score (never overrides deterministic `risk_score`/`decision`)
            gnn_raw = gnn_by_finding.get(finding_id) or {}
            ens_raw = ensemble_by_finding.get(finding_id) or {}
            gnn_loaded = gnn_raw.get("model_status") == "loaded"
            ens_loaded = ens_raw.get("model_status") == "loaded"
            gnn_max = float(gnn_raw.get("max_gnn_risk", max((s.gnn_risk for s in signals if s.gnn_model_status == "loaded"), default=0.0)))
            ens_max = float(ens_raw.get("max_risk_score", 0.0))

            neuro_symbolic_score: float | None = None
            if gnn_loaded and ens_loaded:
                neuro_symbolic_score = round(min(100.0, 0.55 * score + 0.25 * ens_max + 0.20 * gnn_max), 2)
            elif gnn_loaded:
                neuro_symbolic_score = round(min(100.0, 0.70 * score + 0.30 * gnn_max), 2)
            elif ens_loaded:
                neuro_symbolic_score = round(min(100.0, 0.65 * score + 0.35 * ens_max), 2)

            gnn_summary = (
                {
                    "model_status": "loaded",
                    "max_gnn_risk": round(gnn_max, 2),
                    "path_length": len(gnn_raw.get("top_explanation_path") or []),
                }
                if gnn_loaded
                else {}
            )
            ensemble_summary = (
                {
                    "model_status": "loaded",
                    "max_risk_score": round(ens_max, 2),
                    "max_company_risk": round(float(ens_raw.get("max_company_risk", 0.0)), 2),
                    "max_invoice_risk": round(float(ens_raw.get("max_invoice_risk", 0.0)), 2),
                    "dominant_entity_type": (ens_raw.get("component_breakdown") or {}).get("dominant_entity_type"),
                }
                if ens_loaded
                else {}
            )

            assessments.append(RiskAssessment(
                assessment_id=assessment_id,
                finding_id=finding_id,
                risk_score=round(score, 2),
                confidence=round(confidence, 2),
                decision=decision,
                explanation_vi=("GNN đề xuất đối chiếu chứng từ. Chưa có cảnh báo quy tắc cho cụm này."
                                if independent else
                    f"Cảnh báo {finding.get('rule_id', '?')} được tổng hợp từ điểm quy tắc {base:.1f}, "
                    f"tín hiệu tô-pô {topology:.1f} và {verified} kết quả đăng ký có thể xác minh. "
                    "Đây là chỉ báo sàng lọc, không phải kết luận gian lận hay kết luận pháp lý."
                ),
                registry_evidence=registry_items,
                graph_signals=signals,
                source_finding=finding,
                evidence_context=context_by_finding.get(finding_id),
                neuro_symbolic_score=None if independent else neuro_symbolic_score,
                gnn_summary=gnn_summary,
                ensemble_summary=ensemble_summary,
            ))
        return sorted(assessments, key=lambda item: (-item.risk_score, item.assessment_id))
