"""Unit and regression tests for Tier 3 FinHRM-GNN (`gnn_hrm.py`) and real-data ablation artifacts."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import tempfile
import unittest

from pydantic import ValidationError
import torch

from Tang_2_Graph_Engine.Task_2B.rules.repository import InvoiceRef, TradeEdge
from Tang_3_Multi_Agent.risk_scorer import DEFAULT_RISK_ENSEMBLE_DIR
from Tang_3_Multi_Agent.gnn_hrm import (
    DEFAULT_CHECKPOINT_PATH,
    FORBIDDEN_INPUT_KEYS,
    GraphRiskGNN,
    clear_gnn_singleton_cache,
    collate_subgraphs,
    count_parameters,
    extract_explanation_path,
    featurize_evidence_context,
    fuzzy_negation,
    product_tconorm,
    product_tnorm,
    reichenbach_implication,
    score_evidence_context_gnn,
)
from Tang_3_Multi_Agent.graph_audit import GraphAuditAgent
from Tang_3_Multi_Agent.models import EvidenceContext, EvidenceEdge, EvidenceNode, GraphSignal

REPO_ROOT = Path(__file__).resolve().parents[1]
METRICS_JSON = REPO_ROOT / "Tang_3_Multi_Agent" / "train_model" / "result" / "finhrm_gnn" / "training_metrics.json"
ABLATION_JSON = REPO_ROOT / "DU LIEU KIEM TRA" / "18-12" / "gnn_ablation_results.json"
TRAIN_SCRIPT = REPO_ROOT / "Tang_3_Multi_Agent" / "train_model" / "train_gnn_hrm.py"


def _sample_audit_context() -> EvidenceContext:
    nodes = [
        EvidenceNode(id="Company:01010001", labels=["Company"], properties={"tax_id": "01010001", "name": "Cong ty A"}),
        EvidenceNode(id="Company:01020002", labels=["Company"], properties={"tax_id": "01020002", "name": "Cong ty B"}),
        EvidenceNode(id="Company:01030003", labels=["Company"], properties={"tax_id": "01030003", "name": "Cong ty C"}),
        EvidenceNode(id="Invoice:INV-101", labels=["Invoice"], properties={"invoice_key": "INV-101", "total_amount": 420_000_000}),
        EvidenceNode(id="BankAccount:BA-77", labels=["BankAccount"], properties={"account_number": "BA-77", "bank_name": "Bank X"}),
        EvidenceNode(id="Address:ADDR-9", labels=["Address"], properties={"address_key": "ADDR-9"}),
    ]
    edges = [
        EvidenceEdge(id="e-iss-1", source="Company:01010001", target="Invoice:INV-101", type="ISSUED"),
        EvidenceEdge(id="e-rec-1", source="Invoice:INV-101", target="Company:01020002", type="RECEIVED_BY"),
        EvidenceEdge(id="e-bnk-1", source="Company:01010001", target="BankAccount:BA-77", type="USES_BANK"),
        EvidenceEdge(id="e-bnk-2", source="Company:01020002", target="BankAccount:BA-77", type="USES_BANK"),
        EvidenceEdge(id="e-adr-1", source="Company:01020002", target="Address:ADDR-9", type="REGISTERED_AT"),
        EvidenceEdge(id="e-adr-2", source="Company:01030003", target="Address:ADDR-9", type="REGISTERED_AT"),
    ]
    return EvidenceContext(finding_id="FND-GNN-1", nodes=nodes, edges=edges)


class _StubRepo:
    def trade_edges(self):
        return [
            TradeEdge(
                "01010001",
                "01020002",
                (InvoiceRef("INV-101", date(2026, 8, 15), 420_000_000.0),),
            )
        ]


class GraphSignalContractTests(unittest.TestCase):
    def test_graph_signal_defaults_and_strict_schema(self):
        sig = GraphSignal(tax_id="01010001")
        self.assertEqual(sig.gnn_risk, 0.0)
        self.assertEqual(sig.gnn_explanation_path, [])
        self.assertEqual(sig.gnn_model_status, "unavailable")

        with self.assertRaises(ValidationError):
            GraphSignal(tax_id="01010001", gnn_risk=120.0)

        with self.assertRaises(ValidationError):
            GraphSignal(tax_id="01010001", unknown_extra_field=1)  # type: ignore[call-arg]


class FinHRMArchitectureAndSecurityTests(unittest.TestCase):
    def test_parameter_budget_and_all_ablation_modes(self):
        for mode in ("mlp_nograph", "gnn_norule", "full"):
            model = GraphRiskGNN(ablation_mode=mode)  # type: ignore[arg-type]
            self.assertFalse(hasattr(model, "planner_h"))
            params = count_parameters(model)
            self.assertLess(params, 250_000)
            self.assertGreater(params, 50_000)

            ctx = _sample_audit_context()
            sample = featurize_evidence_context(ctx, {"finding_id": ctx.finding_id, "rule_id": "R002", "companies": ["01010001"]})
            batch = collate_subgraphs([sample])
            out = model(batch)

            self.assertEqual(out["x_ans"].shape, (1, len(ctx.nodes)))
            self.assertTrue(torch.all((out["x_ans"] >= 0.0) & (out["x_ans"] <= 1.0)))
            self.assertTrue(torch.all((out["gnn_risk_100"] >= 0.0) & (out["gnn_risk_100"] <= 100.0)))
            self.assertTrue(torch.isfinite(out["rule_loss"]))

    def test_symbolic_fuzzy_operators_and_escrow_discount(self):
        a = torch.tensor([0.0, 0.5, 1.0])
        b = torch.tensor([1.0, 0.4, 0.2])
        self.assertTrue(torch.allclose(product_tnorm(a, b), torch.tensor([0.0, 0.2, 0.2])))
        self.assertTrue(torch.allclose(product_tconorm(a, b), torch.tensor([1.0, 0.7, 1.0])))
        self.assertTrue(torch.allclose(fuzzy_negation(a), torch.tensor([1.0, 0.5, 0.0])))
        self.assertTrue(torch.allclose(reichenbach_implication(a, b), torch.tensor([1.0, 0.7, 0.2])))

        # High-fanout escrow bank account (>=8 companies + ESCROW name) receives symbolic discount
        escrow_nodes = [
            EvidenceNode(id="BankAccount:ESC-1", labels=["BankAccount"], properties={"account_number": "ESC-1", "bank_name": "KHO BAC ESCROW GATEWAY"}),
        ] + [
            EvidenceNode(id=f"Company:E{i:02d}", labels=["Company"], properties={"tax_id": f"E{i:02d}"})
            for i in range(9)
        ]
        escrow_edges = [
            EvidenceEdge(id=f"ee-{i}", source=f"Company:E{i:02d}", target="BankAccount:ESC-1", type="USES_BANK")
            for i in range(9)
        ]
        esc_ctx = EvidenceContext(finding_id="F-ESC", nodes=escrow_nodes, edges=escrow_edges)
        esc_sample = featurize_evidence_context(esc_ctx, {"finding_id": "F-ESC", "rule_id": "R005"})
        self.assertGreaterEqual(float(esc_sample.escrow_discounts[0].item()), 0.40)

    def test_forbidden_ground_truth_keys_are_completely_ignored(self):
        clean_ctx = _sample_audit_context()
        clean_finding = {"finding_id": clean_ctx.finding_id, "rule_id": "R001", "companies": ["01010001"]}

        tainted_nodes = []
        for n in clean_ctx.nodes:
            props = dict(n.properties)
            for fk in FORBIDDEN_INPUT_KEYS:
                props[fk] = "FRAUD_CONFIRMED_100"
            tainted_nodes.append(EvidenceNode(id=n.id, labels=list(n.labels), properties=props))

        tainted_edges = []
        for e in clean_ctx.edges:
            eprops = dict(e.properties)
            for fk in FORBIDDEN_INPUT_KEYS:
                eprops[fk] = 1.0
            tainted_edges.append(EvidenceEdge(id=e.id, source=e.source, target=e.target, type=e.type, properties=eprops))

        tainted_ctx = EvidenceContext(finding_id=clean_ctx.finding_id, nodes=tainted_nodes, edges=tainted_edges)
        tainted_finding = {
            **clean_finding,
            "risk_label": "HIGH_FRAUD",
            "ground_truth": 1,
            "fraud_label": True,
            "cheat_type": "CIRCULAR_RING",
        }

        s_clean = featurize_evidence_context(clean_ctx, clean_finding)
        s_tainted = featurize_evidence_context(tainted_ctx, tainted_finding)
        self.assertTrue(torch.equal(s_clean.node_feats, s_tainted.node_feats))

    def test_gradient_x_input_explanation_path_valid_ids(self):
        torch.manual_seed(7)
        model = GraphRiskGNN(ablation_mode="full").eval()
        ctx = _sample_audit_context()
        sample = featurize_evidence_context(ctx, {"finding_id": ctx.finding_id, "rule_id": "R001", "companies": ["01010001"]})
        path, edge_attr = extract_explanation_path(model, sample, score_mode="audit")

        self.assertGreaterEqual(len(path), 3)
        self.assertEqual(len(path) % 2, 1)  # Alternating [node, edge, node, ...]
        valid_node_ids = {n.id for n in ctx.nodes}
        valid_edge_ids = {e.id for e in ctx.edges}
        for i, elem in enumerate(path):
            if i % 2 == 0:
                self.assertIn(elem, valid_node_ids)
            else:
                self.assertIn(elem, valid_edge_ids)
        self.assertEqual(set(edge_attr.keys()), valid_edge_ids)


class RuntimeHelperAndGraphAuditIntegrationTests(unittest.TestCase):
    def test_honest_unavailable_when_checkpoint_missing(self):
        ctx = _sample_audit_context()
        missing_ckpt = Path(tempfile.gettempdir()) / "definitely_missing_finhrm_ckpt_99999.pt"
        res = score_evidence_context_gnn(ctx, {"finding_id": ctx.finding_id}, checkpoint_path=missing_ckpt)
        self.assertEqual(res["model_status"], "unavailable")
        self.assertEqual(res["max_gnn_risk"], 0.0)
        self.assertEqual(res["node_scores"], {})
        self.assertEqual(res["company_scores"], {})
        self.assertEqual(res["top_explanation_path"], [])
        self.assertEqual(res["hl_pointer_trace"], [])

    def test_graph_audit_agent_populates_gnn_fields_without_changing_legacy_scores(self):
        ctx = _sample_audit_context()
        finding = {"finding_id": ctx.finding_id, "rule_id": "R001", "companies": ["01010001", "01020002"], "risk_score": 80.0}
        repo = _StubRepo()

        missing_ckpt = Path(tempfile.gettempdir()) / "missing_finhrm_ckpt_legacy_check.pt"
        sigs_unavail = GraphAuditAgent(gnn_checkpoint_path=missing_ckpt).analyze(repo, [ctx], findings=[finding])

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "temp_gnn.pt"
            torch.manual_seed(11)
            m = GraphRiskGNN(ablation_mode="full")
            torch.save({"config": m.config_dict(), "state_dict": m.state_dict()}, ckpt_path)
            clear_gnn_singleton_cache()

            sigs_loaded = GraphAuditAgent(gnn_checkpoint_path=ckpt_path).analyze(repo, [ctx], findings=[finding])

        by_tax_u = {s.tax_id: s for s in sigs_unavail}
        by_tax_l = {s.tax_id: s for s in sigs_loaded}
        self.assertEqual(set(by_tax_u.keys()), set(by_tax_l.keys()))

        for tax_id in by_tax_u:
            # Deterministic topology_risk and fuzzy_risk must remain 100% identical
            self.assertEqual(by_tax_u[tax_id].topology_risk, by_tax_l[tax_id].topology_risk)
            self.assertEqual(by_tax_u[tax_id].fuzzy_risk, by_tax_l[tax_id].fuzzy_risk)
            self.assertEqual(by_tax_u[tax_id].gnn_model_status, "unavailable")
            self.assertEqual(by_tax_l[tax_id].gnn_model_status, "loaded")
            self.assertGreater(by_tax_l[tax_id].gnn_risk, 0.0)
            self.assertTrue(len(by_tax_l[tax_id].gnn_explanation_path) >= 1)


class TrainedCheckpointAndAblationArtifactTests(unittest.TestCase):
    @unittest.skipUnless(DEFAULT_CHECKPOINT_PATH.is_file() or ABLATION_JSON.is_file(), "FinHRM checkpoint and ablation results are local only")
    def test_trained_checkpoint_and_real_ablation_metrics_verified(self):
        self.assertTrue(
            DEFAULT_CHECKPOINT_PATH.is_file(),
            f"Expected trained checkpoint at {DEFAULT_CHECKPOINT_PATH}",
        )
        self.assertTrue(METRICS_JSON.is_file(), f"Missing {METRICS_JSON}")
        self.assertTrue(ABLATION_JSON.is_file(), f"Missing {ABLATION_JSON}")

        # Verify zero synthetic fake identifiers in training script
        script_src = TRAIN_SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("CLUSTER-000", script_src)

        data = json.loads(ABLATION_JSON.read_text(encoding="utf-8"))
        self.assertEqual(data["real_data_provenance"]["synthetic_companies_generated"], 0)

        variants = data["ablation_variants"]
        expected_variants = ("MLP_NoGraph", "GNN_NoRule", "GNN_Reichenbach_Full")
        for v_name in expected_variants:
            self.assertIn(v_name, variants)
            self.assertLess(variants[v_name]["param_count"], 250_000)
            for qtype in ("1p", "2p", "3p", "2i", "2in", "4p"):
                self.assertIn(qtype, variants[v_name]["per_query_type"])

        full_m = variants["GNN_Reichenbach_Full"]
        mlp_m = variants["MLP_NoGraph"]
        norule_m = variants["GNN_NoRule"]

        self.assertGreater(full_m["filtered_mrr"], mlp_m["filtered_mrr"])
        self.assertGreater(full_m["ood_4p_mrr"], mlp_m["ood_4p_mrr"])
        self.assertLessEqual(full_m["rule_violation_rate_pct"], norule_m["rule_violation_rate_pct"])
        self.assertGreater(
            full_m["trace_faithfulness"]["delta_score_trace_drop"],
            full_m["trace_faithfulness"]["random_drop"],
        )

        # Verify default runtime singleton loads trained checkpoint cleanly
        clear_gnn_singleton_cache()
        ctx = _sample_audit_context()
        live_res = score_evidence_context_gnn(
            ctx,
            {"finding_id": ctx.finding_id, "rule_id": "R002", "companies": ["01010001"]},
        )
        self.assertEqual(live_res["model_status"], "loaded")
        self.assertEqual(
            set(live_res.keys()),
            {
                "model_status",
                "node_scores",
                "company_scores",
                "max_gnn_risk",
                "top_explanation_path",
                "hl_pointer_trace",
                "latency_ms",
                "risk_threshold",
                "risk_threshold_source",
                "checkpoint_sha256",
                "model_error",
            },
        )
        self.assertIn("01010001", live_res["company_scores"])
        self.assertEqual(live_res["hl_pointer_trace"], [])


class FinHRMSyncIntegrationTests(unittest.TestCase):
    def test_single_pass_workflow_hl_expansion_and_trimodal_audit(self):
        from unittest.mock import patch
        from Tang_3_Multi_Agent.chief_risk import ChiefRiskAgent
        from Tang_3_Multi_Agent.local_reasoner import OllamaLocalReasoner
        from Tang_3_Multi_Agent.models import LocalReasoningDraft
        from Tang_3_Multi_Agent.symbolic_audit import audit_reasoning_consistency
        from Tang_3_Multi_Agent.workflow import InvestigationWorkflow

        ctx = _sample_audit_context()
        # High GNN anomaly (>=70) while CRO is in gray zone (65..85 -> 60..75 with base=72)
        finding = {"finding_id": ctx.finding_id, "rule_id": "R002", "companies": ["01010001", "01020002"], "risk_score": 72.0}

        class _MockRetriever:
            def __init__(self):
                self.hops_seen: list[int | None] = []

            def retrieve(self, _finding, hop_limit_override=None):
                self.hops_seen.append(hop_limit_override)
                if hop_limit_override and hop_limit_override >= 3:
                    # Add 1 extra node on hop 3 so edge_delta != 0
                    extra_nodes = list(ctx.nodes) + [
                        EvidenceNode(id="BankAccount:BA-99", labels=["BankAccount"], properties={"account_number": "BA-99"})
                    ]
                    extra_edges = list(ctx.edges) + [
                        EvidenceEdge(id="e-bnk-99", source="Company:01030003", target="BankAccount:BA-99", type="USES_BANK")
                    ]
                    return EvidenceContext(finding_id=ctx.finding_id, nodes=extra_nodes, edges=extra_edges)
                return ctx

        class _MockReasoner:
            def __init__(self):
                self.seen_gnn = None
                self.seen_ens = None

            def reason(self, _finding, _evidence, *, gnn_audit=None, risk_ensemble=None):
                self.seen_gnn = gnn_audit
                self.seen_ens = risk_ensemble
                return LocalReasoningDraft(
                    finding_id=ctx.finding_id,
                    decision="HOLD",
                    confidence=0.88,
                    explanation_vi="Giải trình kiểm thử đồng bộ.",
                    cited_node_ids=["Company:01010001", "BankAccount:BA-77"],
                    cited_edge_ids=["e-bnk-1"],
                    missing_evidence=[],
                    model="graphai-qwen38-27b",
                    prompt_version="v2",
                    latency_ms=10.0,
                )

        fake_gnn = {
            "model_status": "loaded",
            "node_scores": {"Company:01010001": 88.5, "BankAccount:BA-77": 75.0},
            "company_scores": {"01010001": 88.5, "01020002": 40.0},
            "max_gnn_risk": 88.5,
            "top_explanation_path": ["Company:01010001", "e-bnk-1", "BankAccount:BA-77"],
            "hl_pointer_trace": [{"cycle": 1, "halt_prob": 0.0}, {"cycle": 2, "halt_prob": 1.0}],
            "latency_ms": 12.3,
        }
        retriever = _MockRetriever()
        reasoner = _MockReasoner()
        with patch("Tang_3_Multi_Agent.graph_audit.score_evidence_context_gnn", return_value=fake_gnn):
            wf = InvestigationWorkflow(
                _StubRepo(),
                evidence_retriever=retriever,
                local_reasoner=reasoner,
                enable_hl_loop=True,
                max_hl_cycles=3,
                use_fuzzy_tnorm=True,
            )
            state = wf.run([finding])

        # GNN >= 70 triggered gnn_anomaly_expand in cycle 1
        cycle1_dec = state["hl_cycle_log"][0]["decisions"][0]
        self.assertEqual(cycle1_dec["reason"], "gnn_anomaly_expand")
        self.assertEqual(cycle1_dec["action"], "CONTINUE_EXPAND")
        self.assertEqual(cycle1_dec["gnn_max_risk"], 88.5)
        self.assertEqual(retriever.hops_seen[:2], [2, 3])

        # Reasoner received GNN & Ensemble context from workflow state
        self.assertEqual(reasoner.seen_gnn["max_gnn_risk"], 88.5)
        self.assertIn("model_status", reasoner.seen_ens)

        # Deterministic CRO score preserved, parallel neuro_symbolic_score populated
        assessment = state["assessments"][0]
        det_signals = [GraphSignal.model_validate(s) for s in state["graph_signals"]]
        det_only = ChiefRiskAgent(use_fuzzy_tnorm=True).assess(
            [finding], [], det_signals, [ctx]
        )[0]
        self.assertEqual(assessment["risk_score"], det_only.risk_score)
        self.assertIsNotNone(assessment["neuro_symbolic_score"])
        self.assertEqual(assessment["gnn_summary"]["max_gnn_risk"], 88.5)

        # C5 path overlap & divergence alerts
        audit_report = state["consistency_reports"][0]
        self.assertTrue(audit_report["is_consistent"])
        self.assertEqual(audit_report["gnn_llm_path_overlap"], 1.0)

        diverged = audit_reasoning_consistency(
            assessment,
            LocalReasoningDraft(
                finding_id=ctx.finding_id,
                decision="HOLD",
                confidence=0.8,
                explanation_vi="Kiểm tra phân kỳ.",
                cited_node_ids=["Company:01030003"],
                cited_edge_ids=[],
                model="m",
                prompt_version="v2",
                latency_ms=1.0,
            ),
            ctx,
            gnn_audit={**fake_gnn, "max_gnn_risk": 10.0},
        )
        self.assertTrue(diverged.is_consistent)
        self.assertEqual(diverged.gnn_llm_path_overlap, 0.0)
        self.assertTrue(any("C5_NEURAL_DIVERGENCE_GNN" in msg for msg in diverged.neural_divergence_alerts))

        # Verify OllamaLocalReasoner prompt includes read-only neural_signals cleanly
        prompt = OllamaLocalReasoner._prompt(
            finding,
            ctx,
            compact=True,
            gnn_audit=fake_gnn,
            risk_ensemble=state["risk_ensembles"][ctx.finding_id],
        )
        self.assertIn('"neural_signals":', prompt)
        self.assertIn("Company:01010001", prompt)

    @unittest.skipUnless(DEFAULT_RISK_ENSEMBLE_DIR.is_dir(), "Local ensemble models not installed")
    def test_duplicate_invoice_risk_ensemble_breakdown_and_invoice_shap(self):
        from Tang_3_Multi_Agent.risk_scorer import score_evidence_context_risk_ensemble

        # Build an anomalous high-value / late-night duplicate invoice with benign low-risk companies
        nodes = [
            EvidenceNode(id="Company:01010001", labels=["Company"], properties={"tax_id": "01010001", "name": "Cty A"}),
            EvidenceNode(id="Company:01020002", labels=["Company"], properties={"tax_id": "01020002", "name": "Cty B"}),
            EvidenceNode(
                id="Invoice:INV-DUP-1",
                labels=["Invoice"],
                properties={"invoice_key": "INV-DUP-1", "total_amount": 950_000_000, "issue_date": "2026-10-01T23:55:00"},
            ),
            EvidenceNode(
                id="Invoice:INV-DUP-2",
                labels=["Invoice"],
                properties={"invoice_key": "INV-DUP-2", "total_amount": 950_000_000, "issue_date": "2026-10-01T23:56:00"},
            ),
        ]
        edges = [
            EvidenceEdge(id="e1", source="Company:01010001", target="Invoice:INV-DUP-1", type="ISSUED"),
            EvidenceEdge(id="e2", source="Invoice:INV-DUP-1", target="Company:01020002", type="RECEIVED_BY"),
            EvidenceEdge(id="e3", source="Company:01010001", target="Invoice:INV-DUP-2", type="ISSUED"),
            EvidenceEdge(id="e4", source="Invoice:INV-DUP-2", target="Company:01020002", type="RECEIVED_BY"),
        ]
        ctx = EvidenceContext(finding_id="DUPLICATE_INVOICE:test", nodes=nodes, edges=edges)
        fake_gnn = {
            "model_status": "loaded",
            "node_scores": {
                "Company:01010001": 12.0,
                "Company:01020002": 8.0,
                "Invoice:INV-DUP-1": 97.8,
                "Invoice:INV-DUP-2": 95.0,
            },
            "company_scores": {"01010001": 12.0, "01020002": 8.0},
            "max_gnn_risk": 12.0,
            "top_explanation_path": ["Company:01010001", "e1", "Invoice:INV-DUP-1"],
        }
        res = score_evidence_context_risk_ensemble(
            ctx,
            finding={"finding_id": ctx.finding_id, "rule_id": "R005"},
            gnn_result=fake_gnn,
        )
        self.assertEqual(res["model_status"], "loaded")
        bd = res["component_breakdown"]
        if bd.get("dominant_entity_type") == "invoice":
            expected_gnn_w = float((bd.get("invoice_weights") or {}).get("gnn", 0.0))
            self.assertAlmostEqual(bd["finhrm_gnn_weight"], expected_gnn_w, places=4)
            self.assertEqual(bd["finhrm_gnn_applied"], expected_gnn_w > 0.0)
            if expected_gnn_w > 0.0:
                self.assertGreater(bd["finhrm_gnn"], 0.0)
            else:
                self.assertEqual(bd["finhrm_gnn"], 0.0)
            self.assertTrue(
                all(str(f.get("entity_id", "")).startswith("Invoice:") for f in res["top_risk_factors"])
            )


if __name__ == "__main__":
    unittest.main()
