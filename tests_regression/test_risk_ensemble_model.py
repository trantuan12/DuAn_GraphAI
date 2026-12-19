"""Regression, leakage, native artifact, latency, and API contract tests for Hybrid Risk Ensemble."""

from __future__ import annotations

from datetime import date
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import numpy as np

from Tang_2_Graph_Engine.Task_2B.rules.repository import InvoiceRef, TradeEdge
from Tang_3_Multi_Agent.gnn_hrm import score_evidence_context_gnn
from Tang_3_Multi_Agent.models import EvidenceContext, EvidenceEdge, EvidenceNode
from Tang_3_Multi_Agent.risk_features import (
    FEATURE_NAMES,
    FORBIDDEN_FEATURE_KEYS,
    NUM_RISK_FEATURES,
    extract_subgraph_node_features,
)
from Tang_3_Multi_Agent.risk_scorer import (
    DEFAULT_RISK_ENSEMBLE_DIR,
    clear_risk_ensemble_cache,
    score_evidence_context_risk_ensemble,
)
from Tang_4_Dashboard import server

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_JSON = REPO_ROOT / "DU LIEU KIEM TRA" / "18-12" / "risk_auc_benchmark_results.json"


def _sample_company_invoice_context() -> EvidenceContext:
    nodes = [
        EvidenceNode(id="Company:01010001", labels=["Company"], properties={"tax_id": "01010001", "name": "Cong ty A"}),
        EvidenceNode(id="Company:01020002", labels=["Company"], properties={"tax_id": "01020002", "name": "Cong ty B"}),
        EvidenceNode(id="Company:01030003", labels=["Company"], properties={"tax_id": "01030003", "name": "Cong ty C"}),
        EvidenceNode(id="Invoice:INV-101", labels=["Invoice"], properties={"invoice_key": "INV-101", "total_amount": 450_000_000}),
        EvidenceNode(id="Invoice:INV-102", labels=["Invoice"], properties={"invoice_key": "INV-102", "total_amount": 320_000_000}),
        EvidenceNode(id="BankAccount:BA-77", labels=["BankAccount"], properties={"account_number": "BA-77", "bank_name": "Ngan hang X"}),
        EvidenceNode(id="Address:ADDR-9", labels=["Address"], properties={"address_key": "ADDR-9"}),
        EvidenceNode(id="Person:DIR-1", labels=["Person"], properties={"uid": "DIR-1", "name": "Nguyen Van X"}),
        EvidenceNode(id="PurchaseOrder:PO-1", labels=["PurchaseOrder"], properties={"po_number": "PO-1"}),
    ]
    edges = [
        EvidenceEdge(id="e-1", source="Company:01010001", target="Invoice:INV-101", type="ISSUED", properties={"amount": 450_000_000}),
        EvidenceEdge(id="e-2", source="Invoice:INV-101", target="Company:01020002", type="RECEIVED_BY", properties={"amount": 450_000_000}),
        EvidenceEdge(id="e-3", source="Company:01020002", target="Invoice:INV-102", type="ISSUED", properties={"amount": 320_000_000}),
        EvidenceEdge(id="e-4", source="Invoice:INV-102", target="Company:01030003", type="RECEIVED_BY", properties={"amount": 320_000_000}),
        EvidenceEdge(id="e-5", source="Invoice:INV-102", target="PurchaseOrder:PO-1", type="REFERENCES_PO"),
        EvidenceEdge(id="e-6", source="Company:01010001", target="BankAccount:BA-77", type="USES_BANK"),
        EvidenceEdge(id="e-7", source="Company:01020002", target="BankAccount:BA-77", type="USES_BANK"),
        EvidenceEdge(id="e-8", source="Company:01010001", target="Address:ADDR-9", type="REGISTERED_AT"),
        EvidenceEdge(id="e-9", source="Person:DIR-1", target="Company:01010001", type="DIRECTS"),
    ]
    return EvidenceContext(finding_id="FND-ENS-1", nodes=nodes, edges=edges)


class RiskFeatureAndZeroLeakageTests(unittest.TestCase):
    def test_zero_leakage_forbidden_keys_ignored_identically(self):
        clean_ctx = _sample_company_invoice_context()
        tainted_nodes = []
        for n in clean_ctx.nodes:
            props = dict(n.properties)
            for fk in FORBIDDEN_FEATURE_KEYS:
                props[fk] = "STRUCK OFF FRAUD SANCTIONED 1"
            tainted_nodes.append(EvidenceNode(id=n.id, labels=list(n.labels), properties=props))

        tainted_edges = []
        for e in clean_ctx.edges:
            eprops = dict(e.properties)
            for fk in FORBIDDEN_FEATURE_KEYS:
                eprops[fk] = "ILLEGAL"
            tainted_edges.append(EvidenceEdge(id=e.id, source=e.source, target=e.target, type=e.type, properties=eprops))

        tainted_ctx = EvidenceContext(finding_id=clean_ctx.finding_id, nodes=tainted_nodes, edges=tainted_edges)
        X_clean, _ = extract_subgraph_node_features(clean_ctx)
        X_tainted, _ = extract_subgraph_node_features(tainted_ctx)

        self.assertEqual(X_clean.shape, (len(clean_ctx.nodes), NUM_RISK_FEATURES))
        self.assertEqual(len(FEATURE_NAMES), NUM_RISK_FEATURES)
        self.assertTrue(np.isfinite(X_clean).all())
        self.assertTrue(np.array_equal(X_clean, X_tainted))


class RiskEnsembleRuntimeAndBenchmarkTests(unittest.TestCase):
    def test_honest_unavailable_when_model_dir_missing(self):
        ctx = _sample_company_invoice_context()
        missing_dir = Path(tempfile.gettempdir()) / "definitely_missing_risk_ensemble_99999"
        res = score_evidence_context_risk_ensemble(ctx, {"finding_id": ctx.finding_id}, model_dir=missing_dir)
        self.assertEqual(res["model_status"], "unavailable")
        self.assertEqual(res["max_risk_score"], 0.0)
        self.assertEqual(res["company_scores"], {})
        self.assertEqual(res["invoice_scores"], {})
        self.assertEqual(res["top_risk_factors"], [])

    @unittest.skipUnless(DEFAULT_RISK_ENSEMBLE_DIR.is_dir(), "Local ensemble models not installed")
    def test_native_non_pickle_artifacts_and_live_scoring(self):
        self.assertTrue(DEFAULT_RISK_ENSEMBLE_DIR.is_dir(), f"Missing {DEFAULT_RISK_ENSEMBLE_DIR}")
        for expected in ("lgbm_company.txt", "xgb_company.json", "lgbm_invoice.txt", "xgb_invoice.json", "ensemble_meta.json"):
            self.assertTrue((DEFAULT_RISK_ENSEMBLE_DIR / expected).is_file(), f"Missing {expected}")
        self.assertEqual(list(DEFAULT_RISK_ENSEMBLE_DIR.glob("*.pkl")), [])
        self.assertEqual(list(DEFAULT_RISK_ENSEMBLE_DIR.glob("*.pickle")), [])

        ctx = _sample_company_invoice_context()
        finding = {"finding_id": ctx.finding_id, "rule_id": "R002", "companies": ["01010001", "01020002"]}
        gnn_res = score_evidence_context_gnn(ctx, finding=finding)

        clear_risk_ensemble_cache()
        _ = score_evidence_context_risk_ensemble(ctx, finding=finding, gnn_result=gnn_res)
        warm = score_evidence_context_risk_ensemble(ctx, finding=finding, gnn_result=gnn_res)

        self.assertEqual(warm["model_status"], "loaded")
        self.assertLess(warm["latency_ms"], 100.0)
        self.assertIn("01010001", warm["company_scores"])
        self.assertIn("01020002", warm["company_scores"])
        self.assertIn("INV-101", warm["invoice_scores"])
        self.assertIn("INV-102", warm["invoice_scores"])
        self.assertAlmostEqual(warm["max_risk_score"], max(warm["max_company_risk"], warm["max_invoice_risk"]), places=2)
        self.assertGreater(len(warm["top_risk_factors"]), 0)
        self.assertTrue(all(f.get("label_vi") for f in warm["top_risk_factors"]))

    @unittest.skipUnless(BENCHMARK_JSON.is_file(), "Local benchmark results not installed")
    def test_held_out_benchmark_exceeds_v1_baseline_on_all_datasets(self):
        self.assertTrue(BENCHMARK_JSON.is_file(), f"Missing benchmark JSON: {BENCHMARK_JSON}")
        bench = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))
        comp = bench["company_risk_benchmark"]
        v1 = comp["finhrm_gnn_v1_baseline"]
        ens = comp["hybrid_ensemble"]

        self.assertGreater(ens["overall"]["auc_roc"], 0.85)
        self.assertGreater(ens["overall"]["auc_roc"], v1["overall"]["auc_roc"])

        diag_v1 = v1["diagnostic_per_dataset_test_auc"]
        for ds_name, v1_auc in diag_v1.items():
            self.assertGreater(
                ens["per_dataset"][ds_name]["auc_roc"],
                v1_auc,
                f"Expected hybrid_ensemble to beat v1 baseline on {ds_name}",
            )

        inv = bench["invoice_risk_benchmark"]["hybrid_ensemble"]
        self.assertGreater(inv["overall"]["auc_roc"], 0.80)


class RiskEnsembleDashboardContractTests(unittest.TestCase):
    def setUp(self) -> None:
        env = patch.dict(
            os.environ,
            {"NEO4J_PASSWORD": "", "GRAPHAI_AUTH_ENABLED": "false", "GRAPHAI_AUTH_TOKENS": ""},
            clear=False,
        )
        env.start()
        self.addCleanup(env.stop)
        self.client = TestClient(server.app)
        self.addCleanup(self.client.close)

    @unittest.skipUnless(DEFAULT_RISK_ENSEMBLE_DIR.is_dir(), "Local ensemble models not installed")
    def test_investigate_attaches_risk_ensemble_distinct_from_cro_and_gnn(self):
        ctx = _sample_company_invoice_context()
        nodes_by_id = {n.id: n.model_dump(mode="json") for n in ctx.nodes}
        edges_by_id = {e.id: e.model_dump(mode="json") for e in ctx.edges}
        path_rows = [
            {
                "nodes": [nodes_by_id["Company:01010001"], nodes_by_id["Invoice:INV-101"], nodes_by_id["Company:01020002"]],
                "edges": [edges_by_id["e-1"], edges_by_id["e-2"]],
            },
            {
                "nodes": [nodes_by_id["Company:01010001"], nodes_by_id["BankAccount:BA-77"], nodes_by_id["Company:01020002"]],
                "edges": [edges_by_id["e-6"], edges_by_id["e-7"]],
            },
            {
                "nodes": [nodes_by_id["Company:01010001"], nodes_by_id["Address:ADDR-9"]],
                "edges": [edges_by_id["e-8"]],
            },
        ]
        driver, tx = MagicMock(), MagicMock()
        tx.run.return_value = path_rows
        driver.session.return_value.__enter__.return_value.execute_read.side_effect = lambda fn: fn(tx)

        class _StubRepo:
            def trade_edges(self):
                return [
                    TradeEdge("01010001", "01020002", (InvoiceRef("INV-101", date(2026, 2, 1), 450_000_000.0),))
                ]

        fake_findings = [
            {
                "finding_id": "FND-ENS-1",
                "rule_id": "R002",
                "risk_type": "SHARED_BANK_COLLUSION",
                "risk_score": 82.0,
                "companies": ["01010001", "01020002"],
                "explanation": "Shared bank check",
            }
        ]

        with (
            patch.object(server, "get_findings", return_value=fake_findings),
            patch.object(server, "_get_neo4j_driver", return_value=driver),
            patch.object(server, "_repository", return_value=_StubRepo()),
            patch("Tang_4_Dashboard.server.DashboardSmartReasoner.reason", side_effect=RuntimeError("offline")),
        ):
            resp = self.client.post("/api/workflow/investigate", json={"finding_id": "FND-ENS-1"})

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ASSESSED")
        self.assertEqual(body["gnn_audit"]["model_status"], "loaded")
        self.assertEqual(body["risk_ensemble"]["model_status"], "loaded")
        self.assertIn("01010001", body["risk_ensemble"]["company_scores"])
        self.assertIn("INV-101", body["risk_ensemble"]["invoice_scores"])
        self.assertIn("deterministic_rule", body["decision_comparison"])
        self.assertIn("finhrm_gnn", body["decision_comparison"])
        self.assertIn("risk_ensemble", body["decision_comparison"])
        self.assertNotIn("ChiefRiskAgent", body["decision_comparison"]["risk_ensemble"]["title"])

        html = self.client.get("/").text
        self.assertIn('id="risk-ensemble-score-val"', html)
        self.assertIn('id="risk-ensemble-factors-list"', html)


if __name__ == "__main__":
    unittest.main()
