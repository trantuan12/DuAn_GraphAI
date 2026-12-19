import unittest
from unittest.mock import patch, MagicMock
from tempfile import TemporaryDirectory
from pathlib import Path

from Tang_2_Graph_Engine.Task_2B.rules.repository import TradeEdge, InvoiceRef
from Tang_3_Multi_Agent.gnn_priority import prioritize


def trades():
    return [TradeEdge(a+suffix, a+"B", (InvoiceRef("I"+a+suffix, None, 100),))
            for a in "ABC" for suffix in ("", "X", "Y")]


def scorer(ctx):
    p = ctx.paths[0]
    v = {"IA": 5, "IB": 90, "IC": 88}[p.node_ids[1].split(":")[1]]
    return dict(model_status="loaded", max_gnn_risk=v, company_scores={p.node_ids[0][8:]: v},
                top_explanation_path=[p.node_ids[0], p.edge_ids[0], p.node_ids[1]])


def rule(a, score):
    return dict(rule_id="R003", finding_id=a, companies=[a], invoices=["I"+a], risk_score=score)


class PriorityTests(unittest.TestCase):
    def test_gnn_draft_only_sees_invoice_edges(self):
        from Tang_4_Dashboard import server
        from Tang_3_Multi_Agent.models import EvidenceContext, EvidenceNode, EvidenceEdge
        ctx = EvidenceContext(finding_id="F", nodes=[
            EvidenceNode(id=k, labels=[k]) for k in ("Company", "Invoice", "Payment")
        ], edges=[
            EvidenceEdge(id="e", source="Company", target="Invoice", type="ISSUED"),
            EvidenceEdge(id="p", source="Payment", target="Invoice", type="SETTLES"),
        ])
        finding = {"rule_id": "GNN", "finding_id": "F", "risk_score": 89}
        with patch("Tang_3_Multi_Agent.local_reasoner.OllamaLocalReasoner.reason") as infer:
            server.DashboardSmartReasoner().reason(finding, ctx)
            bounded = infer.call_args.args[1]
            self.assertEqual({e.id for e in bounded.edges}, {"e"})
            self.assertNotIn("Payment", [n.id for n in bounded.nodes])
            self.assertIn("PAYMENT_NOT_VERIFIED", bounded.missing_evidence)

    def test_rank_and_independent(self):
        original = [rule("A", 99), rule("B", 85)]
        rows, info = prioritize(trades(), original, scorer, budget=1)
        self.assertEqual(rows[0]["finding_id"], "B")
        self.assertEqual(rows[0]["priority"], "ESCALATE")
        self.assertEqual(info["independent"], 1)
        self.assertNotIn("priority", original[0])
        self.assertEqual(rows[-1]["priority"], "REVIEW")
        self.assertEqual(rows[-1]["invoices"], ["IC", "ICX", "ICY"])
        self.assertEqual(rows, prioritize(trades()[::-1], original[::-1], scorer, budget=1)[0])

    def test_empty_rules_and_bad_path(self):
        rows, _ = prioritize(trades(), [], scorer)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r["priority"] == "REVIEW" for r in rows))
        self.assertFalse(prioritize(trades(), [], lambda c: dict(scorer(c), top_explanation_path=["x","y","z"]))[0])

    def test_unavailable_and_unmatched(self):
        fs = [rule("A", 92), rule("D", 100)]
        self.assertEqual(prioritize(trades(), fs, lambda c: {})[0], fs)
        rows, info = prioritize(trades(), fs, scorer)
        self.assertEqual(info["unmatched"], 1)
        self.assertIn(fs[1], rows)

    def test_shared_budget(self):
        rows, _ = prioritize(trades(), [rule("B", 95),dict(rule("B", 90),finding_id="B2"),
                                        rule("A", 88)], scorer, budget=1)
        self.assertEqual([r["priority_rank"] for r in rows[:3]], [1,1,2])
        self.assertEqual([r["priority"] for r in rows[:3]], ["ESCALATE","ESCALATE","HOLD"])

    def test_boundary_and_timeout(self):
        def score(ctx):
            if ctx.paths[0].node_ids[0] == "Company:A":
                raise TimeoutError()
            v = 87.5 if ctx.paths[0].node_ids[0] == "Company:B" else 87.49
            return dict(scorer(ctx), max_gnn_risk=v, company_scores={ctx.paths[0].node_ids[0][8:]: v})
        rows, info = prioritize(trades(), [], score)
        self.assertEqual(info["status"], "partial")
        self.assertEqual([r["invoices"] for r in rows], [["IB", "IBX", "IBY"]])

    def test_open_chain_is_not_a_cycle(self):
        edges = [TradeEdge(a,b,(InvoiceRef(k,None,100),)) for a,b,k in
                 [("B","D","IB"),("D","E","ID"),("E","F","IE")]]
        self.assertEqual(prioritize(edges, [], scorer)[0], [])
        edges[-1] = TradeEdge("E","B",(InvoiceRef("IE",None,100),))
        self.assertEqual(len(prioritize(edges, [], scorer)[0]), 1)

    def test_route_cache_and_human_review(self):
        from Tang_4_Dashboard import server
        from Tang_3_Multi_Agent.chief_risk import ChiefRiskAgent
        repo = MagicMock()
        repo.trade_edges.return_value = trades()
        with TemporaryDirectory() as folder, patch.object(server, "LIVE_FINDINGS_PATH", Path(folder)/"demo.json"), \
                patch.object(server, "_get_neo4j_driver"), patch.object(server, "_repository", return_value=repo), \
                patch.object(server, "_score_context_with_gnn", side_effect=scorer), \
                patch("Tang_2_Graph_Engine.Task_2B.rules.engine.RuleEngine.run") as scan:
            scan.return_value.findings = []
            result = server.run_rules_engine()
            self.assertEqual(result["gnn_priority"]["independent"], 2)
            item = server.get_findings(rule_id="GNN")[0]
            self.assertFalse(item["live_verified"])
            assessment = ChiefRiskAgent().assess([item], [], [])[0]
            self.assertEqual(assessment.decision, "REVIEW")
            self.assertIsNone(assessment.neuro_symbolic_score)
            repo.trade_edges.side_effect = TimeoutError()
            scan.return_value.findings = [MagicMock()]
            scan.return_value.findings[0].model_dump.return_value = rule("A", 90)
            self.assertEqual(server.run_rules_engine()["gnn_priority"]["status"], "unavailable")
            self.assertEqual(server.get_findings()[0]["finding_id"], "A")
