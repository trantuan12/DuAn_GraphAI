"""Regression & unit tests for GraphAI upgrades inspired by FinHRM-KG analysis.

Covers:
1. Tier 3 Safe Logical Query DSL & Parameterized Cypher Compiler (query_dsl.py)
2. Tier 3 Indirect Link Derivation (derived=True) & Consistency Audit (symbolic_audit.py)
3. Tier 3 Gray-Zone AI Gate & Per-Step Reasoning Trace (workflow.py)
4. Tier 3 Rigorous Evaluation Tooling (eval_rigorous.py)
5. Tier 4 Dashboard API Integration (/api/graph/dsl, Copilot DSL, trace/audit fields)
"""

from __future__ import annotations

import json
import os
import unittest
from datetime import date
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from Tang_2_Graph_Engine.Task_2B.rules.models import RiskFinding
from Tang_2_Graph_Engine.Task_2B.rules.repository import InvoiceRef, TradeEdge
from Tang_3_Multi_Agent.models import (
    EvidenceContext,
    EvidenceEdge,
    EvidenceNode,
    LocalReasoningDraft,
    RiskAssessment,
)
from Tang_3_Multi_Agent.query_dsl import (
    DSLValidationError,
    compile_to_cypher,
    execute_dsl_on_context,
    parse_dsl,
)
from Tang_3_Multi_Agent.symbolic_audit import (
    audit_reasoning_consistency,
    derive_indirect_links,
)
from Tang_3_Multi_Agent.train_model.eval_rigorous import (
    decompose_errors,
    paired_bootstrap_test,
    temporal_split,
)
from Tang_3_Multi_Agent.workflow import InvestigationWorkflow
from Tang_4_Dashboard import server


def _sample_evidence_context() -> EvidenceContext:
    nodes = [
        EvidenceNode(id="Company:0101", labels=["Company"], properties={"tax_id": "0101", "name": "Alpha"}),
        EvidenceNode(id="Company:0102", labels=["Company"], properties={"tax_id": "0102", "name": "Beta"}),
        EvidenceNode(id="Company:0103", labels=["Company"], properties={"tax_id": "0103", "name": "Gamma"}),
        EvidenceNode(id="BankAccount:BA-1", labels=["BankAccount"], properties={"account_number": "BA-1"}),
        EvidenceNode(id="Address:ADDR-1", labels=["Address"], properties={"address_key": "ADDR-1"}),
        EvidenceNode(id="Person:DIR-1", labels=["Person"], properties={"uid": "DIR-1"}),
        EvidenceNode(id="Invoice:INV-1", labels=["Invoice"], properties={"invoice_key": "INV-1"}),
    ]
    edges = [
        EvidenceEdge(id="e1", type="USES_BANK", source="Company:0101", target="BankAccount:BA-1"),
        EvidenceEdge(id="e2", type="USES_BANK", source="Company:0102", target="BankAccount:BA-1"),
        EvidenceEdge(id="e3", type="REGISTERED_AT", source="Company:0101", target="Address:ADDR-1"),
        EvidenceEdge(id="e4", type="REGISTERED_AT", source="Company:0103", target="Address:ADDR-1"),
        EvidenceEdge(id="e5", type="DIRECTS", source="Person:DIR-1", target="Company:0102"),
        EvidenceEdge(id="e6", type="DIRECTS", source="Person:DIR-1", target="Company:0103"),
        EvidenceEdge(id="e7", type="ISSUED", source="Company:0101", target="Invoice:INV-1"),
        EvidenceEdge(id="e8", type="RECEIVED_BY", source="Invoice:INV-1", target="Company:0102"),
    ]
    return EvidenceContext(finding_id="FND-TEST-1", nodes=nodes, edges=edges)


class QueryDSLTests(unittest.TestCase):
    def test_valid_multihop_and_negation_compiles_parameterized(self):
        dsl = '?C . EXISTS I : ISSUED(C, I) AND NOT USES_BANK(C, "1900999")'
        parsed = parse_dsl(dsl)
        compiled = compile_to_cypher(parsed, limit=25)
        self.assertEqual(parsed.target_var, "C")
        self.assertEqual(compiled.target_label, "Company")
        self.assertIn("MATCH (v_C:Company)-[:ISSUED]->(v_I:Invoice)", compiled.cypher)
        self.assertIn("NOT EXISTS", compiled.cypher)
        self.assertIn("$p0", compiled.cypher)
        self.assertEqual(compiled.parameters["p0"], "1900999")
        self.assertEqual(compiled.parameters["limit"], 25)
        self.assertNotIn("1900999", compiled.cypher)

    def test_union_disjunction_compiles(self):
        dsl = '?C . USES_BANK(C, "BA-1") OR REGISTERED_AT(C, "ADDR-1")'
        compiled = compile_to_cypher(parse_dsl(dsl))
        self.assertIn("UNION", compiled.cypher)
        self.assertEqual(compiled.target_label, "Company")

    def test_inverse_relation_supported(self):
        dsl = '?I . ISSUED^-1(I, "0101")'
        compiled = compile_to_cypher(parse_dsl(dsl))
        self.assertEqual(compiled.target_label, "Invoice")
        self.assertIn("-[:ISSUED]->(v_I:Invoice)", compiled.cypher)

    def test_rejects_unknown_relation_and_type_mismatch(self):
        with self.assertRaises(DSLValidationError):
            compile_to_cypher(parse_dsl('?C . UNKNOWN_REL(C, "X")'))
        with self.assertRaises(DSLValidationError):
            # ISSUED expects (Company, Invoice), USES_BANK expects (Company, BankAccount)
            compile_to_cypher(parse_dsl("?C . EXISTS X : ISSUED(C, X) AND USES_BANK(C, X)"))

    def test_rejects_unbound_variable_in_not(self):
        with self.assertRaises(DSLValidationError):
            compile_to_cypher(parse_dsl("?C . EXISTS I : ISSUED(C, I) AND NOT USES_BANK(C, B)"))

    def test_injection_attempt_is_safely_parameterized(self):
        malicious = '?C . USES_BANK(C, "BA-1\\" MATCH (n) DETACH DELETE n //")'
        compiled = compile_to_cypher(parse_dsl(malicious))
        upper = compiled.cypher.upper()
        for forbidden in ("DELETE", "CREATE", "MERGE", "SET ", "REMOVE", "DROP", "CALL "):
            self.assertNotIn(forbidden, upper)
        self.assertIn("$p0", compiled.cypher)

    def test_execute_dsl_on_context(self):
        ctx = _sample_evidence_context()
        matched_bank = execute_dsl_on_context(parse_dsl('?C . USES_BANK(C, "BA-1")'), ctx)
        self.assertEqual({n["node_id"] for n in matched_bank}, {"Company:0101", "Company:0102"})

        matched_not = execute_dsl_on_context(
            parse_dsl('?C . EXISTS A : REGISTERED_AT(C, A) AND NOT USES_BANK(C, "BA-1")'),
            ctx,
        )
        self.assertEqual({n["node_id"] for n in matched_not}, {"Company:0103"})


class SymbolicAuditTests(unittest.TestCase):
    def test_derive_indirect_links_all_rules_and_derived_tag(self):
        ctx = _sample_evidence_context()
        derived = derive_indirect_links(ctx)
        types = {e.type for e in derived}
        self.assertIn("SHARED_BANK_LINK", types)
        self.assertIn("SHARED_ADDRESS_LINK", types)
        self.assertIn("SHARED_DIRECTOR_LINK", types)
        self.assertIn("INDIRECT_TRADE_LINK", types)
        for edge in derived:
            self.assertTrue(edge.properties.get("derived") is True)
            self.assertNotEqual(edge.source, edge.target)

    def test_consistency_audit_clean_and_violations(self):
        ctx = _sample_evidence_context()
        assessment_escalate = RiskAssessment(
            assessment_id="ASM-1",
            finding_id="FND-TEST-1",
            decision="ESCALATE",
            risk_score=90.0,
            confidence=0.9,
            explanation_vi="Rủi ro cao.",
            source_finding={"finding_id": "FND-TEST-1", "rule_id": "R001"},
        )
        good_draft = LocalReasoningDraft(
            finding_id="FND-TEST-1",
            decision="ESCALATE",
            confidence=0.9,
            explanation_vi="Đồng thuận.",
            cited_node_ids=["Company:0101"],
            cited_edge_ids=["e1"],
            model="test-model",
            prompt_version="v1",
            latency_ms=10.0,
        )
        ok_report = audit_reasoning_consistency(assessment_escalate, good_draft, ctx)
        self.assertTrue(ok_report.is_consistent)
        self.assertEqual(ok_report.violations, [])

        # C1 downgrade + C3 unknown citation
        bad_draft = LocalReasoningDraft(
            finding_id="FND-TEST-1",
            decision="REVIEW",
            confidence=0.8,
            explanation_vi="Hạ mức sai.",
            cited_node_ids=["Company:DOES_NOT_EXIST"],
            cited_edge_ids=[],
            model="test-model",
            prompt_version="v1",
            latency_ms=10.0,
        )
        bad_report = audit_reasoning_consistency(assessment_escalate, bad_draft, ctx)
        self.assertFalse(bad_report.is_consistent)
        joined = "\n".join(bad_report.violations)
        self.assertIn("C1_SEVERITY_DOWNGRADE", joined)
        self.assertIn("C3_UNKNOWN_CITATION", joined)

        # C2 unjustified escalation + C4 empty citations
        assessment_review = RiskAssessment(
            assessment_id="ASM-2",
            finding_id="FND-TEST-1",
            decision="REVIEW",
            risk_score=20.0,
            confidence=0.85,
            explanation_vi="Thấp.",
            source_finding={"finding_id": "FND-TEST-1", "rule_id": "R001"},
        )
        empty_escalate = LocalReasoningDraft(
            finding_id="FND-TEST-1",
            decision="ESCALATE",
            confidence=0.7,
            explanation_vi="Báo động giả.",
            cited_node_ids=[],
            cited_edge_ids=[],
            model="test-model",
            prompt_version="v1",
            latency_ms=10.0,
        )
        c2_report = audit_reasoning_consistency(assessment_review, empty_escalate, ctx)
        joined_2 = "\n".join(c2_report.violations)
        self.assertIn("C2_UNJUSTIFIED_ESCALATION", joined_2)
        self.assertIn("C4_EMPTY_CITATIONS", joined_2)


class _CountingReasoner:
    def __init__(self):
        self.called_ids: list[str] = []

    def reason(self, finding: dict, context: EvidenceContext) -> LocalReasoningDraft:
        fid = str(finding.get("finding_id"))
        self.called_ids.append(fid)
        return LocalReasoningDraft(
            finding_id=fid,
            decision="HOLD",
            confidence=0.8,
            explanation_vi="Phân tích gray-zone.",
            cited_node_ids=[n.id for n in context.nodes[:1]],
            cited_edge_ids=[e.id for e in context.edges[:1]],
            model="test-local-reasoner",
            prompt_version="v1",
            latency_ms=5.0,
        )


class _StubRepository:
    def trade_edges(self):
        return [
            TradeEdge(
                "0101",
                "0102",
                (InvoiceRef("INV-1", date(2026, 1, 10), 100.0),),
            )
        ]


class WorkflowGrayZoneTests(unittest.TestCase):
    def test_gray_zone_skips_high_risk_and_invokes_mid_risk(self):
        repo = _StubRepository()
        reasoner = _CountingReasoner()
        workflow = InvestigationWorkflow(repo, local_reasoner=reasoner, ai_gate_mode="gray_zone")
        f_high = RiskFinding(
            rule_id="R001",
            risk_type="CIRCULAR_INVOICE",
            severity="CRITICAL",
            risk_score=95.0,
            companies=["0101", "0102"],
            explanation="High risk",
        )
        f_gray = RiskFinding(
            rule_id="R005",
            risk_type="SHARED_BANK",
            severity="MEDIUM",
            risk_score=65.0,
            companies=["0101", "0102"],
            explanation="Gray zone risk",
        )
        state = workflow.run([f_high, f_gray])
        # F-HIGH (>= 85 ESCALATE) must be skipped by gray_zone gate; F-GRAY must be invoked.
        self.assertNotIn(f_high.finding_id, reasoner.called_ids)
        self.assertIn(f_gray.finding_id, reasoner.called_ids)

        drafts_by_id = {d["finding_id"]: d for d in state["ai_drafts"]}
        self.assertEqual(drafts_by_id[f_high.finding_id]["status"], "skipped_by_gate")
        self.assertEqual(drafts_by_id[f_gray.finding_id]["status"], "ok")

        # Trace & consistency reports populated
        step_names = [t["step"] for t in state["reasoning_trace"]]
        self.assertEqual(
            step_names,
            ["inspector", "graph_audit", "chief_risk", "local_reasoner", "consistency_audit"],
        )
        self.assertEqual(len(state["consistency_reports"]), 2)


class EvalRigorousTests(unittest.TestCase):
    def test_temporal_split_no_future_leakage(self):
        records = [
            {"case_id": "c3", "issue_date": "2026-03-10"},
            {"case_id": "c1", "issue_date": "2026-01-05"},
            {"case_id": "c5", "issue_date": "2026-05-20"},
            {"case_id": "c2", "issue_date": "2026-02-15"},
            {"case_id": "c4", "issue_date": "2026-04-01"},
            {"case_id": "c6", "issue_date": "2026-06-30"},
        ]
        res = temporal_split(records, val_ratio=0.17, test_ratio=0.17)
        train_dates = [r["issue_date"] for r in res["train"]]
        val_dates = [r["issue_date"] for r in res["val"]]
        test_dates = [r["issue_date"] for r in res["test"]]
        self.assertTrue(max(train_dates) <= min(val_dates))
        self.assertTrue(max(val_dates) <= min(test_dates))

    def test_decompose_errors_all_buckets(self):
        details = [
            {"case_id": "1", "json_valid": True, "schema_valid": True, "citation_valid": True, "decision_match": True},
            {"case_id": "2", "json_valid": False, "schema_valid": False, "citation_valid": False, "decision_match": False},
            {"case_id": "3", "json_valid": True, "schema_valid": True, "citation_valid": False, "decision_match": True},
            {"case_id": "4", "json_valid": True, "schema_valid": True, "citation_valid": True, "decision_match": False},
            {"case_id": "5", "json_valid": True, "schema_valid": True, "citation_valid": True, "decision_match": False},
        ]
        records_by_id = {
            "4": {"evidence_context": {"nodes": [], "edges": []}},
            "5": {"evidence_context": {"nodes": [{"id": "n1"}], "edges": []}},
        }
        out = decompose_errors(details, records_by_id=records_by_id)
        self.assertEqual(out["total"], 5)
        self.assertEqual(out["buckets"]["correct"]["count"], 1)
        self.assertEqual(out["buckets"]["schema_error"]["count"], 1)
        self.assertEqual(out["buckets"]["citation_error"]["count"], 1)
        self.assertEqual(out["buckets"]["retrieval_missing_evidence"]["count"], 1)
        self.assertEqual(out["buckets"]["reasoning_decision_error"]["count"], 1)

    def test_paired_bootstrap_deterministic(self):
        a = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0]
        b = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        r1 = paired_bootstrap_test(a, b, n_boot=2000, seed=123)
        r2 = paired_bootstrap_test(a, b, n_boot=2000, seed=123)
        self.assertEqual(r1, r2)
        self.assertGreater(r1["delta"], 0.5)
        self.assertTrue(r1["significant_at_0_05"])


class Tier4DSLIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(server.app)

    def test_dsl_endpoint_validation_and_offline_neo4j(self):
        with patch.dict(os.environ, {"GRAPHAI_AUTH_ENABLED": "false"}, clear=False):
            # Invalid DSL -> 400
            bad = self.client.post("/api/graph/dsl", json={"dsl": '?C . BAD_REL(C, "1")'})
            self.assertEqual(bad.status_code, 400)
            # Valid DSL with Neo4j down -> 503
            with patch.object(server, "_get_neo4j_driver", return_value=None):
                res = self.client.post("/api/graph/dsl", json={"dsl": '?C . USES_BANK(C, "BA-1")'})
                self.assertEqual(res.status_code, 503)

    def test_dsl_endpoint_rbac_enforced(self):
        tokens = json.dumps({
            "v" * 40: {"role": "viewer", "actor": "viewer-1"},
            "a" * 40: {"role": "analyst", "actor": "analyst-1"},
        })
        with patch.dict(os.environ, {"GRAPHAI_AUTH_ENABLED": "true", "GRAPHAI_AUTH_TOKENS": tokens}, clear=False):
            r_viewer = self.client.post(
                "/api/graph/dsl",
                headers={"Authorization": f"Bearer {'v' * 40}"},
                json={"dsl": '?C . USES_BANK(C, "BA-1")'},
            )
            self.assertEqual(r_viewer.status_code, 403)

            with patch.object(server, "_get_neo4j_driver", return_value=None):
                r_analyst = self.client.post(
                    "/api/graph/dsl",
                    headers={"Authorization": f"Bearer {'a' * 40}"},
                    json={"dsl": '?C . USES_BANK(C, "BA-1")'},
                )
                self.assertEqual(r_analyst.status_code, 503)

    def test_copilot_handles_dsl_question_in_memory(self):
        ctx = _sample_evidence_context()
        finding = {"finding_id": "FND-TEST-1", "rule_id": "R005", "companies": ["0101", "0102"], "risk_score": 75.0}
        res = server._handle_copilot_question('?C . USES_BANK(C, "BA-1")', finding, ctx.model_dump(mode="json"), {"risk_score": 75.0})
        self.assertIn("dsl_result", res)
        self.assertEqual(res["dsl_result"]["match_count"], 2)
        self.assertIn("MATCH (v_C:Company)-[:USES_BANK]->", res["dsl_result"]["compiled_cypher"])

    def test_subgraph_returns_derived_links_and_party_relationships(self):
        ctx = _sample_evidence_context()
        nodes_by_id = {n.id: n.model_dump(mode="json") for n in ctx.nodes}
        edges_by_id = {e.id: e.model_dump(mode="json") for e in ctx.edges}
        rows = [
            {
                "nodes": [nodes_by_id["Company:0101"], nodes_by_id["BankAccount:BA-1"], nodes_by_id["Company:0102"]],
                "edges": [edges_by_id["e1"], edges_by_id["e2"]],
            },
            {
                "nodes": [nodes_by_id["Company:0101"], nodes_by_id["Invoice:INV-1"], nodes_by_id["Company:0102"]],
                "edges": [edges_by_id["e7"], edges_by_id["e8"]],
            },
        ]
        driver, tx = MagicMock(), MagicMock()
        tx.run.return_value = rows
        session = driver.session.return_value.__enter__.return_value
        session.execute_read.side_effect = lambda read: read(tx)

        server._SUBGRAPH_CACHE.clear()
        try:
            with (
                patch.dict(os.environ, {"GRAPHAI_AUTH_ENABLED": "false"}, clear=False),
                patch.object(
                    server,
                    "get_findings",
                    return_value=[{"finding_id": "F-REL-1", "companies": ["0101", "0102"], "rule_id": "R005"}],
                ),
                patch.object(server, "_get_neo4j_driver", return_value=driver),
            ):
                resp = self.client.get("/api/graph/subgraph?finding_id=F-REL-1")
            self.assertEqual(resp.status_code, 200)
            graph = resp.json()

            # Preserve raw edges contract (never mix derived links into raw edges)
            raw_edge_types = [e["type"] for e in graph["edges"]]
            self.assertNotIn("SHARED_BANK_LINK", raw_edge_types)
            self.assertNotIn("INDIRECT_TRADE_LINK", raw_edge_types)

            # Derived party-to-party links returned separately with derived=True
            derived_types = {e["type"] for e in graph["derived_links"]}
            self.assertIn("SHARED_BANK_LINK", derived_types)
            self.assertIn("INDIRECT_TRADE_LINK", derived_types)
            for edge in graph["derived_links"]:
                self.assertTrue(edge["properties"].get("derived") is True)

            # Structured Vietnamese party relationship summary returned
            rels = graph["party_relationships"]
            self.assertTrue(len(rels) > len(graph["edges"]))
            self.assertEqual(graph["meta"]["derived_link_count"], len(graph["derived_links"]))
            self.assertEqual(graph["meta"]["party_relationship_count"], len(rels))

            shared_bank_rel = next(r for r in rels if r["edge_type"] == "SHARED_BANK_LINK")
            self.assertTrue(shared_bank_rel["derived"])
            self.assertIn("Ngân hàng", shared_bank_rel["relation_vi"])
            self.assertTrue(shared_bank_rel["source_role_vi"])
            self.assertTrue(shared_bank_rel["target_role_vi"])
            self.assertEqual(shared_bank_rel["via_node_id"], "BankAccount:BA-1")

            trade_rel = next(r for r in rels if r["edge_type"] == "INDIRECT_TRADE_LINK")
            self.assertTrue(trade_rel["derived"])
            self.assertEqual(trade_rel["source_id"], "Company:0101")
            self.assertEqual(trade_rel["target_id"], "Company:0102")
            self.assertEqual(trade_rel["via_node_id"], "Invoice:INV-1")
        finally:
            server._SUBGRAPH_CACHE.clear()


if __name__ == "__main__":
    unittest.main()
