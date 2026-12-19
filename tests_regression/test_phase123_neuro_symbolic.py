"""Comprehensive regression suite for Phases 1-3 Neuro-Symbolic & HRM upgrades.

Tests:
- P1.2: nl2dsl.py (7 query types, entity linking, Ollama self-repair loop, SSRF guard)
- P2.1: workflow.py two-speed H/L controller + ACT early halting & selective expansion
- P2.2: graph_audit.py rule-conditioned fuzzy propagation + Reichenbach exclusion + ChiefRiskAgent T-conorm
- P2.3: symbolic_audit.py counterfactual trace faithfulness (Delta-Risk bottleneck ranking)
- P3.1: symbolic_audit.py fixed-point forward chaining (max_depth=3) & structural contradictions (S1-S3)
- P3.2: build_vatlogicqa.py & eval_rigorous.py (28-query benchmark + RQ3 depth generalization)
- Tier 4: server.py (/api/graph/dsl natural language, Copilot NL2DSL, H/L + faithfulness payloads)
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
from Tang_3_Multi_Agent.chief_risk import ChiefRiskAgent
from Tang_3_Multi_Agent.evidence_retrieval import EvidenceSubgraphRetriever
from Tang_3_Multi_Agent.graph_audit import GraphAuditAgent, t_conorm
from Tang_3_Multi_Agent.inspector import RegistryProvider
from Tang_3_Multi_Agent.models import EvidenceContext, EvidenceEdge, EvidenceNode, RegistryEvidence
from Tang_3_Multi_Agent.nl2dsl import extract_entity_links, translate_nl_to_dsl
from Tang_3_Multi_Agent.symbolic_audit import (
    derive_indirect_links,
    detect_structural_contradictions,
    evaluate_trace_faithfulness,
)
from Tang_3_Multi_Agent.train_model.build_vatlogicqa import (
    build_reference_vat_context,
    build_vatlogicqa_dataset,
    run_vatlogicqa_benchmark,
)
from Tang_3_Multi_Agent.train_model.eval_rigorous import evaluate_by_depth, format_ablation_markdown
from Tang_3_Multi_Agent.workflow import InvestigationWorkflow
from Tang_4_Dashboard import server


def _rich_context() -> EvidenceContext:
    nodes = [
        EvidenceNode(id="Company:0101000001", labels=["Company"], properties={"tax_id": "0101000001", "name": "Alpha"}),
        EvidenceNode(id="Company:0102000002", labels=["Company"], properties={"tax_id": "0102000002", "name": "Beta"}),
        EvidenceNode(id="Company:0103000003", labels=["Company"], properties={"tax_id": "0103000003", "name": "Gamma"}),
        EvidenceNode(id="Company:9999000009", labels=["Company"], properties={"tax_id": "9999000009", "name": "Isolated"}),
        EvidenceNode(id="BankAccount:BA-1001", labels=["BankAccount"], properties={"account_number": "BA-1001", "bank_name": "VCB"}),
        EvidenceNode(id="Address:ADDR-HN1", labels=["Address"], properties={"address_key": "ADDR-HN1"}),
        EvidenceNode(id="Person:DIR-A1", labels=["Person"], properties={"uid": "DIR-A1", "name": "Director A"}),
        EvidenceNode(id="Invoice:INV-001", labels=["Invoice"], properties={"invoice_key": "INV-001", "total_amount": 500_000_000}),
        EvidenceNode(id="Invoice:INV-002", labels=["Invoice"], properties={"invoice_key": "INV-002", "total_amount": 300_000_000}),
    ]
    edges = [
        EvidenceEdge(id="e1", type="USES_BANK", source="Company:0101000001", target="BankAccount:BA-1001"),
        EvidenceEdge(id="e2", type="USES_BANK", source="Company:0102000002", target="BankAccount:BA-1001"),
        EvidenceEdge(id="e3", type="REGISTERED_AT", source="Company:0102000002", target="Address:ADDR-HN1"),
        EvidenceEdge(id="e4", type="REGISTERED_AT", source="Company:0103000003", target="Address:ADDR-HN1"),
        EvidenceEdge(id="e5", type="DIRECTS", source="Person:DIR-A1", target="Company:0101000001"),
        EvidenceEdge(id="e6", type="ISSUED", source="Company:0101000001", target="Invoice:INV-001"),
        EvidenceEdge(id="e7", type="RECEIVED_BY", source="Invoice:INV-001", target="Company:0102000002"),
        EvidenceEdge(id="e8", type="ISSUED", source="Company:0102000002", target="Invoice:INV-002"),
        EvidenceEdge(id="e9", type="RECEIVED_BY", source="Invoice:INV-002", target="Company:0103000003"),
    ]
    return EvidenceContext(finding_id="FND-RICH-1", nodes=nodes, edges=edges)


class NL2DSLTests(unittest.TestCase):
    def test_vietnamese_templates_and_entity_linking(self):
        ctx = _rich_context()
        links = extract_entity_links("Kiểm tra Beta sử dụng tài khoản BA-1001 và địa chỉ ADDR-HN1", context=ctx)
        self.assertEqual(links.get("tax_id"), "0102000002")
        self.assertEqual(links.get("bank_account"), "BA-1001")
        self.assertEqual(links.get("address_key"), "ADDR-HN1")

        questions = [
            "Những doanh nghiệp nào sử dụng tài khoản ngân hàng BA-1001?",
            "Doanh nghiệp nào mua hóa đơn từ công ty 0101000001?",
            "Doanh nghiệp nào mua hóa đơn từ công ty có giám đốc DIR-A1?",
            "Tìm địa chỉ của doanh nghiệp mua hóa đơn từ công ty dùng tài khoản BA-1001?",
            "Doanh nghiệp nào vừa dùng tài khoản ngân hàng BA-1001 vừa xuất hóa đơn?",
            "Doanh nghiệp nào dùng tài khoản BA-1001 hoặc đăng ký tại địa chỉ ADDR-HN1?",
            "Doanh nghiệp nào xuất hóa đơn nhưng không dùng tài khoản BA-1001?",
        ]
        for q in questions:
            res = translate_nl_to_dsl(q, context=ctx, use_ollama=False)
            self.assertTrue(res.valid, f"Expected valid DSL for {q!r}, got error={res.error}")
            self.assertIn(res.source, {"grammar_template", "direct_dsl"})

    @patch("Tang_3_Multi_Agent.nl2dsl._call_ollama_nl2dsl")
    def test_ollama_self_repair_loop_and_loopback_guard(self, mocked_ollama):
        # 1st attempt returns unknown relation -> repair loop catches error and retries -> 2nd succeeds
        mocked_ollama.side_effect = [
            '?C . INVALID_REL(C, "BA-1001")',
            '?C . USES_BANK(C, "BA-1001")',
        ]
        res = translate_nl_to_dsl(
            "Câu hỏi tự nhiên chưa có mẫu ngữ pháp cố định",
            use_ollama=True,
            max_repairs=2,
        )
        self.assertTrue(res.valid)
        self.assertEqual(res.source, "ollama_nl2dsl")
        self.assertEqual(res.repair_attempts, 1)
        self.assertEqual(mocked_ollama.call_count, 2)

        with self.assertRaises(ValueError):
            translate_nl_to_dsl(
                "Câu hỏi chưa có mẫu",
                use_ollama=True,
                ollama_url="http://192.168.1.99:11434/api/generate",
            )

    @patch("Tang_3_Multi_Agent.nl2dsl._call_ollama_nl2dsl")
    def test_ollama_prompt_includes_mode_tag_and_hoisted_exists_examples(self, mocked_ollama):
        mocked_ollama.return_value = "?C . EXISTS T, I : SELLER_IN(C, T) AND DOCUMENTED_BY(T, I)"
        res = translate_nl_to_dsl(
            "Tìm các công ty làm bên bán trong một giao dịch thương mại mà giao dịch đó có chứng từ hóa đơn",
            use_ollama=True,
            max_repairs=1,
        )
        self.assertTrue(res.valid)
        self.assertEqual(res.source, "ollama_nl2dsl")
        prompt_sent = mocked_ollama.call_args.args[0]
        self.assertTrue(prompt_sent.startswith("[MODE: NL2DSL]\n"))
        self.assertIn("EXISTS T, I : SELLER_IN(C, T) AND DOCUMENTED_BY(T, I)", prompt_sent)
        self.assertIn("NOT EXISTS I : DOCUMENTED_BY(T, I)", prompt_sent)

    @patch("Tang_3_Multi_Agent.nl2dsl._call_ollama_nl2dsl")
    def test_not_exists_dsl_compiles_executes_and_nl2dsl_retries_timeout(self, mocked_ollama):
        from Tang_3_Multi_Agent.query_dsl import compile_to_cypher, execute_dsl_on_context, parse_dsl
        from Tang_3_Multi_Agent.models import EvidenceContext, EvidenceEdge, EvidenceNode

        dsl = "?C . EXISTS T : SELLER_IN(C, T) AND NOT EXISTS I : DOCUMENTED_BY(T, I)"
        parsed = parse_dsl(dsl)
        cypher = compile_to_cypher(parsed, limit=10).cypher
        self.assertIn("NOT EXISTS { MATCH (v_T)-[:DOCUMENTED_BY]->(v_I:Invoice) }", cypher)

        ctx = EvidenceContext(
            finding_id="F-NEG",
            nodes=[
                EvidenceNode(id="C1", labels=["Company"], properties={"tax_id": "0101"}),
                EvidenceNode(id="C2", labels=["Company"], properties={"tax_id": "0102"}),
                EvidenceNode(id="T1", labels=["CommercialTransaction"], properties={"transaction_key": "T1"}),
                EvidenceNode(id="T2", labels=["CommercialTransaction"], properties={"transaction_key": "T2"}),
                EvidenceNode(id="I1", labels=["Invoice"], properties={"invoice_key": "I1"}),
            ],
            edges=[
                EvidenceEdge(id="e1", source="C1", target="T1", type="SELLER_IN"),
                EvidenceEdge(id="e2", source="C2", target="T2", type="SELLER_IN"),
                EvidenceEdge(id="e3", source="T2", target="I1", type="DOCUMENTED_BY"),
            ],
        )
        matched = execute_dsl_on_context(parsed, ctx)
        self.assertEqual([m["node_id"] for m in matched], ["C1"])

        mocked_ollama.side_effect = [TimeoutError("transient timeout"), dsl]
        res = translate_nl_to_dsl(
            "Tìm các công ty tham gia giao dịch thương mại với vai trò bán nhưng thiếu chứng từ hóa đơn",
            use_ollama=True,
            max_repairs=1,
        )
        self.assertTrue(res.valid)
        self.assertEqual(mocked_ollama.call_count, 2)


class HLLoopAndACTTests(unittest.TestCase):
    def test_hl_loop_halts_high_confidence_and_expands_gray_zone(self):
        class _MultiHopExecutor:
            def __init__(self):
                self.calls: list[tuple[list[str], int]] = []

            def __call__(self, _query: str, params: dict):
                hop = int(params["hop_limit"])
                companies = list(params["companies"])
                self.calls.append((companies, hop))
                rows = []
                if "0101000001" in companies:
                    rows.append({
                        "nodes": [
                            {"id": "Company:0101000001", "labels": ["Company"], "properties": {"tax_id": "0101000001"}},
                            {"id": "Invoice:INV-1", "labels": ["Invoice"], "properties": {"invoice_key": "INV-1", "issue_date": "2026-01-10"}},
                            {"id": "Company:0102000002", "labels": ["Company"], "properties": {"tax_id": "0102000002"}},
                        ],
                        "edges": [
                            {"id": "e1", "source": "Company:0101000001", "target": "Invoice:INV-1", "type": "ISSUED"},
                            {"id": "e2", "source": "Invoice:INV-1", "target": "Company:0102000002", "type": "RECEIVED_BY"},
                        ],
                    })
                if "0202000002" in companies and hop >= 3:
                    rows.append({
                        "nodes": [
                            {"id": "Company:0202000002", "labels": ["Company"], "properties": {"tax_id": "0202000002"}},
                            {"id": "BankAccount:BA-9", "labels": ["BankAccount"], "properties": {"account_number": "BA-9"}},
                            {"id": "Company:0203000003", "labels": ["Company"], "properties": {"tax_id": "0203000003"}},
                        ],
                        "edges": [
                            {"id": "e3", "source": "Company:0202000002", "target": "BankAccount:BA-9", "type": "USES_BANK"},
                            {"id": "e4", "source": "Company:0203000003", "target": "BankAccount:BA-9", "type": "USES_BANK"},
                        ],
                    })
                return rows

        class _Reg(RegistryProvider):
            def lookup(self, tax_id: str) -> RegistryEvidence:
                return RegistryEvidence(tax_id=tax_id, status="INACTIVE" if tax_id == "0101000001" else "ACTIVE", source="mock")

        class _Repo:
            def trade_edges(self):
                return [TradeEdge("0101000001", "0102000002", (InvoiceRef("INV-1", date(2026, 1, 10), 100.0),))]

        executor = _MultiHopExecutor()
        retriever = EvidenceSubgraphRetriever(executor, hop_limit=4)
        workflow = InvestigationWorkflow(
            _Repo(),
            registry_provider=_Reg(),
            evidence_retriever=retriever,
            enable_hl_loop=True,
            max_hl_cycles=3,
            use_fuzzy_tnorm=True,
        )
        findings = [
            RiskFinding(
                rule_id="R001",
                risk_type="CIRCULAR_INVOICING",
                severity="CRITICAL",
                risk_score=96.0,
                companies=["0101000001"],
                invoices=["INV-1"],
                evidence={"date_from": "2026-01-01", "date_to": "2026-01-31"},
                explanation="High risk clear cycle",
            ),
            RiskFinding(
                rule_id="R005",
                risk_type="SHARED_BANK",
                severity="MEDIUM",
                risk_score=64.0,
                companies=["0202000002"],
                explanation="Gray zone needs deeper expansion",
            ),
        ]
        state = workflow.run(findings)
        cycle_log = state["hl_cycle_log"]
        self.assertGreaterEqual(len(cycle_log), 2)
        # Cycle 1 runs hop=2 on both; high-risk halted at cycle 1, gray-zone continues to hop=3
        self.assertEqual(cycle_log[0]["hop_limit"], 2)
        self.assertEqual(cycle_log[1]["hop_limit"], 3)
        self.assertEqual(cycle_log[1]["active_before"], 1)
        f1_hops = [hop for comps, hop in executor.calls if "0101000001" in comps]
        f2_hops = [hop for comps, hop in executor.calls if "0202000002" in comps]
        self.assertEqual(f1_hops, [2])
        self.assertIn(3, f2_hops)


class FuzzyTNormAndSymbolicTests(unittest.TestCase):
    def test_fuzzy_tnorm_and_exclusion_discount(self):
        self.assertAlmostEqual(t_conorm(0.5, 0.5), 0.75)
        ctx = _rich_context()
        r1 = GraphAuditAgent.propagate_fuzzy_risk([ctx], [{"finding_id": ctx.finding_id, "rule_id": "R001", "companies": ["0101000001"]}])
        r2 = GraphAuditAgent.propagate_fuzzy_risk([ctx], [{"finding_id": ctx.finding_id, "rule_id": "R002", "companies": ["0101000001"]}])
        self.assertGreater(r1["0101000001"][0], 0.0)
        self.assertGreater(r2["0102000002"][0], 0.0)

        # Shared bank with >=8 companies (or escrow name) gets symbolic exclusion discount
        escrow_nodes = [
            EvidenceNode(id="BankAccount:BA-ESC", labels=["BankAccount"], properties={"account_number": "BA-ESC", "bank_name": "GATEWAY ESCROW"}),
        ] + [
            EvidenceNode(id=f"Company:C{i:02d}", labels=["Company"], properties={"tax_id": f"C{i:02d}"})
            for i in range(9)
        ]
        escrow_edges = [
            EvidenceEdge(id=f"eb-{i}", type="USES_BANK", source=f"Company:C{i:02d}", target="BankAccount:BA-ESC")
            for i in range(9)
        ]
        esc_ctx = EvidenceContext(finding_id="F-ESC", nodes=escrow_nodes, edges=escrow_edges)
        disc_map = GraphAuditAgent.propagate_fuzzy_risk([esc_ctx], [{"finding_id": "F-ESC", "rule_id": "R002", "companies": ["C00"]}])
        self.assertGreaterEqual(disc_map["C00"][1], 0.4)

        # ChiefRiskAgent preserves exact legacy score when use_fuzzy_tnorm=False
        finding = {"finding_id": "F-ESC", "rule_id": "R002", "risk_score": 70.0, "companies": ["C00"]}
        class _EmptyRepo:
            def trade_edges(self): return []
        sigs = GraphAuditAgent().analyze(_EmptyRepo(), [esc_ctx], findings=[finding])
        legacy = ChiefRiskAgent(use_fuzzy_tnorm=False).assess([finding], [], sigs, [esc_ctx])[0]
        tnorm = ChiefRiskAgent(use_fuzzy_tnorm=True).assess([finding], [], sigs, [esc_ctx])[0]
        sig_c00 = next(s for s in sigs if s.tax_id == "C00")
        self.assertEqual(legacy.risk_score, round(0.82 * 70.0 + 0.18 * sig_c00.topology_risk, 2))
        self.assertNotEqual(tnorm.risk_score, legacy.risk_score)

    def test_fixed_point_chaining_and_structural_contradictions(self):
        ctx = _rich_context()
        fp = derive_indirect_links(ctx, fixed_point=True, max_depth=3)
        fp_types = {e.type for e in fp}
        self.assertIn("TRANSITIVE_TRADE_CHAIN", fp_types)
        # 0101 -> 0102 -> 0103 produces transitive trade link 0101 -> 0103 via 0102
        self.assertTrue(any(e.type == "TRANSITIVE_TRADE_CHAIN" and e.source == "Company:0101000001" and e.target == "Company:0103000003" for e in fp))

        # Contradictions S1, S2, S3
        bad_ctx = EvidenceContext(
            finding_id="F-BAD",
            nodes=[
                EvidenceNode(id="Company:C1", labels=["Company"], properties={"tax_id": "C1"}),
                EvidenceNode(id="Invoice:I1", labels=["Invoice"], properties={"invoice_key": "I1", "total_amount": 100.0}),
                EvidenceNode(id="Invoice:I2", labels=["Invoice"], properties={"invoice_key": "I2", "total_amount": 100.0}),
                EvidenceNode(id="PaymentAllocation:PA1", labels=["PaymentAllocation"], properties={"allocated_amount": 250.0}),
            ],
            edges=[
                EvidenceEdge(id="c1", type="ISSUED", source="Company:C1", target="Invoice:I1"),
                EvidenceEdge(id="c2", type="RECEIVED_BY", source="Invoice:I1", target="Company:C1"),
                EvidenceEdge(id="c3", type="ADJUSTS", source="Invoice:I1", target="Invoice:I2"),
                EvidenceEdge(id="c4", type="ADJUSTS", source="Invoice:I2", target="Invoice:I1"),
                EvidenceEdge(id="c5", type="ALLOCATED_TO", source="PaymentAllocation:PA1", target="Invoice:I1"),
            ],
        )
        contradictions = detect_structural_contradictions(bad_ctx)
        joined = "\n".join(contradictions)
        self.assertIn("S1_SELF_INVOICE", joined)
        self.assertIn("S2_CYCLIC_ADJUSTMENT", joined)
        self.assertIn("S3_OVER_ALLOCATION", joined)

    def test_counterfactual_trace_faithfulness(self):
        ctx = _rich_context()
        finding = {"finding_id": ctx.finding_id, "rule_id": "R001", "risk_score": 82.0, "companies": ["0101000001", "0102000002"]}
        faithful = evaluate_trace_faithfulness(
            finding,
            ctx,
            cited_node_ids=["Company:0102000002", "BankAccount:BA-1001"],
            cited_edge_ids=["e1", "e6"],
        )
        self.assertTrue(faithful.is_faithful)
        self.assertGreater(faithful.combined_drop, 1.0)
        self.assertGreater(faithful.faithfulness_score, 0.0)

        # Citing only the isolated disconnected node yields is_faithful=False
        unfaithful = evaluate_trace_faithfulness(
            finding,
            ctx,
            cited_node_ids=["Company:9999000009"],
        )
        self.assertFalse(unfaithful.is_faithful)
        self.assertEqual(unfaithful.combined_drop, 0.0)


class VatLogicQAAndEvalTests(unittest.TestCase):
    def test_vatlogicqa_28_queries_and_depth_generalization(self):
        ctx = build_reference_vat_context()
        ds = build_vatlogicqa_dataset(ctx)
        self.assertEqual(len(ds), 28)
        self.assertEqual({d["query_type"] for d in ds}, {"1p", "2p", "3p", "4p", "2i", "2u", "2in"})
        for item in ds:
            self.assertTrue(len(item["gold_answer_ids"]) >= 1, f"Empty gold set for {item['case_id']}")

        bench = run_vatlogicqa_benchmark()
        rows = {r["variant"]: r for r in bench["ablation_rows"]}
        base_em = rows["Seed Keyword Baseline (no DSL)"]["exact_match"]
        nl_em = rows["NL2DSL + Ontology Type-Check + Fixed-Point KG"]["exact_match"]
        self.assertGreater(nl_em, base_em)
        self.assertEqual(nl_em, 1.0)
        self.assertIn("Exact Match", bench["ablation_markdown"])

        depth_stats = evaluate_by_depth(bench["details"], train_max_depth=3)
        self.assertEqual(depth_stats["in_distribution_rate"], 1.0)
        self.assertEqual(depth_stats["ood_depth_rate"], 1.0)
        md = format_ablation_markdown(bench["ablation_rows"])
        self.assertIn("Depth=4 OOD Acc", md)


class Tier4Phase123IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(server.app)

    def test_route_count_preserved_and_nl_dsl_endpoint(self):
        self.assertEqual(len(server.app.routes), 18)
        with patch.dict(os.environ, {"GRAPHAI_AUTH_ENABLED": "false"}, clear=False):
            with patch.object(server, "_get_neo4j_driver", return_value=None):
                res = self.client.post(
                    "/api/graph/dsl",
                    json={"question": "Những doanh nghiệp nào sử dụng tài khoản ngân hàng BA-1001?"},
                )
                # Translates valid NL -> DSL first, then cleanly hits Neo4j unavailable (503) rather than 400
                self.assertEqual(res.status_code, 503)

    def test_copilot_nl2dsl_in_memory(self):
        ctx = _rich_context()
        finding = {"finding_id": ctx.finding_id, "rule_id": "R005", "companies": ["0101000001", "0102000002"], "risk_score": 78.0}
        res = server._handle_copilot_question(
            "Doanh nghiệp nào vừa dùng tài khoản ngân hàng BA-1001 vừa xuất hóa đơn?",
            finding,
            ctx.model_dump(mode="json"),
            {"risk_score": 78.0},
        )
        self.assertIn("dsl_result", res)
        self.assertEqual(res["dsl_result"]["translation_source"], "grammar_template")
        self.assertEqual(
            set(res["dsl_result"]["matched_node_ids"]),
            {"Company:0101000001", "Company:0102000002"},
        )

    def test_investigate_returns_hl_cycle_log_and_faithfulness_audit(self):
        ctx = _rich_context()
        nodes_by_id = {n.id: n.model_dump(mode="json") for n in ctx.nodes}
        edges_by_id = {e.id: e.model_dump(mode="json") for e in ctx.edges}
        rows = [
            {"nodes": [nodes_by_id["Company:0101000001"], nodes_by_id["BankAccount:BA-1001"], nodes_by_id["Company:0102000002"]],
             "edges": [edges_by_id["e1"], edges_by_id["e2"]]},
            {"nodes": [nodes_by_id["Company:0101000001"], nodes_by_id["Invoice:INV-001"], nodes_by_id["Company:0102000002"]],
             "edges": [edges_by_id["e6"], edges_by_id["e7"]]},
        ]
        driver, tx = MagicMock(), MagicMock()
        tx.run.return_value = rows
        session = driver.session.return_value.__enter__.return_value
        session.execute_read.side_effect = lambda read: read(tx)

        class _StubRepo:
            def trade_edges(self):
                return [
                    TradeEdge(
                        "0101000001",
                        "0102000002",
                        (InvoiceRef("INV-001", date(2026, 1, 10), 500_000_000.0),),
                    )
                ]

        with (
            patch.dict(os.environ, {"GRAPHAI_AUTH_ENABLED": "false"}, clear=False),
            patch.object(
                server,
                "get_findings",
                return_value=[{"finding_id": "F-INT-1", "rule_id": "R001", "companies": ["0101000001", "0102000002"], "risk_score": 90.0}],
            ),
            patch.object(server, "_get_neo4j_driver", return_value=driver),
            patch.object(server, "_repository", return_value=_StubRepo()),
            patch("Tang_4_Dashboard.server.DashboardSmartReasoner.reason", side_effect=RuntimeError("offline-ollama")),
        ):
            resp = self.client.post("/api/workflow/investigate", json={"finding_id": "F-INT-1"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("hl_cycle_log", body)
        self.assertTrue(len(body["hl_cycle_log"]) >= 1)
        self.assertIn("faithfulness_audit", body)
        self.assertIsNotNone(body["faithfulness_audit"])
        self.assertIn("top_bottlenecks", body["faithfulness_audit"])
        self.assertIn("ΔRisk", body["decision_comparison"]["local_ai_reasoner"]["weakest_link"])

    def test_empty_neo4j_subgraph_is_not_sticky_cached(self):
        driver_empty, tx_empty = MagicMock(), MagicMock()
        tx_empty.run.return_value = []
        driver_empty.session.return_value.__enter__.return_value.execute_read.side_effect = lambda read: read(tx_empty)

        ctx = _rich_context()
        nodes_by_id = {n.id: n.model_dump(mode="json") for n in ctx.nodes}
        edges_by_id = {e.id: e.model_dump(mode="json") for e in ctx.edges}
        pop_rows = [
            {"nodes": [nodes_by_id["Company:0101000001"], nodes_by_id["Invoice:INV-001"]], "edges": [edges_by_id["e6"]]},
        ]
        driver_pop, tx_pop = MagicMock(), MagicMock()
        tx_pop.run.return_value = pop_rows
        driver_pop.session.return_value.__enter__.return_value.execute_read.side_effect = lambda read: read(tx_pop)

        server._invalidate_subgraph_cache()
        try:
            with patch.dict(os.environ, {"GRAPHAI_AUTH_ENABLED": "false"}, clear=False):
                with patch.object(server, "_get_neo4j_driver", return_value=driver_empty):
                    r1 = self.client.get("/api/graph/subgraph?tax_ids=0101000001")
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(r1.json()["meta"]["node_count"], 0)
                self.assertFalse(r1.json()["meta"]["cached"])

                # Subsequent request once Neo4j has data must NOT return the prior empty 0-node response.
                with patch.object(server, "_get_neo4j_driver", return_value=driver_pop):
                    r2 = self.client.get("/api/graph/subgraph?tax_ids=0101000001")
                self.assertEqual(r2.status_code, 200)
                self.assertGreater(r2.json()["meta"]["node_count"], 0)
                self.assertFalse(r2.json()["meta"]["cached"])
        finally:
            server._invalidate_subgraph_cache()


if __name__ == "__main__":
    unittest.main()
