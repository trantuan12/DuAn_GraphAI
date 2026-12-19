from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from Tang_2_Graph_Engine.Task_2B.rules.repository import InvoiceRef, TradeEdge
from Tang_3_Multi_Agent.chief_risk import ChiefRiskAgent
from Tang_3_Multi_Agent.evidence_retrieval import EVIDENCE_QUERY, EvidenceSubgraphRetriever
from Tang_3_Multi_Agent.graph_audit import GraphAuditAgent
from Tang_3_Multi_Agent.workflow import InvestigationWorkflow
from Tang_4_Dashboard.app import _findings_from_payload, _graph_data, _load_findings


def node(key, label, **properties):
    return {"id": key, "labels": [label], "properties": properties}


def edge(key, source, target, kind, **properties):
    return {"id": key, "source": source, "target": target, "type": kind, "properties": properties}


def invoice_path(key="I1"):
    return {"nodes": [node("A", "Company", tax_id="A", risk_label="FRAUD"),
                      node(key, "Invoice", invoice_key=key, issue_date=date(2026, 1, 10)),
                      node("B", "Company", tax_id="B")],
            "edges": [edge("issued-" + key, "A", key, "ISSUED", target_label="FRAUD"),
                      edge("received-" + key, key, "B", "RECEIVED_BY")]}


FINDING = {"finding_id": "F-1", "companies": ["B", "A"], "invoices": ["I1"],
           "risk_score": 80, "rule_id": "R001", "evidence": {"date_from": "2026-01-01", "date_to": "2026-01-31"}}


class MemoryRepository:
    def trade_edges(self):
        return [TradeEdge("A", "B", (InvoiceRef("I1", date(2026, 1, 10), 100),
                                     InvoiceRef("OLD", date(2025, 1, 1), 100)))]


class TestEvidenceRetrieval(unittest.TestCase):
    def test_r008_keeps_payment_witness_paths_before_neighborhood_paths(self):
        payment = node("P", "Payment", payment_id="PAY-1")
        transaction = node("T", "CommercialTransaction", transaction_key="TX-1")
        invoice = node("I1", "Invoice", invoice_key="I1")
        witness_rows = [
            {"nodes": [payment, transaction, invoice],
             "edges": [edge("settles", "P", "T", "SETTLES"), edge("documented", "T", "I1", "DOCUMENTED_BY")]},
            {"nodes": [payment, node("FROM", "BankAccount", account_number="FROM")],
             "edges": [edge("from", "P", "FROM", "FROM_ACCOUNT")]},
            {"nodes": [payment, node("TO", "BankAccount", account_number="TO")],
             "edges": [edge("to", "P", "TO", "TO_ACCOUNT")]},
        ]
        finding = dict(FINDING, rule_id="R008", evidence_references=[
            {"entity_type": "Payment", "entity_id": "PAY-1"},
        ])

        def execute(query, params):
            if query == EVIDENCE_QUERY:
                return [invoice_path(key) for key in ("I2", "I3", "I4")]
            self.assertEqual(params["payment_ids"], ["PAY-1"])
            self.assertEqual(params["invoices"], ["I1"])
            return witness_rows

        retriever = EvidenceSubgraphRetriever(execute, max_nodes=5, max_paths=3)
        context = retriever.retrieve(finding, hop_limit_override=2)
        self.assertEqual({e.type for e in context.edges},
                         {"FROM_ACCOUNT", "TO_ACCOUNT", "SETTLES", "DOCUMENTED_BY"})
        self.assertNotIn("R008_PAYMENT_EVIDENCE_INCOMPLETE", context.missing_evidence)
        witness_rows.pop()
        partial = retriever.retrieve(finding, hop_limit_override=2)
        self.assertIn("R008_PAYMENT_EVIDENCE_INCOMPLETE", partial.missing_evidence)

    def test_fixed_parameterized_query_and_property_whitelist(self):
        calls = []

        def execute(query, parameters):
            calls.append((query, parameters))
            return [invoice_path()]

        malicious = "A') DETACH DELETE n //"
        finding = dict(FINDING, companies=[malicious, "B"])
        context = EvidenceSubgraphRetriever(execute).retrieve(finding)
        query, parameters = calls[0]
        self.assertEqual(query, EVIDENCE_QUERY)
        self.assertNotIn(malicious, query)
        self.assertIn(malicious, parameters["companies"])
        self.assertEqual(parameters["date_from"], "2026-01-01")
        self.assertEqual(parameters["hop_limit"], 4)
        self.assertNotIn("risk_label", json.dumps(context.model_dump(mode="json")))
        self.assertNotIn("target_label", json.dumps(context.model_dump(mode="json")))
        self.assertEqual(len(context.paths[0].edge_ids), 2)
        self.assertTrue(context.nodes[0].source_reference["record_id"])

    def test_bounds_keep_whole_paths_without_dangling_edges(self):
        rows = [invoice_path("I2"), invoice_path("I1")]
        context = EvidenceSubgraphRetriever(lambda *_: rows, max_nodes=3, max_edges=2).retrieve(FINDING)
        self.assertEqual(len(context.nodes), 3)
        self.assertEqual(len(context.edges), 2)
        self.assertEqual(len(context.paths), 1)
        self.assertIn("SUBGRAPH_TRUNCATED", context.missing_evidence)
        ids = {item.id for item in context.nodes}
        self.assertTrue(all(item.source in ids and item.target in ids for item in context.edges))
        for options in ({"hop_limit": 5}, {"hop_limit": 0}, {"max_nodes": 0}, {"max_paths": 501}):
            with self.assertRaises(ValueError):
                EvidenceSubgraphRetriever(**options)

    def test_serialization_deterministic_under_row_order_and_budget(self):
        rows = [invoice_path("I2"), invoice_path("I1")]
        first = EvidenceSubgraphRetriever(lambda *_: rows, max_nodes=3, max_paths=1).retrieve(FINDING)
        second = EvidenceSubgraphRetriever(lambda *_: list(reversed(rows)), max_nodes=3, max_paths=1).retrieve(FINDING)
        self.assertEqual(first.model_dump_json(), second.model_dump_json())
        json.dumps(first.model_dump(mode="json"), allow_nan=False)
        self.assertEqual(next(n for n in first.nodes if "Invoice" in n.labels).properties["issue_date"], "2026-01-10")

    def test_offline_projection_uses_real_invoice_incidence_and_time_filter(self):
        context = EvidenceSubgraphRetriever(repository=MemoryRepository()).retrieve(FINDING)
        self.assertEqual({e.type for e in context.edges}, {"ISSUED", "RECEIVED_BY"})
        self.assertEqual({n.properties.get("invoice_key") for n in context.nodes if "Invoice" in n.labels}, {"I1"})
        self.assertIn("OFFLINE_PROJECTION_NO_UPSTREAM_PROVENANCE", context.missing_evidence)
        self.assertEqual(context.query_metadata["mode"], "repository_projection")

    def test_failure_and_empty_seed_are_explicit(self):
        def fail(*_):
            raise ConnectionError("private connection string")

        context = EvidenceSubgraphRetriever(fail).retrieve(FINDING)
        self.assertEqual(context.query_metadata["status"], "unavailable")
        self.assertIn("RETRIEVAL_UNAVAILABLE", context.missing_evidence)
        self.assertNotIn("private connection", context.model_dump_json())
        empty = EvidenceSubgraphRetriever(lambda *_: self.fail("executor called without seeds")).retrieve({})
        self.assertEqual(empty.missing_evidence, ["NO_SEED_ENTITIES"])
        with self.assertRaises(ValueError):
            EvidenceSubgraphRetriever().retrieve(FINDING, date_from="2026-02-01", date_to="2026-01-01")
        with self.assertRaises(ValueError):
            EvidenceSubgraphRetriever().retrieve(dict(FINDING, companies=[None]))

    def test_schema_provenance_path_retains_source_and_time(self):
        row = {"nodes": [node("I1", "Invoice", invoice_key="I1", issue_date="2026-01-10"),
                         node("V1", "InvoiceVersion", content_sha256="abc", valid_from="2026-01-10T00:00:00"),
                         node("R1", "IngestionRun", started_at="2026-01-10T00:00:00"),
                         node("S1", "DataSource", source_id="S1", source_file="invoices.xml")],
               "edges": [edge("iv", "I1", "V1", "HAS_VERSION"), edge("rv", "R1", "V1", "PRODUCED"),
                         edge("rs", "R1", "S1", "READ_FROM")]}
        context = EvidenceSubgraphRetriever(lambda *_: [row]).retrieve(FINDING)
        self.assertNotIn("UPSTREAM_SOURCE_NOT_RETRIEVED", context.missing_evidence)
        source = next(n for n in context.nodes if n.id == "S1")
        self.assertEqual(source.source_reference["source_file"], "invoices.xml")
        self.assertEqual(len(context.paths[0].edge_ids), 3)

    def test_workflow_old_call_and_new_context_and_unavailable_executor(self):
        workflow = InvestigationWorkflow(MemoryRepository())
        state = workflow.run([FINDING])
        self.assertEqual(len(state["assessments"]), 1)
        self.assertEqual(state["evidence_contexts"][0]["finding_id"], "F-1")
        self.assertEqual(state["assessments"][0]["evidence_context"], state["evidence_contexts"][0])
        old = ChiefRiskAgent().assess([FINDING], [], GraphAuditAgent().analyze(MemoryRepository()))
        self.assertEqual(old[0].risk_score, state["assessments"][0]["risk_score"])
        workflow.graph = None
        self.assertEqual(workflow.run([FINDING])["evidence_contexts"], state["evidence_contexts"])
        unavailable = InvestigationWorkflow(MemoryRepository(), evidence_retriever=EvidenceSubgraphRetriever())
        self.assertEqual(len(unavailable.run([FINDING])["assessments"]), 1)

    def test_audit_counts_shared_identity_and_payment_event_paths(self):
        shared = {"nodes": [node("A", "Company", tax_id="A"), node("BANK", "BankAccount", account_number="123"),
                            node("B", "Company", tax_id="B")],
                  "edges": [edge("ab", "A", "BANK", "USES_BANK"), edge("bb", "B", "BANK", "USES_BANK")]}
        payment = {"nodes": [node("A", "Company", tax_id="A"), node("T", "CommercialTransaction", transaction_key="T"),
                             node("P", "Payment", payment_date="2026-01-10", amount=100)],
                   "edges": [edge("at", "A", "T", "SELLER_IN"), edge("pt", "P", "T", "SETTLES")]}
        event = {"nodes": [node("A", "Company", tax_id="A"), node("T", "CommercialTransaction", transaction_key="T"),
                           node("E", "BusinessEvent", event_type="DELIVERED", occurred_at="2026-01-10T00:00:00")],
                 "edges": [edge("at", "A", "T", "SELLER_IN"), edge("te", "T", "E", "HAS_EVENT")]}
        context = EvidenceSubgraphRetriever(lambda *_: [shared, payment, event]).retrieve(FINDING)
        signals = {s.tax_id: s for s in GraphAuditAgent().analyze(MemoryRepository(), [context])}
        self.assertEqual(signals["A"].shared_identity_count, 1)
        self.assertEqual(signals["B"].shared_identity_count, 1)
        self.assertEqual(signals["A"].payment_event_count, 2)
        self.assertEqual(signals["A"].evidence_path_count, 3)

    def test_dashboard_never_infers_edges_from_company_order(self):
        legacy = dict(FINDING, companies=["A", "B", "C"], risk_type="CIRCULAR_INVOICING")
        graph = _graph_data([legacy])
        self.assertEqual(graph["nodes"], [])
        self.assertEqual(graph["edges"], [])
        self.assertEqual(graph["missing_contexts"], ["F-1"])
        context = EvidenceSubgraphRetriever(lambda *_: [invoice_path()]).retrieve(FINDING).model_dump(mode="json")
        actual = _graph_data([dict(FINDING, evidence_context=context)])
        self.assertEqual({e["type"] for e in actual["edges"]}, {"ISSUED", "RECEIVED_BY"})
        self.assertFalse(any(e["source"] == "A" and e["target"] == "B" for e in actual["edges"]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "workflow.json"
            path.write_text(json.dumps({"findings": [FINDING], "evidence_contexts": [context]}), encoding="utf-8")
            self.assertEqual(_load_findings(path)[0]["evidence_context"], context)

    def test_dashboard_normalizes_uploaded_assessments_with_source_metadata(self):
        context = EvidenceSubgraphRetriever(lambda *_: [invoice_path()]).retrieve(FINDING).model_dump(mode="json")
        source = dict(FINDING, risk_type="CIRCULAR_INVOICING", explanation="Actual invoice path")
        assessment = {"finding_id": "F-1", "source_finding": source, "risk_score": 91,
                      "evidence_context": context, "explanation_vi": "Assessment explanation"}
        payload = json.loads(json.dumps({"assessments": [assessment]}).encode("utf-8"))
        finding = _findings_from_payload(payload)[0]
        self.assertEqual(finding["rule_id"], "R001")
        self.assertEqual(finding["risk_type"], "CIRCULAR_INVOICING")
        self.assertEqual(finding["explanation"], "Actual invoice path")
        self.assertEqual(finding["risk_score"], 91)
        self.assertEqual(finding["evidence_context"], context)
        self.assertEqual(len(_graph_data([finding])["edges"]), 2)
        self.assertEqual(_findings_from_payload([assessment])[0], finding)
        with self.assertRaises(ValueError):
            _findings_from_payload("C:/private.json")
        with self.assertRaises(ValueError):
            _findings_from_payload({"assessments": [{"source_finding": "invalid"}]})

    def test_business_entities_sorted_ahead_of_taxonomy_metadata_nodes(self):
        row = {
            "nodes": [
                node("0", "InvoiceType", code="01GTKT"),
                node("528", "Invoice", invoice_key="INV-528", issue_date="2026-01-10"),
                node("527", "Company", tax_id="0101000001"),
                node("10", "Sector", code="4690"),
            ],
            "edges": [
                edge("e0", "528", "0", "HAS_INVOICE_TYPE"),
                edge("e1", "527", "528", "ISSUED"),
                edge("e2", "527", "10", "OPERATES_IN"),
            ],
        }
        context = EvidenceSubgraphRetriever(lambda *_: [row]).retrieve(FINDING)
        self.assertEqual([n.id for n in context.nodes[:2]], ["527", "528"])
        self.assertEqual([e.id for e in context.edges], ["e1", "e0", "e2"])


if __name__ == "__main__":
    unittest.main()
