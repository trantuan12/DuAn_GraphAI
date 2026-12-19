"""Bounded ontology traversal. Only fixed read queries; no generated Cypher."""

from __future__ import annotations

import json
import math
from datetime import date, datetime
from typing import Any, Callable, Iterable

from .models import EvidenceContext, EvidenceEdge, EvidenceNode, EvidencePath


NODE_PROPERTIES = (
    "tax_id", "name", "invoice_key", "invoice_number", "issue_date", "total_amount",
    "currency", "account_number", "bank_name", "address_key", "normalized_text", "uid",
    "transaction_key", "transaction_date", "payment_id", "payment_date", "amount",
    "allocation_id", "allocated_amount", "event_id", "event_type", "occurred_at", "status",
    "source_id", "source_file", "source_format", "run_id", "started_at", "version_id",
    "content_sha256", "valid_from", "lifecycle_status", "po_number", "receipt_number",
    "order_date", "accepted_amount", "code", "description", "method", "reference",
)
EDGE_PROPERTIES = ("amount", "allocated_amount", "reason", "valid_from", "valid_to", "source", "source_file")
RELATIONSHIPS = (
    "ISSUED", "RECEIVED_BY", "USES_BANK", "REGISTERED_AT", "DIRECTS", "SELLER_IN",
    "BUYER_IN", "DOCUMENTED_BY", "SETTLES", "HAS_ALLOCATION", "ALLOCATED_TO", "HAS_EVENT",
    "HAS_VERSION", "PRODUCED", "READ_FROM", "ADJUSTS", "REFERENCES_PO", "FULFILLS",
    "HAS_INVOICE_TYPE", "ISSUED_VIA", "OPERATES_IN", "CLASSIFIED_IN", "FROM_ACCOUNT", "TO_ACCOUNT",
)
LABELS = (
    "Company", "Invoice", "BankAccount", "Address", "Person", "CommercialTransaction",
    "Payment", "PaymentAllocation", "BusinessEvent", "InvoiceVersion", "IngestionRun",
    "DataSource", "PurchaseOrder", "GoodsReceipt", "InvoiceType", "IssuanceMode", "Sector",
)
TIME_PROPERTIES = ("issue_date", "transaction_date", "payment_date", "occurred_at", "valid_from", "started_at", "order_date")

NODE_LABEL_PRIORITY: dict[str, int] = {
    "Company": 0,
    "Invoice": 1,
    "BankAccount": 2,
    "Person": 3,
    "Address": 4,
    "CommercialTransaction": 5,
    "Payment": 6,
    "PaymentAllocation": 7,
    "PurchaseOrder": 8,
    "GoodsReceipt": 9,
    "BusinessEvent": 10,
    "InvoiceVersion": 20,
    "IngestionRun": 21,
    "DataSource": 22,
    "InvoiceType": 30,
    "IssuanceMode": 31,
    "Sector": 32,
}

EDGE_TYPE_PRIORITY: dict[str, int] = {
    "ISSUED": 0,
    "RECEIVED_BY": 1,
    "USES_BANK": 2,
    "DIRECTS": 3,
    "REGISTERED_AT": 4,
    "SELLER_IN": 5,
    "BUYER_IN": 6,
    "DOCUMENTED_BY": 7,
    "SETTLES": 8,
    "FROM_ACCOUNT": 9,
    "TO_ACCOUNT": 10,
    "HAS_ALLOCATION": 11,
    "ALLOCATED_TO": 12,
    "ADJUSTS": 13,
    "REFERENCES_PO": 14,
    "FULFILLS": 15,
    "HAS_EVENT": 16,
    "HAS_VERSION": 20,
    "PRODUCED": 21,
    "READ_FROM": 22,
    "HAS_INVOICE_TYPE": 30,
    "ISSUED_VIA": 31,
    "OPERATES_IN": 32,
    "CLASSIFIED_IN": 33,
}


def node_priority_key(node: EvidenceNode) -> tuple[int, str]:
    """Sort business entity nodes deterministically ahead of metadata/taxonomy nodes."""
    return (min((NODE_LABEL_PRIORITY.get(lbl, 50) for lbl in node.labels), default=50), node.id)


def edge_priority_key(edge: EvidenceEdge) -> tuple[int, str]:
    """Sort high-signal transaction/identity edges deterministically ahead of metadata edges."""
    return (EDGE_TYPE_PRIORITY.get(edge.type, 50), edge.id)

# The hard traversal ceiling is literal; every caller-controlled value is a parameter.
EVIDENCE_QUERY = """
CALL () {
  MATCH (seed:Company) WHERE seed.tax_id IN $companies RETURN seed
  UNION
  MATCH (seed:Invoice) WHERE seed.invoice_key IN $invoices RETURN seed
}
WITH seed
MATCH path = (seed)-[:ISSUED|RECEIVED_BY|USES_BANK|REGISTERED_AT|DIRECTS|SELLER_IN|BUYER_IN|DOCUMENTED_BY|SETTLES|HAS_ALLOCATION|ALLOCATED_TO|HAS_EVENT|HAS_VERSION|PRODUCED|READ_FROM|ADJUSTS|REFERENCES_PO|FULFILLS|HAS_INVOICE_TYPE|ISSUED_VIA|OPERATES_IN|CLASSIFIED_IN*1..4]-(other)
WHERE length(path) <= $hop_limit
  AND all(n IN nodes(path) WHERE any(label IN labels(n) WHERE label IN $labels))
  AND all(n IN nodes(path) WHERE
    coalesce(n.issue_date, n.transaction_date, n.payment_date, n.occurred_at) IS NULL OR
    (($date_from IS NULL OR date(coalesce(n.issue_date, n.transaction_date, n.payment_date, n.occurred_at)) >= date($date_from)) AND
     ($date_to IS NULL OR date(coalesce(n.issue_date, n.transaction_date, n.payment_date, n.occurred_at)) <= date($date_to))))
LIMIT $path_limit
"""

PAYMENT_EVIDENCE_QUERY = """
MATCH (payment:Payment) WHERE payment.payment_id IN $payment_ids
  AND ($date_from IS NULL OR date(payment.payment_date) >= date($date_from))
  AND ($date_to IS NULL OR date(payment.payment_date) <= date($date_to))
CALL (payment) {
  MATCH path = (payment)-[:SETTLES]->(:CommercialTransaction)-[:DOCUMENTED_BY]->(invoice:Invoice)
  WHERE invoice.invoice_key IN $invoices
    AND ($date_from IS NULL OR date(invoice.issue_date) >= date($date_from))
    AND ($date_to IS NULL OR date(invoice.issue_date) <= date($date_to))
  RETURN path
  UNION ALL
  MATCH path = (payment)-[:FROM_ACCOUNT]->(:BankAccount)
  RETURN path
  UNION ALL
  MATCH path = (payment)-[:TO_ACCOUNT]->(:BankAccount)
  RETURN path
}
WITH path WHERE length(path) <= $hop_limit
LIMIT $path_limit
"""

_PATH_PROJECTION = """
RETURN [n IN nodes(path) | {id: elementId(n), labels: labels(n),
    properties: [key IN $node_properties WHERE n[key] IS NOT NULL | {key: key, value: n[key]}]}] AS nodes,
  [r IN relationships(path) | {id: elementId(r), source: elementId(startNode(r)),
    target: elementId(endNode(r)), type: type(r),
    properties: [key IN $edge_properties WHERE r[key] IS NOT NULL | {key: key, value: r[key]}]}] AS edges
"""

EVIDENCE_QUERY += _PATH_PROJECTION
PAYMENT_EVIDENCE_QUERY += _PATH_PROJECTION


def _json_value(value: Any) -> Any:
    if hasattr(value, "to_native"):
        value = value.to_native()
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    raise ValueError("Unsupported evidence property type")


def _properties(raw: Any, whitelist: tuple[str, ...]) -> dict[str, Any]:
    values = raw if isinstance(raw, dict) else {item["key"]: item["value"] for item in raw or []}
    return {key: _json_value(values[key]) for key in sorted(values) if key in whitelist}


def _seed_ids(values: Any) -> list[str]:
    values = [values] if isinstance(values, str) else list(values or [])
    if len(values) > 100 or any(not isinstance(value, str) or not value.strip() or len(value) > 512 for value in values):
        raise ValueError("Evidence seeds must contain at most 100 non-empty string IDs of at most 512 characters")
    return sorted(set(values))


class EvidenceSubgraphRetriever:
    def __init__(self, query_executor: Callable[[str, dict], Iterable[dict]] | None = None,
                 *, repository: Any = None, hop_limit: int = 4, max_nodes: int = 80,
                 max_edges: int = 120, max_paths: int = 80):
        for name, value, ceiling in (("hop_limit", hop_limit, 4), ("max_nodes", max_nodes, 500),
                                     ("max_edges", max_edges, 1000), ("max_paths", max_paths, 500)):
            if type(value) is not int or not 1 <= value <= ceiling:
                raise ValueError(f"{name} must be between 1 and {ceiling}")
        self.executor = query_executor
        self.repository = repository
        self.hop_limit, self.max_nodes, self.max_edges, self.max_paths = hop_limit, max_nodes, max_edges, max_paths

    @classmethod
    def from_repository(cls, repository: Any) -> "EvidenceSubgraphRetriever":
        # Existing repository protocol stays unchanged; no driver is created here.
        driver, config = getattr(repository, "_driver", None), getattr(repository, "config", None)
        if driver is None or config is None:
            return cls(repository=repository)

        def execute(query: str, parameters: dict) -> list[dict]:
            with driver.session(database=config.database) as session:
                return session.execute_read(lambda tx: [dict(row) for row in tx.run(query, parameters)])
        return cls(execute)

    def retrieve(self, finding: dict, *, date_from: str | None = None,
                 date_to: str | None = None,
                 hop_limit_override: int | None = None) -> EvidenceContext:
        effective_hop = self.hop_limit if hop_limit_override is None else hop_limit_override
        if type(effective_hop) is not int or not 1 <= effective_hop <= 4:
            raise ValueError("hop_limit_override must be between 1 and 4")
        evidence = finding.get("evidence") or {}
        start, end = date_from or evidence.get("date_from"), date_to or evidence.get("date_to")
        start = date.fromisoformat(str(start)).isoformat() if start else None
        end = date.fromisoformat(str(end)).isoformat() if end else None
        if start and end and start > end:
            raise ValueError("date_from must not exceed date_to")
        parameters = dict(companies=_seed_ids(finding.get("companies")),
                          invoices=_seed_ids(finding.get("invoices")), date_from=start, date_to=end,
                          hop_limit=effective_hop, path_limit=self.max_paths + 1,
                          labels=list(LABELS), node_properties=list(NODE_PROPERTIES), edge_properties=list(EDGE_PROPERTIES))
        payment_ids = []
        if self.executor and finding.get("rule_id") == "R008":
            payment_ids = _seed_ids([
                ref["entity_id"] for ref in finding.get("evidence_references") or []
                if ref.get("entity_type") == "Payment"
            ] or evidence.get("payment_ids"))
        context = EvidenceContext(finding_id=str(finding.get("finding_id") or "UNIDENTIFIED"),
            query_metadata={"template": "ontology_evidence_v1", "parameters": parameters,
                            "max_nodes": self.max_nodes, "max_edges": self.max_edges,
                            "mode": "neo4j" if self.executor else "repository_projection", "status": "ok"})
        if not parameters["companies"] and not parameters["invoices"]:
            context.missing_evidence = ["NO_SEED_ENTITIES"]
            return context
        try:
            payment_rows = []
            if payment_ids:
                payment_rows = [
                    dict(row, payment_witness=True)
                    for row in self.executor(PAYMENT_EVIDENCE_QUERY, dict(parameters, payment_ids=payment_ids))
                ]
            rows = list(self.executor(EVIDENCE_QUERY, parameters) if self.executor else self._offline_rows(parameters, hop_limit=effective_hop))
            self._assemble(context, payment_rows + rows, hop_limit=effective_hop)
            if payment_ids:
                required = {"FROM_ACCOUNT", "TO_ACCOUNT", "SETTLES"}
                observed = {node.id: set() for node in context.nodes if node.properties.get("payment_id") in payment_ids}
                for edge in context.edges:
                    if edge.source in observed:
                        observed[edge.source].add(edge.type)
                if len(observed) != len(payment_ids) or any(not required <= types for types in observed.values()):
                    context.missing_evidence.append("R008_PAYMENT_EVIDENCE_INCOMPLETE")
        except Exception as exc:
            # Failed queries must never turn partial evidence into a complete-looking graph.
            context.nodes, context.edges, context.paths = [], [], []
            err_msg = str(exc).lower()
            err_type = type(exc).__name__
            is_timeout = ("timeout" in err_msg or "timed out" in err_msg
                          or "deadline" in err_msg or "timeout" in err_type.lower())
            error_code = "RETRIEVAL_TIMEOUT" if is_timeout else "RETRIEVAL_UNAVAILABLE"
            context.query_metadata.update(status="unavailable", error_type=err_type,
                                          error_code=error_code, partial=False)
            context.missing_evidence.append(error_code)
        if not context.paths:
            context.missing_evidence.append("NO_EVIDENCE_PATHS")
        if not self.executor:
            context.missing_evidence.append("OFFLINE_PROJECTION_NO_UPSTREAM_PROVENANCE")
        context.missing_evidence = sorted(set(context.missing_evidence))
        return context

    def _assemble(self, context: EvidenceContext, rows: list[dict], *, hop_limit: int | None = None) -> None:
        effective_hop = self.hop_limit if hop_limit is None else hop_limit
        nodes, edges, paths = {}, {}, {}
        truncated = len(rows) > self.max_paths
        # Stable ordering also protects injected executors returning rows in arbitrary order.
        rows = sorted(rows, key=lambda row: (
            not row.get("payment_witness"), len(row.get("edges", [])), json.dumps(row, sort_keys=True, default=str)
        ))
        for row in rows:
            raw_nodes, raw_edges = row.get("nodes", []), row.get("edges", [])
            if not raw_edges or len(raw_edges) > effective_hop or len(raw_nodes) != len(raw_edges) + 1:
                continue
            path_nodes = [EvidenceNode(id=str(n["id"]), labels=sorted(set(n["labels"]) & set(LABELS)),
                                      properties=_properties(n.get("properties"), NODE_PROPERTIES),
                                      source_reference={"system": "neo4j" if self.executor else "repository", "record_id": str(n["id"])}) for n in raw_nodes]
            path_edges = [EvidenceEdge(id=str(e["id"]), source=str(e["source"]), target=str(e["target"]),
                                      type=str(e["type"]), properties=_properties(e.get("properties"), EDGE_PROPERTIES)) for e in raw_edges]
            node_ids, edge_ids = [n.id for n in path_nodes], [e.id for e in path_edges]
            if any(not n.labels for n in path_nodes) or any(e.type not in RELATIONSHIPS for e in path_edges):
                continue
            if any({e.source, e.target} != {node_ids[i], node_ids[i + 1]} for i, e in enumerate(path_edges)):
                continue
            if (len(set(nodes) | set(node_ids)) > self.max_nodes or len(set(edges) | set(edge_ids)) > self.max_edges
                    or len(paths) >= self.max_paths):
                truncated = True
                continue
            for node in path_nodes:
                node.source_reference.update({key: node.properties[key] for key in ("source_id", "source_file", "content_sha256") if key in node.properties})
                nodes.setdefault(node.id, node)
            for edge in path_edges:
                edges.setdefault(edge.id, edge)
            description = " ; ".join(f"{e.source} -[{e.type}]-> {e.target}" for e in path_edges)
            key = (tuple(node_ids), tuple(edge_ids))
            paths[key] = EvidencePath(node_ids=node_ids, edge_ids=edge_ids, description=description)
        context.nodes = sorted(nodes.values(), key=node_priority_key)
        context.edges = sorted(edges.values(), key=edge_priority_key)
        context.paths = [paths[key] for key in sorted(paths)]
        if truncated:
            context.missing_evidence.append("SUBGRAPH_TRUNCATED")
        if not any(n.properties.get("source_file") or n.properties.get("source_id") for n in context.nodes):
            context.missing_evidence.append("UPSTREAM_SOURCE_NOT_RETRIEVED")
        if not any(any(n.properties.get(key) for key in TIME_PROPERTIES) for n in context.nodes):
            context.missing_evidence.append("TEMPORAL_EVIDENCE_NOT_RETRIEVED")

    def _offline_rows(self, parameters: dict, *, hop_limit: int | None = None) -> Iterable[dict]:
        effective_hop = self.hop_limit if hop_limit is None else hop_limit
        # ponytail: offline fallback projects known invoices only; use an executor for full ontology traversal.
        method = getattr(self.repository, "trade_edges", None)
        if not callable(method):
            return
        for trade in sorted(method(), key=lambda item: (item.seller_tax_id, item.buyer_tax_id)):
            for invoice in sorted(trade.invoices, key=lambda item: item.invoice_key):
                if not (set(parameters["companies"]) & {trade.seller_tax_id, trade.buyer_tax_id}
                        or invoice.invoice_key in parameters["invoices"]):
                    continue
                issued = _json_value(invoice.issue_date)
                if issued and ((parameters["date_from"] and issued[:10] < parameters["date_from"])
                               or (parameters["date_to"] and issued[:10] > parameters["date_to"])):
                    continue
                seller, buyer, inv = "Company:" + trade.seller_tax_id, "Company:" + trade.buyer_tax_id, "Invoice:" + invoice.invoice_key
                nodes = [{"id": seller, "labels": ["Company"], "properties": {"tax_id": trade.seller_tax_id}},
                         {"id": inv, "labels": ["Invoice"], "properties": {"invoice_key": invoice.invoice_key, "issue_date": issued, "total_amount": invoice.total_amount}},
                         {"id": buyer, "labels": ["Company"], "properties": {"tax_id": trade.buyer_tax_id}}]
                edges = [{"id": seller + "|ISSUED|" + inv, "source": seller, "target": inv, "type": "ISSUED"},
                         {"id": inv + "|RECEIVED_BY|" + buyer, "source": inv, "target": buyer, "type": "RECEIVED_BY"}]
                if effective_hop == 1:
                    for i in range(2):
                        yield {"nodes": nodes[i:i + 2], "edges": edges[i:i + 1]}
                else:
                    yield {"nodes": nodes, "edges": edges}
