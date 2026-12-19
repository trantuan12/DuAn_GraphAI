"""Graph-topology audit agent implemented without target-label access."""

from __future__ import annotations

from collections import defaultdict, deque
import math
from typing import Any

from Tang_2_Graph_Engine.Task_2B.rules.repository import GraphRepository

from .gnn_hrm import score_evidence_context_gnn
from .models import EvidenceContext, GraphSignal

# Rule-conditioned propagation weights inspired by NBFProj query conditioning.
RULE_RELATION_WEIGHTS: dict[str, dict[str, float]] = {
    "R001": {"ISSUED": 0.90, "RECEIVED_BY": 0.90, "SETTLES": 0.65, "USES_BANK": 0.40},
    "R002": {"USES_BANK": 0.95, "REGISTERED_AT": 0.85, "DIRECTS": 0.90, "ISSUED": 0.50},
    "R003": {"ISSUED": 0.85, "RECEIVED_BY": 0.85, "ADJUSTS": 0.70},
    "R004": {"ISSUED": 0.80, "RECEIVED_BY": 0.80, "ADJUSTS": 0.85},
    "R005": {"USES_BANK": 0.95, "SETTLES": 0.75, "ALLOCATED_TO": 0.75},
    "R006": {"ISSUED": 0.85, "DOCUMENTED_BY": 0.75, "RECEIVED_BY": 0.75},
    "R007": {"REFERENCES_PO": 0.85, "FULFILLS": 0.85, "DOCUMENTED_BY": 0.70},
    "R008": {"SETTLES": 0.92, "HAS_ALLOCATION": 0.85, "ALLOCATED_TO": 0.85, "ISSUED": 0.60, "RECEIVED_BY": 0.60},
    "DEFAULT": {"ISSUED": 0.75, "RECEIVED_BY": 0.75, "USES_BANK": 0.75, "REGISTERED_AT": 0.65, "DIRECTS": 0.75, "SETTLES": 0.70},
}


def t_conorm(a: float, b: float) -> float:
    """Product probabilistic sum T-conorm: a + b - ab."""
    ca = max(0.0, min(1.0, float(a)))
    cb = max(0.0, min(1.0, float(b)))
    return 1.0 - (1.0 - ca) * (1.0 - cb)


class GraphAuditAgent:
    def __init__(self, *, gnn_checkpoint_path: Any = None, gnn_scorer: Any = None) -> None:
        self.gnn_checkpoint_path = gnn_checkpoint_path
        self.gnn_scorer = gnn_scorer

    def analyze(self, repository: GraphRepository,
                evidence_contexts: list[EvidenceContext] | None = None,
                *,
                findings: list[dict[str, Any]] | None = None) -> list[GraphSignal]:
        signals, _ = self.analyze_with_details(
            repository,
            evidence_contexts,
            findings=findings,
        )
        return signals

    def analyze_with_details(
        self,
        repository: GraphRepository,
        evidence_contexts: list[EvidenceContext] | None = None,
        *,
        findings: list[dict[str, Any]] | None = None,
    ) -> tuple[list[GraphSignal], dict[str, dict[str, Any]]]:
        """Run graph topology, fuzzy propagation, and FinHRM-GNN once, returning signals + raw GNN audits."""
        adjacency: dict[str, set[str]] = defaultdict(set)
        reverse: dict[str, set[str]] = defaultdict(set)
        for edge in repository.trade_edges():
            adjacency[edge.seller_tax_id].add(edge.buyer_tax_id)
            reverse[edge.buyer_tax_id].add(edge.seller_tax_id)
            adjacency.setdefault(edge.buyer_tax_id, set())
            reverse.setdefault(edge.seller_tax_id, set())
        evidence_signals = self._evidence_signals(evidence_contexts or [])
        fuzzy_map = self.propagate_fuzzy_risk(evidence_contexts or [], findings=findings) if evidence_contexts else {}
        gnn_map, gnn_audits_by_finding = (
            self._score_gnn_signals_with_details(
                evidence_contexts,
                findings=findings,
                checkpoint_path=self.gnn_checkpoint_path,
                gnn_scorer=self.gnn_scorer,
            )
            if evidence_contexts
            else ({}, {})
        )
        nodes = sorted(set(adjacency) | set(reverse) | set(evidence_signals) | set(fuzzy_map))
        if not nodes:
            return [], gnn_audits_by_finding
        pagerank = self._pagerank(nodes, adjacency)
        betweenness = self._betweenness(nodes, adjacency)
        max_degree = max(1, max(len(adjacency[n]) + len(reverse[n]) for n in nodes))
        max_between = max(1.0, max(betweenness.values(), default=0.0))
        signals = []
        for node in nodes:
            degree_component = (len(adjacency[node]) + len(reverse[node])) / max_degree
            between_component = betweenness[node] / max_between
            topology_risk = min(100.0, 100 * (0.45 * degree_component + 0.35 * between_component + 0.20 * pagerank[node]))
            fuzzy_risk, exclusion_discount = fuzzy_map.get(node, (0.0, 0.0))
            gnn_risk, gnn_path, gnn_status = gnn_map.get(node, (0.0, [], "unavailable"))
            signals.append(GraphSignal(
                tax_id=node,
                in_degree=len(reverse[node]),
                out_degree=len(adjacency[node]),
                pagerank=round(pagerank[node], 8),
                betweenness=round(betweenness[node], 8),
                topology_risk=round(topology_risk, 2),
                fuzzy_risk=fuzzy_risk,
                exclusion_discount=exclusion_discount,
                gnn_risk=gnn_risk,
                gnn_explanation_path=gnn_path,
                gnn_model_status=gnn_status,
                **evidence_signals.get(node, {}),
            ))
        return signals, gnn_audits_by_finding

    @staticmethod
    def _score_gnn_signals(
        evidence_contexts: list[EvidenceContext],
        *,
        findings: list[dict[str, Any]] | None = None,
        checkpoint_path: Any = None,
    ) -> dict[str, tuple[float, list[str], str]]:
        aggregated, _ = GraphAuditAgent._score_gnn_signals_with_details(
            evidence_contexts,
            findings=findings,
            checkpoint_path=checkpoint_path,
        )
        return aggregated

    @staticmethod
    def _score_gnn_signals_with_details(
        evidence_contexts: list[EvidenceContext],
        *,
        findings: list[dict[str, Any]] | None = None,
        checkpoint_path: Any = None,
        gnn_scorer: Any = None,
    ) -> tuple[dict[str, tuple[float, list[str], str]], dict[str, dict[str, Any]]]:
        finding_by_id = {
            str(item.get("finding_id") or ""): item
            for item in (findings or [])
        }
        aggregated: dict[str, tuple[float, list[str], str]] = {}
        audits_by_finding: dict[str, dict[str, Any]] = {}
        for ctx in evidence_contexts:
            f_meta = finding_by_id.get(ctx.finding_id)
            if gnn_scorer is not None:
                res = gnn_scorer(ctx, finding=f_meta)
            else:
                res = score_evidence_context_gnn(ctx, finding=f_meta, checkpoint_path=checkpoint_path)
            audits_by_finding[ctx.finding_id] = dict(res)
            status = str(res.get("model_status") or "unavailable")
            path = list(res.get("top_explanation_path") or [])
            comp_scores = res.get("company_scores") or {}
            if status == "loaded":
                for tax_id, raw_score in comp_scores.items():
                    score_val = round(float(raw_score), 2)
                    prev = aggregated.get(tax_id)
                    if prev is None or score_val >= prev[0]:
                        aggregated[tax_id] = (score_val, path, status)
            else:
                for node in ctx.nodes:
                    if "Company" not in node.labels:
                        continue
                    tax_id = str(node.properties.get("tax_id") or "")
                    if tax_id and tax_id not in aggregated:
                        aggregated[tax_id] = (0.0, [], "unavailable")
        return aggregated, audits_by_finding

    @staticmethod
    def propagate_fuzzy_risk(
        evidence_contexts: list[EvidenceContext],
        findings: list[dict[str, Any]] | None = None,
        *,
        steps: int = 3,
    ) -> dict[str, tuple[float, float]]:
        """Propagate rule-conditioned fuzzy risk over EvidenceContext edges with Reichenbach exclusion discount."""
        finding_by_id = {
            str(item.get("finding_id") or ""): item
            for item in (findings or [])
        }
        aggregated: dict[str, tuple[float, float]] = {}

        for ctx in evidence_contexts:
            nodes_by_id = {n.id: n for n in ctx.nodes}
            if not nodes_by_id:
                continue
            f_meta = finding_by_id.get(ctx.finding_id, {})
            rule_id = str(f_meta.get("rule_id") or "DEFAULT")
            rel_weights = RULE_RELATION_WEIGHTS.get(rule_id, RULE_RELATION_WEIGHTS["DEFAULT"])
            seed_tax_ids = {str(t) for t in (f_meta.get("companies") or [])}

            membership: dict[str, float] = {}
            incident_adj: dict[str, list[tuple[str, str]]] = defaultdict(list)
            for node in ctx.nodes:
                tax = str(node.properties.get("tax_id") or "")
                if "Company" in node.labels and (tax in seed_tax_ids or (not seed_tax_ids)):
                    membership[node.id] = 0.65
                else:
                    membership[node.id] = 0.20

            bank_companies: dict[str, set[str]] = defaultdict(set)
            has_po_ref = False
            has_grn_fulfill = False
            for edge in ctx.edges:
                if edge.source in nodes_by_id and edge.target in nodes_by_id:
                    incident_adj[edge.source].append((edge.target, edge.type))
                    incident_adj[edge.target].append((edge.source, edge.type))
                if edge.type == "USES_BANK":
                    src_node = nodes_by_id.get(edge.source)
                    dst_node = nodes_by_id.get(edge.target)
                    if src_node and dst_node:
                        if "Company" in src_node.labels and "BankAccount" in dst_node.labels:
                            bank_companies[dst_node.id].add(src_node.id)
                        elif "Company" in dst_node.labels and "BankAccount" in src_node.labels:
                            bank_companies[src_node.id].add(dst_node.id)
                elif edge.type == "REFERENCES_PO":
                    has_po_ref = True
                elif edge.type == "FULFILLS":
                    has_grn_fulfill = True

            # Compute Reichenbach symbolic exclusion discount for legitimate high-fanout escrow/gateways or 3-way match.
            discount = 0.0
            for bank_id, comps in bank_companies.items():
                bank_node = nodes_by_id[bank_id]
                bname = str(bank_node.properties.get("bank_name") or "").upper()
                if len(comps) >= 8 or any(tok in bname for tok in ("ESCROW", "GATEWAY", "KHO BAC", "CONG THANH TOAN")):
                    discount = max(discount, 0.40)
                elif len(comps) >= 5:
                    discount = max(discount, 0.25)
            if has_po_ref and has_grn_fulfill and rule_id == "R007":
                discount = max(discount, 0.20)

            for _ in range(max(1, steps)):
                updated = dict(membership)
                for nid, cur_val in membership.items():
                    neighbors = incident_adj.get(nid, [])
                    if not neighbors:
                        continue
                    deg_norm = 1.0 / math.sqrt(len(neighbors))
                    acc = cur_val
                    for nbr_id, rel_type in neighbors:
                        w = rel_weights.get(rel_type, 0.35)
                        msg = 0.55 * w * deg_norm * membership.get(nbr_id, 0.0)
                        acc = t_conorm(acc, msg)
                    updated[nid] = min(1.0, acc)
                membership = updated

            for nid, val in membership.items():
                node = nodes_by_id[nid]
                if "Company" not in node.labels:
                    continue
                tax_id = str(node.properties.get("tax_id") or "")
                if not tax_id:
                    continue
                score_100 = round(val * 100.0 * (1.0 - 0.5 * discount), 2)
                prev_score, prev_disc = aggregated.get(tax_id, (0.0, 0.0))
                aggregated[tax_id] = (max(prev_score, score_100), max(prev_disc, round(discount, 3)))

        return aggregated

    @staticmethod
    def _evidence_signals(contexts: list[EvidenceContext]) -> dict[str, dict[str, int]]:
        paths, identities, events = defaultdict(set), defaultdict(set), defaultdict(set)
        for context in contexts:
            nodes = {node.id: node for node in context.nodes}
            edges = {edge.id: edge for edge in context.edges}
            for path in context.paths:
                members = [nodes[item] for item in path.node_ids if item in nodes]
                companies = {str(n.properties["tax_id"]) for n in members if "Company" in n.labels and n.properties.get("tax_id")}
                for tax_id in companies:
                    paths[tax_id].add((tuple(path.node_ids), tuple(path.edge_ids)))
                    events[tax_id].update(n.id for n in members if set(n.labels) & {"Payment", "BusinessEvent"})
                # Count actual shared identity incidence, not mere co-occurrence on a path.
                for identity in members:
                    if not set(identity.labels) & {"Address", "Person", "BankAccount"}:
                        continue
                    linked = set()
                    for edge_id in path.edge_ids:
                        edge = edges.get(edge_id)
                        if edge is None or edge.type not in {"REGISTERED_AT", "DIRECTS", "USES_BANK"}:
                            continue
                        other = edge.target if edge.source == identity.id else edge.source if edge.target == identity.id else None
                        company = nodes.get(other)
                        if company and "Company" in company.labels and company.properties.get("tax_id"):
                            linked.add(str(company.properties["tax_id"]))
                    if len(linked) > 1:
                        for tax_id in linked:
                            identities[tax_id].add(identity.id)
        return {tax_id: {"evidence_path_count": len(values), "shared_identity_count": len(identities[tax_id]),
                         "payment_event_count": len(events[tax_id])} for tax_id, values in paths.items()}

    @staticmethod
    def _pagerank(nodes: list[str], adjacency: dict[str, set[str]], iterations: int = 40) -> dict[str, float]:
        size = len(nodes)
        ranks = {node: 1.0 / size for node in nodes}
        damping = 0.85
        for _ in range(iterations):
            dangling = sum(ranks[node] for node in nodes if not adjacency[node]) / size
            updated = {node: (1 - damping) / size + damping * dangling for node in nodes}
            for source in nodes:
                if adjacency[source]:
                    share = damping * ranks[source] / len(adjacency[source])
                    for target in adjacency[source]:
                        updated[target] += share
            ranks = updated
        return ranks

    @staticmethod
    def _betweenness(nodes: list[str], adjacency: dict[str, set[str]]) -> dict[str, float]:
        centrality = {node: 0.0 for node in nodes}
        for source in nodes:
            stack: list[str] = []
            predecessors = {node: [] for node in nodes}
            paths = dict.fromkeys(nodes, 0.0)
            paths[source] = 1.0
            distance = dict.fromkeys(nodes, -1)
            distance[source] = 0
            queue = deque([source])
            while queue:
                current = queue.popleft()
                stack.append(current)
                for neighbour in adjacency[current]:
                    if distance[neighbour] < 0:
                        queue.append(neighbour)
                        distance[neighbour] = distance[current] + 1
                    if distance[neighbour] == distance[current] + 1:
                        paths[neighbour] += paths[current]
                        predecessors[neighbour].append(current)
            dependency = dict.fromkeys(nodes, 0.0)
            while stack:
                target = stack.pop()
                for predecessor in predecessors[target]:
                    if paths[target]:
                        dependency[predecessor] += (paths[predecessor] / paths[target]) * (1 + dependency[target])
                if target != source:
                    centrality[target] += dependency[target]
        return centrality
