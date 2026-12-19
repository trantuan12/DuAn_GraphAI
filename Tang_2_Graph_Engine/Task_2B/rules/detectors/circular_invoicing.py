"""Detect directed invoice cycles with repeated transactions on every edge."""

from __future__ import annotations

from collections import defaultdict
from datetime import date

from ..config import RuleConfig
from ..models import RiskFinding, Severity
from ..repository import GraphRepository, TradeEdge


def _canonical_cycle(nodes: list[str]) -> tuple[str, ...]:
    """Canonicalize directed rotations while preserving edge direction."""

    rotations = [tuple(nodes[index:] + nodes[:index]) for index in range(len(nodes))]
    return min(rotations)


def _temporal_witness(
    edges: list[TradeEdge], window_days: int
) -> tuple[date, date, list[str]] | None:
    """Find a date window containing at least one invoice from every edge."""

    events: list[tuple[date, int, str]] = []
    for edge_index, edge in enumerate(edges):
        dated = [invoice for invoice in edge.invoices if invoice.issue_date is not None]
        if not dated:
            return None
        events.extend(
            (invoice.issue_date, edge_index, invoice.invoice_key)
            for invoice in dated
            if invoice.issue_date is not None
        )
    events.sort()

    counts: dict[int, int] = defaultdict(int)
    left = 0
    for right, (current_date, edge_index, _key) in enumerate(events):
        counts[edge_index] += 1
        while (current_date - events[left][0]).days > window_days:
            old_edge = events[left][1]
            counts[old_edge] -= 1
            if counts[old_edge] == 0:
                del counts[old_edge]
            left += 1
        if len(counts) == len(edges):
            selected = events[left : right + 1]
            return selected[0][0], selected[-1][0], sorted({event[2] for event in selected})
    return None


class CircularInvoicingDetector:
    rule_id = "R001"
    risk_type = "CIRCULAR_INVOICING"

    def detect(self, repository: GraphRepository, config: RuleConfig) -> list[RiskFinding]:
        qualified: dict[tuple[str, str], TradeEdge] = {}
        adjacency: dict[str, set[str]] = defaultdict(set)
        for edge in repository.trade_edges():
            repeated = edge.invoice_count >= config.cycle_min_invoices_per_edge
            material_single = (
                edge.invoice_count == 1
                and edge.total_amount >= config.cycle_single_invoice_min_amount
            )
            if not repeated and not material_single:
                continue
            qualified[(edge.seller_tax_id, edge.buyer_tax_id)] = edge
            adjacency[edge.seller_tax_id].add(edge.buyer_tax_id)

        cycles: set[tuple[str, ...]] = set()
        for start in sorted(adjacency):
            self._dfs(start, start, [start], adjacency, config, cycles)

        findings: list[RiskFinding] = []
        for cycle in sorted(cycles):
            cycle_edges = [
                qualified[(cycle[index], cycle[(index + 1) % len(cycle)])]
                for index in range(len(cycle))
            ]
            temporal = _temporal_witness(cycle_edges, config.cycle_temporal_window_days)
            if temporal is None:
                continue
            date_from, date_to, witness_invoice_keys = temporal
            invoice_keys = sorted(
                {invoice.invoice_key for edge in cycle_edges for invoice in edge.invoices}
            )
            total_value = sum(edge.total_amount for edge in cycle_edges)
            score = max(80.0, 98.0 - (len(cycle) - 3) * 4.0)
            severity = Severity.CRITICAL if score >= 90 else Severity.HIGH
            findings.append(
                RiskFinding(
                    rule_id=self.rule_id,
                    risk_type=self.risk_type,
                    severity=severity,
                    risk_score=score,
                    companies=list(cycle),
                    invoices=invoice_keys,
                    evidence={
                        "cycle_order": list(cycle) + [cycle[0]],
                        "cycle_length": len(cycle),
                        "edge_invoice_counts": [edge.invoice_count for edge in cycle_edges],
                        "total_value": total_value,
                        "temporal_window_days": (date_to - date_from).days,
                        "date_from": date_from.isoformat(),
                        "date_to": date_to.isoformat(),
                        "witness_invoice_keys": witness_invoice_keys,
                    },
                    explanation=(
                        "Phát hiện chu trình giao dịch khép kín "
                        + " → ".join(list(cycle) + [cycle[0]])
                    ),
                    parameters_version=config.parameters_version,
                )
            )
        return findings

    @staticmethod
    def _dfs(
        start: str,
        current: str,
        path: list[str],
        adjacency: dict[str, set[str]],
        config: RuleConfig,
        cycles: set[tuple[str, ...]],
    ) -> None:
        for neighbour in sorted(adjacency.get(current, set())):
            if neighbour == start:
                if len(path) >= config.cycle_min_length:
                    cycles.add(_canonical_cycle(path))
                continue
            if neighbour in path or len(path) >= config.cycle_max_length:
                continue
            CircularInvoicingDetector._dfs(
                start,
                neighbour,
                path + [neighbour],
                adjacency,
                config,
                cycles,
            )
