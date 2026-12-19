"""Build a transparent pseudo-labelled dataset from existing live findings."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from Tang_3_Multi_Agent.models import EvidenceContext, EvidenceEdge, EvidenceNode, EvidencePath


def _groups(findings: list[dict[str, Any]]) -> dict[str, str]:
    parent: dict[str, str] = {}

    def find(value: str) -> str:
        parent.setdefault(value, value)
        if parent[value] != value:
            parent[value] = find(parent[value])
        return parent[value]

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    for finding in findings:
        entities = [f"C:{item}" for item in finding.get("companies", [])]
        entities += [f"I:{item}" for item in finding.get("invoices", [])]
        entities = entities or [f"F:{finding['finding_id']}"]
        for entity in entities[1:]:
            union(entities[0], entity)
    result = {}
    for finding in findings:
        entities = [f"C:{item}" for item in finding.get("companies", [])]
        entities += [f"I:{item}" for item in finding.get("invoices", [])]
        root = find((entities or [f"F:{finding['finding_id']}"])[0])
        result[finding["finding_id"]] = "ENTITY-" + hashlib.sha256(root.encode()).hexdigest()[:16]
    return result


def _event_date(finding: dict[str, Any], context: Any) -> str:
    candidates = []
    for node in context.nodes:
        for key in ("issue_date", "transaction_date", "payment_date", "occurred_at", "valid_from", "date"):
            value = node.properties.get(key)
            if value:
                try:
                    candidates.append(date.fromisoformat(str(value)[:10]))
                except ValueError:
                    pass
    for value in (finding.get("detected_at"), (finding.get("evidence") or {}).get("date_to")):
        if value:
            try:
                candidates.append(date.fromisoformat(str(value)[:10]))
            except ValueError:
                pass
    return max(candidates, default=date(2026, 1, 1)).isoformat()


def _context(finding: dict[str, Any]) -> EvidenceContext:
    nodes: dict[str, EvidenceNode] = {}
    edges: dict[str, EvidenceEdge] = {}
    paths: list[EvidencePath] = []

    def add_node(raw: dict[str, Any]) -> str:
        node_id = f"{raw.get('entity_type', 'Entity')}:{raw['entity_id']}"
        nodes.setdefault(node_id, EvidenceNode(
            id=node_id,
            labels=[str(raw.get("entity_type") or "Entity")],
            properties=dict(raw.get("properties") or {}),
            source_reference={"system": "rule_engine", "role": raw.get("role", "EVIDENCE")},
        ))
        return node_id

    for tax_id in finding.get("companies", []):
        add_node({"entity_type": "Company", "entity_id": tax_id, "properties": {"tax_id": tax_id}})
    for invoice_id in finding.get("invoices", []):
        add_node({"entity_type": "Invoice", "entity_id": invoice_id, "properties": {"invoice_key": invoice_id}})
    for reference in finding.get("evidence_references", []):
        add_node(reference)
    for path_index, raw_path in enumerate(finding.get("evidence_paths", [])):
        node_ids = [add_node(item) for item in raw_path.get("nodes", [])]
        edge_ids = []
        for edge_index, relationship in enumerate(raw_path.get("relationships", [])):
            if edge_index + 1 >= len(node_ids):
                break
            edge_id = f"{finding['finding_id']}:P{path_index}:E{edge_index}"
            edges[edge_id] = EvidenceEdge(
                id=edge_id, source=node_ids[edge_index], target=node_ids[edge_index + 1],
                type=str(relationship), properties={},
            )
            edge_ids.append(edge_id)
        if edge_ids:
            paths.append(EvidencePath(
                node_ids=node_ids[:len(edge_ids) + 1], edge_ids=edge_ids,
                description=str(raw_path.get("description") or "Rule evidence path"),
            ))
    missing = [] if paths else ["NO_RULE_EVIDENCE_PATH"]
    return EvidenceContext(
        finding_id=finding["finding_id"], nodes=list(nodes.values()), edges=list(edges.values()), paths=paths,
        missing_evidence=missing,
        query_metadata={"mode": "rule_evidence_projection", "live_verified": bool(finding.get("live_verified"))},
    )


def build(source: Path, output: Path) -> dict[str, Any]:
    findings = json.loads(source.read_text(encoding="utf-8-sig"))
    if not isinstance(findings, list) or not findings:
        raise ValueError("Findings source must be a non-empty JSON array")
    findings = sorted(findings, key=lambda item: item["finding_id"])
    groups = _groups(findings)
    reviewed_at = datetime.fromtimestamp(source.stat().st_mtime, timezone.utc).isoformat()
    records = []
    for finding in findings:
        context = _context(finding)
        first_path = context.paths[0] if context.paths else None
        score = float(finding.get("risk_score", 0))
        decision = "ESCALATE" if score >= 85 else "HOLD" if score >= 65 else "REVIEW"
        records.append({
            "case_id": "BOOTSTRAP-" + hashlib.sha256(finding["finding_id"].encode()).hexdigest()[:20],
            "split_group": groups[finding["finding_id"]],
            "event_date": _event_date(finding, context),
            "input": {"finding": finding, "evidence_context": context.model_dump(mode="json")},
            "target": {
                "decision": decision,
                "explanation_vi": str(finding.get("explanation") or "Cần chuyên gia kiểm tra bằng chứng."),
                "cited_node_ids": first_path.node_ids if first_path else [],
                "cited_edge_ids": first_path.edge_ids if first_path else [],
                "missing_evidence": context.missing_evidence,
            },
            "adjudication": {
                "reviewer_id": "BOOTSTRAP_RULE_SCORE_V1_NOT_HUMAN",
                "reviewed_at": reviewed_at,
            },
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in records),
                      encoding="utf-8", newline="\n")
    return {
        "cases": len(records),
        "split_groups": len(set(groups.values())),
        "contexts_with_paths": sum(bool(item["input"]["evidence_context"]["paths"]) for item in records),
        "output": str(output),
        "label_source": "BOOTSTRAP_RULE_SCORE_V1_NOT_HUMAN",
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(build(args.source, args.output), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
