"""Optional persistence of rule runs and explainable findings to Neo4j."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from neo4j import GraphDatabase

from Tang_2_Graph_Engine.Task_2A.config.neo4j_config import Neo4jConfig

from .models import RuleRunResult


_CONSTRAINTS = (
    "CREATE CONSTRAINT detection_run_id IF NOT EXISTS FOR (n:DetectionRun) REQUIRE n.run_id IS UNIQUE",
    "CREATE CONSTRAINT finding_id IF NOT EXISTS FOR (n:Finding) REQUIRE n.finding_id IS UNIQUE",
    "CREATE CONSTRAINT evidence_ref_id IF NOT EXISTS FOR (n:EvidenceReference) REQUIRE n.reference_id IS UNIQUE",
)

_MERGE_RUN = """
MERGE (run:DetectionRun {run_id: $run_id})
SET run.started_at = datetime($started_at), run.parameters_version = $parameters_version,
    run.total_findings = $total_findings
"""

_MERGE_FINDING = """
MATCH (run:DetectionRun {run_id: $run_id})
MERGE (finding:Finding {finding_id: $finding.finding_id})
SET finding.rule_id = $finding.rule_id,
    finding.risk_type = $finding.risk_type,
    finding.severity = $finding.severity,
    finding.risk_score = $finding.risk_score,
    finding.explanation = $finding.explanation,
    finding.evidence_json = $finding.evidence_json,
    finding.evidence_paths_json = $finding.evidence_paths_json
MERGE (run)-[:PRODUCED]->(finding)
"""

_LINK_COMPANIES = """
MATCH (finding:Finding {finding_id: $finding_id})
UNWIND $company_ids AS tax_id
MATCH (company:Company {tax_id: tax_id})
MERGE (finding)-[:INVOLVES]->(company)
"""

_LINK_INVOICES = """
MATCH (finding:Finding {finding_id: $finding_id})
UNWIND $invoice_keys AS invoice_key
MATCH (invoice:Invoice {invoice_key: invoice_key})
MERGE (finding)-[:SUPPORTED_BY]->(invoice)
"""

_MERGE_REFERENCE = """
MATCH (finding:Finding {finding_id: $finding_id})
MERGE (reference:EvidenceReference {reference_id: $reference_id})
SET reference.entity_type = $entity_type, reference.entity_id = $entity_id,
    reference.role = $role, reference.properties_json = $properties_json
MERGE (finding)-[:HAS_EVIDENCE]->(reference)
"""


def persist_rule_result(
    result: RuleRunResult,
    config: Neo4jConfig | None = None,
    *,
    run_id: str | None = None,
) -> str:
    """Persist one completed run; the caller must opt in explicitly."""

    import json

    config = config or Neo4jConfig()
    run_id = run_id or f"RUN-{uuid4()}"
    started_at = datetime.now(timezone.utc).isoformat()
    parameter_versions = sorted({finding.parameters_version for finding in result.findings})
    with GraphDatabase.driver(config.uri, auth=(config.username, config.password)) as driver:
        with driver.session(database=config.database) as session:
            for query in _CONSTRAINTS:
                session.run(query).consume()
            session.run(
                _MERGE_RUN,
                run_id=run_id,
                started_at=started_at,
                parameters_version=",".join(parameter_versions),
                total_findings=result.summary.total_findings,
            ).consume()
            for finding in result.findings:
                payload = finding.model_dump(mode="json")
                session.run(
                    _MERGE_FINDING,
                    run_id=run_id,
                    finding={
                        **payload,
                        "evidence_json": json.dumps(payload["evidence"], ensure_ascii=False, sort_keys=True),
                        "evidence_paths_json": json.dumps(payload["evidence_paths"], ensure_ascii=False, sort_keys=True),
                    },
                ).consume()
                session.run(
                    _LINK_COMPANIES,
                    finding_id=finding.finding_id,
                    company_ids=finding.companies,
                ).consume()
                session.run(
                    _LINK_INVOICES,
                    finding_id=finding.finding_id,
                    invoice_keys=finding.invoices,
                ).consume()
                for index, reference in enumerate(finding.evidence_references):
                    session.run(
                        _MERGE_REFERENCE,
                        finding_id=finding.finding_id,
                        reference_id=f"{finding.finding_id}|REF|{index}",
                        entity_type=reference.entity_type,
                        entity_id=reference.entity_id,
                        role=reference.role,
                        properties_json=json.dumps(reference.properties, ensure_ascii=False, sort_keys=True),
                    ).consume()
    return run_id
