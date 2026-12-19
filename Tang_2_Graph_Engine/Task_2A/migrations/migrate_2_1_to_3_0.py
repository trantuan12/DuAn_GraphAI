"""Upgrade a populated Task 2A graph to ontology v3 without deleting data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from neo4j import GraphDatabase

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Tang_2_Graph_Engine.Task_2A.config.neo4j_config import Neo4jConfig
from Tang_2_Graph_Engine.Task_2A.schema.graph_schema import initialize_schema


MIGRATION_QUERIES = (
    """
    MATCH (company:Company)
    WHERE company.address IS NOT NULL AND trim(company.address) <> ''
    WITH company, toLower(trim(company.address)) AS normalized
    MERGE (address:Address {address_key: normalized})
    SET address.raw_text = company.address, address.normalized_text = normalized
    MERGE (company)-[:REGISTERED_AT]->(address)
    """,
    """
    MATCH (company:Company)
    WHERE company.industry_code IS NOT NULL
    WITH company, CASE
      WHEN company.industry_code STARTS WITH '47' OR company.industry_code STARTS WITH '56' THEN 'RETAIL'
      WHEN company.industry_code STARTS WITH '41' OR company.industry_code STARTS WITH '42'
        OR company.industry_code STARTS WITH '43' OR company.industry_code = '4663' THEN 'CONSTRUCTION'
      WHEN company.industry_code STARTS WITH '62' THEN 'TECHNOLOGY'
      WHEN company.industry_code = '4661' THEN 'FUEL'
      ELSE 'GENERAL' END AS sector_code
    MERGE (sector:Sector {code: sector_code})
    MERGE (company)-[:OPERATES_IN]->(sector)
    """,
    """
    MATCH (seller:Company)-[:ISSUED]->(invoice:Invoice)
    OPTIONAL MATCH (invoice)-[:RECEIVED_BY]->(buyer:Company)
    MERGE (tx:CommercialTransaction {transaction_key: 'TX|' + invoice.invoice_key})
    SET tx.transaction_type = coalesce(invoice.transaction_type, 'DOMESTIC_SALE'),
        tx.transaction_date = invoice.issue_date,
        tx.currency = invoice.currency,
        tx.total_amount = invoice.total_amount
    MERGE (seller)-[:SELLER_IN]->(tx)
    MERGE (tx)-[:DOCUMENTED_BY]->(invoice)
    FOREACH (_ IN CASE WHEN buyer IS NULL THEN [] ELSE [1] END | MERGE (buyer)-[:BUYER_IN]->(tx))
    SET invoice.schema_version = '3.0', invoice.lifecycle_status = coalesce(invoice.lifecycle_status, 'VALID')
    """,
)


def migrate(config: Neo4jConfig, *, apply: bool = False) -> dict[str, object]:
    """Return a plan by default; execute only when explicitly requested."""

    if not apply:
        return {"mode": "dry-run", "queries": len(MIGRATION_QUERIES), "target": config.uri}
    initialize_schema(config)
    counters = []
    with GraphDatabase.driver(config.uri, auth=(config.username, config.password)) as driver:
        with driver.session(database=config.database) as session:
            for query in MIGRATION_QUERIES:
                summary = session.run(query).consume()
                counter = summary.counters
                counters.append({
                    name: getattr(counter, name)
                    for name in (
                        "nodes_created", "relationships_created", "properties_set",
                        "labels_added", "indexes_added", "constraints_added",
                    )
                })
    return {"mode": "applied", "queries": len(MIGRATION_QUERIES), "counters": counters}


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate GraphAI Task 2A graph from 2.1 to 3.0")
    parser.add_argument("--apply", action="store_true", help="Execute migration; default is dry-run")
    args = parser.parse_args()
    print(migrate(Neo4jConfig(), apply=args.apply))


if __name__ == "__main__":
    main()
