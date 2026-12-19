"""Data lineage and temporal versioning subgraph."""

PROVENANCE_CONSTRAINTS = [
    "CREATE CONSTRAINT data_source_id IF NOT EXISTS FOR (n:DataSource) REQUIRE n.source_id IS UNIQUE",
    "CREATE CONSTRAINT ingestion_run_id IF NOT EXISTS FOR (n:IngestionRun) REQUIRE n.run_id IS UNIQUE",
    "CREATE CONSTRAINT invoice_version_id IF NOT EXISTS FOR (n:InvoiceVersion) REQUIRE n.version_id IS UNIQUE",
]

PROVENANCE_INDEXES = [
    "CREATE INDEX ingestion_started_idx IF NOT EXISTS FOR (n:IngestionRun) ON (n.started_at)",
]

CYPHER_MERGE_PROVENANCE = """
UNWIND $rows AS row
MERGE (source:DataSource {source_id: row.source_id})
SET source.source_format = row.source_format, source.source_file = row.source_file
MERGE (run:IngestionRun {run_id: row.run_id})
SET run.started_at = datetime(row.started_at), run.parser_version = row.parser_version
MERGE (run)-[:READ_FROM]->(source)
MERGE (version:InvoiceVersion {version_id: row.version_id})
SET version.content_sha256 = row.content_sha256,
    version.lifecycle_status = row.lifecycle_status,
    version.valid_from = datetime(row.valid_from),
    version.previous_invoice_key = row.previous_invoice_key
MERGE (run)-[:PRODUCED]->(version)
WITH row, version
MATCH (invoice:Invoice {invoice_key: row.invoice_key})
SET invoice.lifecycle_status = coalesce(row.lifecycle_status, invoice.lifecycle_status, 'VALID')
MERGE (invoice)-[:HAS_VERSION]->(version)
WITH row, invoice
CALL (row, invoice) {
  MATCH (previous:Invoice {invoice_key: row.previous_invoice_key})
  MERGE (invoice)-[adjustment:ADJUSTS]->(previous)
  SET adjustment.reason = row.reason
  RETURN count(*) AS linked
}
RETURN sum(linked) AS linked
"""
