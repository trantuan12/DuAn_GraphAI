"""Reference/master-data portion of the Knowledge Graph v3 ontology."""

REFERENCE_CONSTRAINTS = [
    "CREATE CONSTRAINT invoice_type_code IF NOT EXISTS FOR (n:InvoiceType) REQUIRE n.code IS UNIQUE",
    "CREATE CONSTRAINT issuance_mode_code IF NOT EXISTS FOR (n:IssuanceMode) REQUIRE n.code IS UNIQUE",
    "CREATE CONSTRAINT sector_code IF NOT EXISTS FOR (n:Sector) REQUIRE n.code IS UNIQUE",
    "CREATE CONSTRAINT product_category_code IF NOT EXISTS FOR (n:ProductCategory) REQUIRE n.code IS UNIQUE",
    "CREATE CONSTRAINT regulation_code IF NOT EXISTS FOR (n:Regulation) REQUIRE n.code IS UNIQUE",
]

REFERENCE_INDEXES = [
    "CREATE INDEX sector_name_idx IF NOT EXISTS FOR (n:Sector) ON (n.name)",
    "CREATE INDEX product_category_name_idx IF NOT EXISTS FOR (n:ProductCategory) ON (n.name)",
]

CYPHER_MERGE_REFERENCE_DATA = """
UNWIND $rows AS row
CALL (row) {
  WITH row WHERE row.kind = 'InvoiceType'
  MERGE (n:InvoiceType {code: row.code}) SET n.name = row.name, n.description = row.description
  RETURN count(*) AS written
  UNION
  WITH row WHERE row.kind = 'IssuanceMode'
  MERGE (n:IssuanceMode {code: row.code}) SET n.name = row.name, n.description = row.description
  RETURN count(*) AS written
  UNION
  WITH row WHERE row.kind = 'Sector'
  MERGE (n:Sector {code: row.code}) SET n.name = row.name, n.description = row.description
  RETURN count(*) AS written
  UNION
  WITH row WHERE row.kind = 'ProductCategory'
  MERGE (n:ProductCategory {code: row.code}) SET n.name = row.name, n.description = row.description
  RETURN count(*) AS written
  UNION
  WITH row WHERE row.kind = 'Regulation'
  MERGE (n:Regulation {code: row.code}) SET n.name = row.name, n.description = row.description
  RETURN count(*) AS written
}
RETURN sum(written) AS written
"""

CYPHER_LINK_INVOICE_SEMANTICS = """
UNWIND $rows AS row
MATCH (invoice:Invoice {invoice_key: row.invoice_key})
FOREACH (_ IN CASE WHEN row.invoice_type_code IS NULL THEN [] ELSE [1] END |
  MERGE (kind:InvoiceType {code: row.invoice_type_code})
  MERGE (invoice)-[:HAS_INVOICE_TYPE]->(kind))
FOREACH (_ IN CASE WHEN row.issuance_mode_code IS NULL THEN [] ELSE [1] END |
  MERGE (mode:IssuanceMode {code: row.issuance_mode_code})
  MERGE (invoice)-[:ISSUED_VIA]->(mode))
FOREACH (sector_code IN coalesce(row.sector_codes, []) |
  MERGE (sector:Sector {code: sector_code})
  MERGE (invoice)-[:CLASSIFIED_IN]->(sector))
"""
