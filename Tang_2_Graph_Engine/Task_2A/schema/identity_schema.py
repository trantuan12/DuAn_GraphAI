"""Reusable identity nodes that replace fragile text-to-text relationships."""

IDENTITY_CONSTRAINTS = [
    "CREATE CONSTRAINT address_key IF NOT EXISTS FOR (n:Address) REQUIRE n.address_key IS UNIQUE",
    "CREATE CONSTRAINT bank_code IF NOT EXISTS FOR (n:Bank) REQUIRE n.bank_code IS UNIQUE",
    "CREATE CONSTRAINT certificate_fingerprint IF NOT EXISTS FOR (n:DigitalCertificate) REQUIRE n.fingerprint IS UNIQUE",
]

IDENTITY_INDEXES = [
    "CREATE INDEX address_normalized_idx IF NOT EXISTS FOR (n:Address) ON (n.normalized_text)",
]

CYPHER_MERGE_IDENTITIES = """
UNWIND $rows AS row
MERGE (address:Address {address_key: row.address_key})
SET address.raw_text = row.raw_text,
    address.normalized_text = row.normalized_text
WITH row, address
MATCH (company:Company {tax_id: row.tax_id})
MERGE (company)-[:REGISTERED_AT]->(address)
FOREACH (_ IN CASE WHEN row.director_uid IS NULL THEN [] ELSE [1] END |
  MERGE (director:Person {uid: row.director_uid})
  SET director.name = row.director_name
  MERGE (director)-[:DIRECTS]->(company))
"""

CYPHER_LINK_COMPANY_SECTORS = """
UNWIND $rows AS row
MATCH (company:Company {tax_id: row.tax_id})
UNWIND coalesce(row.sector_codes, []) AS sector_code
MERGE (sector:Sector {code: sector_code})
MERGE (company)-[:OPERATES_IN]->(sector)
"""
