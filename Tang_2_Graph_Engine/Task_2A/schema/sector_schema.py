"""Retail/POS and construction-specific ontology extensions."""

SECTOR_CONSTRAINTS = [
    "CREATE CONSTRAINT retail_location_id IF NOT EXISTS FOR (n:RetailLocation) REQUIRE n.location_id IS UNIQUE",
    "CREATE CONSTRAINT pos_device_id IF NOT EXISTS FOR (n:POSDevice) REQUIRE n.device_id IS UNIQUE",
    "CREATE CONSTRAINT sale_receipt_id IF NOT EXISTS FOR (n:SaleReceipt) REQUIRE n.receipt_id IS UNIQUE",
    "CREATE CONSTRAINT project_id IF NOT EXISTS FOR (n:ConstructionProject) REQUIRE n.project_id IS UNIQUE",
    "CREATE CONSTRAINT work_package_id IF NOT EXISTS FOR (n:WorkPackage) REQUIRE n.package_id IS UNIQUE",
    "CREATE CONSTRAINT acceptance_id IF NOT EXISTS FOR (n:AcceptanceRecord) REQUIRE n.acceptance_id IS UNIQUE",
    "CREATE CONSTRAINT progress_payment_id IF NOT EXISTS FOR (n:ProgressPayment) REQUIRE n.progress_id IS UNIQUE",
]

SECTOR_INDEXES = [
    "CREATE INDEX receipt_time_idx IF NOT EXISTS FOR (n:SaleReceipt) ON (n.issued_at)",
    "CREATE INDEX project_name_idx IF NOT EXISTS FOR (n:ConstructionProject) ON (n.name)",
]

CYPHER_MERGE_RETAIL_CONTEXT = """
UNWIND $rows AS row
MERGE (location:RetailLocation {location_id: row.location_id}) SET location.name = row.location_name
MERGE (device:POSDevice {device_id: row.device_id}) SET device.serial_number = row.serial_number
MERGE (location)-[:HAS_DEVICE]->(device)
MERGE (receipt:SaleReceipt {receipt_id: row.receipt_id})
SET receipt.issued_at = datetime(row.issued_at), receipt.amount = row.amount
MERGE (device)-[:GENERATED]->(receipt)
WITH row, receipt
MATCH (invoice:Invoice {invoice_key: row.invoice_key})
MERGE (receipt)-[:REPRESENTED_BY]->(invoice)
"""

CYPHER_MERGE_CONSTRUCTION_CONTEXT = """
UNWIND $rows AS row
MERGE (project:ConstructionProject {project_id: row.project_id}) SET project.name = row.project_name
MERGE (package:WorkPackage {package_id: row.package_id}) SET package.name = row.package_name
MERGE (project)-[:HAS_WORK_PACKAGE]->(package)
MERGE (acceptance:AcceptanceRecord {acceptance_id: row.acceptance_id})
SET acceptance.accepted_date = date(row.accepted_date), acceptance.accepted_amount = row.accepted_amount
MERGE (package)-[:HAS_ACCEPTANCE]->(acceptance)
MERGE (progress:ProgressPayment {progress_id: row.progress_id})
SET progress.amount = row.progress_amount, progress.due_date = date(row.due_date)
MERGE (package)-[:HAS_PROGRESS_PAYMENT]->(progress)
WITH row, progress
MATCH (invoice:Invoice {invoice_key: row.invoice_key})
MERGE (progress)-[:INVOICED_BY]->(invoice)
"""
