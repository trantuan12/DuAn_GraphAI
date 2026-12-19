"""Neo4j schema and Cypher statements for the Task 2A data foundation."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from neo4j import GraphDatabase


if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Tang_2_Graph_Engine.Task_2A.config.neo4j_config import Neo4jConfig
from Tang_2_Graph_Engine.Task_2A.schema.commerce_schema import (
    COMMERCE_CONSTRAINTS, COMMERCE_INDEXES, CYPHER_MERGE_BUSINESS_EVENTS,
    CYPHER_MERGE_PAYMENTS, CYPHER_MERGE_TRANSACTIONS,
)
from Tang_2_Graph_Engine.Task_2A.schema.identity_schema import (
    IDENTITY_CONSTRAINTS, IDENTITY_INDEXES, CYPHER_LINK_COMPANY_SECTORS,
    CYPHER_MERGE_IDENTITIES,
)
from Tang_2_Graph_Engine.Task_2A.schema.provenance_schema import (
    PROVENANCE_CONSTRAINTS, PROVENANCE_INDEXES, CYPHER_MERGE_PROVENANCE,
)
from Tang_2_Graph_Engine.Task_2A.schema.reference_schema import (
    REFERENCE_CONSTRAINTS, REFERENCE_INDEXES, CYPHER_LINK_INVOICE_SEMANTICS,
    CYPHER_MERGE_REFERENCE_DATA,
)
from Tang_2_Graph_Engine.Task_2A.schema.sector_schema import (
    SECTOR_CONSTRAINTS, SECTOR_INDEXES, CYPHER_MERGE_CONSTRUCTION_CONTEXT,
    CYPHER_MERGE_RETAIL_CONTEXT,
)

logger = logging.getLogger("GraphSchema")






SCHEMA_CONSTRAINTS = [



    "CREATE CONSTRAINT company_tax_id IF NOT EXISTS "
    "FOR (c:Company) REQUIRE c.tax_id IS UNIQUE",


    "CREATE CONSTRAINT person_uid IF NOT EXISTS "
    "FOR (p:Person) REQUIRE p.uid IS UNIQUE",


    "CREATE CONSTRAINT invoice_key IF NOT EXISTS "
    "FOR (inv:Invoice) REQUIRE inv.invoice_key IS UNIQUE",


    "CREATE CONSTRAINT bank_account_number IF NOT EXISTS "
    "FOR (b:BankAccount) REQUIRE b.account_number IS UNIQUE",


    "CREATE CONSTRAINT invoice_item_key IF NOT EXISTS "
    "FOR (item:InvoiceItem) REQUIRE item.item_key IS UNIQUE",

    "CREATE CONSTRAINT purchase_order_number IF NOT EXISTS "
    "FOR (po:PurchaseOrder) REQUIRE po.po_number IS UNIQUE",

    "CREATE CONSTRAINT goods_receipt_number IF NOT EXISTS "
    "FOR (gr:GoodsReceipt) REQUIRE gr.receipt_number IS UNIQUE",

    "CREATE CONSTRAINT blacklist_entry_key IF NOT EXISTS "
    "FOR (entry:BlacklistEntry) REQUIRE entry.entry_key IS UNIQUE",
]
SCHEMA_CONSTRAINTS.extend(
    REFERENCE_CONSTRAINTS + IDENTITY_CONSTRAINTS + COMMERCE_CONSTRAINTS
    + PROVENANCE_CONSTRAINTS + SECTOR_CONSTRAINTS
)

SCHEMA_INDEXES = [

    "CREATE INDEX company_name_idx IF NOT EXISTS FOR (c:Company) ON (c.name)",
    "CREATE INDEX company_address_idx IF NOT EXISTS FOR (c:Company) ON (c.address)",
    "CREATE INDEX invoice_date_idx IF NOT EXISTS FOR (inv:Invoice) ON (inv.issue_date)",
    "CREATE INDEX invoice_amount_idx IF NOT EXISTS FOR (inv:Invoice) ON (inv.total_amount)",
    "CREATE INDEX person_name_idx IF NOT EXISTS FOR (p:Person) ON (p.name)",
    "CREATE INDEX purchase_order_date_idx IF NOT EXISTS FOR (po:PurchaseOrder) ON (po.order_date)",
    "CREATE INDEX blacklist_tax_id_idx IF NOT EXISTS FOR (entry:BlacklistEntry) ON (entry.tax_id)",



]
SCHEMA_INDEXES.extend(
    REFERENCE_INDEXES + IDENTITY_INDEXES + COMMERCE_INDEXES
    + PROVENANCE_INDEXES + SECTOR_INDEXES
)






CYPHER_MERGE_COMPANY = """
UNWIND $companies AS c
MERGE (comp:Company {tax_id: c.tax_id})
SET comp.name = coalesce(c.name, comp.name),
    comp.address = coalesce(c.address, comp.address),
    comp.phone = coalesce(c.phone, comp.phone),
    comp.email = coalesce(c.email, comp.email),
    comp.director_name = coalesce(c.director_name, comp.director_name),
    comp.charter_capital = coalesce(c.charter_capital, comp.charter_capital),
    comp.registration_date = CASE
        WHEN c.registration_date IS NULL THEN comp.registration_date
        ELSE date(c.registration_date)
    END,
    comp.industry_code = coalesce(c.industry_code, comp.industry_code),
    comp.is_active = coalesce(c.is_active, comp.is_active)
"""

CYPHER_MERGE_PERSON = """
UNWIND $persons AS p
MERGE (per:Person {uid: p.uid})
SET per.name = p.name,
    per.address = p.address,
    per.phone = p.phone
"""

CYPHER_MERGE_BANK_ACCOUNT = """
UNWIND $accounts AS a
MERGE (ba:BankAccount {account_number: a.account_number})
SET ba.bank_name = a.bank_name
"""

CYPHER_MERGE_INVOICE = """
UNWIND $invoices AS inv
MERGE (i:Invoice {invoice_key: inv.invoice_key})
SET i.seller_tax_id = inv.seller_tax_id,
    i.invoice_series = inv.invoice_series,
    i.invoice_number = inv.invoice_number,
    i.invoice_name = inv.invoice_name,
    i.issue_date = date(inv.issue_date),
    i.total_before_tax = inv.total_before_tax,
    i.total_tax = inv.total_tax,
    i.total_amount = inv.total_amount,
    i.payment_method = inv.payment_method,
    i.currency = inv.currency,
    i.tax_authority_code = inv.tax_authority_code,
    i.has_tax_authority_code = inv.has_tax_authority_code,
    i.seller_signed = inv.seller_signed,
    i.tax_signed = inv.tax_signed,
    i.is_fully_certified = inv.is_fully_certified,
    i.schema_version = coalesce(inv.schema_version, i.schema_version, '2.1'),
    i.transaction_type = coalesce(inv.transaction_type, i.transaction_type),
    i.lifecycle_status = coalesce(inv.lifecycle_status, i.lifecycle_status, 'VALID')
"""

CYPHER_REMOVE_GROUND_TRUTH_LABELS = """
MATCH (node)
WHERE (node:Company OR node:Invoice) AND node.risk_label IS NOT NULL
REMOVE node.risk_label
"""

CYPHER_MERGE_INVOICE_ITEM = """
UNWIND $items AS it
MATCH (i:Invoice {invoice_key: it.invoice_key})
MERGE (item:InvoiceItem {item_key: it.item_key})
SET item.line_number = it.line_number,
    item.item_name = it.item_name,
    item.item_code = it.item_code,
    item.unit = it.unit,
    item.quantity = it.quantity,
    item.unit_price = it.unit_price,
    item.total_amount = it.total_amount,
    item.tax_rate = it.tax_rate
MERGE (i)-[rel:CONTAINS]->(item)
SET rel.line_number = it.line_number
"""

CYPHER_MERGE_PURCHASE_ORDER = """
UNWIND $orders AS row
MATCH (seller:Company {tax_id: row.seller_tax_id})
MATCH (buyer:Company {tax_id: row.buyer_tax_id})
MATCH (invoice:Invoice {invoice_key: row.invoice_key})
MERGE (po:PurchaseOrder {po_number: row.po_number})
SET po.order_date = date(row.order_date),
    po.currency = row.currency,
    po.total_amount = row.total_amount
MERGE (buyer)-[:PLACED]->(po)
MERGE (po)-[:ORDERED_FROM]->(seller)
MERGE (invoice)-[:REFERENCES_PO]->(po)
"""

CYPHER_MERGE_GOODS_RECEIPT = """
UNWIND $receipts AS row
MATCH (po:PurchaseOrder {po_number: row.po_number})
MATCH (buyer:Company {tax_id: row.buyer_tax_id})
MERGE (gr:GoodsReceipt {receipt_number: row.receipt_number})
SET gr.receipt_date = date(row.receipt_date),
    gr.accepted_amount = row.accepted_amount
MERGE (buyer)-[:RECORDED]->(gr)
MERGE (gr)-[:FULFILLS]->(po)
"""

CYPHER_MERGE_BLACKLIST_ENTRY = """
UNWIND $entries AS row
MATCH (company:Company {tax_id: row.tax_id})
MERGE (entry:BlacklistEntry {entry_key: row.entry_key})
SET entry.tax_id = row.tax_id,
    entry.status = row.status,
    entry.source = row.source,
    entry.effective_date = date(row.effective_date),
    entry.reason = row.reason
MERGE (company)-[:LISTED_IN]->(entry)
"""



CYPHER_REL_ISSUED = """
UNWIND $rels AS r
MATCH (c:Company {tax_id: r.seller_tax_id})
MATCH (i:Invoice {invoice_key: r.invoice_key})
MERGE (c)-[:ISSUED]->(i)
"""

CYPHER_REL_RECEIVED_COMPANY = """
UNWIND $rels AS r
MATCH (i:Invoice {invoice_key: r.invoice_key})
MATCH (c:Company {tax_id: r.buyer_tax_id})
MERGE (i)-[:RECEIVED_BY]->(c)
"""

CYPHER_REL_RECEIVED_PERSON = """
UNWIND $rels AS r
MATCH (i:Invoice {invoice_key: r.invoice_key})
MATCH (p:Person {uid: r.buyer_uid})
MERGE (i)-[:RECEIVED_BY]->(p)
"""

CYPHER_REL_USES_BANK = """
UNWIND $rels AS r
MATCH (c:Company {tax_id: r.tax_id})
MATCH (b:BankAccount {account_number: r.account_number})
MERGE (c)-[:USES_BANK]->(b)
"""






CYPHER_INFER_SHARED_ADDRESS = """
MATCH (c:Company)
WHERE c.address IS NOT NULL AND trim(c.address) <> ''
WITH c.address AS address, c ORDER BY c.tax_id
WITH address, collect(c) AS companies
WHERE size(companies) > 1
UNWIND range(0, size(companies) - 2) AS i
UNWIND range(i + 1, size(companies) - 1) AS j
WITH address, companies[i] AS c1, companies[j] AS c2
MERGE (c1)-[:SHARED_ADDRESS {address: address}]->(c2)
"""

CYPHER_INFER_SHARED_DIRECTOR = """
MATCH (c:Company)
WHERE c.director_name IS NOT NULL AND trim(c.director_name) <> ''
WITH c.director_name AS director_name, c ORDER BY c.tax_id
WITH director_name, collect(c) AS companies
WHERE size(companies) > 1
UNWIND range(0, size(companies) - 2) AS i
UNWIND range(i + 1, size(companies) - 1) AS j
WITH director_name, companies[i] AS c1, companies[j] AS c2
MERGE (c1)-[:SHARED_DIRECTOR {director_name: director_name}]->(c2)
"""

CYPHER_INFER_SHARED_BANK = """
MATCH (c1:Company)-[:USES_BANK]->(b:BankAccount)<-[:USES_BANK]-(c2:Company)
WHERE c1.tax_id < c2.tax_id
MERGE (c1)-[:SHARED_BANK_ACCOUNT {account_number: b.account_number}]->(c2)
"""


CYPHER_AGGREGATE_TRADED_WITH = """
MATCH (seller:Company)-[:ISSUED]->(inv:Invoice)-[:RECEIVED_BY]->(buyer:Company)
WITH seller, buyer, count(inv) AS invoice_count, sum(inv.total_amount) AS total_value
MERGE (seller)-[t:TRADED_WITH]->(buyer)
SET t.invoice_count = invoice_count,
    t.total_value = total_value
"""






def initialize_schema(
    config: Neo4jConfig | None = None,
    *,
    raise_on_error: bool = True,
) -> dict:
    """
    Kết nối Neo4j và tạo toàn bộ Constraints + Indexes.
    Trả về dict thống kê kết quả.
    """
    if config is None:
        config = Neo4jConfig()

    stats = {"constraints_created": 0, "indexes_created": 0, "errors": []}
    driver = None

    try:
        driver = GraphDatabase.driver(config.uri, auth=(config.username, config.password))
        driver.verify_connectivity()
        logger.info(f"✅ Kết nối Neo4j thành công: {config.uri}")

        with driver.session(database=config.database) as session:

            for cypher in SCHEMA_CONSTRAINTS:
                try:
                    summary = session.run(cypher).consume()
                    stats["constraints_created"] += summary.counters.constraints_added
                    logger.info(f"  [CONSTRAINT] {cypher[:60]}...")
                except Exception as e:
                    stats["errors"].append(f"Constraint error: {e}")
                    logger.warning(f"  [SKIP] {e}")


            for cypher in SCHEMA_INDEXES:
                try:
                    summary = session.run(cypher).consume()
                    stats["indexes_created"] += summary.counters.indexes_added
                    logger.info(f"  [INDEX] {cypher[:60]}...")
                except Exception as e:
                    stats["errors"].append(f"Index error: {e}")
                    logger.warning(f"  [SKIP] {e}")

            session.run("CALL db.awaitIndexes(300)").consume()

        logger.info(
            f"🏁 Schema khởi tạo xong: {stats['constraints_created']} constraints, "
            f"{stats['indexes_created']} indexes."
        )

    except Exception as e:
        error_msg = f"❌ Không thể kết nối Neo4j ({config.uri}): {e}"
        stats["errors"].append(error_msg)
        logger.error(error_msg)
        if raise_on_error:
            raise
    finally:
        if driver is not None:
            driver.close()

    if stats["errors"] and raise_on_error:
        raise RuntimeError("Không thể khởi tạo đầy đủ schema: " + "; ".join(stats["errors"]))

    return stats


def clear_all_data(config: Neo4jConfig | None = None, *, confirm: bool = False) -> None:
    """Xóa toàn bộ dữ liệu trong Neo4j (CẢNH BÁO: destructive!)."""
    if not confirm:
        raise ValueError("Phải truyền confirm=True để xác nhận xóa toàn bộ dữ liệu Neo4j")
    if config is None:
        config = Neo4jConfig()

    driver = GraphDatabase.driver(config.uri, auth=(config.username, config.password))
    try:
        with driver.session(database=config.database) as session:
            session.run("MATCH (n) DETACH DELETE n").consume()
            logger.warning("⚠️ Đã xóa toàn bộ dữ liệu trong Neo4j!")
    finally:
        driver.close()






if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
    )
    print("=" * 70)
    print("GRAPHAI - KHỞI TẠO GRAPH SCHEMA TRÊN NEO4J")
    print("=" * 70)

    result = initialize_schema()
    print(f"\nKết quả: {result}")
