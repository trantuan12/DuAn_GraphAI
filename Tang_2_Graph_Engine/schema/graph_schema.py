"""
GraphAI - Tầng 2: Định nghĩa Graph Schema & Cypher Constraints/Indexes cho Neo4j
Tác giả: Trần Anh Tuấn (MSSV: 24022484)

Schema này thiết kế theo mô hình Property Graph gồm 5 Node Labels chính
và 8 Relationship Types, tối ưu cho bài toán phát hiện gian lận hóa đơn.
"""

from __future__ import annotations

import logging
import sys

from neo4j import GraphDatabase

# Cấu hình UTF-8 cho Windows Console
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Thêm đường dẫn cha để import config
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from config.neo4j_config import Neo4jConfig

logger = logging.getLogger("GraphSchema")


# ==============================================================================
# 1. DANH SÁCH CYPHER CONSTRAINTS & INDEXES
# ==============================================================================

SCHEMA_CONSTRAINTS = [
    # --- Unique Constraints (Khóa chính đảm bảo duy nhất) ---

    # Company: Mã số thuế là khóa duy nhất
    "CREATE CONSTRAINT company_tax_id IF NOT EXISTS "
    "FOR (c:Company) REQUIRE c.tax_id IS UNIQUE",

    # Person: Tổ hợp tên + địa chỉ làm khóa (không có CCCD trong HĐĐT)
    "CREATE CONSTRAINT person_uid IF NOT EXISTS "
    "FOR (p:Person) REQUIRE p.uid IS UNIQUE",

    # Invoice: Ký hiệu + Số hóa đơn là khóa duy nhất
    "CREATE CONSTRAINT invoice_key IF NOT EXISTS "
    "FOR (inv:Invoice) REQUIRE inv.invoice_key IS UNIQUE",

    # BankAccount: Số tài khoản là khóa duy nhất
    "CREATE CONSTRAINT bank_account_number IF NOT EXISTS "
    "FOR (b:BankAccount) REQUIRE b.account_number IS UNIQUE",

    # InvoiceItem: Khóa dòng hàng duy nhất trên toàn bộ dataset
    "CREATE CONSTRAINT invoice_item_key IF NOT EXISTS "
    "FOR (item:InvoiceItem) REQUIRE item.item_key IS UNIQUE",
]

SCHEMA_INDEXES = [
    # --- Performance Indexes ---
    "CREATE INDEX company_name_idx IF NOT EXISTS FOR (c:Company) ON (c.name)",
    "CREATE INDEX company_address_idx IF NOT EXISTS FOR (c:Company) ON (c.address)",
    "CREATE INDEX invoice_date_idx IF NOT EXISTS FOR (inv:Invoice) ON (inv.issue_date)",
    "CREATE INDEX invoice_amount_idx IF NOT EXISTS FOR (inv:Invoice) ON (inv.total_amount)",
    "CREATE INDEX person_name_idx IF NOT EXISTS FOR (p:Person) ON (p.name)",

    # Full-text search indexes cho tìm kiếm gần đúng địa chỉ/tên
    # (Sẽ bổ sung khi cần tìm kiếm fuzzy matching ở Rule Engine)
]


# ==============================================================================
# 2. CYPHER MERGE TEMPLATES (Dùng cho Data Loader)
# ==============================================================================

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
    comp.is_active = coalesce(c.is_active, comp.is_active),
    comp.risk_label = CASE
        WHEN c.risk_label = 'REAL_DATA' THEN coalesce(comp.risk_label, c.risk_label)
        ELSE coalesce(c.risk_label, comp.risk_label)
    END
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
    i.risk_label = inv.risk_label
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

# --- Relationships ---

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


# ==============================================================================
# 3. CYPHER SUY DIỄN QUAN HỆ ẨN (Inferred Relationships)
# ==============================================================================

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

# Tổng hợp quan hệ giao dịch giữa các công ty (dùng cho phân tích đồ thị)
CYPHER_AGGREGATE_TRADED_WITH = """
MATCH (seller:Company)-[:ISSUED]->(inv:Invoice)-[:RECEIVED_BY]->(buyer:Company)
WITH seller, buyer, count(inv) AS invoice_count, sum(inv.total_amount) AS total_value
MERGE (seller)-[t:TRADED_WITH]->(buyer)
SET t.invoice_count = invoice_count,
    t.total_value = total_value
"""


# ==============================================================================
# 4. HÀM KHỞI TẠO SCHEMA TRÊN NEO4J
# ==============================================================================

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
            # Tạo Constraints
            for cypher in SCHEMA_CONSTRAINTS:
                try:
                    session.run(cypher).consume()
                    stats["constraints_created"] += 1
                    logger.info(f"  [CONSTRAINT] {cypher[:60]}...")
                except Exception as e:
                    stats["errors"].append(f"Constraint error: {e}")
                    logger.warning(f"  [SKIP] {e}")

            # Tạo Indexes
            for cypher in SCHEMA_INDEXES:
                try:
                    session.run(cypher).consume()
                    stats["indexes_created"] += 1
                    logger.info(f"  [INDEX] {cypher[:60]}...")
                except Exception as e:
                    stats["errors"].append(f"Index error: {e}")
                    logger.warning(f"  [SKIP] {e}")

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


# ==============================================================================
# 5. CHẠY ĐỘC LẬP
# ==============================================================================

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
