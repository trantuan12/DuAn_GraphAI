"""Kiểm tra chỉ-đọc các điều kiện hạ tầng/dữ liệu của cột mốc 2B."""

from __future__ import annotations

import json
import sys
from pathlib import Path

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PROJECT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from neo4j import GraphDatabase

from Tang_2_Graph_Engine.Task_2A.config.neo4j_config import Neo4jConfig


REQUIRED_CONSTRAINTS = {
    "company_tax_id",
    "person_uid",
    "invoice_key",
    "bank_account_number",
    "invoice_item_key",
    "purchase_order_number",
    "goods_receipt_number",
    "blacklist_entry_key",
}


def _count(session, query: str) -> int:
    return int(session.run(query).single()["count"])


def main() -> int:
    config = Neo4jConfig()
    checks: dict[str, object] = {}
    failures: list[str] = []
    with GraphDatabase.driver(config.uri, auth=(config.username, config.password)) as driver:
        driver.verify_connectivity()
        with driver.session(database=config.database) as session:
            constraints = {
                row["name"] for row in session.run("SHOW CONSTRAINTS YIELD name RETURN name")
            }
            checks["constraints"] = sorted(constraints)
            missing = sorted(REQUIRED_CONSTRAINTS - constraints)
            if missing:
                failures.append(f"Thiếu constraints: {missing}")

            count_queries = {
                "purchase_orders": "MATCH (n:PurchaseOrder) RETURN count(n) AS count",
                "goods_receipts": "MATCH (n:GoodsReceipt) RETURN count(n) AS count",
                "blacklist_entries": "MATCH (n:BlacklistEntry) RETURN count(n) AS count",
                "po_without_invoice": (
                    "MATCH (po:PurchaseOrder) WHERE NOT EXISTS { "
                    "MATCH (:Invoice)-[:REFERENCES_PO]->(po) } RETURN count(po) AS count"
                ),
                "receipt_without_po": (
                    "MATCH (gr:GoodsReceipt) WHERE NOT EXISTS { "
                    "MATCH (gr)-[:FULFILLS]->(:PurchaseOrder) } RETURN count(gr) AS count"
                ),
                "blacklist_without_company": (
                    "MATCH (entry:BlacklistEntry) WHERE NOT EXISTS { "
                    "MATCH (:Company)-[:LISTED_IN]->(entry) } RETURN count(entry) AS count"
                ),
            }
            for name, query in count_queries.items():
                checks[name] = _count(session, query)

    for name in ("purchase_orders", "goods_receipts", "blacklist_entries"):
        if checks[name] == 0:
            failures.append(f"{name} phải lớn hơn 0")
    for name in ("po_without_invoice", "receipt_without_po", "blacklist_without_company"):
        if checks[name] != 0:
            failures.append(f"{name} phải bằng 0, thực tế {checks[name]}")

    print(json.dumps({"checks": checks, "failures": failures}, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
