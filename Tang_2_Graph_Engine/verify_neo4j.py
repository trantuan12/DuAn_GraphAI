"""Kiểm tra chỉ-đọc cho nghiệm thu thủ công cột mốc 2A trên Neo4j."""

from __future__ import annotations

import argparse
import json

from neo4j import GraphDatabase

from config.neo4j_config import Neo4jConfig


REQUIRED_CONSTRAINTS = {
    "company_tax_id",
    "person_uid",
    "invoice_key",
    "bank_account_number",
    "invoice_item_key",
}


def scalar(session, query: str) -> int:
    return session.run(query).single()["count"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Xác minh graph sau khi nạp dữ liệu 2A")
    parser.add_argument("--min-companies", type=int, default=500)
    parser.add_argument("--min-invoices", type=int, default=3000)
    args = parser.parse_args()

    config = Neo4jConfig()
    checks = {}
    failures = []
    with GraphDatabase.driver(
        config.uri, auth=(config.username, config.password)
    ) as driver:
        driver.verify_connectivity()
        with driver.session(database=config.database) as session:
            constraint_names = {
                row["name"] for row in session.run("SHOW CONSTRAINTS YIELD name RETURN name")
            }
            missing_constraints = sorted(REQUIRED_CONSTRAINTS - constraint_names)
            checks["constraints"] = sorted(constraint_names)
            if missing_constraints:
                failures.append(f"Thiếu constraints: {missing_constraints}")

            checks["companies"] = scalar(session, "MATCH (n:Company) RETURN count(n) AS count")
            checks["invoices"] = scalar(session, "MATCH (n:Invoice) RETURN count(n) AS count")
            checks["invoice_items"] = scalar(
                session, "MATCH (n:InvoiceItem) RETURN count(n) AS count"
            )
            checks["orphan_items"] = scalar(
                session,
                "MATCH (item:InvoiceItem) "
                "WHERE NOT EXISTS { MATCH (:Invoice)-[:CONTAINS]->(item) } "
                "RETURN count(item) AS count",
            )
            checks["invoices_without_seller"] = scalar(
                session,
                "MATCH (inv:Invoice) "
                "WHERE NOT EXISTS { MATCH (:Company)-[:ISSUED]->(inv) } "
                "RETURN count(inv) AS count",
            )
            checks["invoices_without_buyer"] = scalar(
                session,
                "MATCH (inv:Invoice) "
                "WHERE NOT EXISTS { MATCH (inv)-[:RECEIVED_BY]->() } "
                "RETURN count(inv) AS count",
            )
            checks["shared_address"] = scalar(
                session, "MATCH ()-[r:SHARED_ADDRESS]->() RETURN count(r) AS count"
            )
            checks["shared_director"] = scalar(
                session, "MATCH ()-[r:SHARED_DIRECTOR]->() RETURN count(r) AS count"
            )
            checks["shared_bank"] = scalar(
                session, "MATCH ()-[r:SHARED_BANK_ACCOUNT]->() RETURN count(r) AS count"
            )
            checks["traded_with"] = scalar(
                session, "MATCH ()-[r:TRADED_WITH]->() RETURN count(r) AS count"
            )

    if checks["companies"] < args.min_companies:
        failures.append(f"Chỉ có {checks['companies']} Company, cần >= {args.min_companies}")
    if checks["invoices"] < args.min_invoices:
        failures.append(f"Chỉ có {checks['invoices']} Invoice, cần >= {args.min_invoices}")
    for name in ("orphan_items", "invoices_without_seller", "invoices_without_buyer"):
        if checks[name] != 0:
            failures.append(f"{name} phải bằng 0, thực tế {checks[name]}")
    for name in ("shared_address", "shared_director", "shared_bank", "traded_with"):
        if checks[name] == 0:
            failures.append(f"Quan hệ suy diễn {name} chưa được tạo")

    print(json.dumps({"checks": checks, "failures": failures}, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
