"""Tier 2A Neo4j loader for matched GDT public high-tax-risk disclosures."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Tang_2_Graph_Engine.Task_2A.schema.graph_schema import CYPHER_MERGE_BLACKLIST_ENTRY  # noqa: E402
from Tang_3_Multi_Agent.gdt_risk_index import (  # noqa: E402
    GdtTaxRiskIndex,
    get_default_gdt_risk_index,
)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)


def _load_env_files() -> None:
    """Populate unset Neo4j env vars from local .env files without printing secrets."""
    for env_path in (REPO_ROOT / ".env", REPO_ROOT / "Tang_2_Graph_Engine" / "Task_2A" / ".env"):
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and not os.environ.get(key):
                os.environ[key] = value


def backup_neo4j_blacklist(driver: Any, database: str, backup_path: Path) -> int:
    """Export all existing BlacklistEntry nodes and Company links before updating."""
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    with driver.session(database=database) as session:
        rows = session.run(
            """
            MATCH (e:BlacklistEntry)
            OPTIONAL MATCH (c:Company)-[:LISTED_IN]->(e)
            RETURN properties(e) AS entry_props, c.tax_id AS company_tax_id
            ORDER BY e.entry_key, c.tax_id
            """
        ).data()
    payload = {
        "backed_up_at": datetime.now().isoformat(timespec="seconds"),
        "database": database,
        "existing_rows_count": len(rows),
        "rows": _json_safe(rows),
    }
    backup_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(rows)


def sync_gdt_blacklist_to_neo4j(
    driver: Any,
    database: str,
    *,
    csv_path: Path | str | None = None,
    include_review_rows: bool = False,
    include_amendments: bool = False,
    batch_size: int = 500,
) -> dict[str, Any]:
    """Merge GDT BlacklistEntry nodes strictly for Companies already present in Neo4j."""
    index = GdtTaxRiskIndex(csv_path) if csv_path is not None else get_default_gdt_risk_index()
    idx_stats = index.stats()
    if not idx_stats["available"]:
        return {
            "available": False,
            "csv_path": idx_stats["csv_path"],
            "candidate_tax_ids": 0,
            "neo4j_companies_checked": 0,
            "matched_companies": 0,
            "entries_merged": 0,
            "matched_tax_ids_sample": [],
        }

    candidates = index.iter_blacklist_candidates(
        include_review_rows=include_review_rows,
        include_amendments=include_amendments,
    )
    candidate_by_tax = {item["tax_id"]: item for item in candidates}
    if not candidate_by_tax:
        return {
            "available": True,
            "csv_path": idx_stats["csv_path"],
            "candidate_tax_ids": 0,
            "neo4j_companies_checked": 0,
            "matched_companies": 0,
            "entries_merged": 0,
            "matched_tax_ids_sample": [],
        }

    step = max(1, int(batch_size))
    with driver.session(database=database) as session:
        company_rows = session.run(
            "MATCH (c:Company) WHERE c.tax_id IS NOT NULL RETURN DISTINCT c.tax_id AS tax_id"
        ).data()
        existing_tax_ids = {
            str(r["tax_id"]).strip()
            for r in company_rows
            if isinstance(r, dict) and r.get("tax_id")
        }
        matched_tax_ids = sorted(existing_tax_ids & set(candidate_by_tax))
        entries = [candidate_by_tax[tid] for tid in matched_tax_ids]
        merged = 0
        for start in range(0, len(entries), step):
            chunk = entries[start : start + step]
            session.run(CYPHER_MERGE_BLACKLIST_ENTRY, {"entries": chunk}).consume()
            merged += len(chunk)

    return {
        "available": True,
        "csv_path": idx_stats["csv_path"],
        "candidate_tax_ids": len(candidate_by_tax),
        "neo4j_companies_checked": len(existing_tax_ids),
        "matched_companies": len(matched_tax_ids),
        "entries_merged": merged,
        "matched_tax_ids_sample": matched_tax_ids[:25],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync matched GDT tax-risk records into Neo4j BlacklistEntry.")
    parser.add_argument("--csv", default=None, help="Path to doanh_nghiep_gdt.csv")
    parser.add_argument(
        "--backup-dir",
        default=str(REPO_ROOT / "DU LIEU KIEM TRA" / "16-12" / "neo4j_blacklist_backup"),
        help="Directory to store pre-sync Neo4j BlacklistEntry backup JSON.",
    )
    parser.add_argument("--include-review-rows", action="store_true", help="Include review_against_original rows.")
    parser.add_argument("--include-amendments", action="store_true", help="Include amendment_mentioned rows.")
    args = parser.parse_args(argv)

    _load_env_files()
    from neo4j import GraphDatabase
    from Tang_2_Graph_Engine.Task_2A.config.neo4j_config import Neo4jConfig

    config = Neo4jConfig()
    backup_dir = Path(args.backup_dir)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_dir / f"blacklist_backup_{stamp}.json"
    report_path = backup_dir / f"blacklist_sync_report_{stamp}.json"

    with GraphDatabase.driver(config.uri, auth=(config.username, config.password)) as driver:
        driver.verify_connectivity()
        backed_up = backup_neo4j_blacklist(driver, config.database, backup_path)
        sync_stats = sync_gdt_blacklist_to_neo4j(
            driver,
            config.database,
            csv_path=args.csv,
            include_review_rows=bool(args.include_review_rows),
            include_amendments=bool(args.include_amendments),
            batch_size=config.batch_size,
        )
        with driver.session(database=config.database) as session:
            total_bl = int(session.run("MATCH (n:BlacklistEntry) RETURN count(n) AS cnt").single()["cnt"])
            orphan_bl = int(
                session.run(
                    "MATCH (e:BlacklistEntry) WHERE NOT EXISTS { MATCH (:Company)-[:LISTED_IN]->(e) } "
                    "RETURN count(e) AS cnt"
                ).single()["cnt"]
            )

    summary = {
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "backup_file": str(backup_path),
        "backed_up_rows": backed_up,
        "neo4j_total_blacklist_entries": total_bl,
        "neo4j_orphan_blacklist_entries": orphan_bl,
        **sync_stats,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
