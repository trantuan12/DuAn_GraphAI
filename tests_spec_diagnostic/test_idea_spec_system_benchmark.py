"""
System-Wide Benchmark & Metrics Collector
=========================================
Executes automated stress tests, throughput benchmarks, and accuracy metrics
across Tier 1 Ingestion, Tier 2A Knowledge Graph, and Tier 2B Rule Engine.
Outputs structured metrics for the final diagnostic report.
"""

import sys
import os
import time
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
TANG1_ROOT = PROJECT_ROOT / "Tang_1_Data_Ingestion"
if str(TANG1_ROOT) not in sys.path:
    sys.path.insert(0, str(TANG1_ROOT))
TANG2_ROOT = PROJECT_ROOT / "Tang_2_Graph_Engine"
if str(TANG2_ROOT) not in sys.path:
    sys.path.insert(0, str(TANG2_ROOT))


def benchmark_tier1_ingestion():
    """Benchmark XML and PDF parsing speed, throughput, and error rates."""
    from invoice_parser import parse_einvoice_xml
    from pdf_parser import parse_einvoice_pdf

    metrics = {}
    data_dir = PROJECT_ROOT / "Tang_1_Data_Ingestion" / "HoaDonThue"
    xml_files = list(data_dir.glob("*.xml"))
    pdf_files = list(data_dir.glob("*.pdf"))

    # XML Benchmark
    xml_times = []
    xml_success = 0
    xml_bytes = 0
    for xml_path in xml_files:
        xml_bytes += xml_path.stat().st_size
        t0 = time.perf_counter()
        try:
            record = parse_einvoice_xml(xml_path)
            xml_times.append((time.perf_counter() - t0) * 1000)
            xml_success += 1
        except Exception as e:
            xml_times.append((time.perf_counter() - t0) * 1000)

    # PDF Benchmark
    pdf_times = []
    pdf_success = 0
    for pdf_path in pdf_files:
        t0 = time.perf_counter()
        try:
            record = parse_einvoice_pdf(pdf_path)
            pdf_times.append((time.perf_counter() - t0) * 1000)
            pdf_success += 1
        except Exception:
            pdf_times.append((time.perf_counter() - t0) * 1000)

    avg_xml_ms = sum(xml_times) / len(xml_times) if xml_times else 0
    avg_pdf_ms = sum(pdf_times) / len(pdf_times) if pdf_times else 0

    metrics["tier1"] = {
        "xml_file_count": len(xml_files),
        "xml_success_count": xml_success,
        "xml_success_rate_pct": (xml_success / len(xml_files) * 100) if xml_files else 0,
        "xml_avg_latency_ms": round(avg_xml_ms, 2),
        "xml_throughput_invoices_per_sec": round(1000.0 / avg_xml_ms, 1) if avg_xml_ms > 0 else 0,
        "pdf_file_count": len(pdf_files),
        "pdf_success_count": pdf_success,
        "pdf_avg_latency_ms": round(avg_pdf_ms, 2),
    }
    return metrics


def benchmark_tier2a_graph():
    """Benchmark Neo4j graph traversal and entity statistics."""
    from neo4j import GraphDatabase

    metrics = {}
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    pwd = os.getenv("NEO4J_PASSWORD", "graphai2026")

    driver = GraphDatabase.driver(uri, auth=(user, pwd))
    with driver.session() as session:
        # Count stats
        counts = session.run("""
            RETURN
                count { MATCH (c:Company) } AS companies,
                count { MATCH (p:Person) } AS persons,
                count { MATCH (b:BankAccount) } AS bank_accounts,
                count { MATCH (i:Invoice) } AS invoices,
                count { MATCH (it:InvoiceItem) } AS invoice_items,
                count { MATCH (po:PurchaseOrder) } AS purchase_orders,
                count { MATCH (gr:GoodsReceipt) } AS goods_receipts,
                count { MATCH (bl:BlacklistEntry) } AS blacklist_entries,
                count { MATCH ()-[r:TRADED_WITH]->() } AS rel_traded_with,
                count { MATCH ()-[r:SHARED_BANK_ACCOUNT]->() } AS rel_shared_bank,
                count { MATCH ()-[r:SHARED_ADDRESS]->() } AS rel_shared_address
        """).single().data()

        # Query Latency: 1-Hop Neighbor Lookup
        t0 = time.perf_counter()
        session.run("MATCH (c:Company)-[:ISSUED]->(i:Invoice) RETURN c.tax_id, count(i) LIMIT 100").consume()
        lat_1hop_ms = (time.perf_counter() - t0) * 1000

        # Query Latency: 2-Hop Network Traversal
        t0 = time.perf_counter()
        session.run("MATCH (c1:Company)-[:TRADED_WITH]->(c2:Company)-[:TRADED_WITH]->(c3:Company) RETURN c1.tax_id, c3.tax_id LIMIT 100").consume()
        lat_2hop_ms = (time.perf_counter() - t0) * 1000

        # Query Latency: Cycle Traversal (3 to 6 hops)
        t0 = time.perf_counter()
        session.run("MATCH p = (c:Company)-[:TRADED_WITH*3..5]->(c) RETURN length(p) LIMIT 10").consume()
        lat_cycle_ms = (time.perf_counter() - t0) * 1000

    driver.close()

    metrics["tier2a"] = {
        "graph_statistics": counts,
        "query_latency_1hop_ms": round(lat_1hop_ms, 2),
        "query_latency_2hop_ms": round(lat_2hop_ms, 2),
        "query_latency_cycle_search_ms": round(lat_cycle_ms, 2),
    }
    return metrics


def benchmark_tier2b_rule_engine():
    """Benchmark all 7 core detectors and sector rules on live Neo4j database."""
    from Task_2B.rules.engine import RuleEngine
    from Task_2B.rules.config import RuleConfig
    from Task_2B.rules.detectors import default_detectors, sector_detectors
    from Task_2B.rules.repository import Neo4jGraphRepository

    repo = Neo4jGraphRepository()
    config = RuleConfig()
    engine = RuleEngine(repo, list(default_detectors()) + list(sector_detectors()), config)

    rule_timings = {}
    rule_counts = {}

    start_total = time.perf_counter()
    run_result = engine.run()
    total_engine_ms = (time.perf_counter() - start_total) * 1000
    summary = run_result.summary

    metrics = {
        "tier2b": {
            "total_execution_ms": round(total_engine_ms, 2),
            "total_findings": summary.total_findings,
            "findings_by_rule": summary.by_rule,
            "findings_by_risk_type": summary.by_risk_type,
            "findings_by_severity": {k.value if hasattr(k, "value") else str(k): v for k, v in summary.by_severity.items()},
        }
    }
    return metrics


def main():
    print("=" * 60)
    print("RUNNING SYSTEM-WIDE BENCHMARK & METRICS HARVESTER")
    print("=" * 60)

    all_metrics = {}
    print("[1/3] Benchmarking Tier 1 (Data Ingestion & Parsers)...")
    t1_m = benchmark_tier1_ingestion()
    all_metrics.update(t1_m)

    print("[2/3] Benchmarking Tier 2A (Neo4j Graph Database & Topology)...")
    t2a_m = benchmark_tier2a_graph()
    all_metrics.update(t2a_m)

    print("[3/3] Benchmarking Tier 2B (Rule Engine & Detectors on Live Graph)...")
    t2b_m = benchmark_tier2b_rule_engine()
    all_metrics.update(t2b_m)

    out_file = PROJECT_ROOT / "tests_spec_diagnostic" / "benchmark_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)

    print("\nBENCHMARK COMPLETED SUCCESSFULLY!")
    print(f"Results written to: {out_file}")
    print(json.dumps(all_metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
