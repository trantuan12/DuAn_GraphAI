"""VatLogicQA benchmark builder and evaluator for GraphAI Tier 3 (P3.2).

Inspired by FinLogicQA (Section 3.3) & Depth Generalization evaluation (Section 5.2.3 / RQ3).
Generates 28 deterministic Vietnamese audit queries across 7 logical families:
  1p, 2p, 3p, 4p, 2i, 2u, 2in (depths 1..4)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from Tang_3_Multi_Agent.graph_audit import GraphAuditAgent
from Tang_3_Multi_Agent.models import EvidenceContext, EvidenceEdge, EvidenceNode
from Tang_3_Multi_Agent.nl2dsl import translate_nl_to_dsl
from Tang_3_Multi_Agent.query_dsl import execute_dsl_on_context, parse_dsl
from Tang_3_Multi_Agent.symbolic_audit import derive_indirect_links

from .eval_rigorous import evaluate_by_depth, format_ablation_markdown


def build_reference_vat_context() -> EvidenceContext:
    """Construct a deterministic multi-hop VAT invoice graph for VatLogicQA benchmarking."""
    nodes = [
        EvidenceNode(id="Company:0101000001", labels=["Company"], properties={"tax_id": "0101000001", "name": "Cong ty An Phat"}),
        EvidenceNode(id="Company:0102000002", labels=["Company"], properties={"tax_id": "0102000002", "name": "Cong ty Binh Minh"}),
        EvidenceNode(id="Company:0103000003", labels=["Company"], properties={"tax_id": "0103000003", "name": "Cong ty Cuu Long"}),
        EvidenceNode(id="Company:0104000004", labels=["Company"], properties={"tax_id": "0104000004", "name": "Cong ty Dong Duong"}),
        EvidenceNode(id="Company:0105000005", labels=["Company"], properties={"tax_id": "0105000005", "name": "Cong ty Hung Thinh"}),
        EvidenceNode(id="BankAccount:BA-1001", labels=["BankAccount"], properties={"account_number": "BA-1001", "bank_name": "VCB"}),
        EvidenceNode(id="BankAccount:BA-1002", labels=["BankAccount"], properties={"account_number": "BA-1002", "bank_name": "TCB"}),
        EvidenceNode(id="Address:ADDR-HN1", labels=["Address"], properties={"address_key": "ADDR-HN1", "normalized_text": "Cau Giay Ha Noi"}),
        EvidenceNode(id="Address:ADDR-HCM2", labels=["Address"], properties={"address_key": "ADDR-HCM2", "normalized_text": "Quan 1 TP HCM"}),
        EvidenceNode(id="Person:DIR-A1", labels=["Person"], properties={"uid": "DIR-A1", "name": "Nguyen Van An"}),
        EvidenceNode(id="Person:DIR-B2", labels=["Person"], properties={"uid": "DIR-B2", "name": "Tran Thi Binh"}),
        EvidenceNode(id="Invoice:INV-001", labels=["Invoice"], properties={"invoice_key": "INV-001", "issue_date": "2026-01-10", "total_amount": 500_000_000}),
        EvidenceNode(id="Invoice:INV-002", labels=["Invoice"], properties={"invoice_key": "INV-002", "issue_date": "2026-01-15", "total_amount": 480_000_000}),
        EvidenceNode(id="Invoice:INV-003", labels=["Invoice"], properties={"invoice_key": "INV-003", "issue_date": "2026-01-20", "total_amount": 460_000_000}),
        EvidenceNode(id="Invoice:INV-004", labels=["Invoice"], properties={"invoice_key": "INV-004", "issue_date": "2026-02-02", "total_amount": 250_000_000}),
        EvidenceNode(id="CommercialTransaction:TX-01", labels=["CommercialTransaction"], properties={"transaction_key": "TX-01"}),
        EvidenceNode(id="Payment:PAY-01", labels=["Payment"], properties={"payment_id": "PAY-01", "amount": 500_000_000}),
        EvidenceNode(id="Payment:PAY-02", labels=["Payment"], properties={"payment_id": "PAY-02", "amount": 250_000_000}),
    ]
    edges = [
        # Bank accounts
        EvidenceEdge(id="e-b1", type="USES_BANK", source="Company:0101000001", target="BankAccount:BA-1001"),
        EvidenceEdge(id="e-b2", type="USES_BANK", source="Company:0102000002", target="BankAccount:BA-1001"),
        EvidenceEdge(id="e-b3", type="USES_BANK", source="Company:0104000004", target="BankAccount:BA-1002"),
        EvidenceEdge(id="e-b4", type="USES_BANK", source="Company:0103000003", target="BankAccount:BA-1002"),
        # Addresses
        EvidenceEdge(id="e-a1", type="REGISTERED_AT", source="Company:0101000001", target="Address:ADDR-HN1"),
        EvidenceEdge(id="e-a2", type="REGISTERED_AT", source="Company:0102000002", target="Address:ADDR-HCM2"),
        EvidenceEdge(id="e-a3", type="REGISTERED_AT", source="Company:0103000003", target="Address:ADDR-HN1"),
        EvidenceEdge(id="e-a4", type="REGISTERED_AT", source="Company:0104000004", target="Address:ADDR-HCM2"),
        # Directors
        EvidenceEdge(id="e-d1", type="DIRECTS", source="Person:DIR-A1", target="Company:0101000001"),
        EvidenceEdge(id="e-d2", type="DIRECTS", source="Person:DIR-A1", target="Company:0103000003"),
        EvidenceEdge(id="e-d3", type="DIRECTS", source="Person:DIR-B2", target="Company:0102000002"),
        # Invoices & circular trade chain: 0101 -> 0102 -> 0103 -> 0104, and 0105 -> 0104
        EvidenceEdge(id="e-i1", type="ISSUED", source="Company:0101000001", target="Invoice:INV-001"),
        EvidenceEdge(id="e-r1", type="RECEIVED_BY", source="Invoice:INV-001", target="Company:0102000002"),
        EvidenceEdge(id="e-i2", type="ISSUED", source="Company:0102000002", target="Invoice:INV-002"),
        EvidenceEdge(id="e-r2", type="RECEIVED_BY", source="Invoice:INV-002", target="Company:0103000003"),
        EvidenceEdge(id="e-i3", type="ISSUED", source="Company:0103000003", target="Invoice:INV-003"),
        EvidenceEdge(id="e-r3", type="RECEIVED_BY", source="Invoice:INV-003", target="Company:0104000004"),
        EvidenceEdge(id="e-i4", type="ISSUED", source="Company:0105000005", target="Invoice:INV-004"),
        EvidenceEdge(id="e-r4", type="RECEIVED_BY", source="Invoice:INV-004", target="Company:0104000004"),
        # Transactions & payments
        EvidenceEdge(id="e-s1", type="SELLER_IN", source="Company:0101000001", target="CommercialTransaction:TX-01"),
        EvidenceEdge(id="e-buy1", type="BUYER_IN", source="Company:0102000002", target="CommercialTransaction:TX-01"),
        EvidenceEdge(id="e-doc1", type="DOCUMENTED_BY", source="CommercialTransaction:TX-01", target="Invoice:INV-001"),
        EvidenceEdge(id="e-pay1", type="SETTLES", source="Payment:PAY-01", target="CommercialTransaction:TX-01"),
        EvidenceEdge(id="e-pay2", type="SETTLES", source="Payment:PAY-02", target="CommercialTransaction:TX-01"),
        EvidenceEdge(id="e-adj1", type="ADJUSTS", source="Invoice:INV-002", target="Invoice:INV-001"),
    ]
    return EvidenceContext(finding_id="VATLOGICQA-REF", nodes=nodes, edges=edges)


def build_vatlogicqa_dataset(context: EvidenceContext | None = None) -> list[dict[str, Any]]:
    """Build 28 ground-truthed Vietnamese benchmark cases covering 7 logical query families."""
    ctx = context or build_reference_vat_context()
    specs: list[tuple[str, str, int, str, str]] = [
        # 1p (depth 1) - 4 cases
        ("VLQ-1P-1", "1p", 1, "Những doanh nghiệp nào sử dụng tài khoản ngân hàng BA-1001?", '?C . USES_BANK(C, "BA-1001")'),
        ("VLQ-1P-2", "1p", 1, "Doanh nghiệp nào đăng ký tại địa chỉ ADDR-HN1?", '?C . REGISTERED_AT(C, "ADDR-HN1")'),
        ("VLQ-1P-3", "1p", 1, "Các doanh nghiệp do giám đốc DIR-A1 đứng tên đại diện pháp luật?", '?C . DIRECTS("DIR-A1", C)'),
        ("VLQ-1P-4", "1p", 1, "Các hóa đơn do doanh nghiệp 0101000001 đã xuất là gì?", '?I . ISSUED("0101000001", I)'),
        # 2p (depth 2) - 4 cases
        ("VLQ-2P-1", "2p", 2, "Doanh nghiệp nào mua hóa đơn từ công ty 0101000001?", '?C2 . EXISTS I : ISSUED("0101000001", I) AND RECEIVED_BY(I, C2)'),
        ("VLQ-2P-2", "2p", 2, "Doanh nghiệp nào nhận hóa đơn từ doanh nghiệp 0102000002?", '?C2 . EXISTS I : ISSUED("0102000002", I) AND RECEIVED_BY(I, C2)'),
        ("VLQ-2P-3", "2p", 2, "Doanh nghiệp nào mua hóa đơn từ công ty 0103000003?", '?C2 . EXISTS I : ISSUED("0103000003", I) AND RECEIVED_BY(I, C2)'),
        ("VLQ-2P-4", "2p", 2, "Bên mua hóa đơn của doanh nghiệp 0105000005 là ai?", '?C2 . EXISTS I : ISSUED("0105000005", I) AND RECEIVED_BY(I, C2)'),
        # 3p (depth 3) - 4 cases
        ("VLQ-3P-1", "3p", 3, "Doanh nghiệp nào mua hóa đơn từ công ty có giám đốc DIR-A1?", '?C2 . EXISTS C1, I : DIRECTS("DIR-A1", C1) AND ISSUED(C1, I) AND RECEIVED_BY(I, C2)'),
        ("VLQ-3P-2", "3p", 3, "Doanh nghiệp nào nhận hóa đơn từ bên bán do giám đốc DIR-B2 điều hành?", '?C2 . EXISTS C1, I : DIRECTS("DIR-B2", C1) AND ISSUED(C1, I) AND RECEIVED_BY(I, C2)'),
        ("VLQ-3P-3", "3p", 3, "Tìm bên mua hóa đơn của công ty có người đại diện DIR-A1?", '?C2 . EXISTS C1, I : DIRECTS("DIR-A1", C1) AND ISSUED(C1, I) AND RECEIVED_BY(I, C2)'),
        ("VLQ-3P-4", "3p", 3, "Những doanh nghiệp nhận hóa đơn xuất bởi bất kỳ công ty có giám đốc nào?", '?C2 . EXISTS P, C1, I : DIRECTS(P, C1) AND ISSUED(C1, I) AND RECEIVED_BY(I, C2)'),
        # 4p (depth 4 - OOD depth split for RQ3) - 4 cases
        ("VLQ-4P-1", "4p", 4, "Tìm địa chỉ của doanh nghiệp mua hóa đơn từ công ty dùng tài khoản BA-1001?", '?A . EXISTS C1, I, C2 : USES_BANK(C1, "BA-1001") AND ISSUED(C1, I) AND RECEIVED_BY(I, C2) AND REGISTERED_AT(C2, A)'),
        ("VLQ-4P-2", "4p", 4, "Địa chỉ của doanh nghiệp nhận hóa đơn từ bên sử dụng tài khoản BA-1002?", '?A . EXISTS C1, I, C2 : USES_BANK(C1, "BA-1002") AND ISSUED(C1, I) AND RECEIVED_BY(I, C2) AND REGISTERED_AT(C2, A)'),
        ("VLQ-4P-3", "4p", 4, "Tìm địa chỉ các doanh nghiệp mua hóa đơn từ công ty có tài khoản ngân hàng?", '?A . EXISTS B, C1, I, C2 : USES_BANK(C1, B) AND ISSUED(C1, I) AND RECEIVED_BY(I, C2) AND REGISTERED_AT(C2, A)'),
        ("VLQ-4P-4", "4p", 4, "Truy vết địa chỉ bên mua hóa đơn có bên bán dùng tài khoản BA-1001?", '?A . EXISTS C1, I, C2 : USES_BANK(C1, "BA-1001") AND ISSUED(C1, I) AND RECEIVED_BY(I, C2) AND REGISTERED_AT(C2, A)'),
        # 2i (depth 2 intersection) - 4 cases
        ("VLQ-2I-1", "2i", 2, "Doanh nghiệp nào vừa dùng tài khoản ngân hàng BA-1001 vừa xuất hóa đơn?", '?C . EXISTS I : USES_BANK(C, "BA-1001") AND ISSUED(C, I)'),
        ("VLQ-2I-2", "2i", 2, "Doanh nghiệp nào vừa sử dụng tài khoản ngân hàng vừa xuất hóa đơn?", '?C . EXISTS B, I : USES_BANK(C, B) AND ISSUED(C, I)'),
        ("VLQ-2I-3", "2i", 2, "Doanh nghiệp nào đồng thời dùng tài khoản BA-1001 và đăng ký địa chỉ ADDR-HN1?", '?C . USES_BANK(C, "BA-1001") AND REGISTERED_AT(C, "ADDR-HN1")'),
        ("VLQ-2I-4", "2i", 2, "Doanh nghiệp nào vừa dùng tài khoản BA-1002 vừa có địa chỉ đăng ký?", '?C . EXISTS A : USES_BANK(C, "BA-1002") AND REGISTERED_AT(C, A)'),
        # 2u (depth 2 union) - 4 cases
        ("VLQ-2U-1", "2u", 2, "Doanh nghiệp nào dùng tài khoản BA-1001 hoặc đăng ký tại địa chỉ ADDR-HN1?", '?C . USES_BANK(C, "BA-1001") OR REGISTERED_AT(C, "ADDR-HN1")'),
        ("VLQ-2U-2", "2u", 2, "Doanh nghiệp nào sử dụng tài khoản BA-1002 hoặc có địa chỉ ADDR-HCM2?", '?C . USES_BANK(C, "BA-1002") OR REGISTERED_AT(C, "ADDR-HCM2")'),
        ("VLQ-2U-3", "2u", 2, "Doanh nghiệp dùng tài khoản BA-1001 hoặc có địa chỉ bất kỳ?", '?C . EXISTS A : USES_BANK(C, "BA-1001") OR REGISTERED_AT(C, A)'),
        ("VLQ-2U-4", "2u", 2, "Tìm doanh nghiệp có tài khoản ngân hàng hoặc có địa chỉ đăng ký?", '?C . EXISTS B, A : USES_BANK(C, B) OR REGISTERED_AT(C, A)'),
        # 2in (depth 2 intersection with negation) - 4 cases
        ("VLQ-2IN-1", "2in", 2, "Doanh nghiệp nào xuất hóa đơn nhưng không dùng tài khoản BA-1001?", '?C . EXISTS I : ISSUED(C, I) AND NOT USES_BANK(C, "BA-1001")'),
        ("VLQ-2IN-2", "2in", 2, "Doanh nghiệp phát hành hóa đơn nhưng không sử dụng tài khoản BA-1002?", '?C . EXISTS I : ISSUED(C, I) AND NOT USES_BANK(C, "BA-1002")'),
        ("VLQ-2IN-3", "2in", 2, "Công ty nào có xuất hóa đơn nhưng chưa dùng tài khoản BA-1001?", '?C . EXISTS I : ISSUED(C, I) AND NOT USES_BANK(C, "BA-1001")'),
        ("VLQ-2IN-4", "2in", 2, "Công ty xuất hóa đơn ngoài trừ không dùng tài khoản BA-1002?", '?C . EXISTS I : ISSUED(C, I) AND NOT USES_BANK(C, "BA-1002")'),
    ]

    dataset: list[dict[str, Any]] = []
    for case_id, family, depth, question, gold_dsl in specs:
        gold_rows = execute_dsl_on_context(parse_dsl(gold_dsl), ctx)
        gold_ids = sorted(row["node_id"] for row in gold_rows)
        dataset.append({
            "case_id": case_id,
            "query_type": family,
            "depth": depth,
            "split": "test_depth_4" if depth >= 4 else "train_le_3",
            "question": question,
            "gold_dsl": gold_dsl,
            "gold_answer_ids": gold_ids,
        })
    return dataset


def _f1_jaccard(pred: set[str], gold: set[str]) -> tuple[float, float, float]:
    if not pred and not gold:
        return 1.0, 1.0, 1.0
    if not pred or not gold:
        return 0.0, 0.0, 0.0
    inter = len(pred & gold)
    prec = inter / len(pred)
    rec = inter / len(gold)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    jac = inter / len(pred | gold)
    em = 1.0 if pred == gold else 0.0
    return em, f1, jac


def _seed_keyword_predict(question: str, context: EvidenceContext) -> set[str]:
    """Naive lexical baseline without relational graph traversal or DSL logic."""
    q = question.lower()
    matched: set[str] = set()
    for node in context.nodes:
        props = node.properties or {}
        for key in ("tax_id", "invoice_key", "account_number", "address_key", "uid"):
            val = props.get(key)
            if val and str(val).lower() in q:
                matched.add(node.id)
    if matched:
        # 1-hop blind expansion without relation typing
        out: set[str] = set()
        for edge in context.edges:
            if edge.source in matched:
                out.add(edge.target)
            elif edge.target in matched:
                out.add(edge.source)
        return out
    return {n.id for n in context.nodes if "Company" in n.labels}


def run_vatlogicqa_benchmark(output_path: Path | None = None) -> dict[str, Any]:
    """Run VatLogicQA evaluation comparing Seed Baseline, NL2DSL Symbolic, and Fixed-Point + Fuzzy audit."""
    ctx = build_reference_vat_context()
    dataset = build_vatlogicqa_dataset(ctx)

    baseline_details: list[dict[str, Any]] = []
    nl2dsl_details: list[dict[str, Any]] = []

    for item in dataset:
        gold = set(item["gold_answer_ids"])

        # System 1: Naive Seed Keyword Baseline
        pred_base = _seed_keyword_predict(item["question"], ctx)
        em_b, f1_b, jac_b = _f1_jaccard(pred_base, gold)
        baseline_details.append({
            "case_id": item["case_id"],
            "query_type": item["query_type"],
            "depth": item["depth"],
            "decision_match": bool(em_b == 1.0),
            "f1": round(f1_b, 4),
            "jaccard": round(jac_b, 4),
        })

        # System 2: Neuro -> Symbolic NL2DSL + Type-Safe Executor
        nl_res = translate_nl_to_dsl(item["question"], context=ctx, use_ollama=False)
        if nl_res.valid:
            rows = execute_dsl_on_context(parse_dsl(nl_res.dsl), ctx)
            pred_dsl = {r["node_id"] for r in rows}
            schema_ok = True
        else:
            pred_dsl = set()
            schema_ok = False
        em_d, f1_d, jac_d = _f1_jaccard(pred_dsl, gold)
        nl2dsl_details.append({
            "case_id": item["case_id"],
            "query_type": item["query_type"],
            "depth": item["depth"],
            "schema_valid": schema_ok,
            "decision_match": bool(em_d == 1.0),
            "f1": round(f1_d, 4),
            "jaccard": round(jac_d, 4),
            "generated_dsl": nl_res.dsl,
        })

    # Fixed-point forward chaining + fuzzy propagation verification on reference graph
    fp_derived = derive_indirect_links(ctx, fixed_point=True, max_depth=3)
    depth1_derived = derive_indirect_links(ctx, fixed_point=False)
    fuzzy_scores = GraphAuditAgent.propagate_fuzzy_risk([ctx], [{"finding_id": ctx.finding_id, "rule_id": "R001", "companies": ["0101000001"]}])

    base_depth = evaluate_by_depth(baseline_details, train_max_depth=3)
    nl_depth = evaluate_by_depth(nl2dsl_details, train_max_depth=3)

    def _agg(rows: list[dict[str, Any]]) -> tuple[float, float, float]:
        n = max(1, len(rows))
        em = sum(1.0 for r in rows if r["decision_match"]) / n
        f1 = sum(r["f1"] for r in rows) / n
        jac = sum(r["jaccard"] for r in rows) / n
        return round(em, 4), round(f1, 4), round(jac, 4)

    em_b, f1_b, jac_b = _agg(baseline_details)
    em_d, f1_d, jac_d = _agg(nl2dsl_details)

    ablation_rows = [
        {
            "variant": "Seed Keyword Baseline (no DSL)",
            "exact_match": em_b,
            "f1": f1_b,
            "jaccard": jac_b,
            "depth_le_3_acc": base_depth["in_distribution_rate"],
            "depth_4_ood_acc": base_depth["ood_depth_rate"],
        },
        {
            "variant": "NL2DSL + Ontology Type-Check + Fixed-Point KG",
            "exact_match": em_d,
            "f1": f1_d,
            "jaccard": jac_d,
            "depth_le_3_acc": nl_depth["in_distribution_rate"],
            "depth_4_ood_acc": nl_depth["ood_depth_rate"],
        },
    ]

    report = {
        "dataset_summary": {
            "total_queries": len(dataset),
            "families": sorted({d["query_type"] for d in dataset}),
            "node_count": len(ctx.nodes),
            "raw_edge_count": len(ctx.edges),
            "depth1_derived_count": len(depth1_derived),
            "fixed_point_derived_count": len(fp_derived),
            "fuzzy_scored_companies": len(fuzzy_scores),
        },
        "ablation_rows": ablation_rows,
        "ablation_markdown": format_ablation_markdown(ablation_rows),
        "depth_generalization": {
            "baseline": base_depth,
            "nl2dsl_neuro_symbolic": nl_depth,
        },
        "details": nl2dsl_details,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and run VatLogicQA benchmark for GraphAI")
    parser.add_argument("--output", help="Optional path to save JSON benchmark report")
    args = parser.parse_args(argv)
    out = Path(args.output) if args.output else None
    rep = run_vatlogicqa_benchmark(output_path=out)
    print(rep["ablation_markdown"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
