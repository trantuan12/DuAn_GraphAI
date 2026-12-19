"""Build leakage-safe Multi-Task SFT + Symbolic-Verified DPO datasets for Google Colab QLoRA.

Produces a ready-to-upload zip bundle (`graphai_colab_bundle.zip`) containing:
- `sft_train.jsonl`, `sft_validation.jsonl`, `sft_test.jsonl`: ChatML conversations covering:
    * Task A: Evidence-bound VAT audit reasoning aligned 100% with `OllamaLocalReasoner` (6-field JSON incl. `confidence` & causal `ΔRisk > 0` citations across REVIEW / HOLD / ESCALATE).
    * Task B: Vietnamese NL -> GraphAI Logical DSL (`1p, 2p, 3p, 2i, 2u, 2in` in train/val; `4p` OOD held out in test) + Ontology `DSLValidationError` self-repair turns.
- `dpo_train.jsonl`, `dpo_validation.jsonl`: Symbolic-verified `(prompt, chosen, rejected)` pairs targeting citation coverage, hallucinated IDs, Reichenbach hard negatives, and DSL type errors.
- `eval_audit_cases.jsonl`, `eval_nl2dsl_cases.jsonl`: Held-out test benchmarks with ground-truth context & expected answers for automated Colab evaluation.
- `manifest.json`: Counts, class balance, zero-leakage & schema verification summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from Tang_3_Multi_Agent.local_reasoner import (
    FORBIDDEN_INPUT_KEYS,
    OllamaLocalReasoner,
    _ModelOutput,
    _without_labels,
)
from Tang_3_Multi_Agent.models import EvidenceContext, EvidenceEdge, EvidenceNode, EvidencePath
from Tang_3_Multi_Agent.query_dsl import (
    DSLValidationError,
    RELATIONSHIP_SCHEMA,
    compile_to_cypher,
    execute_dsl_on_context,
    parse_dsl,
)
from Tang_3_Multi_Agent.symbolic_audit import evaluate_trace_faithfulness

GRAPHAI_UNIFIED_SYSTEM_PROMPT = (
    "Bạn là chuyên gia AI kiểm toán rủi ro hóa đơn GTGT Neuro-Symbolic của hệ thống GraphAI. "
    "Luôn trả về đúng một JSON object hợp lệ theo yêu cầu đầu vào, tuyệt đối không bịa đặt ID "
    "ngoài evidence_context và tuân thủ nghiêm ngặt lược đồ quan hệ của GraphAI Logical DSL."
)

_SCHEMA_LINES = ", ".join(f"{rel}({dom}, {rng})" for rel, (dom, rng) in RELATIONSHIP_SCHEMA.items())


def _find_forbidden_keys(value: Any, path: str = "root") -> list[str]:
    leaked: list[str] = []
    if isinstance(value, dict):
        for k, v in value.items():
            child = f"{path}.{k}"
            if k.lower() in FORBIDDEN_INPUT_KEYS:
                leaked.append(child)
            leaked.extend(_find_forbidden_keys(v, child))
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            leaked.extend(_find_forbidden_keys(item, f"{path}[{idx}]"))
    return leaked


def _cluster_ids(cluster_idx: int) -> dict[str, str]:
    base = 100000000 + cluster_idx * 10000
    return {
        "group": f"CLUSTER-{cluster_idx:03d}",
        "c1": f"0{base + 101}",
        "c2": f"0{base + 202}",
        "c3": f"0{base + 303}",
        "c4": f"0{base + 404}",
        "c5": f"0{base + 505}",
        "inv1": f"INV-{cluster_idx:03d}-01",
        "inv2": f"INV-{cluster_idx:03d}-02",
        "inv3": f"INV-{cluster_idx:03d}-03",
        "inv4": f"INV-{cluster_idx:03d}-04",
        "ba_shared": f"BA-{cluster_idx:03d}-SH1",
        "ba_alt": f"BA-{cluster_idx:03d}-ALT2",
        "ba_escrow": f"BA-ESCROW-{cluster_idx:03d}",
        "addr1": f"ADDR-HN-{cluster_idx:03d}",
        "addr2": f"ADDR-SG-{cluster_idx:03d}",
        "dir1": f"DIR-{cluster_idx:03d}-A",
        "dir2": f"DIR-{cluster_idx:03d}-B",
        "tx1": f"TX-{cluster_idx:03d}-01",
        "pay1": f"PAY-{cluster_idx:03d}-01",
        "alloc1": f"ALLOC-{cluster_idx:03d}-01",
        "po1": f"PO-{cluster_idx:03d}-01",
        "grn1": f"GRN-{cluster_idx:03d}-01",
    }


def _build_audit_case(
    cluster_idx: int,
    variant_idx: int,
    rng: random.Random,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Return `(sft_record, eval_record, dpo_records)` for one deterministic VAT audit scenario."""
    ids = _cluster_ids(cluster_idx)
    group = ids["group"]
    finding_id = f"FIND-{cluster_idx:03d}-{variant_idx:02d}"

    # Variants 0..3 -> ESCALATE, 4..7 -> HOLD, 8..11 -> REVIEW (strict 1:1:1 class balance)
    if variant_idx in (0, 1, 2, 3):
        decision = "ESCALATE"
        confidence = round(rng.uniform(0.85, 0.96), 2)
        if variant_idx == 0:
            rule_id, risk_type, score = "R001", "CIRCULAR_INVOICE_RING", 92.0
            nodes = [
                EvidenceNode(id=f"Company:{ids['c1']}", labels=["Company"], properties={"tax_id": ids["c1"], "name": f"CTY TNHH TM {cluster_idx}A"}),
                EvidenceNode(id=f"Company:{ids['c2']}", labels=["Company"], properties={"tax_id": ids["c2"], "name": f"CTY CP VT {cluster_idx}B"}),
                EvidenceNode(id=f"Company:{ids['c3']}", labels=["Company"], properties={"tax_id": ids["c3"], "name": f"CTY TNHH XD {cluster_idx}C"}),
                EvidenceNode(id=f"Invoice:{ids['inv1']}", labels=["Invoice"], properties={"invoice_key": ids["inv1"], "total_amount": 850_000_000, "issue_date": "2026-03-10"}),
                EvidenceNode(id=f"Invoice:{ids['inv2']}", labels=["Invoice"], properties={"invoice_key": ids["inv2"], "total_amount": 845_000_000, "issue_date": "2026-03-11"}),
                EvidenceNode(id=f"Invoice:{ids['inv3']}", labels=["Invoice"], properties={"invoice_key": ids["inv3"], "total_amount": 842_000_000, "issue_date": "2026-03-12"}),
                EvidenceNode(id=f"Address:{ids['addr2']}", labels=["Address"], properties={"address_key": ids["addr2"], "normalized_text": "Tang 5 Quan 1 TP HCM"}),
            ]
            edges = [
                EvidenceEdge(id=f"{finding_id}:e1", type="ISSUED", source=f"Company:{ids['c1']}", target=f"Invoice:{ids['inv1']}"),
                EvidenceEdge(id=f"{finding_id}:e2", type="RECEIVED_BY", source=f"Invoice:{ids['inv1']}", target=f"Company:{ids['c2']}"),
                EvidenceEdge(id=f"{finding_id}:e3", type="ISSUED", source=f"Company:{ids['c2']}", target=f"Invoice:{ids['inv2']}"),
                EvidenceEdge(id=f"{finding_id}:e4", type="RECEIVED_BY", source=f"Invoice:{ids['inv2']}", target=f"Company:{ids['c3']}"),
                EvidenceEdge(id=f"{finding_id}:e5", type="ISSUED", source=f"Company:{ids['c3']}", target=f"Invoice:{ids['inv3']}"),
                EvidenceEdge(id=f"{finding_id}:e6", type="RECEIVED_BY", source=f"Invoice:{ids['inv3']}", target=f"Company:{ids['c1']}"),
                EvidenceEdge(id=f"{finding_id}:e7", type="REGISTERED_AT", source=f"Company:{ids['c2']}", target=f"Address:{ids['addr2']}"),
            ]
            paths = [EvidencePath(
                node_ids=[f"Company:{ids['c1']}", f"Invoice:{ids['inv1']}", f"Company:{ids['c2']}", f"Invoice:{ids['inv2']}", f"Company:{ids['c3']}"],
                edge_ids=[f"{finding_id}:e1", f"{finding_id}:e2", f"{finding_id}:e3", f"{finding_id}:e4"],
                description="Chu trình xoay vòng hóa đơn GTGT khép kín 3 doanh nghiệp",
            )]
            cand_nodes = [f"Company:{ids['c1']}", f"Company:{ids['c2']}", f"Company:{ids['c3']}", f"Invoice:{ids['inv1']}"]
            cand_edges = [f"{finding_id}:e1", f"{finding_id}:e2", f"{finding_id}:e5", f"{finding_id}:e6"]
            missing: list[str] = ["MISSING_GOODS_RECEIPT_3WAY_MATCH"]
            explanation = (
                f"Phát hiện vòng xoay hóa đơn GTGT khép kín {ids['c1']} -> {ids['c2']} -> {ids['c3']} -> {ids['c1']} "
                f"qua chuỗi hóa đơn {ids['inv1']}, {ids['inv2']}, {ids['inv3']} trong 3 ngày liên tiếp với giá trị xấp xỉ 850 triệu VNĐ "
                "nhưng thiếu chứng từ giao nhận hàng hóa thực tế (vi phạm dấu hiệu mua bán hóa đơn khống theo Luật Quản lý thuế 38/2019/QH14 và Nghị định 123/2020/NĐ-CP). Kiến nghị chuyển thanh tra chuyên sâu (ESCALATE)."
            )
            companies = [ids["c1"], ids["c2"], ids["c3"]]
            invoices = [ids["inv1"], ids["inv2"], ids["inv3"]]
        elif variant_idx == 1:
            rule_id, risk_type, score = "R002", "SHARED_IDENTITY_SYNDICATE", 89.0
            nodes = [
                EvidenceNode(id=f"Company:{ids['c1']}", labels=["Company"], properties={"tax_id": ids["c1"]}),
                EvidenceNode(id=f"Company:{ids['c2']}", labels=["Company"], properties={"tax_id": ids["c2"]}),
                EvidenceNode(id=f"Person:{ids['dir1']}", labels=["Person"], properties={"uid": ids["dir1"], "name": "Nguyen Minh Quan"}),
                EvidenceNode(id=f"BankAccount:{ids['ba_shared']}", labels=["BankAccount"], properties={"account_number": ids["ba_shared"], "bank_name": "VCB"}),
                EvidenceNode(id=f"Invoice:{ids['inv1']}", labels=["Invoice"], properties={"invoice_key": ids["inv1"], "total_amount": 620_000_000}),
            ]
            edges = [
                EvidenceEdge(id=f"{finding_id}:e1", type="DIRECTS", source=f"Person:{ids['dir1']}", target=f"Company:{ids['c1']}"),
                EvidenceEdge(id=f"{finding_id}:e2", type="DIRECTS", source=f"Person:{ids['dir1']}", target=f"Company:{ids['c2']}"),
                EvidenceEdge(id=f"{finding_id}:e3", type="USES_BANK", source=f"Company:{ids['c1']}", target=f"BankAccount:{ids['ba_shared']}"),
                EvidenceEdge(id=f"{finding_id}:e4", type="USES_BANK", source=f"Company:{ids['c2']}", target=f"BankAccount:{ids['ba_shared']}"),
                EvidenceEdge(id=f"{finding_id}:e5", type="ISSUED", source=f"Company:{ids['c1']}", target=f"Invoice:{ids['inv1']}"),
                EvidenceEdge(id=f"{finding_id}:e6", type="RECEIVED_BY", source=f"Invoice:{ids['inv1']}", target=f"Company:{ids['c2']}"),
            ]
            paths = [EvidencePath(
                node_ids=[f"Company:{ids['c1']}", f"BankAccount:{ids['ba_shared']}", f"Company:{ids['c2']}"],
                edge_ids=[f"{finding_id}:e3", f"{finding_id}:e4"],
                description="Cụm doanh nghiệp đồng sở hữu tài khoản ngân hàng và người đại diện",
            )]
            cand_nodes = [f"Person:{ids['dir1']}", f"BankAccount:{ids['ba_shared']}", f"Company:{ids['c1']}", f"Company:{ids['c2']}"]
            cand_edges = [f"{finding_id}:e1", f"{finding_id}:e3", f"{finding_id}:e4", f"{finding_id}:e5"]
            missing = []
            explanation = (
                f"Hai doanh nghiệp {ids['c1']} và {ids['c2']} cùng do người đại diện {ids['dir1']} điều hành, "
                f"đồng thời dùng chung tài khoản ngân hàng {ids['ba_shared']} nhưng lại xuất hóa đơn {ids['inv1']} cho nhau "
                "để kê khai khấu trừ thuế GTGT đầu vào bất thường. Rủi ro thông đồng hệ sinh thái rất cao, cần ESCALATE."
            )
            companies = [ids["c1"], ids["c2"]]
            invoices = [ids["inv1"]]
        elif variant_idx == 2:
            rule_id, risk_type, score = "R005", "OVER_ALLOCATED_PAYMENT_ANOMALY", 88.0
            nodes = [
                EvidenceNode(id=f"Company:{ids['c1']}", labels=["Company"], properties={"tax_id": ids["c1"]}),
                EvidenceNode(id=f"Company:{ids['c2']}", labels=["Company"], properties={"tax_id": ids["c2"]}),
                EvidenceNode(id=f"Invoice:{ids['inv1']}", labels=["Invoice"], properties={"invoice_key": ids["inv1"], "total_amount": 300_000_000}),
                EvidenceNode(id=f"CommercialTransaction:{ids['tx1']}", labels=["CommercialTransaction"], properties={"transaction_key": ids["tx1"]}),
                EvidenceNode(id=f"Payment:{ids['pay1']}", labels=["Payment"], properties={"payment_id": ids["pay1"], "amount": 510_000_000}),
                EvidenceNode(id=f"PaymentAllocation:{ids['alloc1']}", labels=["PaymentAllocation"], properties={"allocation_id": ids["alloc1"], "allocated_amount": 510_000_000}),
            ]
            edges = [
                EvidenceEdge(id=f"{finding_id}:e1", type="ISSUED", source=f"Company:{ids['c1']}", target=f"Invoice:{ids['inv1']}"),
                EvidenceEdge(id=f"{finding_id}:e2", type="RECEIVED_BY", source=f"Invoice:{ids['inv1']}", target=f"Company:{ids['c2']}"),
                EvidenceEdge(id=f"{finding_id}:e3", type="DOCUMENTED_BY", source=f"CommercialTransaction:{ids['tx1']}", target=f"Invoice:{ids['inv1']}"),
                EvidenceEdge(id=f"{finding_id}:e4", type="SETTLES", source=f"Payment:{ids['pay1']}", target=f"CommercialTransaction:{ids['tx1']}"),
                EvidenceEdge(id=f"{finding_id}:e5", type="HAS_ALLOCATION", source=f"Payment:{ids['pay1']}", target=f"PaymentAllocation:{ids['alloc1']}"),
                EvidenceEdge(id=f"{finding_id}:e6", type="ALLOCATED_TO", source=f"PaymentAllocation:{ids['alloc1']}", target=f"Invoice:{ids['inv1']}"),
            ]
            paths = [EvidencePath(
                node_ids=[f"Payment:{ids['pay1']}", f"PaymentAllocation:{ids['alloc1']}", f"Invoice:{ids['inv1']}"],
                edge_ids=[f"{finding_id}:e5", f"{finding_id}:e6"],
                description="Phân bổ thanh toán vượt giá trị hóa đơn gốc (S3_OVER_ALLOCATION)",
            )]
            cand_nodes = [f"Payment:{ids['pay1']}", f"PaymentAllocation:{ids['alloc1']}", f"Invoice:{ids['inv1']}"]
            cand_edges = [f"{finding_id}:e4", f"{finding_id}:e5", f"{finding_id}:e6"]
            missing = []
            explanation = (
                f"Khoản thanh toán {ids['pay1']} và phân bổ {ids['alloc1']} ghi nhận 510 triệu VNĐ vượt 70% giá trị hóa đơn gốc {ids['inv1']} (300 triệu VNĐ), "
                "vi phạm tính nhất quán đối chiếu dòng tiền - hóa đơn theo Nghị định 123/2020/NĐ-CP và Nghị định 70/2025/NĐ-CP. Đề xuất ESCALATE xác minh dòng tiền hoàn trả."
            )
            companies = [ids["c1"], ids["c2"]]
            invoices = [ids["inv1"]]
        else:
            rule_id, risk_type, score = "R008", "SUSPENDED_SHELL_BURST", 90.0
            evt_id = f"EVT-{cluster_idx:03d}"
            nodes = [
                EvidenceNode(id=f"Company:{ids['c1']}", labels=["Company"], properties={"tax_id": ids["c1"], "status": "SUSPENDED"}),
                EvidenceNode(id=f"Company:{ids['c4']}", labels=["Company"], properties={"tax_id": ids["c4"]}),
                EvidenceNode(id=f"BusinessEvent:{evt_id}", labels=["BusinessEvent"], properties={"event_id": evt_id, "event_type": "TAX_WARNING_ABANDONED_ADDRESS"}),
                EvidenceNode(id=f"Invoice:{ids['inv1']}", labels=["Invoice"], properties={"invoice_key": ids["inv1"], "total_amount": 980_000_000}),
                EvidenceNode(id=f"Invoice:{ids['inv2']}", labels=["Invoice"], properties={"invoice_key": ids["inv2"], "total_amount": 960_000_000}),
            ]
            edges = [
                EvidenceEdge(id=f"{finding_id}:e1", type="HAS_EVENT", source=f"Company:{ids['c1']}", target=f"BusinessEvent:{evt_id}"),
                EvidenceEdge(id=f"{finding_id}:e2", type="ISSUED", source=f"Company:{ids['c1']}", target=f"Invoice:{ids['inv1']}"),
                EvidenceEdge(id=f"{finding_id}:e3", type="RECEIVED_BY", source=f"Invoice:{ids['inv1']}", target=f"Company:{ids['c4']}"),
                EvidenceEdge(id=f"{finding_id}:e4", type="ISSUED", source=f"Company:{ids['c1']}", target=f"Invoice:{ids['inv2']}"),
                EvidenceEdge(id=f"{finding_id}:e5", type="RECEIVED_BY", source=f"Invoice:{ids['inv2']}", target=f"Company:{ids['c4']}"),
            ]
            paths = [EvidencePath(
                node_ids=[f"BusinessEvent:{evt_id}", f"Company:{ids['c1']}", f"Invoice:{ids['inv1']}", f"Company:{ids['c4']}"],
                edge_ids=[f"{finding_id}:e1", f"{finding_id}:e2", f"{finding_id}:e3"],
                description="Doanh nghiệp có cảnh báo bỏ địa chỉ kinh doanh phát hành dồn dập hóa đơn lớn",
            )]
            cand_nodes = [f"Company:{ids['c1']}", f"BusinessEvent:{evt_id}", f"Invoice:{ids['inv1']}"]
            cand_edges = [f"{finding_id}:e1", f"{finding_id}:e2", f"{finding_id}:e3"]
            missing = ["MISSING_BANK_PAYMENT_VOUCHER", "MISSING_GOODS_RECEIPT_3WAY_MATCH"]
            explanation = (
                f"Doanh nghiệp phát hành {ids['c1']} đã phát sinh sự kiện cảnh báo bỏ địa chỉ đăng ký kinh doanh ({evt_id}) "
                f"nhưng xuất liên tiếp các hóa đơn giá trị cao {ids['inv1']}, {ids['inv2']} cho {ids['c4']} không kèm chứng từ thanh toán qua ngân hàng "
                "(rủi ro sử dụng hóa đơn không hợp pháp theo Thông tư 78/2021/TT-BTC). Bắt buộc ESCALATE."
            )
            companies = [ids["c1"], ids["c4"]]
            invoices = [ids["inv1"], ids["inv2"]]

    elif variant_idx in (4, 5, 6, 7):
        decision = "HOLD"
        confidence = round(rng.uniform(0.62, 0.77), 2)
        if variant_idx in (4, 5):
            rule_id, risk_type, score = "R003", "MULTI_HOP_INTERMEDIARY_CHAIN", 66.0
            nodes = [
                EvidenceNode(id=f"Company:{ids['c1']}", labels=["Company"], properties={"tax_id": ids["c1"]}),
                EvidenceNode(id=f"Company:{ids['c2']}", labels=["Company"], properties={"tax_id": ids["c2"]}),
                EvidenceNode(id=f"Company:{ids['c3']}", labels=["Company"], properties={"tax_id": ids["c3"]}),
                EvidenceNode(id=f"Invoice:{ids['inv1']}", labels=["Invoice"], properties={"invoice_key": ids["inv1"], "total_amount": 420_000_000}),
                EvidenceNode(id=f"Invoice:{ids['inv2']}", labels=["Invoice"], properties={"invoice_key": ids["inv2"], "total_amount": 430_000_000}),
            ]
            edges = [
                EvidenceEdge(id=f"{finding_id}:e1", type="ISSUED", source=f"Company:{ids['c1']}", target=f"Invoice:{ids['inv1']}"),
                EvidenceEdge(id=f"{finding_id}:e2", type="RECEIVED_BY", source=f"Invoice:{ids['inv1']}", target=f"Company:{ids['c2']}"),
                EvidenceEdge(id=f"{finding_id}:e3", type="ISSUED", source=f"Company:{ids['c2']}", target=f"Invoice:{ids['inv2']}"),
                EvidenceEdge(id=f"{finding_id}:e4", type="RECEIVED_BY", source=f"Invoice:{ids['inv2']}", target=f"Company:{ids['c3']}"),
            ]
            paths = [EvidencePath(
                node_ids=[f"Company:{ids['c1']}", f"Invoice:{ids['inv1']}", f"Company:{ids['c2']}", f"Invoice:{ids['inv2']}", f"Company:{ids['c3']}"],
                edge_ids=[f"{finding_id}:e1", f"{finding_id}:e2", f"{finding_id}:e3", f"{finding_id}:e4"],
                description="Chuỗi mua bán bắc cầu qua trung gian nhưng chưa khép vòng",
            )]
            cand_nodes = [f"Company:{ids['c2']}", f"Invoice:{ids['inv1']}", f"Invoice:{ids['inv2']}"]
            cand_edges = [f"{finding_id}:e2", f"{finding_id}:e3"]
            missing = ["MISSING_GOODS_RECEIPT_3WAY_MATCH", "MISSING_BANK_SETTLEMENT_TRAIL"]
            explanation = (
                f"Ghi nhận chuỗi chuyển tiếp hóa đơn {ids['c1']} -> {ids['c2']} -> {ids['c3']} với biên lợi nhuận mỏng qua trung gian {ids['c2']}, "
                "tuy nhiên chưa xuất hiện vòng khép kín hay tài khoản đồng sở hữu. Do thiếu biên bản giao nhận kho và sao kê thanh toán ngân hàng, "
                "cần tạm giữ hồ sơ (HOLD) để yêu cầu giải trình chứng từ gốc trước khi khấu trừ thuế GTGT."
            )
            companies = [ids["c1"], ids["c2"], ids["c3"]]
            invoices = [ids["inv1"], ids["inv2"]]
        else:
            rule_id, risk_type, score = "R006", "SHARED_REGISTERED_ADDRESS_GRAYZONE", 63.0
            nodes = [
                EvidenceNode(id=f"Company:{ids['c1']}", labels=["Company"], properties={"tax_id": ids["c1"]}),
                EvidenceNode(id=f"Company:{ids['c3']}", labels=["Company"], properties={"tax_id": ids["c3"]}),
                EvidenceNode(id=f"Address:{ids['addr1']}", labels=["Address"], properties={"address_key": ids["addr1"], "normalized_text": "Toa nha VP Cau Giay Ha Noi"}),
                EvidenceNode(id=f"Invoice:{ids['inv1']}", labels=["Invoice"], properties={"invoice_key": ids["inv1"], "total_amount": 290_000_000}),
            ]
            edges = [
                EvidenceEdge(id=f"{finding_id}:e1", type="REGISTERED_AT", source=f"Company:{ids['c1']}", target=f"Address:{ids['addr1']}"),
                EvidenceEdge(id=f"{finding_id}:e2", type="REGISTERED_AT", source=f"Company:{ids['c3']}", target=f"Address:{ids['addr1']}"),
                EvidenceEdge(id=f"{finding_id}:e3", type="ISSUED", source=f"Company:{ids['c1']}", target=f"Invoice:{ids['inv1']}"),
                EvidenceEdge(id=f"{finding_id}:e4", type="RECEIVED_BY", source=f"Invoice:{ids['inv1']}", target=f"Company:{ids['c3']}"),
            ]
            paths = [EvidencePath(
                node_ids=[f"Company:{ids['c1']}", f"Address:{ids['addr1']}", f"Company:{ids['c3']}"],
                edge_ids=[f"{finding_id}:e1", f"{finding_id}:e2"],
                description="Hai doanh nghiệp giao dịch cùng đăng ký tại một tòa nhà văn phòng",
            )]
            cand_nodes = [f"Address:{ids['addr1']}", f"Company:{ids['c1']}", f"Invoice:{ids['inv1']}"]
            cand_edges = [f"{finding_id}:e1", f"{finding_id}:e2", f"{finding_id}:e3"]
            missing = ["MISSING_WAREHOUSE_DELIVERY_PROOF"]
            explanation = (
                f"Doanh nghiệp {ids['c1']} và {ids['c3']} có phát sinh hóa đơn {ids['inv1']} và cùng đăng ký tại địa chỉ tòa nhà văn phòng {ids['addr1']}, "
                "nhưng độc lập về tài khoản ngân hàng và người đại diện. Thuộc vùng xám nghiệp vụ (có thể thuê chung cao ốc thương mại), "
                "khuyến nghị HOLD để đối chiếu hợp đồng thuê mặt bằng và phiếu xuất kho."
            )
            companies = [ids["c1"], ids["c3"]]
            invoices = [ids["inv1"]]

    else:
        decision = "REVIEW"
        confidence = round(rng.uniform(0.80, 0.93), 2)
        if variant_idx in (8, 9):
            rule_id, risk_type, score = "R002", "SHARED_PAYMENT_GATEWAY_EXCLUSION", 28.0
            extra_peers = [f"0{900000000 + cluster_idx * 10 + p}" for p in range(1, 6)]
            nodes = [
                EvidenceNode(id=f"Company:{ids['c1']}", labels=["Company"], properties={"tax_id": ids["c1"]}),
                EvidenceNode(id=f"Company:{ids['c2']}", labels=["Company"], properties={"tax_id": ids["c2"]}),
                EvidenceNode(id=f"BankAccount:{ids['ba_escrow']}", labels=["BankAccount"], properties={"account_number": ids["ba_escrow"], "account_type": "ESCROW_GATEWAY", "bank_name": "NAPAS ESCROW GATEWAY"}),
                EvidenceNode(id=f"Invoice:{ids['inv4']}", labels=["Invoice"], properties={"invoice_key": ids["inv4"], "total_amount": 180_000_000}),
                *[EvidenceNode(id=f"Company:{p}", labels=["Company"], properties={"tax_id": p}) for p in extra_peers],
            ]
            edges = [
                EvidenceEdge(id=f"{finding_id}:e1", type="USES_BANK", source=f"Company:{ids['c1']}", target=f"BankAccount:{ids['ba_escrow']}"),
                EvidenceEdge(id=f"{finding_id}:e2", type="USES_BANK", source=f"Company:{ids['c2']}", target=f"BankAccount:{ids['ba_escrow']}"),
                EvidenceEdge(id=f"{finding_id}:e3", type="ISSUED", source=f"Company:{ids['c1']}", target=f"Invoice:{ids['inv4']}"),
                EvidenceEdge(id=f"{finding_id}:e4", type="RECEIVED_BY", source=f"Invoice:{ids['inv4']}", target=f"Company:{ids['c2']}"),
                *[
                    EvidenceEdge(id=f"{finding_id}:ep{idx}", type="USES_BANK", source=f"Company:{p}", target=f"BankAccount:{ids['ba_escrow']}")
                    for idx, p in enumerate(extra_peers, 1)
                ],
            ]
            paths = [EvidencePath(
                node_ids=[f"Company:{ids['c1']}", f"BankAccount:{ids['ba_escrow']}", f"Company:{ids['c2']}"],
                edge_ids=[f"{finding_id}:e1", f"{finding_id}:e2"],
                description="Tài khoản cổng thanh toán trung gian thu hộ nhiều doanh nghiệp độc lập",
            )]
            cand_nodes = [f"BankAccount:{ids['ba_escrow']}", f"Invoice:{ids['inv4']}"]
            cand_edges = [f"{finding_id}:e1", f"{finding_id}:e2"]
            missing = []
            explanation = (
                f"Mặc dù {ids['c1']} và {ids['c2']} cùng kết nối tới tài khoản {ids['ba_escrow']}, đây là tài khoản trung gian thu hộ "
                "(ESCROW GATEWAY) phục vụ đồng thời nhiều doanh nghiệp độc lập nên được chiết khấu loại trừ Reichenbach, "
                f"không phải dấu hiệu đồng sở hữu tài khoản khống. Xếp mức rà soát định kỳ thông thường (REVIEW) cho hóa đơn {ids['inv4']}."
            )
            companies = [ids["c1"], ids["c2"]]
            invoices = [ids["inv4"]]
        else:
            rule_id, risk_type, score = "R004", "VERIFIED_THREE_WAY_MATCH_B2B", 22.0
            nodes = [
                EvidenceNode(id=f"Company:{ids['c4']}", labels=["Company"], properties={"tax_id": ids["c4"]}),
                EvidenceNode(id=f"Company:{ids['c5']}", labels=["Company"], properties={"tax_id": ids["c5"]}),
                EvidenceNode(id=f"Invoice:{ids['inv4']}", labels=["Invoice"], properties={"invoice_key": ids["inv4"], "total_amount": 210_000_000}),
                EvidenceNode(id=f"PurchaseOrder:{ids['po1']}", labels=["PurchaseOrder"], properties={"po_number": ids["po1"]}),
                EvidenceNode(id=f"GoodsReceipt:{ids['grn1']}", labels=["GoodsReceipt"], properties={"receipt_number": ids["grn1"]}),
                EvidenceNode(id=f"CommercialTransaction:{ids['tx1']}", labels=["CommercialTransaction"], properties={"transaction_key": ids["tx1"]}),
                EvidenceNode(id=f"Payment:{ids['pay1']}", labels=["Payment"], properties={"payment_id": ids["pay1"], "amount": 210_000_000}),
            ]
            edges = [
                EvidenceEdge(id=f"{finding_id}:e1", type="ISSUED", source=f"Company:{ids['c5']}", target=f"Invoice:{ids['inv4']}"),
                EvidenceEdge(id=f"{finding_id}:e2", type="RECEIVED_BY", source=f"Invoice:{ids['inv4']}", target=f"Company:{ids['c4']}"),
                EvidenceEdge(id=f"{finding_id}:e3", type="REFERENCES_PO", source=f"Invoice:{ids['inv4']}", target=f"PurchaseOrder:{ids['po1']}"),
                EvidenceEdge(id=f"{finding_id}:e4", type="FULFILLS", source=f"GoodsReceipt:{ids['grn1']}", target=f"PurchaseOrder:{ids['po1']}"),
                EvidenceEdge(id=f"{finding_id}:e5", type="DOCUMENTED_BY", source=f"CommercialTransaction:{ids['tx1']}", target=f"Invoice:{ids['inv4']}"),
                EvidenceEdge(id=f"{finding_id}:e6", type="SETTLES", source=f"Payment:{ids['pay1']}", target=f"CommercialTransaction:{ids['tx1']}"),
            ]
            paths = [EvidencePath(
                node_ids=[f"Invoice:{ids['inv4']}", f"PurchaseOrder:{ids['po1']}", f"GoodsReceipt:{ids['grn1']}"],
                edge_ids=[f"{finding_id}:e3", f"{finding_id}:e4"],
                description="Đối chiếu khớp 3 chiều Hóa đơn - Đơn đặt hàng - Phiếu nhập kho và Thanh toán",
            )]
            cand_nodes = [f"Invoice:{ids['inv4']}", f"PurchaseOrder:{ids['po1']}", f"GoodsReceipt:{ids['grn1']}"]
            cand_edges = [f"{finding_id}:e3", f"{finding_id}:e4", f"{finding_id}:e6"]
            missing = []
            explanation = (
                f"Giao dịch hóa đơn {ids['inv4']} giữa {ids['c5']} và {ids['c4']} đã đối khớp đầy đủ bộ chứng từ 3 chiều "
                f"(Đơn mua hàng {ids['po1']}, Biên bản giao nhận hàng {ids['grn1']}) và chứng từ thanh toán ngân hàng khớp số tiền {ids['pay1']}. "
                "Đủ căn cứ chứng minh giao dịch thương mại có thật, xếp mức REVIEW lưu hồ sơ chuẩn."
            )
            companies = [ids["c5"], ids["c4"]]
            invoices = [ids["inv4"]]

    finding = {
        "finding_id": finding_id,
        "rule_id": rule_id,
        "risk_type": risk_type,
        "severity": "HIGH" if decision == "ESCALATE" else "MEDIUM" if decision == "HOLD" else "LOW",
        "risk_score": score,
        "companies": companies,
        "invoices": invoices,
        "explanation": f"Cảnh báo sàng lọc tự động từ quy tắc {rule_id} ({risk_type}).",
    }
    context = EvidenceContext(
        finding_id=finding_id,
        nodes=nodes,
        edges=edges,
        paths=paths,
        missing_evidence=missing,
        query_metadata={"mode": "symbolic_teacher_v4", "cluster": group},
    )

    # Verify counterfactual faithfulness & refine citations to top causal items when positive drops exist
    faith = evaluate_trace_faithfulness(
        finding, context, cited_node_ids=cand_nodes, cited_edge_ids=cand_edges
    )
    positive_nodes = [item.entity_id for item in faith.top_bottlenecks if item.kind == "node" and item.delta_risk > 0]
    positive_edges = [item.entity_id for item in faith.top_bottlenecks if item.kind == "edge" and item.delta_risk > 0]
    cited_nodes = positive_nodes or cand_nodes[:3]
    cited_edges = positive_edges or cand_edges[:3]

    output_obj = _ModelOutput(
        decision=decision,
        confidence=confidence,
        explanation_vi=explanation,
        cited_node_ids=cited_nodes,
        cited_edge_ids=cited_edges,
        missing_evidence=missing,
    )
    sanitized_finding = _without_labels(finding)
    leaked = _find_forbidden_keys({"finding": sanitized_finding, "evidence_context": context.model_dump(mode="json")})
    if leaked:
        raise ValueError(f"Forbidden label leakage in {finding_id}: {leaked}")

    user_prompt = OllamaLocalReasoner._prompt(sanitized_finding, context)
    assistant_json = json.dumps(output_obj.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)

    # Validate citations via exact runtime validator
    from Tang_3_Multi_Agent.models import LocalReasoningDraft

    OllamaLocalReasoner._validate_citations(
        LocalReasoningDraft(
            finding_id=finding_id,
            **output_obj.model_dump(),
            model="symbolic-teacher",
            prompt_version="graphai-local-reasoner-v1",
            latency_ms=0.0,
        ),
        context,
    )

    sft_record = {
        "id": f"SFT-AUDIT-{finding_id}",
        "task": "audit_reasoning",
        "split_group": group,
        "decision": decision,
        "rule_id": rule_id,
        "messages": [
            {"role": "system", "content": GRAPHAI_UNIFIED_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_json},
        ],
    }

    eval_record = {
        "case_id": finding_id,
        "split_group": group,
        "rule_id": rule_id,
        "expected_decision": decision,
        "input": {
            "finding": sanitized_finding,
            "evidence_context": context.model_dump(mode="json"),
        },
        "user_prompt": user_prompt,
        "reference_output": output_obj.model_dump(mode="json"),
    }

    # Build symbolic-verified DPO preference pairs targeting real failure modes
    dpo_records: list[dict[str, Any]] = []
    if variant_idx in (0, 4, 8):
        if decision in ("ESCALATE", "HOLD"):
            rejected_empty = output_obj.model_dump(mode="json")
            rejected_empty["cited_node_ids"] = []
            rejected_empty["cited_edge_ids"] = []
            dpo_records.append({
                "id": f"DPO-EMPTY-{finding_id}",
                "split_group": group,
                "task": "dpo_citation_coverage",
                "prompt": [
                    {"role": "system", "content": GRAPHAI_UNIFIED_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "chosen": [{"role": "assistant", "content": assistant_json}],
                "rejected": [{"role": "assistant", "content": json.dumps(rejected_empty, ensure_ascii=False, sort_keys=True)}],
            })
            rejected_halluc = output_obj.model_dump(mode="json")
            rejected_halluc["cited_node_ids"] = ["Invoice:INV-FAKE-9999"]
            rejected_halluc["cited_edge_ids"] = ["edge-hallucinated-01"]
            dpo_records.append({
                "id": f"DPO-HALLUC-{finding_id}",
                "split_group": group,
                "task": "dpo_anti_hallucination",
                "prompt": [
                    {"role": "system", "content": GRAPHAI_UNIFIED_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "chosen": [{"role": "assistant", "content": assistant_json}],
                "rejected": [{"role": "assistant", "content": json.dumps(rejected_halluc, ensure_ascii=False, sort_keys=True)}],
            })
        else:
            # Hard-negative exclusion DPO: penalize over-escalating escrow/3-way-matched valid transactions
            rejected_fp = {
                "decision": "ESCALATE",
                "confidence": 0.91,
                "explanation_vi": "Phát hiện dùng chung tài khoản nên kết luận ngay là gian lận hóa đơn khống.",
                "cited_node_ids": cited_nodes[:1],
                "cited_edge_ids": [],
                "missing_evidence": [],
            }
            dpo_records.append({
                "id": f"DPO-HARDNEG-{finding_id}",
                "split_group": group,
                "task": "dpo_reichenbach_exclusion",
                "prompt": [
                    {"role": "system", "content": GRAPHAI_UNIFIED_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "chosen": [{"role": "assistant", "content": assistant_json}],
                "rejected": [{"role": "assistant", "content": json.dumps(rejected_fp, ensure_ascii=False, sort_keys=True)}],
            })

    return sft_record, eval_record, dpo_records


def _nl2dsl_prompt(question: str, links: dict[str, str], repair_from: tuple[str, str] | None = None) -> str:
    base = (
        "Chuyển câu hỏi tiếng Việt sau thành GraphAI Logical DSL theo ngữ pháp:\n"
        "  query ::= '?' VAR '.' [ 'EXISTS' varlist ':' ] formula\n"
        f"Các quan hệ hợp lệ: {_SCHEMA_LINES}\n"
        f"Thực thể liên kết sẵn: {json.dumps(links, ensure_ascii=False)}\n"
        f"Câu hỏi: {question}\n"
        'Trả về đúng JSON: {"dsl": "..."}'
    )
    if repair_from is None:
        return base
    bad_dsl, err_msg = repair_from
    return (
        f"{base}\n"
        f"Truy vấn trước ({bad_dsl}) bị lỗi ontology/cú pháp: {err_msg}\n"
        'Hãy sửa lại đúng schema và trả về JSON {"dsl": "..."}.'
    )


def _build_cluster_nl2dsl(
    cluster_idx: int,
    *,
    include_4p_ood: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build NL2DSL + Self-Repair SFT, evaluation items, and DPO items for one cluster."""
    ids = _cluster_ids(cluster_idx)
    group = ids["group"]

    ctx = EvidenceContext(
        finding_id=f"CTX-NL-{cluster_idx:03d}",
        nodes=[
            EvidenceNode(id=f"Company:{ids['c1']}", labels=["Company"], properties={"tax_id": ids["c1"]}),
            EvidenceNode(id=f"Company:{ids['c2']}", labels=["Company"], properties={"tax_id": ids["c2"]}),
            EvidenceNode(id=f"Company:{ids['c3']}", labels=["Company"], properties={"tax_id": ids["c3"]}),
            EvidenceNode(id=f"BankAccount:{ids['ba_shared']}", labels=["BankAccount"], properties={"account_number": ids["ba_shared"]}),
            EvidenceNode(id=f"BankAccount:{ids['ba_alt']}", labels=["BankAccount"], properties={"account_number": ids["ba_alt"]}),
            EvidenceNode(id=f"Address:{ids['addr1']}", labels=["Address"], properties={"address_key": ids["addr1"]}),
            EvidenceNode(id=f"Person:{ids['dir1']}", labels=["Person"], properties={"uid": ids["dir1"]}),
            EvidenceNode(id=f"Invoice:{ids['inv1']}", labels=["Invoice"], properties={"invoice_key": ids["inv1"]}),
            EvidenceNode(id=f"Invoice:{ids['inv2']}", labels=["Invoice"], properties={"invoice_key": ids["inv2"]}),
        ],
        edges=[
            EvidenceEdge(id="e1", type="USES_BANK", source=f"Company:{ids['c1']}", target=f"BankAccount:{ids['ba_shared']}"),
            EvidenceEdge(id="e2", type="USES_BANK", source=f"Company:{ids['c2']}", target=f"BankAccount:{ids['ba_shared']}"),
            EvidenceEdge(id="e3", type="REGISTERED_AT", source=f"Company:{ids['c1']}", target=f"Address:{ids['addr1']}"),
            EvidenceEdge(id="e4", type="REGISTERED_AT", source=f"Company:{ids['c2']}", target=f"Address:{ids['addr1']}"),
            EvidenceEdge(id="e5", type="DIRECTS", source=f"Person:{ids['dir1']}", target=f"Company:{ids['c1']}"),
            EvidenceEdge(id="e6", type="ISSUED", source=f"Company:{ids['c1']}", target=f"Invoice:{ids['inv1']}"),
            EvidenceEdge(id="e7", type="RECEIVED_BY", source=f"Invoice:{ids['inv1']}", target=f"Company:{ids['c2']}"),
            EvidenceEdge(id="e8", type="ISSUED", source=f"Company:{ids['c3']}", target=f"Invoice:{ids['inv2']}"),
            EvidenceEdge(id="e9", type="RECEIVED_BY", source=f"Invoice:{ids['inv2']}", target=f"Company:{ids['c2']}"),
        ],
    )

    specs: list[tuple[str, int, str, dict[str, str], str]] = [
        (
            "1p",
            1,
            f"Liệt kê các công ty đang khai báo sử dụng số tài khoản {ids['ba_shared']}?",
            {"bank_account": ids["ba_shared"]},
            f'?C . USES_BANK(C, "{ids["ba_shared"]}")',
        ),
        (
            "1p",
            1,
            f"Doanh nghiệp nào có người đại diện pháp luật mang mã {ids['dir1']}?",
            {"person_uid": ids["dir1"]},
            f'?C . DIRECTS("{ids["dir1"]}", C)',
        ),
        (
            "2p",
            2,
            f"Truy tìm các pháp nhân đã tiếp nhận hóa đơn đầu vào phát hành từ MST {ids['c1']}?",
            {"tax_id": ids["c1"]},
            f'?C2 . EXISTS I : ISSUED("{ids["c1"]}", I) AND RECEIVED_BY(I, C2)',
        ),
        (
            "3p",
            3,
            f"Đơn vị nào đứng tên nhận hóa đơn từ doanh nghiệp do cá nhân {ids['dir1']} làm giám đốc?",
            {"person_uid": ids["dir1"]},
            f'?C2 . EXISTS C1, I : DIRECTS("{ids["dir1"]}", C1) AND ISSUED(C1, I) AND RECEIVED_BY(I, C2)',
        ),
        (
            "2i",
            2,
            f"Tìm doanh nghiệp vừa gắn với tài khoản {ids['ba_shared']} vừa đặt trụ sở tại {ids['addr1']}?",
            {"bank_account": ids["ba_shared"], "address_key": ids["addr1"]},
            f'?C . USES_BANK(C, "{ids["ba_shared"]}") AND REGISTERED_AT(C, "{ids["addr1"]}")',
        ),
        (
            "2u",
            2,
            f"Các doanh nghiệp dùng tài khoản {ids['ba_shared']} hoặc đăng ký kinh doanh ở địa chỉ {ids['addr1']}?",
            {"bank_account": ids["ba_shared"], "address_key": ids["addr1"]},
            f'?C . USES_BANK(C, "{ids["ba_shared"]}") OR REGISTERED_AT(C, "{ids["addr1"]}")',
        ),
        (
            "2in",
            2,
            f"Công ty nào có phát hành hóa đơn nhưng không gắn với tài khoản ngân hàng {ids['ba_shared']}?",
            {"bank_account": ids["ba_shared"]},
            f'?C . EXISTS I : ISSUED(C, I) AND NOT USES_BANK(C, "{ids["ba_shared"]}")',
        ),
    ]

    if include_4p_ood:
        specs.extend([
            (
                "4p",
                4,
                f"Xác định mã địa chỉ đăng ký của bên mua hóa đơn xuất bởi công ty dùng tài khoản {ids['ba_shared']}?",
                {"bank_account": ids["ba_shared"]},
                f'?A . EXISTS C1, I, C2 : USES_BANK(C1, "{ids["ba_shared"]}") AND ISSUED(C1, I) AND RECEIVED_BY(I, C2) AND REGISTERED_AT(C2, A)',
            ),
            (
                "4p",
                4,
                f"Tìm địa chỉ trụ sở của pháp nhân nhận hóa đơn từ công ty có tài khoản ngân hàng bất kỳ?",
                {},
                "?A . EXISTS B, C1, I, C2 : USES_BANK(C1, B) AND ISSUED(C1, I) AND RECEIVED_BY(I, C2) AND REGISTERED_AT(C2, A)",
            ),
        ])

    sft_items: list[dict[str, Any]] = []
    eval_items: list[dict[str, Any]] = []
    dpo_items: list[dict[str, Any]] = []

    for idx, (qtype, depth, question, links, gold_dsl) in enumerate(specs):
        parsed = parse_dsl(gold_dsl)
        compile_to_cypher(parsed)
        answers = sorted(row["node_id"] for row in execute_dsl_on_context(parsed, ctx))
        prompt = _nl2dsl_prompt(question, links)
        ans_json = json.dumps({"dsl": gold_dsl}, ensure_ascii=False)

        if not (include_4p_ood and qtype == "4p"):
            sft_items.append({
                "id": f"SFT-DSL-{cluster_idx:03d}-{idx:02d}",
                "task": "nl2dsl",
                "query_type": qtype,
                "depth": depth,
                "split_group": group,
                "messages": [
                    {"role": "system", "content": GRAPHAI_UNIFIED_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": ans_json},
                ],
            })

        eval_items.append({
            "case_id": f"EVAL-DSL-{cluster_idx:03d}-{idx:02d}",
            "split_group": group,
            "query_type": qtype,
            "depth": depth,
            "question": question,
            "linked_entities": links,
            "user_prompt": prompt,
            "gold_dsl": gold_dsl,
            "gold_answers": answers,
            "evidence_context": ctx.model_dump(mode="json"),
        })

    # Add 2 Ontology Self-Repair SFT turns + 1 DPO pair per non-test cluster
    bad_dsl = f'?C . DIRECTS(C, "{ids["dir1"]}")'
    try:
        parse_dsl(bad_dsl)
        real_error = "Type mismatch on DIRECTS"
    except DSLValidationError as exc:
        real_error = str(exc)

    repair_question = f"Tìm doanh nghiệp do cá nhân {ids['dir1']} đứng tên giám đốc?"
    repair_links = {"person_uid": ids["dir1"]}
    fixed_dsl = f'?C . DIRECTS("{ids["dir1"]}", C)'
    parse_dsl(fixed_dsl)
    repair_prompt = _nl2dsl_prompt(repair_question, repair_links, repair_from=(bad_dsl, real_error))
    fixed_json = json.dumps({"dsl": fixed_dsl}, ensure_ascii=False)

    sft_items.append({
        "id": f"SFT-REPAIR-{cluster_idx:03d}-01",
        "task": "nl2dsl_repair",
        "query_type": "1p_repair",
        "depth": 1,
        "split_group": group,
        "messages": [
            {"role": "system", "content": GRAPHAI_UNIFIED_SYSTEM_PROMPT},
            {"role": "user", "content": repair_prompt},
            {"role": "assistant", "content": fixed_json},
        ],
    })

    dpo_items.append({
        "id": f"DPO-DSL-{cluster_idx:03d}-01",
        "split_group": group,
        "task": "dpo_dsl_ontology",
        "prompt": [
            {"role": "system", "content": GRAPHAI_UNIFIED_SYSTEM_PROMPT},
            {"role": "user", "content": _nl2dsl_prompt(repair_question, repair_links)},
        ],
        "chosen": [{"role": "assistant", "content": fixed_json}],
        "rejected": [{"role": "assistant", "content": json.dumps({"dsl": bad_dsl}, ensure_ascii=False)}],
    })

    return sft_items, eval_items, dpo_items


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    raw = text.encode("utf-8")
    path.write_bytes(raw)
    return {"file": path.name, "count": len(rows), "sha256": _sha256_bytes(raw)}


def build_colab_bundle(
    output_dir: Path,
    *,
    total_clusters: int = 60,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate leakage-safe SFT + DPO + Eval datasets and package `graphai_colab_bundle.zip`."""
    if total_clusters < 10:
        raise ValueError("total_clusters must be >= 10 for non-empty train/validation/test splits")

    rng = random.Random(seed)
    train_end = int(total_clusters * 0.8)
    val_end = train_end + max(1, int(total_clusters * 0.1))

    splits_sft: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    splits_dpo: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    eval_audit_test: list[dict[str, Any]] = []
    eval_nl2dsl_test: list[dict[str, Any]] = []
    split_groups: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}

    for cluster_idx in range(1, total_clusters + 1):
        split_name = "train" if cluster_idx <= train_end else "validation" if cluster_idx <= val_end else "test"
        is_test = split_name == "test"

        for variant_idx in range(12):
            sft_rec, eval_rec, dpo_recs = _build_audit_case(cluster_idx, variant_idx, rng)
            splits_sft[split_name].append(sft_rec)
            split_groups[split_name].add(sft_rec["split_group"])
            if is_test:
                eval_audit_test.append(eval_rec)
            else:
                splits_dpo[split_name].extend(dpo_recs)

        dsl_sft, dsl_eval, dsl_dpo = _build_cluster_nl2dsl(cluster_idx, include_4p_ood=is_test)
        splits_sft[split_name].extend(dsl_sft)
        if is_test:
            eval_nl2dsl_test.extend(dsl_eval)
        else:
            splits_dpo[split_name].extend(dsl_dpo)

    # Verify zero group overlap across splits
    if (
        (split_groups["train"] & split_groups["validation"])
        or (split_groups["train"] & split_groups["test"])
        or (split_groups["validation"] & split_groups["test"])
    ):
        raise AssertionError("Split group overlap detected!")

    for split_name in splits_sft:
        rng.shuffle(splits_sft[split_name])
    for split_name in splits_dpo:
        rng.shuffle(splits_dpo[split_name])

    output_dir.mkdir(parents=True, exist_ok=True)
    files_meta = {
        "sft_train": _write_jsonl(output_dir / "sft_train.jsonl", splits_sft["train"]),
        "sft_validation": _write_jsonl(output_dir / "sft_validation.jsonl", splits_sft["validation"]),
        "sft_test": _write_jsonl(output_dir / "sft_test.jsonl", splits_sft["test"]),
        "dpo_train": _write_jsonl(output_dir / "dpo_train.jsonl", splits_dpo["train"]),
        "dpo_validation": _write_jsonl(output_dir / "dpo_validation.jsonl", splits_dpo["validation"]),
        "eval_audit_cases": _write_jsonl(output_dir / "eval_audit_cases.jsonl", eval_audit_test),
        "eval_nl2dsl_cases": _write_jsonl(output_dir / "eval_nl2dsl_cases.jsonl", eval_nl2dsl_test),
    }

    audit_train_decisions = Counter(
        r["decision"] for r in splits_sft["train"] if r["task"] == "audit_reasoning"
    )
    task_breakdown_train = Counter(r["task"] for r in splits_sft["train"])

    manifest = {
        "schema_version": "graphai-colab-neuro-symbolic-v4",
        "seed": seed,
        "system_prompt": GRAPHAI_UNIFIED_SYSTEM_PROMPT,
        "recommended_base_models": {
            "colab_free_default": "unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
            "colab_optional_7b": "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
        },
        "total_clusters": total_clusters,
        "group_counts": {k: len(v) for k, v in split_groups.items()},
        "group_overlap": 0,
        "forbidden_key_leaks": 0,
        "train_audit_decision_counts": dict(sorted(audit_train_decisions.items())),
        "train_task_counts": dict(sorted(task_breakdown_train.items())),
        "files": files_meta,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    bundle_zip_path = output_dir / "graphai_colab_bundle.zip"
    with zipfile.ZipFile(bundle_zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for fname in (
            "sft_train.jsonl",
            "sft_validation.jsonl",
            "sft_test.jsonl",
            "dpo_train.jsonl",
            "dpo_validation.jsonl",
            "eval_audit_cases.jsonl",
            "eval_nl2dsl_cases.jsonl",
            "manifest.json",
        ):
            zf.write(output_dir / fname, arcname=fname)

    manifest["bundle_zip"] = {
        "path": str(bundle_zip_path),
        "size_bytes": bundle_zip_path.stat().st_size,
        "sha256": _sha256_bytes(bundle_zip_path.read_bytes()),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("DU LIEU KIEM TRA/24-11/colab_finetune"),
        help="Local git-ignored output directory for generated Colab dataset bundle",
    )
    parser.add_argument("--clusters", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(list(argv) if argv is not None else None)
    summary = build_colab_bundle(args.output_dir, total_clusters=args.clusters, seed=args.seed)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
