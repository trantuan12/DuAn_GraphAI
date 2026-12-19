"""Universal zero-leakage graph & financial feature extraction for Company and Invoice risk scoring.

Computes structural, relational, flow, three-way matching, centrality, cycle, and
1-hop/2-hop neighborhood features strictly from observable EvidenceContext topology
and clean transaction attributes. All target-label and registry-outcome attributes
are stripped before feature computation to guarantee zero label leakage.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

import numpy as np

from .models import EvidenceContext

NODE_LABELS: tuple[str, ...] = (
    "Company",
    "Invoice",
    "BankAccount",
    "Address",
    "Person",
    "CommercialTransaction",
    "Payment",
    "PaymentAllocation",
    "BusinessEvent",
    "PurchaseOrder",
    "GoodsReceipt",
    "Sector",
    "Other",
)
LABEL_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(NODE_LABELS)}

# Forbidden keys stripped prior to any feature extraction (prevents ground-truth leakage).
FORBIDDEN_FEATURE_KEYS: frozenset[str] = frozenset(
    {
        "risk_label",
        "ground_truth",
        "fraud_label",
        "cheat_type",
        "status",
        "struck_off_date",
        "inactivation_date",
        "dorm_date",
        "sanctioned",
    }
)

TRACKED_RELATIONS: tuple[str, ...] = (
    "ISSUED",
    "RECEIVED_BY",
    "USES_BANK",
    "REGISTERED_AT",
    "DIRECTS",
    "SETTLES",
    "REFERENCES_PO",
    "FULFILLS",
    "OPERATES_IN",
)
_TRACKED_REL_SET: frozenset[str] = frozenset(TRACKED_RELATIONS)

ESCROW_NAME_TOKENS: tuple[str, ...] = (
    "ESCROW",
    "GATEWAY",
    "KHO BAC",
    "CONG THANH TOAN",
    "TREASURY",
    "HMRC",
    "CLEARING",
)


def _strip_forbidden_props(raw_props: dict[str, Any] | None) -> dict[str, Any]:
    if not raw_props:
        return {}
    return {
        k: v
        for k, v in raw_props.items()
        if str(k).lower() not in FORBIDDEN_FEATURE_KEYS
    }


def _primary_label_idx(labels: list[str] | tuple[str, ...]) -> int:
    for lbl in labels:
        if lbl in LABEL_TO_IDX:
            return LABEL_TO_IDX[lbl]
    return LABEL_TO_IDX["Other"]


def _parse_positive_amount(props: dict[str, Any]) -> float:
    for key in ("total_amount", "amount", "allocated_amount", "value", "net_amount"):
        val = props.get(key)
        if val is not None:
            try:
                num = float(val)
                if math.isfinite(num) and num > 0.0:
                    return num
            except (TypeError, ValueError):
                continue
    return 0.0


def _build_feature_names() -> tuple[str, ...]:
    names: list[str] = []
    # 1. Node label one-hot (13)
    for lbl in NODE_LABELS:
        names.append(f"lbl_{lbl}")
    # 2. Per-relation directed degrees: out & in (20) + aggregate degree stats (4)
    for rel in TRACKED_RELATIONS + ("OTHER_REL",):
        names.append(f"deg_out_{rel}")
        names.append(f"deg_in_{rel}")
    names.extend(["in_deg_log", "out_deg_log", "tot_deg_log", "in_out_ratio"])
    # 3. Shared-hub fanout & co-company structure (10)
    names.extend(
        [
            "bank_shared_max_fanout",
            "bank_shared_sum_fanout",
            "addr_shared_max_fanout",
            "person_shared_max_fanout",
            "sector_shared_fanout",
            "distinct_shared_hub_types",
            "total_shared_hub_count_log",
            "has_shared_hub",
            "co_company_2hop_count_log",
            "co_company_2hop_ratio",
        ]
    )
    # 4. Three-way matching, document backing & identity structural presence (9)
    names.extend(
        [
            "po_coverage_ratio",
            "grn_coverage_ratio",
            "settle_coverage_ratio",
            "unbacked_invoice_count_log",
            "unbacked_volume_ratio",
            "has_address",
            "has_bank",
            "has_director",
            "is_escrow_gateway",
        ]
    )
    # 5. Financial flow & invoice distribution stats (11)
    names.extend(
        [
            "flow_in_log",
            "flow_out_log",
            "flow_total_log",
            "flow_asymmetry_abs",
            "flow_net_ratio",
            "pass_through_ratio",
            "amt_mean_log",
            "amt_max_log",
            "amt_cv",
            "round_amt_ratio",
            "counterparty_hhi",
        ]
    )
    # 6. Subgraph topology, centrality & trade cycles (15)
    names.extend(
        [
            "pagerank_norm",
            "pagerank_pct",
            "hits_hub",
            "hits_auth",
            "local_clustering",
            "unique_buyers_log",
            "unique_sellers_log",
            "trade_reciprocity_ratio",
            "in_2cycle",
            "in_3or4_cycle",
            "deg_zscore",
            "deg_percentile",
            "flow_zscore",
            "subgraph_nodes_log",
            "subgraph_density",
        ]
    )
    # 7. 1-hop & 2-hop neighborhood aggregations (24)
    agg_base = ("tot_deg_log", "in_out_ratio", "flow_total_log", "pagerank_norm", "bank_shared_max_fanout")
    for b in agg_base:
        names.append(f"nbr1_mean_{b}")
    for b in agg_base:
        names.append(f"nbr1_max_{b}")
    names.extend(["nbr1_std_tot_deg_log", "nbr1_std_flow_total_log"])
    names.extend(
        [
            "up_mean_out_deg_log",
            "up_mean_in_deg_log",
            "up_mean_flow_log",
            "up_mean_po_coverage",
            "up_mean_has_address",
            "down_mean_in_deg_log",
            "down_mean_out_deg_log",
            "down_mean_flow_log",
            "peer2_mean_tot_deg_log",
            "peer2_mean_shared_hub_count_log",
            "peer2_mean_po_coverage",
            "peer2_mean_has_address",
        ]
    )
    return tuple(names)


FEATURE_NAMES: tuple[str, ...] = _build_feature_names()
NUM_RISK_FEATURES: int = len(FEATURE_NAMES)
_FEAT_IDX: dict[str, int] = {name: i for i, name in enumerate(FEATURE_NAMES)}

FEATURE_LABELS_VI: dict[str, str] = {
    "deg_out_ISSUED": "Số hóa đơn/chứng từ phát hành (ISSUED out)",
    "deg_in_RECEIVED_BY": "Số hóa đơn đầu vào nhận được (RECEIVED_BY in)",
    "deg_out_USES_BANK": "Số tài khoản ngân hàng/trung gian liên kết",
    "deg_out_REGISTERED_AT": "Số địa chỉ đăng ký (REGISTERED_AT)",
    "deg_out_DIRECTS": "Quan hệ điều hành/giám đốc (DIRECTS out)",
    "deg_in_DIRECTS": "Số giám đốc/cổ đông điều hành (DIRECTS in)",
    "deg_out_REFERENCES_PO": "Số liên kết Đơn đặt hàng (PO)",
    "deg_in_FULFILLS": "Số liên kết Phiếu nhập kho (GRN)",
    "deg_out_OPERATES_IN": "Số nhóm ngành/lĩnh vực hoạt động",
    "in_deg_log": "Mật độ liên kết đầu vào (log in-degree)",
    "out_deg_log": "Mật độ liên kết đầu ra (log out-degree)",
    "tot_deg_log": "Tổng bậc liên kết thực thể (log degree)",
    "in_out_ratio": "Tỷ lệ đầu vào trên tổng liên kết",
    "bank_shared_max_fanout": "Mức độ dùng chung tài khoản NH/trung gian tối đa",
    "bank_shared_sum_fanout": "Tổng DN liên kết qua tài khoản NH/trung gian",
    "addr_shared_max_fanout": "Mức độ dùng chung địa chỉ đăng ký tối đa",
    "person_shared_max_fanout": "Mức độ dùng chung giám đốc/người đại diện",
    "sector_shared_fanout": "Số DN cùng ngành/khu vực pháp lý trong cụm",
    "distinct_shared_hub_types": "Số loại định danh dùng chung (TK/ĐC/GĐ)",
    "total_shared_hub_count_log": "Tổng số đầu mối định danh dùng chung",
    "has_shared_hub": "Có dấu hiệu dùng chung định danh (>=2 DN)",
    "co_company_2hop_count_log": "Số DN liên kết chéo 2 bước",
    "co_company_2hop_ratio": "Tỷ lệ DN liên kết chéo trong cụm",
    "po_coverage_ratio": "Tỷ lệ hóa đơn có Đơn đặt hàng (PO)",
    "grn_coverage_ratio": "Tỷ lệ hóa đơn khớp Phiếu nhập kho (GRN)",
    "settle_coverage_ratio": "Tỷ lệ chứng từ có đối soát thanh toán",
    "unbacked_invoice_count_log": "Số lượng hóa đơn thiếu PO đối chiếu",
    "unbacked_volume_ratio": "Tỷ lệ giá trị hóa đơn không có PO",
    "has_address": "Có thông tin địa chỉ đăng ký hợp lệ",
    "has_bank": "Có tài khoản ngân hàng/trung gian gắn kèm",
    "has_director": "Có người đại diện/giám đốc quản lý",
    "is_escrow_gateway": "Là cổng thanh toán/kho bạc trung gian hợp lệ",
    "flow_in_log": "Tổng giá trị dòng tiền/hóa đơn đầu vào (log)",
    "flow_out_log": "Tổng giá trị dòng tiền/hóa đơn đầu ra (log)",
    "flow_total_log": "Tổng quy mô giá trị giao dịch (log)",
    "flow_asymmetry_abs": "Độ chênh lệch bất đối xứng dòng tiền vào/ra",
    "flow_net_ratio": "Tỷ lệ dòng tiền ròng (xuất - nhập)",
    "pass_through_ratio": "Tỷ lệ tiền chuyển tiếp tức thời (in ≈ out)",
    "amt_mean_log": "Giá trị hóa đơn/giao dịch trung bình (log)",
    "amt_max_log": "Giá trị hóa đơn/giao dịch lớn nhất (log)",
    "amt_cv": "Hệ số biến thiên giá trị hóa đơn",
    "round_amt_ratio": "Tỷ lệ giao dịch số tiền tròn nghìn/triệu",
    "counterparty_hhi": "Mức độ tập trung đối tác giao dịch (HHI)",
    "pagerank_norm": "Độ trung tâm PageRank chuẩn hóa trong cụm",
    "pagerank_pct": "Phân vị PageRank trong đồ thị con",
    "hits_hub": "Điểm trung tâm phát luồng (HITS Hub)",
    "hits_auth": "Điểm trung tâm nhận luồng (HITS Authority)",
    "local_clustering": "Hệ số phân cụm tam giác cục bộ",
    "unique_buyers_log": "Số bên mua duy nhất (log)",
    "unique_sellers_log": "Số bên bán duy nhất (log)",
    "trade_reciprocity_ratio": "Tỷ lệ giao dịch hai chiều mua-bán lại nhau",
    "in_2cycle": "Tham gia chu kỳ giao dịch 2 bước (A ↔ B)",
    "in_3or4_cycle": "Tham gia vòng xoay giao dịch 3–4 bước",
    "deg_zscore": "Độ lệch chuẩn bậc kết nối so với cụm",
    "deg_percentile": "Phân vị bậc kết nối trong cụm",
    "flow_zscore": "Độ lệch chuẩn dòng tiền so với cụm",
    "subgraph_nodes_log": "Quy mô đồ thị con bằng chứng (log V)",
    "subgraph_density": "Mật độ cạnh đồ thị con",
    "nbr1_mean_tot_deg_log": "Bậc kết nối TB của các nút lân cận 1-hop",
    "nbr1_max_tot_deg_log": "Bậc kết nối cực đại của lân cận 1-hop",
    "nbr1_mean_flow_total_log": "Quy mô dòng tiền TB lân cận 1-hop",
    "nbr1_mean_bank_shared_max_fanout": "Mức dùng chung TK trung bình lân cận 1-hop",
    "up_mean_po_coverage": "Tỷ lệ phủ PO trung bình ở bên bán/nguồn cung",
    "up_mean_has_address": "Tỷ lệ có địa chỉ của các bên nguồn cung",
    "up_mean_out_deg_log": "Bậc xuất TB của các bên thượng nguồn",
    "down_mean_in_deg_log": "Bậc nhận TB của các bên hạ nguồn",
    "peer2_mean_po_coverage": "Tỷ lệ phủ PO của các DN cùng cụm 2-hop",
    "peer2_mean_shared_hub_count_log": "Mật độ đầu mối chung của DN 2-hop",
}


def feature_label_vi(feat_name: str) -> str:
    """Return human-readable Vietnamese label for any tabular risk feature."""
    if feat_name in FEATURE_LABELS_VI:
        return FEATURE_LABELS_VI[feat_name]
    if feat_name.startswith("lbl_"):
        return f"Loại thực thể: {feat_name[4:]}"
    return feat_name


def _fast_pagerank(v_cnt: int, adj_out: list[list[int]], iters: int = 15, alpha: float = 0.85) -> np.ndarray:
    if v_cnt == 0:
        return np.zeros((0,), dtype=np.float32)
    rank = np.full((v_cnt,), 1.0 / v_cnt, dtype=np.float64)
    out_deg = np.array([len(nbrs) for nbrs in adj_out], dtype=np.float64)
    base = (1.0 - alpha) / v_cnt
    edges_u: list[int] = []
    edges_v: list[int] = []
    for u, nbrs in enumerate(adj_out):
        for v in nbrs:
            edges_u.append(u)
            edges_v.append(v)
    if not edges_u:
        return rank.astype(np.float32)
    eu = np.asarray(edges_u, dtype=np.int64)
    ev = np.asarray(edges_v, dtype=np.int64)
    inv_d = 1.0 / np.maximum(out_deg[eu], 1.0)
    dangling = out_deg == 0.0
    for _ in range(iters):
        dangling_mass = alpha * (rank[dangling].sum() / v_cnt)
        nxt = np.full((v_cnt,), base + dangling_mass, dtype=np.float64)
        np.add.at(nxt, ev, alpha * rank[eu] * inv_d)
        rank = nxt
    return rank.astype(np.float32)


def _fast_hits(v_cnt: int, adj_out: list[list[int]], iters: int = 10) -> tuple[np.ndarray, np.ndarray]:
    if v_cnt == 0:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    hub = np.full((v_cnt,), 1.0, dtype=np.float64)
    auth = np.full((v_cnt,), 1.0, dtype=np.float64)
    edges_u: list[int] = []
    edges_v: list[int] = []
    for u, nbrs in enumerate(adj_out):
        for v in nbrs:
            edges_u.append(u)
            edges_v.append(v)
    if not edges_u:
        return np.zeros((v_cnt,), dtype=np.float32), np.zeros((v_cnt,), dtype=np.float32)
    eu = np.asarray(edges_u, dtype=np.int64)
    ev = np.asarray(edges_v, dtype=np.int64)
    for _ in range(iters):
        new_auth = np.zeros((v_cnt,), dtype=np.float64)
        np.add.at(new_auth, ev, hub[eu])
        max_a = float(new_auth.max())
        if max_a > 0.0:
            auth = new_auth / max_a
        new_hub = np.zeros((v_cnt,), dtype=np.float64)
        np.add.at(new_hub, eu, auth[ev])
        max_h = float(new_hub.max())
        if max_h > 0.0:
            hub = new_hub / max_h
    return hub.astype(np.float32), auth.astype(np.float32)


def _rank_percentiles(vals: np.ndarray) -> np.ndarray:
    n = len(vals)
    if n <= 1:
        return np.zeros((n,), dtype=np.float32)
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty((n,), dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    # Average ties
    sorted_v = vals[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(float(sorted_v[j]) - float(sorted_v[i])) <= 1e-12:
            j += 1
        if j - i > 1:
            avg_r = 0.5 * (i + j - 1)
            ranks[order[i:j]] = avg_r
        i = j
    return (ranks / float(n - 1)).astype(np.float32)


def extract_subgraph_node_features(
    context: EvidenceContext,
    finding: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute universal zero-leakage (V, NUM_RISK_FEATURES) float32 features and metadata."""
    del finding  # Deliberately unused so risk features depend strictly on EvidenceContext
    node_ids = [n.id for n in context.nodes]
    v_cnt = len(node_ids)
    if v_cnt == 0:
        empty = np.zeros((0, NUM_RISK_FEATURES), dtype=np.float32)
        return empty, {
            "node_ids": [],
            "node_labels": [],
            "escrow_discounts": np.zeros((0,), dtype=np.float32),
            "company_indices": [],
            "invoice_indices": [],
            "safe_node_props": [],
        }

    node_id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    node_labels = [_primary_label_idx(n.labels) for n in context.nodes]
    safe_props = [_strip_forbidden_props(n.properties) for n in context.nodes]

    company_lbl = LABEL_TO_IDX["Company"]
    invoice_lbl = LABEL_TO_IDX["Invoice"]
    bank_lbl = LABEL_TO_IDX["BankAccount"]
    addr_lbl = LABEL_TO_IDX["Address"]
    person_lbl = LABEL_TO_IDX["Person"]
    po_lbl = LABEL_TO_IDX["PurchaseOrder"]
    grn_lbl = LABEL_TO_IDX["GoodsReceipt"]
    sector_lbl = LABEL_TO_IDX["Sector"]

    company_indices = [i for i, l in enumerate(node_labels) if l == company_lbl]
    invoice_indices = [i for i, l in enumerate(node_labels) if l == invoice_lbl]

    rel_out_counts = {r: np.zeros((v_cnt,), dtype=np.float32) for r in TRACKED_RELATIONS + ("OTHER_REL",)}
    rel_in_counts = {r: np.zeros((v_cnt,), dtype=np.float32) for r in TRACKED_RELATIONS + ("OTHER_REL",)}
    in_deg = [0] * v_cnt
    out_deg = [0] * v_cnt
    flow_in = [0.0] * v_cnt
    flow_out = [0.0] * v_cnt
    node_amts: list[list[float]] = [[] for _ in range(v_cnt)]

    adj_dir: list[list[int]] = [[] for _ in range(v_cnt)]
    adj_undir: list[set[int]] = [set() for _ in range(v_cnt)]
    unique_undir_edges: set[tuple[int, int]] = set()

    # Specific structural mappings
    bank_companies: dict[int, set[int]] = defaultdict(set)
    addr_companies: dict[int, set[int]] = defaultdict(set)
    person_companies: dict[int, set[int]] = defaultdict(set)
    sector_companies: dict[int, set[int]] = defaultdict(set)
    comp_banks: dict[int, set[int]] = defaultdict(set)
    comp_addrs: dict[int, set[int]] = defaultdict(set)
    comp_persons: dict[int, set[int]] = defaultdict(set)
    comp_sectors: dict[int, set[int]] = defaultdict(set)

    # Invoice / three-way / trade adjacency
    comp_issued_invoices: dict[int, list[int]] = defaultdict(list)
    inv_issuer: dict[int, list[int]] = defaultdict(list)
    inv_receivers: dict[int, list[int]] = defaultdict(list)
    inv_pos: dict[int, set[int]] = defaultdict(set)
    inv_settled: set[int] = set()
    po_has_grn: set[int] = set()
    inv_amounts: dict[int, float] = {}

    for i in invoice_indices:
        iamt = _parse_positive_amount(safe_props[i])
        if iamt > 0.0:
            inv_amounts[i] = iamt

    trade_buyers: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    trade_sellers: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))

    for edge in context.edges:
        u = node_id_to_idx.get(edge.source)
        v = node_id_to_idx.get(edge.target)
        if u is None or v is None:
            continue
        rel = str(edge.type or "OTHER_REL").upper()
        rel_key = rel if rel in _TRACKED_REL_SET else "OTHER_REL"
        eprops = _strip_forbidden_props(edge.properties)

        rel_out_counts[rel_key][u] += 1.0
        rel_in_counts[rel_key][v] += 1.0
        out_deg[u] += 1
        in_deg[v] += 1
        adj_dir[u].append(v)
        if u != v:
            adj_undir[u].add(v)
            adj_undir[v].add(u)
            unique_undir_edges.add((min(u, v), max(u, v)))

        amt = _parse_positive_amount(eprops)
        if amt <= 0.0:
            amt = max(
                _parse_positive_amount(safe_props[u]),
                _parse_positive_amount(safe_props[v]),
                0.0,
            )
        if amt > 0.0:
            node_amts[u].append(amt)
            node_amts[v].append(amt)
        eff_flow = amt if amt > 0.0 else 1.0
        flow_out[u] += eff_flow
        flow_in[v] += eff_flow

        ul, vl = node_labels[u], node_labels[v]
        if rel == "ISSUED" and ul == company_lbl and vl == invoice_lbl:
            comp_issued_invoices[u].append(v)
            inv_issuer[v].append(u)
            if v not in inv_amounts and amt > 0.0:
                inv_amounts[v] = amt
        elif rel == "RECEIVED_BY" and ul == invoice_lbl and vl == company_lbl:
            inv_receivers[u].append(v)
            if u not in inv_amounts and amt > 0.0:
                inv_amounts[u] = amt
        elif rel == "REFERENCES_PO":
            if ul == invoice_lbl and vl == po_lbl:
                inv_pos[u].add(v)
            elif ul == company_lbl and vl == po_lbl:
                inv_pos[u].add(v)
        elif rel == "FULFILLS":
            if ul == grn_lbl and vl == po_lbl:
                po_has_grn.add(v)
            elif ul == po_lbl and vl == grn_lbl:
                po_has_grn.add(u)
        elif rel in {"SETTLES", "DOCUMENTED_BY"}:
            if ul == invoice_lbl:
                inv_settled.add(u)
            if vl == invoice_lbl:
                inv_settled.add(v)
        elif rel == "USES_BANK":
            if ul == company_lbl and vl == bank_lbl:
                bank_companies[v].add(u)
                comp_banks[u].add(v)
            elif vl == company_lbl and ul == bank_lbl:
                bank_companies[u].add(v)
                comp_banks[v].add(u)
        elif rel == "REGISTERED_AT":
            if ul == company_lbl and vl == addr_lbl:
                addr_companies[v].add(u)
                comp_addrs[u].add(v)
            elif vl == company_lbl and ul == addr_lbl:
                addr_companies[u].add(v)
                comp_addrs[v].add(u)
        elif rel == "DIRECTS":
            if ul == person_lbl and vl == company_lbl:
                person_companies[u].add(v)
                comp_persons[v].add(u)
            elif vl == person_lbl and ul == company_lbl:
                person_companies[v].add(u)
                comp_persons[u].add(v)
        elif rel == "OPERATES_IN":
            if ul == company_lbl and vl == sector_lbl:
                sector_companies[v].add(u)
                comp_sectors[u].add(v)
            elif vl == company_lbl and ul == sector_lbl:
                sector_companies[u].add(v)
                comp_sectors[v].add(u)
        elif rel in {"SETTLES", "TRADES_WITH", "TRANSACTS"} and ul == company_lbl and vl == company_lbl and u != v:
            trade_buyers[u][v] += eff_flow
            trade_sellers[v][u] += eff_flow

    # Build projected Company -> Company trade graph through invoices
    for inv_i, issuers in inv_issuer.items():
        receivers = inv_receivers.get(inv_i, ())
        iamt = inv_amounts.get(inv_i, 1.0)
        for s_i in issuers:
            for b_i in receivers:
                if s_i != b_i:
                    trade_buyers[s_i][b_i] += iamt
                    trade_sellers[b_i][s_i] += iamt

    # Token-verified escrow / treasury / clearing gateway discount (no false blanket discounts!)
    escrow_hub_disc: dict[int, float] = {}
    for hub_idx, comps in bank_companies.items():
        bname = str(safe_props[hub_idx].get("bank_name") or safe_props[hub_idx].get("name") or "").upper()
        if any(tok in bname for tok in ESCROW_NAME_TOKENS) and len(comps) >= 5:
            escrow_hub_disc[hub_idx] = 0.40 if len(comps) >= 8 else 0.25

    escrow_discounts = np.zeros((v_cnt,), dtype=np.float32)
    is_escrow_flag = np.zeros((v_cnt,), dtype=np.float32)
    for i in range(v_cnt):
        disc = escrow_hub_disc.get(i, 0.0)
        cname = str(safe_props[i].get("name") or safe_props[i].get("bank_name") or "").upper()
        tot_d = in_deg[i] + out_deg[i]
        if tot_d >= 5 and any(tok in cname for tok in ESCROW_NAME_TOKENS):
            disc = max(disc, 0.35 if tot_d < 8 else 0.40)
        if node_labels[i] == company_lbl:
            for b_idx in comp_banks.get(i, ()):
                disc = max(disc, escrow_hub_disc.get(b_idx, 0.0))
        escrow_discounts[i] = min(0.45, disc)
        is_escrow_flag[i] = 1.0 if disc >= 0.20 else 0.0

    # Per-node PO/GRN/Settle backing ratios
    inv_has_po = {i: (1.0 if inv_pos.get(i) else 0.0) for i in invoice_indices}
    inv_has_grn = {
        i: (1.0 if any(po_i in po_has_grn for po_i in inv_pos.get(i, ())) else 0.0)
        for i in invoice_indices
    }
    inv_has_settle = {i: (1.0 if i in inv_settled else 0.0) for i in invoice_indices}

    po_cov = np.zeros((v_cnt,), dtype=np.float32)
    grn_cov = np.zeros((v_cnt,), dtype=np.float32)
    settle_cov = np.zeros((v_cnt,), dtype=np.float32)
    unbacked_inv_log = np.zeros((v_cnt,), dtype=np.float32)
    unbacked_vol_ratio = np.zeros((v_cnt,), dtype=np.float32)

    for inv_i in invoice_indices:
        po_cov[inv_i] = inv_has_po[inv_i]
        grn_cov[inv_i] = inv_has_grn[inv_i]
        settle_cov[inv_i] = inv_has_settle[inv_i]
        unbacked = 1.0 - inv_has_po[inv_i]
        unbacked_inv_log[inv_i] = unbacked
        unbacked_vol_ratio[inv_i] = unbacked

    for c_i in company_indices:
        invs = comp_issued_invoices.get(c_i)
        if not invs:
            continue
        n_inv = float(len(invs))
        po_cnt = sum(inv_has_po.get(inv_i, 0.0) for inv_i in invs)
        grn_cnt = sum(inv_has_grn.get(inv_i, 0.0) for inv_i in invs)
        stl_cnt = sum(inv_has_settle.get(inv_i, 0.0) for inv_i in invs)
        unbacked_cnt = n_inv - po_cnt
        tot_v = sum(inv_amounts.get(inv_i, 1.0) for inv_i in invs)
        unb_v = sum(inv_amounts.get(inv_i, 1.0) for inv_i in invs if inv_has_po.get(inv_i, 0.0) < 0.5)
        po_cov[c_i] = po_cnt / n_inv
        grn_cov[c_i] = grn_cnt / n_inv
        settle_cov[c_i] = stl_cnt / n_inv
        unbacked_inv_log[c_i] = math.log1p(max(0.0, unbacked_cnt))
        unbacked_vol_ratio[c_i] = unb_v / max(1e-6, tot_v)

    # Centrality & subgraph rank stats
    pagerank = _fast_pagerank(v_cnt, adj_dir, iters=15)
    pr_max = float(pagerank.max()) if v_cnt > 0 else 1.0
    pagerank_norm = (pagerank / max(pr_max, 1e-12)).astype(np.float32)
    pagerank_pct = _rank_percentiles(pagerank)
    hits_hub, hits_auth = _fast_hits(v_cnt, adj_dir, iters=10)

    # Trade cycles on company trade graph
    trade_adj_set: dict[int, set[int]] = {
        u: set(buyers.keys()) for u, buyers in trade_buyers.items() if buyers
    }
    in_2cycle = np.zeros((v_cnt,), dtype=np.float32)
    in_3or4_cycle = np.zeros((v_cnt,), dtype=np.float32)
    for u, bset in trade_adj_set.items():
        if any(u in trade_adj_set.get(v, ()) for v in bset):
            in_2cycle[u] = 1.0
        found_34 = False
        for v1 in bset:
            for v2 in trade_adj_set.get(v1, ()):
                if v2 == u:
                    continue
                if u in trade_adj_set.get(v2, ()):
                    found_34 = True
                    break
                for v3 in trade_adj_set.get(v2, ()):
                    if v3 != u and v3 != v1 and u in trade_adj_set.get(v3, ()):
                        found_34 = True
                        break
                if found_34:
                    break
            if found_34:
                break
        if found_34:
            in_3or4_cycle[u] = 1.0

    # Shared co-company neighborhoods (2-hop via shared Bank/Address/Person/Trade)
    co_companies: list[set[int]] = [set() for _ in range(v_cnt)]
    num_comps = max(1, len(company_indices) - 1)
    for c_i in company_indices:
        peers = co_companies[c_i]
        for b_i in comp_banks.get(c_i, ()):
            peers.update(bank_companies.get(b_i, ()))
        for a_i in comp_addrs.get(c_i, ()):
            peers.update(addr_companies.get(a_i, ()))
        for p_i in comp_persons.get(c_i, ()):
            peers.update(person_companies.get(p_i, ()))
        peers.update(trade_buyers.get(c_i, {}).keys())
        peers.update(trade_sellers.get(c_i, {}).keys())
        peers.discard(c_i)

    X = np.zeros((v_cnt, NUM_RISK_FEATURES), dtype=np.float32)

    # Populate sections 1..6
    tot_deg_arr = np.array([in_deg[i] + out_deg[i] for i in range(v_cnt)], dtype=np.float32)
    flow_tot_log_arr = np.array([math.log1p(flow_in[i] + flow_out[i]) for i in range(v_cnt)], dtype=np.float32)
    deg_mean = float(tot_deg_arr.mean())
    deg_std = max(1e-6, float(tot_deg_arr.std()))
    deg_pct = _rank_percentiles(tot_deg_arr)
    flow_mean = float(flow_tot_log_arr.mean())
    flow_std = max(1e-6, float(flow_tot_log_arr.std()))
    subgraph_nodes_log = math.log1p(v_cnt)
    subgraph_density = (2.0 * len(unique_undir_edges)) / max(1, v_cnt * (v_cnt - 1))

    for i in range(v_cnt):
        lbl_i = node_labels[i]
        X[i, _FEAT_IDX[f"lbl_{NODE_LABELS[lbl_i]}"]] = 1.0

        for rel in TRACKED_RELATIONS + ("OTHER_REL",):
            X[i, _FEAT_IDX[f"deg_out_{rel}"]] = math.log1p(float(rel_out_counts[rel][i]))
            X[i, _FEAT_IDX[f"deg_in_{rel}"]] = math.log1p(float(rel_in_counts[rel][i]))

        id_i, od_i = in_deg[i], out_deg[i]
        td_i = id_i + od_i
        X[i, _FEAT_IDX["in_deg_log"]] = math.log1p(id_i)
        X[i, _FEAT_IDX["out_deg_log"]] = math.log1p(od_i)
        X[i, _FEAT_IDX["tot_deg_log"]] = math.log1p(td_i)
        X[i, _FEAT_IDX["in_out_ratio"]] = id_i / max(1, td_i)

        # Shared hub fanouts
        if lbl_i == bank_lbl:
            b_fan = [len(bank_companies.get(i, ()))]
        else:
            b_fan = [len(bank_companies.get(b, ())) for b in comp_banks.get(i, ())]
        if lbl_i == addr_lbl:
            a_fan = [len(addr_companies.get(i, ()))]
        else:
            a_fan = [len(addr_companies.get(a, ())) for a in comp_addrs.get(i, ())]
        if lbl_i == person_lbl:
            p_fan = [len(person_companies.get(i, ()))]
        else:
            p_fan = [len(person_companies.get(p, ())) for p in comp_persons.get(i, ())]
        if lbl_i == sector_lbl:
            s_fan = [len(sector_companies.get(i, ()))]
        else:
            s_fan = [len(sector_companies.get(s, ())) for s in comp_sectors.get(i, ())]

        b_shared = [f for f in b_fan if f >= 2]
        a_shared = [f for f in a_fan if f >= 2]
        p_shared = [f for f in p_fan if f >= 2]
        s_shared = [f for f in s_fan if f >= 2]

        X[i, _FEAT_IDX["bank_shared_max_fanout"]] = math.log1p(max(b_shared, default=0))
        X[i, _FEAT_IDX["bank_shared_sum_fanout"]] = math.log1p(sum(b_shared))
        X[i, _FEAT_IDX["addr_shared_max_fanout"]] = math.log1p(max(a_shared, default=0))
        X[i, _FEAT_IDX["person_shared_max_fanout"]] = math.log1p(max(p_shared, default=0))
        X[i, _FEAT_IDX["sector_shared_fanout"]] = math.log1p(max(s_shared, default=0))

        hub_types = int(bool(b_shared)) + int(bool(a_shared)) + int(bool(p_shared))
        tot_hub_cnt = len(b_shared) + len(a_shared) + len(p_shared)
        X[i, _FEAT_IDX["distinct_shared_hub_types"]] = float(hub_types)
        X[i, _FEAT_IDX["total_shared_hub_count_log"]] = math.log1p(tot_hub_cnt)
        X[i, _FEAT_IDX["has_shared_hub"]] = 1.0 if tot_hub_cnt > 0 else 0.0
        X[i, _FEAT_IDX["co_company_2hop_count_log"]] = math.log1p(len(co_companies[i]))
        X[i, _FEAT_IDX["co_company_2hop_ratio"]] = len(co_companies[i]) / num_comps

        # Backing & identity presence
        X[i, _FEAT_IDX["po_coverage_ratio"]] = po_cov[i]
        X[i, _FEAT_IDX["grn_coverage_ratio"]] = grn_cov[i]
        X[i, _FEAT_IDX["settle_coverage_ratio"]] = settle_cov[i]
        X[i, _FEAT_IDX["unbacked_invoice_count_log"]] = unbacked_inv_log[i]
        X[i, _FEAT_IDX["unbacked_volume_ratio"]] = unbacked_vol_ratio[i]
        X[i, _FEAT_IDX["has_address"]] = 1.0 if (rel_out_counts["REGISTERED_AT"][i] + rel_in_counts["REGISTERED_AT"][i]) > 0 else 0.0
        X[i, _FEAT_IDX["has_bank"]] = 1.0 if (rel_out_counts["USES_BANK"][i] + rel_in_counts["USES_BANK"][i]) > 0 else 0.0
        X[i, _FEAT_IDX["has_director"]] = 1.0 if (rel_out_counts["DIRECTS"][i] + rel_in_counts["DIRECTS"][i]) > 0 else 0.0
        X[i, _FEAT_IDX["is_escrow_gateway"]] = is_escrow_flag[i]

        # Financial flow stats
        fi, fo = flow_in[i], flow_out[i]
        ft = fi + fo
        X[i, _FEAT_IDX["flow_in_log"]] = math.log1p(fi)
        X[i, _FEAT_IDX["flow_out_log"]] = math.log1p(fo)
        X[i, _FEAT_IDX["flow_total_log"]] = math.log1p(ft)
        X[i, _FEAT_IDX["flow_asymmetry_abs"]] = abs(fi - fo) / (ft + 1e-6)
        X[i, _FEAT_IDX["flow_net_ratio"]] = (fo - fi) / (ft + 1e-6)
        X[i, _FEAT_IDX["pass_through_ratio"]] = min(fi, fo) / (max(fi, fo) + 1e-6)

        amts = node_amts[i]
        if amts:
            arr_a = np.asarray(amts, dtype=np.float64)
            mu_a = float(arr_a.mean())
            sd_a = float(arr_a.std())
            mx_a = float(arr_a.max())
            rnd_cnt = sum(1 for a in amts if a >= 1000.0 and abs(a - round(a / 1000.0) * 1000.0) < 1e-3)
            X[i, _FEAT_IDX["amt_mean_log"]] = math.log1p(mu_a)
            X[i, _FEAT_IDX["amt_max_log"]] = math.log1p(mx_a)
            X[i, _FEAT_IDX["amt_cv"]] = sd_a / (mu_a + 1e-6)
            X[i, _FEAT_IDX["round_amt_ratio"]] = rnd_cnt / len(amts)

        # Counterparty HHI
        if lbl_i == company_lbl:
            cp_vols: dict[int, float] = {}
            for k_c, val in trade_buyers.get(i, {}).items():
                cp_vols[k_c] = cp_vols.get(k_c, 0.0) + val
            for k_c, val in trade_sellers.get(i, {}).items():
                cp_vols[k_c] = cp_vols.get(k_c, 0.0) + val
            if cp_vols:
                tot_cp = sum(cp_vols.values())
                X[i, _FEAT_IDX["counterparty_hhi"]] = sum((v / tot_cp) ** 2 for v in cp_vols.values())
        elif td_i > 0:
            X[i, _FEAT_IDX["counterparty_hhi"]] = 1.0 / float(max(1, len(adj_undir[i])))

        # Topology, centrality & cycles
        X[i, _FEAT_IDX["pagerank_norm"]] = pagerank_norm[i]
        X[i, _FEAT_IDX["pagerank_pct"]] = pagerank_pct[i]
        X[i, _FEAT_IDX["hits_hub"]] = hits_hub[i]
        X[i, _FEAT_IDX["hits_auth"]] = hits_auth[i]

        nbr_set = adj_undir[i]
        k_u = len(nbr_set)
        if k_u >= 2:
            nbr_list = list(nbr_set)[:32]
            k_eff = len(nbr_list)
            tri = 0
            for idx_a in range(k_eff):
                na = nbr_list[idx_a]
                adj_na = adj_undir[na]
                for idx_b in range(idx_a + 1, k_eff):
                    if nbr_list[idx_b] in adj_na:
                        tri += 1
            X[i, _FEAT_IDX["local_clustering"]] = (2.0 * tri) / max(1, k_eff * (k_eff - 1))

        buyers_set = set(trade_buyers.get(i, {}).keys())
        sellers_set = set(trade_sellers.get(i, {}).keys())
        X[i, _FEAT_IDX["unique_buyers_log"]] = math.log1p(len(buyers_set))
        X[i, _FEAT_IDX["unique_sellers_log"]] = math.log1p(len(sellers_set))
        union_bs = len(buyers_set | sellers_set)
        X[i, _FEAT_IDX["trade_reciprocity_ratio"]] = len(buyers_set & sellers_set) / max(1, union_bs)
        X[i, _FEAT_IDX["in_2cycle"]] = in_2cycle[i]
        X[i, _FEAT_IDX["in_3or4_cycle"]] = in_3or4_cycle[i]
        X[i, _FEAT_IDX["deg_zscore"]] = (tot_deg_arr[i] - deg_mean) / deg_std
        X[i, _FEAT_IDX["deg_percentile"]] = deg_pct[i]
        X[i, _FEAT_IDX["flow_zscore"]] = (flow_tot_log_arr[i] - flow_mean) / flow_std
        X[i, _FEAT_IDX["subgraph_nodes_log"]] = subgraph_nodes_log
        X[i, _FEAT_IDX["subgraph_density"]] = subgraph_density

    # Section 7: 1-hop & 2-hop neighborhood aggregations
    agg_cols = [
        _FEAT_IDX["tot_deg_log"],
        _FEAT_IDX["in_out_ratio"],
        _FEAT_IDX["flow_total_log"],
        _FEAT_IDX["pagerank_norm"],
        _FEAT_IDX["bank_shared_max_fanout"],
    ]
    nbr1_mean_cols = [_FEAT_IDX[f"nbr1_mean_{c}"] for c in ("tot_deg_log", "in_out_ratio", "flow_total_log", "pagerank_norm", "bank_shared_max_fanout")]
    nbr1_max_cols = [_FEAT_IDX[f"nbr1_max_{c}"] for c in ("tot_deg_log", "in_out_ratio", "flow_total_log", "pagerank_norm", "bank_shared_max_fanout")]
    i_deg_out = _FEAT_IDX["out_deg_log"]
    i_deg_in = _FEAT_IDX["in_deg_log"]
    i_deg_tot = _FEAT_IDX["tot_deg_log"]
    i_flow = _FEAT_IDX["flow_total_log"]
    i_po = _FEAT_IDX["po_coverage_ratio"]
    i_addr = _FEAT_IDX["has_address"]
    i_hubs = _FEAT_IDX["total_shared_hub_count_log"]

    for i in range(v_cnt):
        nbrs = list(adj_undir[i])
        if nbrs:
            sub_1 = X[nbrs][:, agg_cols]
            X[i, nbr1_mean_cols] = sub_1.mean(axis=0)
            X[i, nbr1_max_cols] = sub_1.max(axis=0)
            X[i, _FEAT_IDX["nbr1_std_tot_deg_log"]] = float(sub_1[:, 0].std())
            X[i, _FEAT_IDX["nbr1_std_flow_total_log"]] = float(sub_1[:, 2].std())

        lbl_i = node_labels[i]
        # Upstream / downstream nodes
        if lbl_i == invoice_lbl:
            up_nodes = inv_issuer.get(i, [])
            down_nodes = inv_receivers.get(i, [])
        elif lbl_i == company_lbl:
            up_nodes = list(trade_sellers.get(i, {}).keys())
            down_nodes = list(trade_buyers.get(i, {}).keys())
        else:
            up_nodes = []
            down_nodes = []

        if up_nodes:
            u_arr = np.asarray(up_nodes, dtype=np.int64)
            X[i, _FEAT_IDX["up_mean_out_deg_log"]] = float(X[u_arr, i_deg_out].mean())
            X[i, _FEAT_IDX["up_mean_in_deg_log"]] = float(X[u_arr, i_deg_in].mean())
            X[i, _FEAT_IDX["up_mean_flow_log"]] = float(X[u_arr, i_flow].mean())
            X[i, _FEAT_IDX["up_mean_po_coverage"]] = float(X[u_arr, i_po].mean())
            X[i, _FEAT_IDX["up_mean_has_address"]] = float(X[u_arr, i_addr].mean())

        if down_nodes:
            d_arr = np.asarray(down_nodes, dtype=np.int64)
            X[i, _FEAT_IDX["down_mean_in_deg_log"]] = float(X[d_arr, i_deg_in].mean())
            X[i, _FEAT_IDX["down_mean_out_deg_log"]] = float(X[d_arr, i_deg_out].mean())
            X[i, _FEAT_IDX["down_mean_flow_log"]] = float(X[d_arr, i_flow].mean())

        # 2-hop peer companies
        peers = list(co_companies[i])
        if not peers and lbl_i == invoice_lbl:
            inv_peers: set[int] = set()
            for u_c in up_nodes + down_nodes:
                inv_peers.update(co_companies[u_c])
            peers = list(inv_peers)
        if peers:
            p_arr = np.asarray(peers, dtype=np.int64)
            X[i, _FEAT_IDX["peer2_mean_tot_deg_log"]] = float(X[p_arr, i_deg_tot].mean())
            X[i, _FEAT_IDX["peer2_mean_shared_hub_count_log"]] = float(X[p_arr, i_hubs].mean())
            X[i, _FEAT_IDX["peer2_mean_po_coverage"]] = float(X[p_arr, i_po].mean())
            X[i, _FEAT_IDX["peer2_mean_has_address"]] = float(X[p_arr, i_addr].mean())

    np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return X, {
        "node_ids": node_ids,
        "node_labels": node_labels,
        "escrow_discounts": escrow_discounts,
        "company_indices": company_indices,
        "invoice_indices": invoice_indices,
        "safe_node_props": safe_props,
    }


GNN_COMPAT_DIM: int = 48

_GNN_COMPAT_COLS: tuple[str, ...] = (
    tuple(f"lbl_{lbl}" for lbl in NODE_LABELS)
    + tuple(
        col
        for rel in TRACKED_RELATIONS + ("OTHER_REL",)
        for col in (f"deg_out_{rel}", f"deg_in_{rel}")
    )
    + (
        "in_deg_log",
        "out_deg_log",
        "flow_asymmetry_abs",
        "flow_net_ratio",
        "flow_total_log",
        "pass_through_ratio",
        "po_coverage_ratio",
        "grn_coverage_ratio",
        "has_address",
        "has_bank",
        "bank_shared_max_fanout",
        "distinct_shared_hub_types",
        "pagerank_norm",
    )
)
_GNN_COMPAT_COL_INDICES: tuple[int, ...] = tuple(_FEAT_IDX[c] for c in _GNN_COMPAT_COLS)


def extract_gnn_compat_features(
    context: EvidenceContext,
    anchor_indices: set[int] | list[int] | None = None,
    *,
    finding: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return compact (V, 48) float32 tensor and (V,) escrow discounts for FinHRMGraphNet."""
    X_full, meta = extract_subgraph_node_features(context, finding=finding)
    v_cnt = X_full.shape[0]
    escrow = meta["escrow_discounts"]
    if v_cnt == 0:
        return np.zeros((0, GNN_COMPAT_DIM), dtype=np.float32), escrow

    out = np.zeros((v_cnt, GNN_COMPAT_DIM), dtype=np.float32)
    out[:, :46] = X_full[:, _GNN_COMPAT_COL_INDICES]

    # Normalize log degrees & log flow safely to ~[0, 1] inside the subgraph
    for deg_c in (33, 34):
        mx = float(out[:, deg_c].max())
        if mx > 0.0:
            out[:, deg_c] /= mx
    flow_mx = float(out[:, 37].max())
    if flow_mx > 0.0:
        out[:, 37] /= flow_mx
    out[:, 43] = np.minimum(1.0, out[:, 43] / 3.0)
    out[:, 44] = np.minimum(1.0, out[:, 44] / 3.0)

    out[:, 46] = escrow
    if anchor_indices:
        for idx in anchor_indices:
            if 0 <= int(idx) < v_cnt:
                out[int(idx), 47] = 1.0
    return out, escrow
