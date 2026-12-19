"""Pure Multi-Relational Graph Neural Network with Reichenbach Constraints (GraphRiskGNN).

Implements a lightweight single-pass multi-relational GNN adapted to GraphAI Tier 3
audit subgraphs without hierarchical Module H / FiLM / ACT overhead:
- RelationalNBFNet: single-pass multi-relational NBFNet message-passing executor
  conditioned directly on edge relation types over topological node features
  (strictly excluding forbidden ground-truth keys).
- RelationalRiskEncoder: query-independent 2-layer multi-relational graph encoder.
- Symbolic Layer & Gradient x Input Attribution: parameter-free Product T-norm,
  Product T-conorm, negation, Reichenbach high-fanout escrow discount, ontology
  domain/range rule violation penalty L_rule, and Gradient x Input beam search
  explanation path extraction.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import time
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import EvidenceContext
from .query_dsl import RELATIONSHIP_SCHEMA
from .risk_features import GNN_COMPAT_DIM, extract_gnn_compat_features

FORBIDDEN_INPUT_KEYS: frozenset[str] = frozenset(
    {"risk_label", "ground_truth", "fraud_label", "cheat_type"}
)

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

BASE_RELATIONS: tuple[str, ...] = tuple(RELATIONSHIP_SCHEMA.keys()) + ("UNKNOWN_REL",)
NUM_BASE_RELATIONS: int = len(BASE_RELATIONS)  # 23
NUM_RELATIONS: int = NUM_BASE_RELATIONS * 2     # 46 (forward + inverse)
REL_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(BASE_RELATIONS)}

ALL_RELATION_NAMES: tuple[str, ...] = BASE_RELATIONS + tuple(
    f"{name}^-1" for name in BASE_RELATIONS
)


def _build_relation_target_labels() -> tuple[int, ...]:
    targets: list[int] = []
    for name in BASE_RELATIONS:
        if name in RELATIONSHIP_SCHEMA:
            _, rng = RELATIONSHIP_SCHEMA[name]
            targets.append(LABEL_TO_IDX.get(rng, LABEL_TO_IDX["Other"]))
        else:
            targets.append(-1)
    for name in BASE_RELATIONS:
        if name in RELATIONSHIP_SCHEMA:
            dom, _ = RELATIONSHIP_SCHEMA[name]
            targets.append(LABEL_TO_IDX.get(dom, LABEL_TO_IDX["Other"]))
        else:
            targets.append(-1)
    return tuple(targets)


REL_TARGET_LABEL_IDX: tuple[int, ...] = _build_relation_target_labels()

PROGRAM_OPS: tuple[str, ...] = (
    "PAD",
    "ANCHOR",
    "PROJ",
    "INTERSECT",
    "UNION",
    "NEGATE",
)
OP_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(PROGRAM_OPS)}

RULE_TYPES: tuple[str, ...] = (
    "DEFAULT",
    "R001",
    "R002",
    "R003",
    "R004",
    "R005",
    "R006",
    "R007",
    "R008",
    "1p",
    "2p",
    "3p",
    "4p",
    "2i",
    "2in",
    "2u",
)
RULE_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(RULE_TYPES)}

NODE_FEAT_DIM: int = GNN_COMPAT_DIM
MAX_PROGRAM_STEPS: int = 7

AblationMode = Literal["mlp_nograph", "gnn_norule", "full"]


def _normalize_ablation_mode(mode: str) -> AblationMode:
    if mode in ("gnnqe_1pass", "no_rule"):
        return "gnn_norule"
    if mode in ("mlp_nograph", "gnn_norule", "full"):
        return mode  # type: ignore[return-value]
    raise ValueError(f"Unsupported ablation_mode: {mode!r}")

DEFAULT_CHECKPOINT_PATH: Path = (
    Path(__file__).resolve().parent
    / "train_model"
    / "result"
    / "finhrm_gnn"
    / "finhrm_gnn_best.pt"
)

_RULE_PRIMARY_RELATIONS: dict[str, tuple[tuple[str, bool], tuple[str, bool], tuple[str, bool]]] = {
    "R001": (("ISSUED", False), ("RECEIVED_BY", False), ("USES_BANK", False)),
    "R002": (("USES_BANK", False), ("USES_BANK", True), ("REGISTERED_AT", False)),
    "R003": (("ISSUED", False), ("RECEIVED_BY", False), ("ADJUSTS", False)),
    "R004": (("ISSUED", False), ("ADJUSTS", False), ("RECEIVED_BY", False)),
    "R005": (("USES_BANK", False), ("USES_BANK", True), ("SETTLES", False)),
    "R006": (("ISSUED", False), ("DOCUMENTED_BY", True), ("RECEIVED_BY", False)),
    "R007": (("ISSUED", False), ("REFERENCES_PO", False), ("FULFILLS", True)),
    "R008": (("SETTLES", False), ("DOCUMENTED_BY", False), ("RECEIVED_BY", False)),
    "DEFAULT": (("ISSUED", False), ("RECEIVED_BY", False), ("USES_BANK", False)),
}


# ---------------------------------------------------------------------------
# Parameter-Free Symbolic Fuzzy Operators (Product T-norm & Reichenbach)
# ---------------------------------------------------------------------------

def product_tnorm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Parameter-free Product T-norm: T(a, b) = a * b."""
    return (a.clamp(0.0, 1.0) * b.clamp(0.0, 1.0)).clamp(0.0, 1.0)


def product_tconorm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Parameter-free Product probabilistic sum T-conorm: S(a, b) = a + b - a*b."""
    ca = a.clamp(0.0, 1.0)
    cb = b.clamp(0.0, 1.0)
    return (ca + cb - ca * cb).clamp(0.0, 1.0)


def fuzzy_negation(a: torch.Tensor) -> torch.Tensor:
    """Standard involutive fuzzy negation: N(a) = 1 - a."""
    return (1.0 - a.clamp(0.0, 1.0)).clamp(0.0, 1.0)


def reichenbach_implication(premise: torch.Tensor, conclusion: torch.Tensor) -> torch.Tensor:
    """Reichenbach fuzzy implication: I(a, b) = 1 - a + a * b."""
    a = premise.clamp(0.0, 1.0)
    b = conclusion.clamp(0.0, 1.0)
    return (1.0 - a + a * b).clamp(1e-6, 1.0)


def relation_index(rel_name: str, *, inverse: bool = False) -> int:
    """Resolve relation name and direction into [0, NUM_RELATIONS)."""
    clean = str(rel_name or "").strip().upper()
    if clean.endswith("^-1"):
        clean = clean[:-3]
        inverse = not inverse
    elif clean.endswith("⁻¹"):
        clean = clean[:-2]
        inverse = not inverse
    base_idx = REL_TO_IDX.get(clean, REL_TO_IDX["UNKNOWN_REL"])
    return base_idx + NUM_BASE_RELATIONS if inverse else base_idx


def _safe_props(raw_props: dict[str, Any] | None) -> dict[str, Any]:
    """Filter out forbidden label-leakage keys from node/edge properties."""
    if not raw_props:
        return {}
    return {
        k: v
        for k, v in raw_props.items()
        if str(k).lower() not in FORBIDDEN_INPUT_KEYS
    }


def _primary_label_idx(labels: list[str] | tuple[str, ...]) -> int:
    for lbl in labels:
        if lbl in LABEL_TO_IDX:
            return LABEL_TO_IDX[lbl]
    return LABEL_TO_IDX["Other"]


@dataclass
class SubgraphSample:
    """Featurized single subgraph + linearized logic program ready for batching."""

    node_ids: list[str]
    node_labels: list[int]          # len V
    node_feats: torch.Tensor        # (V, NODE_FEAT_DIM)
    escrow_discounts: torch.Tensor  # (V,)
    edge_src: list[int]             # len E (includes forward + inverse edges)
    edge_dst: list[int]             # len E
    edge_rel: list[int]             # len E
    edge_orig_idx: list[int]        # len E -> index into raw_edge_ids
    raw_edge_ids: list[str]
    raw_edge_endpoints: list[tuple[int, int, str]]
    # Program tensors (length <= MAX_PROGRAM_STEPS)
    op_ids: list[int]
    arg1_ids: list[int]
    arg2_ids: list[int]
    rel_ids: list[int]
    target_label_ids: list[int]
    anchor_masks: list[list[float]]  # per-step initial fuzzy mask over V (non-zero for ANCHOR)
    answer_step: int
    rule_idx: int


def collate_subgraphs(
    samples: list[SubgraphSample],
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Collate variable-size SubgraphSamples into dense padded batch tensors."""
    bsz = len(samples)
    v_max = max(max(len(s.node_ids) for s in samples), 1)
    e_max = max(max(len(s.edge_src) for s in samples), 1)
    k_max = MAX_PROGRAM_STEPS

    node_feats = torch.zeros((bsz, v_max, NODE_FEAT_DIM), dtype=torch.float32)
    node_mask = torch.zeros((bsz, v_max), dtype=torch.bool)
    node_labels = torch.full((bsz, v_max), -1, dtype=torch.long)
    escrow_discounts = torch.zeros((bsz, v_max), dtype=torch.float32)

    edge_src = torch.zeros((bsz, e_max), dtype=torch.long)
    edge_dst = torch.zeros((bsz, e_max), dtype=torch.long)
    edge_rel = torch.zeros((bsz, e_max), dtype=torch.long)
    edge_mask = torch.zeros((bsz, e_max), dtype=torch.float32)

    op_ids = torch.zeros((bsz, k_max), dtype=torch.long)
    arg1_ids = torch.zeros((bsz, k_max), dtype=torch.long)
    arg2_ids = torch.zeros((bsz, k_max), dtype=torch.long)
    rel_ids = torch.zeros((bsz, k_max), dtype=torch.long)
    target_label_ids = torch.full((bsz, k_max), -1, dtype=torch.long)
    anchor_init = torch.zeros((bsz, k_max, v_max), dtype=torch.float32)
    answer_step = torch.zeros((bsz,), dtype=torch.long)
    rule_ids = torch.zeros((bsz,), dtype=torch.long)

    for b, s in enumerate(samples):
        v = len(s.node_ids)
        e = len(s.edge_src)
        k = min(len(s.op_ids), k_max)

        if v > 0:
            node_feats[b, :v] = s.node_feats
            node_mask[b, :v] = True
            node_labels[b, :v] = torch.tensor(s.node_labels, dtype=torch.long)
            escrow_discounts[b, :v] = s.escrow_discounts

        if e > 0:
            edge_src[b, :e] = torch.tensor(s.edge_src, dtype=torch.long)
            edge_dst[b, :e] = torch.tensor(s.edge_dst, dtype=torch.long)
            edge_rel[b, :e] = torch.tensor(s.edge_rel, dtype=torch.long)
            edge_mask[b, :e] = 1.0

        if k > 0:
            op_ids[b, :k] = torch.tensor(s.op_ids[:k], dtype=torch.long)
            arg1_ids[b, :k] = torch.tensor(s.arg1_ids[:k], dtype=torch.long).clamp(0, k_max - 1)
            arg2_ids[b, :k] = torch.tensor(s.arg2_ids[:k], dtype=torch.long).clamp(0, k_max - 1)
            rel_ids[b, :k] = torch.tensor(s.rel_ids[:k], dtype=torch.long).clamp(0, NUM_RELATIONS - 1)
            target_label_ids[b, :k] = torch.tensor(s.target_label_ids[:k], dtype=torch.long)
            for step_i in range(min(k, len(s.anchor_masks))):
                am = s.anchor_masks[step_i]
                if am and v > 0:
                    anchor_init[b, step_i, : min(v, len(am))] = torch.tensor(
                        am[:v], dtype=torch.float32
                    )
        answer_step[b] = min(max(int(s.answer_step), 0), max(k - 1, 0))
        rule_ids[b] = s.rule_idx

    has_sym_per_k: list[bool] = []
    for step_k in range(k_max):
        has_sym_per_k.append(
            any(
                step_k < len(s.op_ids)
                and s.op_ids[step_k]
                in (OP_TO_IDX["INTERSECT"], OP_TO_IDX["UNION"], OP_TO_IDX["NEGATE"])
                for s in samples
            )
        )
    max_proj_count = max(
        (sum(1 for op in s.op_ids[:k_max] if op == OP_TO_IDX["PROJ"]) for s in samples),
        default=1,
    )

    return {
        "node_feats": node_feats.to(device),
        "node_mask": node_mask.to(device),
        "node_labels": node_labels.to(device),
        "escrow_discounts": escrow_discounts.to(device),
        "edge_src": edge_src.to(device),
        "edge_dst": edge_dst.to(device),
        "edge_rel": edge_rel.to(device),
        "edge_mask": edge_mask.to(device),
        "op_ids": op_ids.to(device),
        "arg1_ids": arg1_ids.to(device),
        "arg2_ids": arg2_ids.to(device),
        "rel_ids": rel_ids.to(device),
        "target_label_ids": target_label_ids.to(device),
        "anchor_init": anchor_init.to(device),
        "answer_step": answer_step.to(device),
        "rule_ids": rule_ids.to(device),
        "_sym_step_indices": tuple(k for k, flag in enumerate(has_sym_per_k) if flag),
        "_max_proj_count": max(1, max_proj_count),
    }


def _choose_context_audit_program(
    node_labels: list[int],
    raw_edges: list[tuple[int, int, str]],
    seed_indices: list[int],
    rule_id: str,
) -> tuple[list[int], list[int], list[int], list[int], list[int], list[list[float]], int]:
    """Synthesize a 6-step linearized audit program for an EvidenceContext."""
    v_cnt = len(node_labels)
    anchor_vec = [0.0] * v_cnt
    if seed_indices:
        for idx in seed_indices:
            if 0 <= idx < v_cnt:
                anchor_vec[idx] = 1.0
    else:
        comp_indices = [i for i, lbl in enumerate(node_labels) if lbl == LABEL_TO_IDX["Company"]]
        chosen = comp_indices if comp_indices else list(range(v_cnt))
        for idx in chosen:
            anchor_vec[idx] = 1.0

    present_fwd = {e[2] for e in raw_edges}
    pref = _RULE_PRIMARY_RELATIONS.get(rule_id, _RULE_PRIMARY_RELATIONS["DEFAULT"])

    # Pick primary chain relations, adapting gracefully to actual context relations when needed
    r1_name, r1_inv = pref[0]
    r2_name, r2_inv = pref[1]
    r3_name, r3_inv = pref[2]

    if r1_name not in present_fwd:
        if "ISSUED" in present_fwd:
            r1_name, r1_inv, r2_name, r2_inv = "ISSUED", False, "RECEIVED_BY", False
        elif "USES_BANK" in present_fwd:
            r1_name, r1_inv, r2_name, r2_inv = "USES_BANK", False, "USES_BANK", True
        elif "REGISTERED_AT" in present_fwd:
            r1_name, r1_inv, r2_name, r2_inv = "REGISTERED_AT", False, "REGISTERED_AT", True
        elif "DIRECTS" in present_fwd:
            r1_name, r1_inv, r2_name, r2_inv = "DIRECTS", True, "DIRECTS", False
        elif "SETTLES" in present_fwd:
            r1_name, r1_inv, r2_name, r2_inv = "SETTLES", False, "DOCUMENTED_BY", False

    if r3_name not in present_fwd:
        for cand_rel, cand_inv in (
            ("USES_BANK", False),
            ("REGISTERED_AT", False),
            ("DIRECTS", True),
            ("ISSUED", False),
        ):
            if cand_rel in present_fwd:
                r3_name, r3_inv = cand_rel, cand_inv
                break

    rel1 = relation_index(r1_name, inverse=r1_inv)
    rel2 = relation_index(r2_name, inverse=r2_inv)
    rel3 = relation_index(r3_name, inverse=r3_inv)
    has_po = "REFERENCES_PO" in present_fwd or "FULFILLS" in present_fwd

    if has_po:
        # Compact 5-step PO-aware program (2 PROJ + NEGATE + INTERSECT):
        # p0: ANCHOR(seeds), p1: PROJ(p0, rel1), p2: PROJ(p1, REFERENCES_PO),
        # p3: NEGATE(p2), p4: INTERSECT(p1, p3)
        rel_po = relation_index("REFERENCES_PO", inverse=False)
        op_ids = [
            OP_TO_IDX["ANCHOR"],
            OP_TO_IDX["PROJ"],
            OP_TO_IDX["PROJ"],
            OP_TO_IDX["NEGATE"],
            OP_TO_IDX["INTERSECT"],
        ]
        arg1_ids = [0, 0, 1, 2, 1]
        arg2_ids = [0, 0, 0, 0, 3]
        rel_ids = [0, rel1, rel_po, 0, 0]
        target_labels = [
            LABEL_TO_IDX["Company"],
            REL_TARGET_LABEL_IDX[rel1],
            REL_TARGET_LABEL_IDX[rel_po],
            -1,
            REL_TARGET_LABEL_IDX[rel1],
        ]
        anchor_masks = [anchor_vec] + [[] for _ in range(4)]
        return op_ids, arg1_ids, arg2_ids, rel_ids, target_labels, anchor_masks, 4

    # Compact 4-step rule-conditioned multi-hop program (2 PROJ + UNION):
    # p0: ANCHOR(seeds)
    # p1: PROJ(p0, rel1)
    # p2: PROJ(p1, rel2)
    # p3: UNION(p0, p2) if same Company domain else PROJ chain answer p2
    t2 = REL_TARGET_LABEL_IDX[rel2]
    if t2 == LABEL_TO_IDX["Company"]:
        op_ids = [
            OP_TO_IDX["ANCHOR"],
            OP_TO_IDX["PROJ"],
            OP_TO_IDX["PROJ"],
            OP_TO_IDX["UNION"],
        ]
        arg1_ids = [0, 0, 1, 0]
        arg2_ids = [0, 0, 0, 2]
        rel_ids = [0, rel1, rel2, 0]
        target_labels = [
            LABEL_TO_IDX["Company"],
            REL_TARGET_LABEL_IDX[rel1],
            t2,
            LABEL_TO_IDX["Company"],
        ]
        anchor_masks = [anchor_vec, [], [], []]
        return op_ids, arg1_ids, arg2_ids, rel_ids, target_labels, anchor_masks, 3

    rel3_inv = (
        rel3 - NUM_BASE_RELATIONS if rel3 >= NUM_BASE_RELATIONS else rel3 + NUM_BASE_RELATIONS
    )
    op_ids = [
        OP_TO_IDX["ANCHOR"],
        OP_TO_IDX["PROJ"],
        OP_TO_IDX["PROJ"],
    ]
    arg1_ids = [0, 0, 1]
    arg2_ids = [0, 0, 0]
    rel_ids = [0, rel3, rel3_inv]
    target_labels = [
        LABEL_TO_IDX["Company"],
        REL_TARGET_LABEL_IDX[rel3],
        REL_TARGET_LABEL_IDX[rel3_inv],
    ]
    anchor_masks = [anchor_vec, [], []]
    return op_ids, arg1_ids, arg2_ids, rel_ids, target_labels, anchor_masks, 2


def featurize_evidence_context(
    context: EvidenceContext,
    finding: dict[str, Any] | None = None,
    *,
    custom_program: dict[str, Any] | None = None,
) -> SubgraphSample:
    """Convert an EvidenceContext into a leakage-free SubgraphSample."""
    f_meta = _safe_props(finding)
    rule_raw = str(f_meta.get("rule_id") or "DEFAULT").upper()
    rule_idx = RULE_TO_IDX.get(rule_raw, RULE_TO_IDX["DEFAULT"])
    seed_companies = {str(c) for c in (f_meta.get("companies") or []) if c}

    node_ids = [n.id for n in context.nodes]
    node_id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    v_cnt = len(node_ids)

    node_labels: list[int] = []
    seed_indices: list[int] = []

    for i, node in enumerate(context.nodes):
        lbl_idx = _primary_label_idx(node.labels)
        node_labels.append(lbl_idx)
        sprops = _safe_props(node.properties)
        tax_id = str(sprops.get("tax_id") or "")
        if not tax_id and node.id.startswith("Company:"):
            tax_id = node.id.split(":", 1)[1]
        if lbl_idx == LABEL_TO_IDX["Company"] and tax_id and tax_id in seed_companies:
            seed_indices.append(i)

    raw_edge_ids: list[str] = []
    raw_edge_endpoints: list[tuple[int, int, str]] = []
    edge_src: list[int] = []
    edge_dst: list[int] = []
    edge_rel: list[int] = []
    edge_orig_idx: list[int] = []

    for edge in context.edges:
        u = node_id_to_idx.get(edge.source)
        v = node_id_to_idx.get(edge.target)
        if u is None or v is None:
            continue
        rel_type = str(edge.type or "UNKNOWN_REL").upper()
        orig_i = len(raw_edge_ids)
        raw_edge_ids.append(edge.id)
        raw_edge_endpoints.append((u, v, rel_type))

        fwd_rel = relation_index(rel_type, inverse=False)
        inv_rel = relation_index(rel_type, inverse=True)

        edge_src.append(u)
        edge_dst.append(v)
        edge_rel.append(fwd_rel)
        edge_orig_idx.append(orig_i)

        edge_src.append(v)
        edge_dst.append(u)
        edge_rel.append(inv_rel)
        edge_orig_idx.append(orig_i)

    if custom_program is not None:
        op_ids = list(custom_program["op_ids"])
        arg1_ids = list(custom_program["arg1_ids"])
        arg2_ids = list(custom_program["arg2_ids"])
        rel_ids = list(custom_program["rel_ids"])
        target_labels = list(custom_program["target_label_ids"])
        anchor_masks = list(custom_program["anchor_masks"])
        answer_step = int(custom_program["answer_step"])
        if "rule_type" in custom_program:
            rule_idx = RULE_TO_IDX.get(str(custom_program["rule_type"]), rule_idx)
        anchor_seed_set = {
            idx
            for am in anchor_masks
            for idx, val in enumerate(am)
            if val > 0.5
        }
    else:
        (
            op_ids,
            arg1_ids,
            arg2_ids,
            rel_ids,
            target_labels,
            anchor_masks,
            answer_step,
        ) = _choose_context_audit_program(node_labels, raw_edge_endpoints, seed_indices, rule_raw)
        anchor_seed_set = set(seed_indices)

    feats_np, escrow_np = extract_gnn_compat_features(
        context,
        anchor_seed_set,
        finding=finding,
    )
    feats = torch.from_numpy(feats_np).clone()
    escrow_discounts = torch.from_numpy(escrow_np).clone()

    return SubgraphSample(
        node_ids=node_ids,
        node_labels=node_labels,
        node_feats=feats,
        escrow_discounts=escrow_discounts,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_rel=edge_rel,
        edge_orig_idx=edge_orig_idx,
        raw_edge_ids=raw_edge_ids,
        raw_edge_endpoints=raw_edge_endpoints,
        op_ids=op_ids,
        arg1_ids=arg1_ids,
        arg2_ids=arg2_ids,
        rel_ids=rel_ids,
        target_label_ids=target_labels,
        anchor_masks=anchor_masks,
        answer_step=answer_step,
        rule_idx=rule_idx,
    )


# ---------------------------------------------------------------------------
# Pure Multi-Relational GNN & Reichenbach Architecture (< 250K parameters)
# ---------------------------------------------------------------------------


class RelationalNBFNet(nn.Module):
    """Multi-relational NBFNet executor over subgraphs without FiLM conditioning."""

    def __init__(
        self,
        *,
        node_feat_dim: int = NODE_FEAT_DIM,
        d_l: int = 64,
        num_steps: int = 3,
        num_relations: int = NUM_RELATIONS,
    ) -> None:
        super().__init__()
        self.d_l = d_l
        self.num_steps = num_steps
        self.num_relations = num_relations

        self.node_feat_proj = nn.Sequential(
            nn.Linear(node_feat_dim, d_l),
            nn.LayerNorm(d_l),
            nn.GELU(),
        )
        self.query_rel_emb = nn.Embedding(num_relations, d_l)
        self.edge_rel_emb = nn.Embedding(num_relations, d_l)
        self.query_to_edge = nn.Linear(d_l, d_l)

        self.shared_update = nn.Sequential(
            nn.Linear(d_l * 2, d_l * 2),
            nn.GELU(),
            nn.Linear(d_l * 2, d_l),
        )
        self.step_norms = nn.ModuleList([nn.LayerNorm(d_l) for _ in range(max(1, num_steps))])
        self.state_gate = nn.Linear(d_l * 2, d_l)

        # Membership readout combines direct 1-hop matching + multi-hop NBFNet state
        self.membership_head = nn.Sequential(
            nn.Linear(d_l * 3 + 1, d_l),
            nn.GELU(),
            nn.Linear(d_l, 1),
        )
        # Positive skip weight on direct relational match for sharp compositional multi-hop queries
        self.direct_hop_scale = nn.Parameter(torch.tensor(4.5))
        self.direct_hop_bias = nn.Parameter(torch.tensor(-2.2))

    def forward(
        self,
        x_in: torch.Tensor,            # (B, V)
        beta: torch.Tensor,            # (B, R)
        z_l: torch.Tensor,             # (B, V, d_L)
        node_feats: torch.Tensor,      # (B, V, F)
        node_mask: torch.Tensor,       # (B, V)
        edge_src: torch.Tensor,        # (B, E)
        edge_dst: torch.Tensor,        # (B, E)
        edge_rel: torch.Tensor,        # (B, E)
        edge_weight: torch.Tensor,     # (B, E)
        *,
        disable_mp: bool = False,
        override_steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, v_max, _ = node_feats.shape
        e_max = edge_src.shape[1]

        f_v = self.node_feat_proj(node_feats)  # (B, V, d_L)
        q_beta = torch.matmul(beta, self.query_rel_emb.weight)  # (B, d_L)

        h0 = (
            x_in.unsqueeze(-1) * q_beta.unsqueeze(1)
            + 0.25 * z_l
            + 0.20 * f_v
        )

        if disable_mp or self.num_steps == 0:
            z_l_next = h0 * node_mask.unsqueeze(-1).float()
            mem_in = torch.cat(
                [z_l_next, h0, q_beta.unsqueeze(1).expand(bsz, v_max, self.d_l), x_in.unsqueeze(-1)],
                dim=-1,
            )
            logits = self.membership_head(mem_in).squeeze(-1)
            logits = logits.masked_fill(~node_mask, -20.0)
            return torch.sigmoid(logits) * node_mask.float(), logits, z_l_next

        steps = override_steps if override_steps is not None else self.num_steps
        steps = max(1, steps)

        q_edge_mod = self.query_to_edge(q_beta).unsqueeze(1)  # (B, 1, d_L)
        w_rel = self.edge_rel_emb(edge_rel) * (1.0 + torch.tanh(q_edge_mod))  # (B, E, d_L)

        beta_edge = torch.gather(beta, 1, edge_rel)  # (B, E)
        eff_edge_w = edge_weight * beta_edge  # (B, E)

        src_x = torch.gather(x_in, 1, edge_src) * eff_edge_w  # (B, E)
        direct_proj = torch.zeros((bsz, v_max), dtype=x_in.dtype, device=x_in.device)
        direct_proj.scatter_add_(1, edge_dst, src_x)
        direct_proj = direct_proj.clamp(0.0, 1.0)

        deg = torch.zeros((bsz, v_max), dtype=x_in.dtype, device=x_in.device)
        deg.scatter_add_(1, edge_dst, (edge_weight > 0.0).float())
        deg_inv_sqrt = torch.rsqrt(deg.clamp(min=1.0))

        h = h0
        step_states: list[torch.Tensor] = []
        src_idx_exp = edge_src.unsqueeze(-1).expand(bsz, e_max, self.d_l)
        dst_idx_exp = edge_dst.unsqueeze(-1).expand(bsz, e_max, self.d_l)
        edge_gate = (edge_weight * (0.10 + 0.90 * beta_edge)).unsqueeze(-1)  # (B, E, 1)

        for t in range(steps):
            h_src = torch.gather(h, 1, src_idx_exp)  # (B, E, d_L)
            msg = h_src * w_rel * edge_gate
            agg = torch.zeros_like(h)
            agg.scatter_add_(1, dst_idx_exp, msg)
            agg = agg * deg_inv_sqrt.unsqueeze(-1)

            upd = self.shared_update(torch.cat([agg, h0], dim=-1))
            norm_layer = self.step_norms[min(t, len(self.step_norms) - 1)]
            h = norm_layer(h + upd) * node_mask.unsqueeze(-1).float()
            step_states.append(h)

        h_combined = step_states[-1]
        gate = torch.sigmoid(self.state_gate(torch.cat([z_l, h_combined], dim=-1)))
        z_l_next = (gate * h_combined + (1.0 - gate) * z_l) * node_mask.unsqueeze(-1).float()

        mem_in = torch.cat(
            [
                h_combined,
                f_v,
                q_beta.unsqueeze(1).expand(bsz, v_max, self.d_l),
                direct_proj.unsqueeze(-1),
            ],
            dim=-1,
        )
        neural_logits = self.membership_head(mem_in).squeeze(-1)
        skip_logits = self.direct_hop_scale * direct_proj + self.direct_hop_bias
        logits = neural_logits + skip_logits
        logits = logits.masked_fill(~node_mask, -20.0)
        x_hat = torch.sigmoid(logits) * node_mask.float()
        return x_hat, logits, z_l_next


class RelationalRiskEncoder(nn.Module):
    """Query-independent 2-layer multi-relational graph encoder for node risk scoring."""

    def __init__(
        self,
        *,
        node_feat_dim: int = NODE_FEAT_DIM,
        d_l: int = 64,
        num_relations: int = NUM_RELATIONS,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.d_l = d_l
        self.num_layers = num_layers
        self.feat_proj = nn.Sequential(
            nn.Linear(node_feat_dim, d_l),
            nn.LayerNorm(d_l),
            nn.GELU(),
        )
        self.rel_embs = nn.ModuleList(
            [nn.Embedding(num_relations, d_l) for _ in range(num_layers)]
        )
        self.updates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_l * 2, d_l * 2),
                    nn.GELU(),
                    nn.Linear(d_l * 2, d_l),
                )
                for _ in range(num_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(d_l) for _ in range(num_layers)])

    def forward(
        self,
        node_feats: torch.Tensor,
        node_mask: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_rel: torch.Tensor,
        edge_weight: torch.Tensor,
        *,
        disable_mp: bool = False,
    ) -> torch.Tensor:
        mask_f = node_mask.unsqueeze(-1).float()
        h = self.feat_proj(node_feats) * mask_f
        if disable_mp or edge_src.shape[1] == 0:
            return h

        bsz, v_max, _ = h.shape
        e_max = edge_src.shape[1]
        deg = torch.zeros((bsz, v_max), dtype=h.dtype, device=h.device)
        deg.scatter_add_(1, edge_dst, (edge_weight > 0.0).float())
        deg_inv_sqrt = torch.rsqrt(deg.clamp(min=1.0)).unsqueeze(-1)
        src_idx = edge_src.unsqueeze(-1).expand(bsz, e_max, self.d_l)
        dst_idx = edge_dst.unsqueeze(-1).expand(bsz, e_max, self.d_l)
        ew = edge_weight.unsqueeze(-1)

        for layer_idx in range(self.num_layers):
            h_src = torch.gather(h, 1, src_idx)
            rel_w = self.rel_embs[layer_idx](edge_rel)
            msg = h_src * rel_w * ew
            agg = torch.zeros_like(h)
            agg.scatter_add_(1, dst_idx, msg)
            agg = agg * deg_inv_sqrt
            upd = self.updates[layer_idx](torch.cat([h, agg], dim=-1))
            h = self.norms[layer_idx](h + upd) * mask_f
        return h


class GraphRiskGNN(nn.Module):
    """Pure single-pass Multi-Relational GNN with Reichenbach constraints (< 250K params)."""

    def __init__(
        self,
        *,
        node_feat_dim: int = NODE_FEAT_DIM,
        d_l: int = 64,
        t_steps: int = 3,
        ablation_mode: AblationMode = "full",
    ) -> None:
        super().__init__()
        self.node_feat_dim = node_feat_dim
        self.d_l = d_l
        self.t_steps = t_steps
        self.ablation_mode: AblationMode = _normalize_ablation_mode(ablation_mode)

        self.executor_l = RelationalNBFNet(
            node_feat_dim=node_feat_dim,
            d_l=d_l,
            num_steps=t_steps,
            num_relations=NUM_RELATIONS,
        )
        self.risk_encoder = RelationalRiskEncoder(
            node_feat_dim=node_feat_dim,
            d_l=d_l,
            num_relations=NUM_RELATIONS,
            num_layers=2,
        )
        self.node_risk_head = nn.Sequential(
            nn.Linear(d_l * 3 + 2, d_l * 2),
            nn.LayerNorm(d_l * 2),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_l * 2, d_l),
            nn.GELU(),
            nn.Linear(d_l, 1),
        )

    def config_dict(self) -> dict[str, Any]:
        return {
            "node_feat_dim": self.node_feat_dim,
            "arch_version": "v3_pure_gnn",
            "d_l": self.d_l,
            "t_steps": self.t_steps,
            "ablation_mode": self.ablation_mode,
        }

    @staticmethod
    def symbolic_update(
        x_mem: torch.Tensor,
        op_ids: torch.Tensor,
        arg1_ids: torch.Tensor,
        arg2_ids: torch.Tensor,
        node_mask: torch.Tensor,
        sym_steps: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        """Parameter-free topological propagation for INTERSECT, UNION, NEGATE."""
        bsz, k_max, v_max = x_mem.shape
        steps_iter = sym_steps if sym_steps is not None else tuple(range(1, k_max))
        if not steps_iter:
            return x_mem
        mask_f = node_mask.float()
        rows = [x_mem[:, k, :] for k in range(k_max)]

        for k in steps_iter:
            op_k = op_ids[:, k]  # (B,)
            stacked_cur = torch.stack(rows, dim=1)  # (B, K, V)
            a1 = torch.gather(
                stacked_cur, 1, arg1_ids[:, k].view(bsz, 1, 1).expand(bsz, 1, v_max)
            ).squeeze(1)
            a2 = torch.gather(
                stacked_cur, 1, arg2_ids[:, k].view(bsz, 1, 1).expand(bsz, 1, v_max)
            ).squeeze(1)

            inter_val = product_tnorm(a1, a2) * mask_f
            union_val = product_tconorm(a1, a2) * mask_f
            neg_val = fuzzy_negation(a1) * mask_f

            cur = rows[k]
            cur = torch.where((op_k == OP_TO_IDX["INTERSECT"]).unsqueeze(-1), inter_val, cur)
            cur = torch.where((op_k == OP_TO_IDX["UNION"]).unsqueeze(-1), union_val, cur)
            cur = torch.where((op_k == OP_TO_IDX["NEGATE"]).unsqueeze(-1), neg_val, cur)
            rows[k] = cur

        return torch.stack(rows, dim=1)

    @staticmethod
    def compute_rule_violation_loss(
        x_ans: torch.Tensor,             # (B, V)
        node_risk_prob: torch.Tensor,    # (B, V)
        node_labels: torch.Tensor,       # (B, V)
        node_mask: torch.Tensor,         # (B, V)
        target_label_ids: torch.Tensor,  # (B, K)
        answer_step: torch.Tensor,       # (B,)
        escrow_discounts: torch.Tensor,  # (B, V)
        anchor_init: torch.Tensor,       # (B, K, V)
        edge_src: torch.Tensor,          # (B, E)
        edge_dst: torch.Tensor,          # (B, E)
        edge_mask: torch.Tensor,         # (B, E)
    ) -> torch.Tensor:
        """Compute Reichenbach domain/range and escrow implication penalty L_rule."""
        bsz, v_max = x_ans.shape
        mask_f = node_mask.float()
        valid_denom = mask_f.sum().clamp(min=1.0)

        # 1. Ontology target-type implication: x_ans(v) => 1[label(v) == expected_target_label]
        expected_lbl = torch.gather(target_label_ids, 1, answer_step.unsqueeze(1))  # (B, 1)
        has_constraint = (expected_lbl >= 0).float()  # (B, 1)
        type_match = (node_labels == expected_lbl).float()
        imp_type = reichenbach_implication(x_ans * has_constraint, type_match)
        loss_type = (-torch.log(imp_type) * mask_f).sum() / valid_denom

        # 2. Reichenbach escrow/3-way-match mitigation implication: escrow(v) => (1 - risk(v))
        has_escrow = (escrow_discounts > 0.05).float()
        imp_escrow = reichenbach_implication(escrow_discounts * has_escrow, 1.0 - node_risk_prob)
        loss_escrow = (-torch.log(imp_escrow) * mask_f).sum() / valid_denom

        # 3. Disconnected non-anchor conservation: deg(v)==0 & ~anchor(v) => ~x_ans(v)
        deg = torch.zeros((bsz, v_max), dtype=x_ans.dtype, device=x_ans.device)
        deg.scatter_add_(1, edge_src, (edge_mask > 0.0).float())
        deg.scatter_add_(1, edge_dst, (edge_mask > 0.0).float())
        any_anchor = (anchor_init.sum(dim=1) > 0.1).float()
        isolated_non_anchor = ((deg < 0.5).float() * (1.0 - any_anchor)) * mask_f
        imp_iso = reichenbach_implication(isolated_non_anchor, 1.0 - x_ans)
        loss_iso = (-torch.log(imp_iso) * mask_f).sum() / valid_denom

        return loss_type + 2.0 * loss_escrow + 0.5 * loss_iso

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        edge_weights: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        node_feats = batch["node_feats"]
        node_mask = batch["node_mask"]
        node_labels = batch["node_labels"]
        escrow_discounts = batch["escrow_discounts"]
        edge_src = batch["edge_src"]
        edge_dst = batch["edge_dst"]
        edge_rel = batch["edge_rel"]
        op_ids = batch["op_ids"]
        arg1_ids = batch["arg1_ids"]
        arg2_ids = batch["arg2_ids"]
        rel_ids = batch["rel_ids"]
        target_label_ids = batch["target_label_ids"]
        anchor_init = batch["anchor_init"]
        answer_step = batch["answer_step"]

        sym_steps: tuple[int, ...] | None = batch.get("_sym_step_indices")  # type: ignore[assignment]
        eff_edge_w = edge_weights if edge_weights is not None else batch["edge_mask"]
        bsz, v_max, _ = node_feats.shape
        k_max = op_ids.shape[1]
        device = node_feats.device

        x_mem = (anchor_init * node_mask.unsqueeze(1).float()).clamp(0.0, 1.0)
        x_mem = self.symbolic_update(x_mem, op_ids, arg1_ids, arg2_ids, node_mask, sym_steps)

        z_l = self.executor_l.node_feat_proj(node_feats) * node_mask.unsqueeze(-1).float()
        mode = self.ablation_mode
        steps_executed = torch.zeros((bsz,), dtype=torch.float32, device=device)
        last_proj_logits = torch.full((bsz, v_max), -10.0, dtype=torch.float32, device=device)

        if mode == "mlp_nograph":
            any_anchor = anchor_init.sum(dim=1).clamp(0.0, 1.0)
            beta_fallback = F.one_hot(rel_ids[:, 0], num_classes=NUM_RELATIONS).float()
            x_hat, last_proj_logits, z_l = self.executor_l(
                any_anchor, beta_fallback, z_l, node_feats, node_mask,
                edge_src, edge_dst, edge_rel, eff_edge_w,
                disable_mp=True,
            )
            proj_mask = (op_ids == OP_TO_IDX["PROJ"]).unsqueeze(-1).float()
            x_mem = x_mem * (1.0 - proj_mask) + x_hat.unsqueeze(1) * proj_mask
            x_mem = self.symbolic_update(x_mem, op_ids, arg1_ids, arg2_ids, node_mask, sym_steps)
            steps_executed.fill_(1.0)
        else:
            # Deterministic single-pass topological execution across PROJ steps + symbolic updates
            for k in range(1, k_max):
                op_k = op_ids[:, k]
                is_proj_k = op_k == OP_TO_IDX["PROJ"]
                if not bool(is_proj_k.any().item()):
                    continue
                parent_x = torch.gather(
                    x_mem, 1, arg1_ids[:, k].view(bsz, 1, 1).expand(bsz, 1, v_max)
                ).squeeze(1)
                beta_k = F.one_hot(rel_ids[:, k], num_classes=NUM_RELATIONS).float()
                x_hat, step_logits, z_l_step = self.executor_l(
                    parent_x, beta_k, z_l, node_feats, node_mask,
                    edge_src, edge_dst, edge_rel, eff_edge_w,
                    disable_mp=False, override_steps=1,
                )
                active_f = is_proj_k.float()
                z_l = torch.where(active_f.view(bsz, 1, 1) > 0.5, z_l_step, z_l)
                last_proj_logits = torch.where(active_f.unsqueeze(-1) > 0.5, step_logits, last_proj_logits)
                rows = [x_mem[:, idx, :] for idx in range(k_max)]
                rows[k] = torch.where(is_proj_k.unsqueeze(-1), x_hat, rows[k])
                x_mem = torch.stack(rows, dim=1)
                x_mem = self.symbolic_update(x_mem, op_ids, arg1_ids, arg2_ids, node_mask, sym_steps)
                steps_executed = steps_executed + active_f

        x_ans = torch.gather(
            x_mem, 1, answer_step.view(bsz, 1, 1).expand(bsz, 1, v_max)
        ).squeeze(1)

        # In "full" mode, apply smooth Reichenbach domain-type gating
        if mode == "full":
            expected_lbl = torch.gather(target_label_ids, 1, answer_step.unsqueeze(1))  # (B, 1)
            constrained = expected_lbl >= 0
            valid_type = (node_labels == expected_lbl) | (~constrained)
            type_gate = torch.where(valid_type, torch.ones_like(x_ans), torch.full_like(x_ans, 0.08))
            x_ans = (x_ans * type_gate * node_mask.float()).clamp(0.0, 1.0)

        ans_logits = torch.logit(x_ans.clamp(1e-5, 1.0 - 1e-5))
        ans_logits = ans_logits.masked_fill(~node_mask, -20.0)

        # Node anomaly / audit risk prediction in [0, 1] & [0, 100]
        z_risk = self.risk_encoder(
            node_feats,
            node_mask,
            edge_src,
            edge_dst,
            edge_rel,
            eff_edge_w,
            disable_mp=(mode == "mlp_nograph"),
        )
        f_proj = self.executor_l.node_feat_proj(node_feats)
        risk_in = torch.cat(
            [
                z_risk,
                z_l,
                f_proj,
                x_ans.unsqueeze(-1),
                escrow_discounts.unsqueeze(-1),
            ],
            dim=-1,
        )
        raw_risk_logits = self.node_risk_head(risk_in).squeeze(-1)
        raw_risk_prob = torch.sigmoid(raw_risk_logits) * node_mask.float()

        if mode == "full":
            node_risk_prob = raw_risk_prob * (1.0 - 0.85 * escrow_discounts)
        else:
            node_risk_prob = raw_risk_prob

        rule_loss = self.compute_rule_violation_loss(
            x_ans=x_ans,
            node_risk_prob=node_risk_prob,
            node_labels=node_labels,
            node_mask=node_mask,
            target_label_ids=target_label_ids,
            answer_step=answer_step,
            escrow_discounts=escrow_discounts,
            anchor_init=anchor_init,
            edge_src=edge_src,
            edge_dst=edge_dst,
            edge_mask=eff_edge_w,
        )

        return {
            "x_ans": x_ans,
            "ans_logits": ans_logits,
            "last_proj_logits": last_proj_logits,
            "x_mem": x_mem,
            "node_risk_logits": raw_risk_logits,
            "node_risk_prob": node_risk_prob,
            "gnn_risk_100": (node_risk_prob * 100.0).clamp(0.0, 100.0),
            "steps_executed": steps_executed,
            "rule_loss": rule_loss,
        }


FinHRMGraphNet = GraphRiskGNN


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Gradient x Input Edge Attribution & Beam Search Explanation Path
# ---------------------------------------------------------------------------

def _beam_search_path(
    sample: SubgraphSample,
    attr_vec: torch.Tensor,
    tgt_i: int,
    *,
    beam_width: int = 8,
    max_hops: int = 4,
) -> tuple[list[str], dict[str, float]]:
    """Run beam search over canonical EvidenceEdges weighted by Gradient x Input."""
    raw_attr: dict[int, float] = defaultdict(float)
    attr_list = attr_vec.tolist()
    for dir_i, orig_i in enumerate(sample.edge_orig_idx):
        raw_attr[orig_i] += float(attr_list[dir_i])

    edge_attributions = {
        sample.raw_edge_ids[orig_i]: round(score, 6)
        for orig_i, score in raw_attr.items()
    }

    adj: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
    for orig_i, (u, v, _rel) in enumerate(sample.raw_edge_endpoints):
        w = raw_attr.get(orig_i, 0.0) + 1e-6
        adj[u].append((v, orig_i, w))
        if u != v:
            adj[v].append((u, orig_i, w))

    anchor_starts = [
        idx
        for am in sample.anchor_masks
        for idx, val in enumerate(am)
        if val > 0.5 and idx in adj
    ]
    if not anchor_starts:
        if tgt_i in adj:
            anchor_starts = [tgt_i]
        else:
            best_orig = max(range(len(sample.raw_edge_ids)), key=lambda i: raw_attr.get(i, 0.0))
            u0, v0, _ = sample.raw_edge_endpoints[best_orig]
            return [sample.node_ids[u0], sample.raw_edge_ids[best_orig], sample.node_ids[v0]], edge_attributions

    beams: list[tuple[float, list[int], list[int]]] = [
        (0.0, [start_idx], []) for start_idx in sorted(set(anchor_starts))[:beam_width]
    ]
    completed: list[tuple[float, list[int], list[int]]] = []

    for _hop in range(max(1, max_hops)):
        candidates: list[tuple[float, list[int], list[int]]] = []
        for cur_score, n_seq, e_seq in beams:
            last_n = n_seq[-1]
            extended = False
            for nxt_n, orig_e, w in adj.get(last_n, ()):
                if orig_e in e_seq or (nxt_n in n_seq and len(n_seq) > 1):
                    continue
                extended = True
                new_n = n_seq + [nxt_n]
                new_e = e_seq + [orig_e]
                step_gain = w + (0.25 * w if nxt_n == tgt_i else 0.0)
                norm_score = (cur_score * max(1, len(e_seq)) + step_gain) / (len(new_e) ** 0.75)
                cand = (norm_score, new_n, new_e)
                candidates.append(cand)
                completed.append(cand)
            if not extended and e_seq:
                completed.append((cur_score, n_seq, e_seq))
        if not candidates:
            break
        candidates.sort(key=lambda item: item[0], reverse=True)
        beams = candidates[:beam_width]

    pool = completed if completed else beams
    pool_non_empty = [p for p in pool if p[2]]
    if not pool_non_empty:
        best_orig = max(range(len(sample.raw_edge_ids)), key=lambda i: raw_attr.get(i, 0.0))
        u0, v0, _ = sample.raw_edge_endpoints[best_orig]
        return [sample.node_ids[u0], sample.raw_edge_ids[best_orig], sample.node_ids[v0]], edge_attributions

    _best_score, best_nodes, best_edges = max(pool_non_empty, key=lambda item: item[0])
    interleaved: list[str] = [sample.node_ids[best_nodes[0]]]
    for hop_i, orig_e in enumerate(best_edges):
        interleaved.append(sample.raw_edge_ids[orig_e])
        interleaved.append(sample.node_ids[best_nodes[hop_i + 1]])
    return interleaved, edge_attributions


def extract_explanation_path(
    model: GraphRiskGNN,
    sample: SubgraphSample,
    *,
    device: torch.device | str = "cpu",
    beam_width: int = 8,
    max_hops: int = 4,
    target_node_idx: int | None = None,
    score_mode: Literal["audit", "query"] = "audit",
) -> tuple[list[str], dict[str, float]]:
    """Compute Gradient x Input edge attributions and extract top beam-search path."""
    if not sample.node_ids:
        return [], {}
    if not sample.raw_edge_ids or not sample.edge_src:
        best_idx = target_node_idx if target_node_idx is not None else 0
        return [sample.node_ids[min(best_idx, len(sample.node_ids) - 1)]], {}

    was_training = model.training
    model.eval()
    try:
        batch = collate_subgraphs([sample], device=device)
        with torch.enable_grad():
            edge_w = batch["edge_mask"].clone().detach().requires_grad_(True)
            out = model(
                batch,
                edge_weights=edge_w,
            )
            v_cnt = len(sample.node_ids)
            if target_node_idx is not None and 0 <= target_node_idx < v_cnt:
                tgt_i = target_node_idx
            elif score_mode == "query":
                tgt_i = int(out["x_ans"][0, :v_cnt].argmax().item())
            else:
                comp_indices = [
                    i for i, lbl in enumerate(sample.node_labels) if lbl == LABEL_TO_IDX["Company"]
                ]
                if comp_indices:
                    comp_t = torch.tensor(comp_indices, device=edge_w.device, dtype=torch.long)
                    best_local = int(out["node_risk_prob"][0, comp_t].argmax().item())
                    tgt_i = comp_indices[best_local]
                else:
                    tgt_i = int(out["node_risk_prob"][0, :v_cnt].argmax().item())

            if score_mode == "query":
                target_scalar = out["ans_logits"][0, tgt_i] + out["x_ans"][0, tgt_i]
            else:
                target_scalar = (
                    out["node_risk_logits"][0, tgt_i]
                    + out["ans_logits"][0, tgt_i]
                    + out["node_risk_prob"][0, :v_cnt].max()
                )

            grads = torch.autograd.grad(
                target_scalar,
                edge_w,
                retain_graph=False,
                create_graph=False,
                allow_unused=True,
            )[0]
            attr_vec = (
                torch.zeros_like(edge_w[0]).cpu()
                if grads is None
                else (grads[0] * edge_w[0]).abs().detach().cpu()
            )
    finally:
        if was_training:
            model.train()

    return _beam_search_path(sample, attr_vec, tgt_i, beam_width=beam_width, max_hops=max_hops)


# ---------------------------------------------------------------------------
# Singleton Checkpoint Cache & Runtime Scoring Helper
# ---------------------------------------------------------------------------

_MODEL_SINGLETON_CACHE: dict[tuple[str, int, str], GraphRiskGNN] = {}


def clear_gnn_singleton_cache() -> None:
    """Clear in-memory cached GraphRiskGNN checkpoints (useful in tests)."""
    _MODEL_SINGLETON_CACHE.clear()


def _sha256_file_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class CheckpointLoadError(RuntimeError):
    """Structured checkpoint loading error preserving root cause code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def load_cached_finhrm_gnn_checked(
    checkpoint_path: Path | str | None = None,
    *,
    device: str = "cpu",
) -> GraphRiskGNN:
    """Load and validate GraphRiskGNN singleton with threshold & SHA-256 metadata."""
    if checkpoint_path is not None:
        ckpt = Path(checkpoint_path)
    else:
        env_override = os.getenv("GRAPHAI_FINHRM_GNN_CHECKPOINT", "").strip()
        ckpt = Path(env_override) if env_override else DEFAULT_CHECKPOINT_PATH

    if not ckpt.is_file():
        raise CheckpointLoadError("missing_checkpoint", f"Checkpoint not found: {ckpt}")

    resolved = str(ckpt.resolve())
    mtime_ns = ckpt.stat().st_mtime_ns
    cache_key = (resolved, mtime_ns, device)
    cached = _MODEL_SINGLETON_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        payload = torch.load(ckpt, map_location=device, weights_only=True)
    except Exception as exc:
        raise CheckpointLoadError("corrupt_checkpoint", f"Cannot read checkpoint: {type(exc).__name__}") from exc

    if not isinstance(payload, dict) or "state_dict" not in payload or not isinstance(payload.get("state_dict"), dict):
        raise CheckpointLoadError("corrupt_checkpoint", "Checkpoint missing valid state_dict")

    cfg = dict(payload.get("config") or {})
    feat_dim = int(cfg.get("node_feat_dim", NODE_FEAT_DIM))
    if feat_dim != NODE_FEAT_DIM:
        raise CheckpointLoadError(
            "incompatible_checkpoint",
            f"Expected node_feat_dim={NODE_FEAT_DIM}, got {feat_dim}",
        )
    arch_ver = str(cfg.get("arch_version") or "v3_pure_gnn")
    if arch_ver not in {"v3_pure_gnn", "v2_gnn", "legacy"}:
        raise CheckpointLoadError("incompatible_checkpoint", f"Unsupported arch_version={arch_ver}")

    try:
        model = GraphRiskGNN(
            node_feat_dim=feat_dim,
            d_l=int(cfg.get("d_l", 64)),
            t_steps=int(cfg.get("t_steps", 3)),
            ablation_mode=cfg.get("ablation_mode", "full"),
        )
        model.load_state_dict(payload["state_dict"], strict=True)
    except Exception as exc:
        raise CheckpointLoadError("incompatible_checkpoint", f"Incompatible state_dict/config: {exc}") from exc

    raw_th = payload.get("risk_threshold")
    if raw_th is not None:
        try:
            th_val = float(raw_th)
            if math.isfinite(th_val) and 0.0 < th_val < 1.0:
                model.risk_threshold = th_val  # type: ignore[attr-defined]
                model.risk_threshold_source = str(payload.get("risk_threshold_source") or "checkpoint_validation")  # type: ignore[attr-defined]
            else:
                model.risk_threshold = 0.50  # type: ignore[attr-defined]
                model.risk_threshold_source = "default_0.50"  # type: ignore[attr-defined]
        except (TypeError, ValueError):
            model.risk_threshold = 0.50  # type: ignore[attr-defined]
            model.risk_threshold_source = "default_0.50"  # type: ignore[attr-defined]
    else:
        model.risk_threshold = 0.50  # type: ignore[attr-defined]
        model.risk_threshold_source = "default_0.50"  # type: ignore[attr-defined]

    model.checkpoint_sha256 = _sha256_file_bytes(ckpt)  # type: ignore[attr-defined]
    model.arch_version = arch_ver  # type: ignore[attr-defined]
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    _MODEL_SINGLETON_CACHE[cache_key] = model
    return model


def load_cached_finhrm_gnn(
    checkpoint_path: Path | str | None = None,
    *,
    device: str = "cpu",
) -> GraphRiskGNN | None:
    """Load and cache GraphRiskGNN singleton; return None if checkpoint is absent or invalid."""
    try:
        return load_cached_finhrm_gnn_checked(checkpoint_path=checkpoint_path, device=device)
    except CheckpointLoadError:
        return None


load_cached_risk_gnn = load_cached_finhrm_gnn


def score_evidence_context_gnn(
    context: EvidenceContext | dict[str, Any],
    finding: dict[str, Any] | None = None,
    checkpoint_path: Path | str | None = None,
) -> dict[str, Any]:
    """Score an EvidenceContext with GraphRiskGNN (<10ms singleton inference).

    If the trained checkpoint does not exist on disk, returns `model_status="unavailable"`
    honestly without fabricating predictions.
    """
    t0 = time.perf_counter()
    ctx = context if isinstance(context, EvidenceContext) else EvidenceContext.model_validate(context)

    # Prefer CPU for tiny audit subgraphs (<256 nodes) to avoid PCIe transfer overhead (<5ms);
    # use warm CUDA automatically for larger subgraphs when available.
    infer_device = (
        "cuda"
        if (len(ctx.nodes) >= 256 and torch.cuda.is_available() and torch.cuda.is_initialized())
        else "cpu"
    )
    load_error: str | None = None
    load_error_detail: str | None = None
    try:
        model = load_cached_finhrm_gnn_checked(checkpoint_path=checkpoint_path, device=infer_device)
    except CheckpointLoadError as exc:
        model = None
        load_error = exc.code
        load_error_detail = str(exc)
    except Exception as exc:
        model = None
        load_error = "corrupt_checkpoint"
        load_error_detail = type(exc).__name__

    if model is None:
        return {
            "model_status": "unavailable",
            "model_error": load_error or "missing_checkpoint",
            "model_error_detail": load_error_detail or "",
            "node_scores": {},
            "company_scores": {},
            "max_gnn_risk": 0.0,
            "risk_threshold": 0.50,
            "risk_threshold_source": "default_0.50",
            "checkpoint_sha256": None,
            "top_explanation_path": [],
            "hl_pointer_trace": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    risk_th = float(getattr(model, "risk_threshold", 0.50))
    risk_th_src = str(getattr(model, "risk_threshold_source", "default_0.50"))
    ckpt_sha = getattr(model, "checkpoint_sha256", None)

    if not ctx.nodes:
        return {
            "model_status": "loaded",
            "model_error": None,
            "node_scores": {},
            "company_scores": {},
            "max_gnn_risk": 0.0,
            "risk_threshold": risk_th,
            "risk_threshold_source": risk_th_src,
            "checkpoint_sha256": ckpt_sha,
            "top_explanation_path": [],
            "hl_pointer_trace": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    sample = featurize_evidence_context(ctx, finding=finding)
    batch = collate_subgraphs([sample], device=infer_device)
    v_cnt = len(sample.node_ids)
    has_edges = bool(sample.raw_edge_ids and sample.edge_src)

    if has_edges:
        with torch.enable_grad():
            edge_w = batch["edge_mask"].clone().detach().requires_grad_(True)
            out = model(
                batch,
                edge_weights=edge_w,
            )
            comp_indices = [
                i for i, lbl in enumerate(sample.node_labels) if lbl == LABEL_TO_IDX["Company"]
            ]
            if comp_indices:
                comp_t = torch.tensor(comp_indices, device=edge_w.device, dtype=torch.long)
                best_local = int(out["node_risk_prob"][0, comp_t].argmax().item())
                tgt_i = comp_indices[best_local]
            else:
                tgt_i = int(out["node_risk_prob"][0, :v_cnt].argmax().item())

            target_scalar = (
                out["node_risk_logits"][0, tgt_i]
                + out["ans_logits"][0, tgt_i]
                + out["node_risk_prob"][0, :v_cnt].max()
            )
            grads = torch.autograd.grad(
                target_scalar,
                edge_w,
                retain_graph=False,
                create_graph=False,
                allow_unused=True,
            )[0]
            attr_vec = (
                torch.zeros_like(edge_w[0]).cpu()
                if grads is None
                else (grads[0] * edge_w[0]).abs().detach().cpu()
            )
        top_path, _ = _beam_search_path(sample, attr_vec, tgt_i, beam_width=8, max_hops=4)
    else:
        with torch.no_grad():
            out = model(batch)
        tgt_i = int(out["node_risk_prob"][0, :v_cnt].argmax().item())
        top_path = [sample.node_ids[tgt_i]]

    risk_100 = out["gnn_risk_100"][0, :v_cnt].detach().cpu().tolist()

    node_scores: dict[str, float] = {}
    company_scores: dict[str, float] = {}
    for idx, node in enumerate(ctx.nodes):
        score_val = round(float(risk_100[idx]), 2)
        node_scores[node.id] = score_val
        if "Company" in node.labels:
            sprops = _safe_props(node.properties)
            tax_key = str(sprops.get("tax_id") or "")
            if not tax_key and node.id.startswith("Company:"):
                tax_key = node.id.split(":", 1)[1]
            if not tax_key:
                tax_key = node.id
            company_scores[tax_key] = max(company_scores.get(tax_key, 0.0), score_val)

    max_gnn_risk = round(
        max(company_scores.values(), default=max(node_scores.values(), default=0.0)),
        2,
    )

    return {
        "model_status": "loaded",
        "model_error": None,
        "node_scores": node_scores,
        "company_scores": company_scores,
        "max_gnn_risk": max_gnn_risk,
        "risk_threshold": risk_th,
        "risk_threshold_source": risk_th_src,
        "checkpoint_sha256": ckpt_sha,
        "top_explanation_path": top_path,
        "hl_pointer_trace": [],
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
