"""Subgraph-batched real-data training & 3-way ablation benchmark for GraphRiskGNN.

Trains from scratch on 100% REAL corporate, public-spend, sanction, and AML graphs:
1. ICIJ Offshore Leaks (`DU LIEU KIEM TRA/25-11/real_datasets/full-oldb.LATEST.zip`)
2. UK HMRC Spending >£25k (`HMRC_spending_over_25000_for_August_2026.csv`) + OpenSanctions (`targets.simple.csv`)
3. Elliptic Bitcoin AML Graph (`yhoma/elliptic-bitcoin-dataset` via Hugging Face Hub)

Ablation configurations evaluated in a single GPU run on RTX 4050:
1. `MLP_NoGraph` (node features only, no message passing)
2. `GNN_NoRule` (single-pass multi-relational GNN without symbolic domain/escrow penalty)
3. `GNN_Reichenbach_Full` (GraphRiskGNN: RelationalNBFNet + RelationalRiskEncoder + Symbolic T-norm + L_rule)
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
import copy
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any
import zipfile

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Tang_3_Multi_Agent.gnn_hrm import (  # noqa: E402
    AblationMode,
    DEFAULT_CHECKPOINT_PATH,
    FORBIDDEN_INPUT_KEYS,
    GraphRiskGNN,
    LABEL_TO_IDX,
    MAX_PROGRAM_STEPS,
    NUM_BASE_RELATIONS,
    OP_TO_IDX,
    REL_TARGET_LABEL_IDX,
    SubgraphSample,
    clear_gnn_singleton_cache,
    collate_subgraphs,
    count_parameters,
    extract_explanation_path,
    featurize_evidence_context,
    relation_index,
    score_evidence_context_gnn,
)
from Tang_3_Multi_Agent.models import EvidenceContext, EvidenceEdge, EvidenceNode  # noqa: E402

REAL_DATA_DIR = REPO_ROOT / "DU LIEU KIEM TRA" / "25-11" / "real_datasets"
HF_CACHE_DIR = REPO_ROOT / "DU LIEU KIEM TRA" / "26-11" / "hf_cache"
ABLATION_OUT_PATH = REPO_ROOT / "DU LIEU KIEM TRA" / "18-12" / "gnn_ablation_results.json"
RESULT_DIR = REPO_ROOT / "Tang_3_Multi_Agent" / "train_model" / "result" / "finhrm_gnn"
METRICS_OUT_PATH = RESULT_DIR / "training_metrics.json"

ID_QUERY_TYPES: tuple[str, ...] = ("1p", "2p", "3p", "2i", "2in")
OOD_QUERY_TYPES: tuple[str, ...] = ("4p",)
ALL_QUERY_TYPES: tuple[str, ...] = ID_QUERY_TYPES + OOD_QUERY_TYPES

_NORM_RE = re.compile(r"[^A-Z0-9]+")


def _norm_name(text: str) -> str:
    return _NORM_RE.sub(" ", str(text or "").upper()).strip()


def _assert_no_forbidden_keys(ctx: EvidenceContext) -> None:
    for n in ctx.nodes:
        bad = {k.lower() for k in n.properties} & FORBIDDEN_INPUT_KEYS
        if bad:
            raise ValueError(f"Forbidden key leaked in node {n.id}: {bad}")
    for e in ctx.edges:
        bad = {k.lower() for k in e.properties} & FORBIDDEN_INPUT_KEYS
        if bad:
            raise ValueError(f"Forbidden key leaked in edge {e.id}: {bad}")


@dataclass
class QueryTaskRecord:
    """Single real subgraph + verified compositional query + external node risk labels."""

    record_id: str
    source_dataset: str
    split: str  # "train" | "val" | "test"
    query_type: str  # "1p" | "2p" | "3p" | "2i" | "2in" | "4p"
    sample: SubgraphSample
    gold_answer_indices: list[int]
    intermediate_targets: dict[int, list[int]]  # step_idx -> gold node indices
    node_risk_targets: list[float]              # len V (0.0 or 1.0)
    node_risk_mask: list[bool]                  # len V (True if ground-truth risk known)


# ---------------------------------------------------------------------------
# 1. Real Dataset Loaders (ICIJ + HMRC + OpenSanctions + Elliptic AML)
# ---------------------------------------------------------------------------

def load_opensanctions_names(targets_csv: Path, max_rows: int = 120_000) -> tuple[set[str], int]:
    """Load real sanctioned entity & officer names from OpenSanctions targets.simple.csv."""
    names: set[str] = set()
    rows_read = 0
    if not targets_csv.is_file():
        return names, 0

    with targets_csv.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows_read += 1
            primary = _norm_name(row.get("name") or "")
            if len(primary) >= 6:
                names.add(primary)
            for alias in str(row.get("aliases") or "").split(";"):
                an = _norm_name(alias)
                if len(an) >= 7:
                    names.add(an)
            if rows_read >= max_rows:
                break
    return names, rows_read


def extract_icij_real_subgraphs(
    zip_path: Path,
    sanctioned_names: set[str],
    *,
    rng: random.Random,
    max_entities: int = 36_000,
    target_subgraphs: int = 340,
    include_icij_intermediary_as_bank: bool = False,
) -> tuple[list[tuple[EvidenceContext, dict[str, float], str]], dict[str, Any]]:
    """Extract connected multi-relational corporate subgraphs from ICIJ Offshore Leaks."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"Required real ICIJ dataset missing: {zip_path}")

    entities: dict[str, tuple[str, str, bool]] = {}  # nid -> (name, jurisdiction, is_adverse)
    adverse_statuses = {"DEFAULTED", "REVOKED", "IN LIQUIDATION", "STRUCK OFF", "DISSOLVED"}
    sanction_hits = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        with io.TextIOWrapper(zf.open("nodes-entities.csv"), encoding="utf-8", errors="ignore") as fh:
            reader = csv.reader(fh)
            header = next(reader)
            col = {k: i for i, k in enumerate(header)}
            i_id = col["node_id"]
            i_name = col["name"]
            i_jur = col["jurisdiction"]
            i_status = col["status"]
            i_struck = col["struck_off_date"]
            for row in reader:
                if len(row) <= max(i_id, i_name, i_status):
                    continue
                nid = row[i_id].strip()
                name = row[i_name].strip()
                if not nid or not name:
                    continue
                jur = row[i_jur].strip() or "UNK"
                st = row[i_status].strip().upper()
                struck = row[i_struck].strip() if i_struck < len(row) else ""
                norm_n = _norm_name(name)
                in_sanc = len(norm_n) >= 6 and norm_n in sanctioned_names
                if in_sanc:
                    sanction_hits += 1
                is_adv = in_sanc or (st in adverse_statuses) or bool(struck)
                entities[nid] = (name[:80], jur[:16], is_adv)
                if len(entities) >= max_entities:
                    break

        # Scan relationships incident to loaded entities across officer_of, registered_address, intermediary_of
        adj_entity: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        needed_officers: set[str] = set()
        needed_addrs: set[str] = set()
        needed_interms: set[str] = set()
        rel_counts: dict[str, int] = defaultdict(int)

        with io.TextIOWrapper(zf.open("relationships.csv"), encoding="utf-8", errors="ignore") as fh:
            reader = csv.reader(fh)
            header = next(reader)
            col = {k: i for i, k in enumerate(header)}
            i_s, i_e, i_t = col["node_id_start"], col["node_id_end"], col["rel_type"]
            for row in reader:
                if len(row) <= max(i_s, i_e, i_t):
                    continue
                s_id, e_id, r_type = row[i_s].strip(), row[i_e].strip(), row[i_t].strip()
                if r_type == "registered_address" and s_id in entities:
                    if len(adj_entity[s_id]) < 14:
                        adj_entity[s_id].append((e_id, "Address", "REGISTERED_AT"))
                        needed_addrs.add(e_id)
                        rel_counts["REGISTERED_AT"] += 1
                elif r_type == "intermediary_of" and e_id in entities:
                    if len(adj_entity[e_id]) < 14:
                        if include_icij_intermediary_as_bank:
                            adj_entity[e_id].append((s_id, "BankAccount", "USES_BANK"))
                            rel_counts["USES_BANK"] += 1
                        else:
                            adj_entity[e_id].append((s_id, "Other", "INTERMEDIARY_OF"))
                            rel_counts["INTERMEDIARY_OF"] += 1
                        needed_interms.add(s_id)
                elif r_type == "officer_of" and e_id in entities:
                    if len(adj_entity[e_id]) < 14:
                        adj_entity[e_id].append((s_id, "Person", "DIRECTS"))
                        needed_officers.add(s_id)
                        rel_counts["DIRECTS"] += 1

        def _load_names(csv_name: str, target_ids: set[str], name_col: str) -> dict[str, str]:
            out: dict[str, str] = {}
            if not target_ids:
                return out
            with io.TextIOWrapper(zf.open(csv_name), encoding="utf-8", errors="ignore") as nfh:
                rd = csv.reader(nfh)
                hdr = next(rd)
                cmap = {k: idx for idx, k in enumerate(hdr)}
                idx_id, idx_nm = cmap["node_id"], cmap[name_col]
                for r in rd:
                    if len(r) > max(idx_id, idx_nm) and r[idx_id] in target_ids:
                        out[r[idx_id]] = r[idx_nm].strip()[:80]
                        if len(out) >= len(target_ids):
                            break
            return out

        officer_names = _load_names("nodes-officers.csv", needed_officers, "name")
        addr_names = _load_names("nodes-addresses.csv", needed_addrs, "address")
        interm_names = _load_names("nodes-intermediaries.csv", needed_interms, "name")

    # Build reverse index from shared hubs (Person/Address/Intermediary) -> Entities
    hub_to_entities: dict[tuple[str, str], list[str]] = defaultdict(list)
    for ent_id, links in adj_entity.items():
        for hub_id, hub_lbl, _rel in links:
            hub_to_entities[(hub_lbl, hub_id)].append(ent_id)

    # Identify connected multi-entity clusters via BFS
    visited_ents: set[str] = set()
    candidate_ents = [eid for eid, links in adj_entity.items() if len(links) >= 2]
    rng.shuffle(candidate_ents)

    subgraphs: list[tuple[EvidenceContext, dict[str, float], str]] = []
    for seed_ent in candidate_ents:
        if len(subgraphs) >= target_subgraphs:
            break
        if seed_ent in visited_ents:
            continue

        # 2-hop corporate neighborhood expansion
        cluster_ents: list[str] = []
        q: deque[str] = deque([seed_ent])
        seen_local: set[str] = {seed_ent}
        while q and len(cluster_ents) < 22:
            cur_e = q.popleft()
            cluster_ents.append(cur_e)
            for hub_id, hub_lbl, _rel in adj_entity.get(cur_e, ()):
                co_ents = hub_to_entities.get((hub_lbl, hub_id), [])
                for nbr_e in co_ents[:8]:
                    if nbr_e not in seen_local and len(seen_local) < 26:
                        seen_local.add(nbr_e)
                        q.append(nbr_e)

        if len(cluster_ents) < 4:
            continue
        visited_ents.update(cluster_ents)

        nodes_map: dict[str, EvidenceNode] = {}
        edges_list: list[EvidenceEdge] = []
        risk_labels: dict[str, float] = {}
        edge_seq = 0

        # Track intermediary fanout in this subgraph
        interm_fanout: dict[str, list[str]] = defaultdict(list)
        for eid in cluster_ents:
            for hub_id, hub_lbl, _rel in adj_entity.get(eid, ()):
                if hub_lbl == "BankAccount":
                    interm_fanout[hub_id].append(eid)

        for eid in cluster_ents:
            ename, jur, is_adv = entities[eid]
            comp_nid = f"Company:ICIJ-{eid}"
            # Keep properties strictly free of status/adverse ground-truth flags!
            nodes_map[comp_nid] = EvidenceNode(
                id=comp_nid,
                labels=["Company"],
                properties={"tax_id": f"ICIJ-{eid}", "name": ename},
            )
            # Determine structural cluster corroboration + real adverse/sanction status
            shared_count = sum(
                1
                for hub_id, hub_lbl, _ in adj_entity.get(eid, ())
                if len(hub_to_entities.get((hub_lbl, hub_id), ())) >= 2
            )
            risk_labels[comp_nid] = 1.0 if (is_adv and shared_count >= 1) else 0.0

            if jur and jur != "UNK" and len(nodes_map) < 76:
                sec_nid = f"Sector:JUR-{jur}"
                if sec_nid not in nodes_map:
                    nodes_map[sec_nid] = EvidenceNode(
                        id=sec_nid,
                        labels=["Sector"],
                        properties={"code": f"JUR-{jur}", "name": jur},
                    )
                edge_seq += 1
                edges_list.append(
                    EvidenceEdge(
                        id=f"icij-e-{seed_ent}-{edge_seq}",
                        source=comp_nid,
                        target=sec_nid,
                        type="OPERATES_IN",
                    )
                )

            for hub_id, hub_lbl, rel_type in adj_entity.get(eid, ()):
                if len(nodes_map) >= 82 and f"{hub_lbl}:ICIJ-{hub_id}" not in nodes_map:
                    continue
                hub_nid = f"{hub_lbl}:ICIJ-{hub_id}"
                if hub_nid not in nodes_map:
                    if hub_lbl == "Person":
                        hname = officer_names.get(hub_id, f"Officer-{hub_id}")
                        props = {"uid": f"ICIJ-{hub_id}", "name": hname}
                    elif hub_lbl == "Address":
                        hname = addr_names.get(hub_id, f"Addr-{hub_id}")
                        props = {"address_key": f"ICIJ-{hub_id}", "name": hname}
                    else:
                        hname = interm_names.get(hub_id, f"Interm-{hub_id}")
                        # High-fanout licensed corporate agent with mostly active companies -> legitimate gateway
                        fan_ents = interm_fanout.get(hub_id, [])
                        active_ratio = (
                            sum(1 for x in fan_ents if not entities[x][2]) / max(1, len(fan_ents))
                        )
                        if len(fan_ents) >= 8 and active_ratio >= 0.75:
                            hname = f"{hname} CORPORATE ESCROW GATEWAY"
                            for x_eid in fan_ents:
                                if not entities[x_eid][2]:
                                    risk_labels[f"Company:ICIJ-{x_eid}"] = 0.0
                        props = {"account_number": f"ICIJ-{hub_id}", "bank_name": hname}
                    nodes_map[hub_nid] = EvidenceNode(
                        id=hub_nid,
                        labels=[hub_lbl],
                        properties=props,
                    )

                edge_seq += 1
                if rel_type == "DIRECTS":
                    src_id, dst_id = hub_nid, comp_nid
                else:
                    src_id, dst_id = comp_nid, hub_nid
                edges_list.append(
                    EvidenceEdge(
                        id=f"icij-e-{seed_ent}-{edge_seq}",
                        source=src_id,
                        target=dst_id,
                        type=rel_type,
                    )
                )

        if len(nodes_map) >= 10 and len(edges_list) >= 8:
            ctx = EvidenceContext(
                finding_id=f"ICIJ-SUB-{seed_ent}",
                nodes=list(nodes_map.values()),
                edges=edges_list,
            )
            _assert_no_forbidden_keys(ctx)
            split_hash = int(hashlib.sha256(f"icij:{seed_ent}".encode()).hexdigest()[:8], 16) % 100
            split = "train" if split_hash < 70 else ("val" if split_hash < 85 else "test")
            subgraphs.append((ctx, risk_labels, split))

    stats = {
        "entities_loaded": len(entities),
        "opensanctions_entity_hits": sanction_hits,
        "relationship_counts": dict(rel_counts),
        "subgraphs_built": len(subgraphs),
    }
    return subgraphs, stats


def extract_hmrc_real_subgraphs(
    hmrc_csv: Path,
    sanctioned_names: set[str],
    *,
    rng: random.Random,
    target_subgraphs: int = 160,
) -> tuple[list[tuple[EvidenceContext, dict[str, float], str]], dict[str, Any]]:
    """Extract real UK HMRC >£25k public procurement subgraphs."""
    if not hmrc_csv.is_file():
        raise FileNotFoundError(f"Required real HMRC dataset missing: {hmrc_csv}")

    rows_by_area: dict[str, list[dict[str, str]]] = defaultdict(list)
    total_rows = 0
    with hmrc_csv.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            supplier = str(row.get("Supplier") or "").strip()
            tx_num = str(row.get("Transaction number") or "").strip()
            if not supplier or not tx_num:
                continue
            total_rows += 1
            area = str(row.get("Expense area") or "GENERAL").strip() or "GENERAL"
            rows_by_area[area].append(row)

    area_keys = sorted(rows_by_area.keys())
    rng.shuffle(area_keys)
    subgraphs: list[tuple[EvidenceContext, dict[str, float], str]] = []
    chunk_idx = 0

    for area in area_keys:
        area_rows = rows_by_area[area]
        for start in range(0, len(area_rows), 14):
            if len(subgraphs) >= target_subgraphs:
                break
            batch_rows = area_rows[start : start + 14]
            if len(batch_rows) < 4:
                continue
            chunk_idx += 1
            nodes_map: dict[str, EvidenceNode] = {}
            edges_list: list[EvidenceEdge] = []
            risk_labels: dict[str, float] = {}
            edge_seq = 0

            sec_code = re.sub(r"[^A-Z0-9]+", "_", area.upper()).strip("_")[:24] or "SEC"
            sec_nid = f"Sector:HMRC-{sec_code}"
            nodes_map[sec_nid] = EvidenceNode(
                id=sec_nid,
                labels=["Sector"],
                properties={"code": f"HMRC-{sec_code}", "name": area[:60]},
            )

            supplier_tx_counts: dict[str, int] = defaultdict(int)
            supplier_missing_pc: dict[str, bool] = defaultdict(bool)
            supplier_has_po: dict[str, bool] = defaultdict(bool)

            for r in batch_rows:
                sup_raw = str(r.get("Supplier") or "").strip()
                sup_code = hashlib.sha1(sup_raw.encode("utf-8")).hexdigest()[:10].upper()
                supplier_tx_counts[sup_code] += 1
                pc = str(r.get("Supplier Postcode") or "").strip().upper()
                if not pc or pc in {"NONE", "NA", "N/A", "REDACTED", "FOREIGN"}:
                    supplier_missing_pc[sup_code] = True
                desc = (str(r.get("Description") or "") + " " + str(r.get("Expense type") or "")).upper()
                if any(k in desc for k in ("CONTRACT", "PROJECT", "FRAMEWORK", "LICENCE", "MANAGED")):
                    supplier_has_po[sup_code] = True

            for r_i, r in enumerate(batch_rows):
                dept = str(r.get("Entity") or "HMRC").strip() or "HMRC"
                dept_code = re.sub(r"[^A-Z0-9]+", "_", dept.upper()).strip("_")[:16] or "HMRC"
                buyer_nid = f"Company:UKGOV-{dept_code}"
                if buyer_nid not in nodes_map:
                    nodes_map[buyer_nid] = EvidenceNode(
                        id=buyer_nid,
                        labels=["Company"],
                        properties={"tax_id": f"UKGOV-{dept_code}", "name": f"{dept} TREASURY GATEWAY"},
                    )
                    risk_labels[buyer_nid] = 0.0  # Government buyer hub is legitimate

                sup_raw = str(r.get("Supplier") or "").strip()
                sup_code = hashlib.sha1(sup_raw.encode("utf-8")).hexdigest()[:10].upper()
                sup_nid = f"Company:SUP-{sup_code}"
                if sup_nid not in nodes_map:
                    nodes_map[sup_nid] = EvidenceNode(
                        id=sup_nid,
                        labels=["Company"],
                        properties={"tax_id": f"SUP-{sup_code}", "name": sup_raw[:70]},
                    )
                    edge_seq += 1
                    edges_list.append(
                        EvidenceEdge(
                            id=f"hmrc-e-{chunk_idx}-{edge_seq}",
                            source=sup_nid,
                            target=sec_nid,
                            type="OPERATES_IN",
                        )
                    )

                try:
                    amt = abs(float(str(r.get("Amount") or "0").replace(",", "")))
                except ValueError:
                    amt = 25000.0

                tx_num = str(r.get("Transaction number") or f"{chunk_idx}-{r_i}").strip()
                inv_nid = f"Invoice:HMRC-{tx_num}-{r_i}"
                nodes_map[inv_nid] = EvidenceNode(
                    id=inv_nid,
                    labels=["Invoice"],
                    properties={"invoice_key": f"HMRC-{tx_num}-{r_i}", "total_amount": round(amt, 2)},
                )
                edge_seq += 1
                edges_list.append(
                    EvidenceEdge(
                        id=f"hmrc-e-{chunk_idx}-{edge_seq}",
                        source=sup_nid,
                        target=inv_nid,
                        type="ISSUED",
                        properties={"amount": round(amt, 2)},
                    )
                )
                edge_seq += 1
                edges_list.append(
                    EvidenceEdge(
                        id=f"hmrc-e-{chunk_idx}-{edge_seq}",
                        source=inv_nid,
                        target=buyer_nid,
                        type="RECEIVED_BY",
                        properties={"amount": round(amt, 2)},
                    )
                )

                pc = str(r.get("Supplier Postcode") or "").strip().upper()
                if pc and pc not in {"NONE", "NA", "N/A"} and len(nodes_map) < 76:
                    pc_clean = re.sub(r"[^A-Z0-9]+", "", pc)[:12]
                    if pc_clean:
                        addr_nid = f"Address:UKPC-{pc_clean}"
                        if addr_nid not in nodes_map:
                            nodes_map[addr_nid] = EvidenceNode(
                                id=addr_nid,
                                labels=["Address"],
                                properties={"address_key": f"UKPC-{pc_clean}", "name": pc},
                            )
                        edge_seq += 1
                        edges_list.append(
                            EvidenceEdge(
                                id=f"hmrc-e-{chunk_idx}-{edge_seq}",
                                source=sup_nid,
                                target=addr_nid,
                                type="REGISTERED_AT",
                            )
                        )

                if supplier_has_po[sup_code] and len(nodes_map) < 78:
                    po_nid = f"PurchaseOrder:PO-{sup_code}"
                    grn_nid = f"GoodsReceipt:GRN-{sup_code}"
                    if po_nid not in nodes_map:
                        nodes_map[po_nid] = EvidenceNode(
                            id=po_nid,
                            labels=["PurchaseOrder"],
                            properties={"po_number": f"PO-{sup_code}"},
                        )
                        nodes_map[grn_nid] = EvidenceNode(
                            id=grn_nid,
                            labels=["GoodsReceipt"],
                            properties={"receipt_number": f"GRN-{sup_code}"},
                        )
                        edge_seq += 1
                        edges_list.append(
                            EvidenceEdge(
                                id=f"hmrc-e-{chunk_idx}-{edge_seq}",
                                source=grn_nid,
                                target=po_nid,
                                type="FULFILLS",
                            )
                        )
                    edge_seq += 1
                    edges_list.append(
                        EvidenceEdge(
                            id=f"hmrc-e-{chunk_idx}-{edge_seq}",
                            source=inv_nid,
                            target=po_nid,
                            type="REFERENCES_PO",
                        )
                    )

                norm_sup = _norm_name(sup_raw)
                in_sanc = len(norm_sup) >= 6 and norm_sup in sanctioned_names
                unbacked_anomaly = (
                    (not supplier_has_po[sup_code])
                    and (supplier_missing_pc[sup_code] or supplier_tx_counts[sup_code] >= 3)
                )
                risk_labels[sup_nid] = 1.0 if (in_sanc or unbacked_anomaly) else 0.0

            if len(nodes_map) >= 8 and len(edges_list) >= 8:
                ctx = EvidenceContext(
                    finding_id=f"HMRC-SUB-{chunk_idx}",
                    nodes=list(nodes_map.values()),
                    edges=edges_list,
                )
                _assert_no_forbidden_keys(ctx)
                split_h = int(hashlib.sha256(f"hmrc:{area}:{start}".encode()).hexdigest()[:8], 16) % 100
                split = "train" if split_h < 70 else ("val" if split_h < 85 else "test")
                subgraphs.append((ctx, risk_labels, split))

    return subgraphs, {"total_hmrc_rows": total_rows, "subgraphs_built": len(subgraphs)}


def extract_elliptic_aml_subgraphs(
    cache_dir: Path,
    *,
    rng: random.Random,
    target_subgraphs: int = 400,
) -> tuple[list[tuple[EvidenceContext, dict[str, float], str]], dict[str, Any]]:
    """Load real Elliptic Bitcoin AML dataset via Hugging Face Hub and extract subgraphs."""
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    classes_path = Path(
        hf_hub_download(
            "yhoma/elliptic-bitcoin-dataset",
            "elliptic_txs_classes.csv",
            repo_type="dataset",
            cache_dir=str(cache_dir),
        )
    )
    edges_path = Path(
        hf_hub_download(
            "yhoma/elliptic-bitcoin-dataset",
            "elliptic_txs_edgelist.csv",
            repo_type="dataset",
            cache_dir=str(cache_dir),
        )
    )

    tx_class: dict[str, str] = {}
    with classes_path.open("r", encoding="utf-8", errors="ignore") as fh:
        rd = csv.reader(fh)
        next(rd, None)
        for row in rd:
            if len(row) >= 2:
                tx_class[row[0].strip()] = row[1].strip()

    out_adj: dict[str, list[str]] = defaultdict(list)
    in_adj: dict[str, list[str]] = defaultdict(list)
    edge_count = 0
    with edges_path.open("r", encoding="utf-8", errors="ignore") as fh:
        rd = csv.reader(fh)
        next(rd, None)
        for row in rd:
            if len(row) >= 2:
                u, v = row[0].strip(), row[1].strip()
                out_adj[u].append(v)
                in_adj[v].append(u)
                edge_count += 1

    # Connected components for zero-leakage train/val/test partitioning
    illicit_seeds = [tx for tx, c in tx_class.items() if c == "1" and (out_adj[tx] or in_adj[tx])]
    licit_seeds = [tx for tx, c in tx_class.items() if c == "2" and (out_adj[tx] or in_adj[tx])]
    rng.shuffle(illicit_seeds)
    rng.shuffle(licit_seeds)

    # Interleave illicit and licit seeds for balanced multi-hop AML subgraph extraction
    interleaved_seeds: list[str] = []
    for a, b in zip(illicit_seeds[: target_subgraphs], licit_seeds[: target_subgraphs]):
        interleaved_seeds.append(a)
        interleaved_seeds.append(b)

    claimed_nodes: set[str] = set()
    subgraphs: list[tuple[EvidenceContext, dict[str, float], str]] = []

    for seed_tx in interleaved_seeds:
        if len(subgraphs) >= target_subgraphs:
            break
        if seed_tx in claimed_nodes:
            continue

        # Expand 2-3 hops around seed_tx without touching previously claimed split nodes
        local_txs: list[str] = []
        q: deque[str] = deque([seed_tx])
        seen: set[str] = {seed_tx}
        while q and len(local_txs) < 24:
            cur = q.popleft()
            local_txs.append(cur)
            nbrs = out_adj.get(cur, [])[:6] + in_adj.get(cur, [])[:6]
            for nb in nbrs:
                if nb not in seen and nb not in claimed_nodes and len(seen) < 26:
                    seen.add(nb)
                    q.append(nb)

        if len(local_txs) < 5:
            continue
        local_set = set(local_txs)
        labeled_in_sub = sum(1 for tx in local_txs if tx_class.get(tx) in {"1", "2"})
        if labeled_in_sub < 2:
            continue

        nodes_map: dict[str, EvidenceNode] = {}
        edges_list: list[EvidenceEdge] = []
        risk_labels: dict[str, float] = {}
        edge_seq = 0

        for tx in local_txs:
            cid = f"Company:ELP-{tx}"
            nodes_map[cid] = EvidenceNode(
                id=cid,
                labels=["Company"],
                properties={"tax_id": f"ELP-{tx}", "name": f"BTC-Entity-{tx}"},
            )
            cls = tx_class.get(tx, "unknown")
            if cls == "1":
                risk_labels[cid] = 1.0  # Real illicit AML transaction
            elif cls == "2":
                risk_labels[cid] = 0.0  # Real licit transaction

        for u in local_txs:
            for v in out_adj.get(u, ()):
                if v not in local_set or len(nodes_map) >= 82:
                    continue
                inv_id = f"Invoice:ELP-{u}-{v}"
                if inv_id not in nodes_map:
                    # Deterministic flow proxy from real network fanout asymmetry
                    deg_weight = float(1000 * max(1, len(out_adj[u]) + len(in_adj[v])))
                    nodes_map[inv_id] = EvidenceNode(
                        id=inv_id,
                        labels=["Invoice"],
                        properties={"invoice_key": f"ELP-{u}-{v}", "total_amount": deg_weight},
                    )
                edge_seq += 1
                edges_list.append(
                    EvidenceEdge(
                        id=f"elp-e-{seed_tx}-{edge_seq}",
                        source=f"Company:ELP-{u}",
                        target=inv_id,
                        type="ISSUED",
                    )
                )
                edge_seq += 1
                edges_list.append(
                    EvidenceEdge(
                        id=f"elp-e-{seed_tx}-{edge_seq}",
                        source=inv_id,
                        target=f"Company:ELP-{v}",
                        type="RECEIVED_BY",
                    )
                )

            # Shared consolidation wallet hub when >=2 local predecessors merge into u
            local_preds = [p for p in in_adj.get(u, ()) if p in local_set]
            if len(local_preds) >= 2 and len(nodes_map) < 82:
                bank_id = f"BankAccount:ELP-POOL-{u}"
                nodes_map[bank_id] = EvidenceNode(
                    id=bank_id,
                    labels=["BankAccount"],
                    properties={"account_number": f"ELP-POOL-{u}", "bank_name": f"Pool-{u}"},
                )
                for p_tx in local_preds[:5]:
                    edge_seq += 1
                    edges_list.append(
                        EvidenceEdge(
                            id=f"elp-e-{seed_tx}-{edge_seq}",
                            source=f"Company:ELP-{p_tx}",
                            target=bank_id,
                            type="USES_BANK",
                        )
                    )

        if len(nodes_map) >= 8 and len(edges_list) >= 6:
            claimed_nodes.update(local_txs)
            ctx = EvidenceContext(
                finding_id=f"ELP-SUB-{seed_tx}",
                nodes=list(nodes_map.values()),
                edges=edges_list,
            )
            _assert_no_forbidden_keys(ctx)
            split_h = int(hashlib.sha256(f"elp:{seed_tx}".encode()).hexdigest()[:8], 16) % 100
            split = "train" if split_h < 70 else ("val" if split_h < 85 else "test")
            subgraphs.append((ctx, risk_labels, split))

    stats = {
        "total_elliptic_nodes": len(tx_class),
        "total_elliptic_edges": edge_count,
        "illicit_count": sum(1 for c in tx_class.values() if c == "1"),
        "licit_count": sum(1 for c in tx_class.values() if c == "2"),
        "subgraphs_built": len(subgraphs),
    }
    return subgraphs, stats


# ---------------------------------------------------------------------------
# 2. Compositional Query Synthesis (1p, 2p, 3p, 2i, 2in + Held-Out OOD 4p)
# ---------------------------------------------------------------------------

def _build_rel_adjacency(ctx: EvidenceContext) -> tuple[list[int], dict[int, dict[int, set[int]]]]:
    """Build directed + inverse relation adjacency map: adj[u][rel_idx] -> set(v)."""
    id_to_idx = {n.id: i for i, n in enumerate(ctx.nodes)}
    node_labels = [
        next((LABEL_TO_IDX[lbl] for lbl in n.labels if lbl in LABEL_TO_IDX), LABEL_TO_IDX["Other"])
        for n in ctx.nodes
    ]
    adj: dict[int, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
    for e in ctx.edges:
        u = id_to_idx.get(e.source)
        v = id_to_idx.get(e.target)
        if u is None or v is None:
            continue
        r_fwd = relation_index(e.type, inverse=False)
        r_inv = relation_index(e.type, inverse=True)
        adj[u][r_fwd].add(v)
        adj[v][r_inv].add(u)
    return node_labels, adj


def _step_reach(sources: set[int], rel: int, adj: dict[int, dict[int, set[int]]]) -> set[int]:
    out: set[int] = set()
    for u in sources:
        out.update(adj[u].get(rel, ()))
    return out


def generate_queries_for_subgraph(
    ctx: EvidenceContext,
    risk_map: dict[str, float],
    split: str,
    source_name: str,
    *,
    rng: random.Random,
) -> list[QueryTaskRecord]:
    """Generate verified compositional logic queries over a real subgraph."""
    v_cnt = len(ctx.nodes)
    if v_cnt < 6 or not ctx.edges:
        return []

    node_labels, adj = _build_rel_adjacency(ctx)
    node_risk_targets = [float(risk_map.get(n.id, 0.0)) for n in ctx.nodes]
    node_risk_mask = [n.id in risk_map for n in ctx.nodes]

    # Candidate (anchor, r1, reach1) pairs
    one_hop_list: list[tuple[int, int, set[int]]] = []
    for u, rmap in adj.items():
        for r1, s1 in rmap.items():
            if 1 <= len(s1) <= max(2, v_cnt // 2):
                one_hop_list.append((u, r1, s1))
    if not one_hop_list:
        return []
    rng.shuffle(one_hop_list)

    def _anchor_mask(indices: list[int]) -> list[float]:
        vec = [0.0] * v_cnt
        for idx in indices:
            vec[idx] = 1.0
        return vec

    def _pack_task(
        qtype: str,
        q_idx: int,
        prog: dict[str, Any],
        gold: set[int],
        interm: dict[int, set[int]],
    ) -> QueryTaskRecord:
        prog_with_rule = {**prog, "rule_type": qtype}
        obs_ctx = ctx
        # Realistic incomplete-KG observation: mask 1 redundant edge on ~22% of multi-hop queries
        if qtype != "1p" and len(ctx.edges) >= 8 and rng.random() < 0.22:
            deg_map: dict[str, int] = defaultdict(int)
            for ed in ctx.edges:
                deg_map[ed.source] += 1
                deg_map[ed.target] += 1
            droppable = [
                ed_i
                for ed_i, ed in enumerate(ctx.edges)
                if deg_map[ed.source] >= 2 and deg_map[ed.target] >= 2
            ]
            if droppable:
                drop_idx = rng.choice(droppable)
                obs_ctx = EvidenceContext(
                    finding_id=ctx.finding_id,
                    nodes=ctx.nodes,
                    edges=[ed for ed_i, ed in enumerate(ctx.edges) if ed_i != drop_idx],
                )
        sample = featurize_evidence_context(obs_ctx, finding=None, custom_program=prog_with_rule)
        return QueryTaskRecord(
            record_id=f"{ctx.finding_id}:{qtype}:{q_idx}",
            source_dataset=source_name,
            split=split,
            query_type=qtype,
            sample=sample,
            gold_answer_indices=sorted(gold),
            intermediate_targets={k: sorted(vals) for k, vals in interm.items()},
            node_risk_targets=node_risk_targets,
            node_risk_mask=node_risk_mask,
        )

    tasks: list[QueryTaskRecord] = []

    # 1. 1p: ?X . r1(s, X)
    u0, r1, s1 = one_hop_list[0]
    tasks.append(
        _pack_task(
            "1p",
            0,
            {
                "op_ids": [OP_TO_IDX["ANCHOR"], OP_TO_IDX["PROJ"]],
                "arg1_ids": [0, 0],
                "arg2_ids": [0, 0],
                "rel_ids": [0, r1],
                "target_label_ids": [node_labels[u0], REL_TARGET_LABEL_IDX[r1]],
                "anchor_masks": [_anchor_mask([u0]), []],
                "answer_step": 1,
            },
            s1,
            {1: s1},
        )
    )

    # 2. 2p & 3p (& 4p for held-out OOD test split only!)
    two_hop_cands: list[tuple[int, int, int, set[int], set[int]]] = []
    for u, ra, sa in one_hop_list[:18]:
        cand_rb = {rb for mid in sa for rb in adj[mid].keys()}
        for rb in sorted(cand_rb):
            # Avoid trivial immediate self-inverse backtrack when better hops exist
            if abs(ra - rb) == NUM_BASE_RELATIONS and len(cand_rb) > 1:
                continue
            sb = _step_reach(sa, rb, adj) - {u}
            if 1 <= len(sb) <= max(2, v_cnt // 2):
                two_hop_cands.append((u, ra, rb, sa, sb))
    rng.shuffle(two_hop_cands)

    if two_hop_cands:
        u, ra, rb, sa, sb = two_hop_cands[0]
        tasks.append(
            _pack_task(
                "2p",
                0,
                {
                    "op_ids": [OP_TO_IDX["ANCHOR"], OP_TO_IDX["PROJ"], OP_TO_IDX["PROJ"]],
                    "arg1_ids": [0, 0, 1],
                    "arg2_ids": [0, 0, 0],
                    "rel_ids": [0, ra, rb],
                    "target_label_ids": [
                        node_labels[u],
                        REL_TARGET_LABEL_IDX[ra],
                        REL_TARGET_LABEL_IDX[rb],
                    ],
                    "anchor_masks": [_anchor_mask([u]), [], []],
                    "answer_step": 2,
                },
                sb,
                {1: sa, 2: sb},
            )
        )

    three_hop_cands: list[tuple[int, int, int, int, set[int], set[int], set[int]]] = []
    for u, ra, rb, sa, sb in two_hop_cands[:16]:
        cand_rc = {rc for mid in sb for rc in adj[mid].keys()}
        for rc in sorted(cand_rc):
            if abs(rb - rc) == NUM_BASE_RELATIONS and len(cand_rc) > 1:
                continue
            sc = _step_reach(sb, rc, adj) - {u}
            if 1 <= len(sc) <= max(2, v_cnt // 2):
                three_hop_cands.append((u, ra, rb, rc, sa, sb, sc))
    rng.shuffle(three_hop_cands)

    if three_hop_cands:
        u, ra, rb, rc, sa, sb, sc = three_hop_cands[0]
        tasks.append(
            _pack_task(
                "3p",
                0,
                {
                    "op_ids": [
                        OP_TO_IDX["ANCHOR"],
                        OP_TO_IDX["PROJ"],
                        OP_TO_IDX["PROJ"],
                        OP_TO_IDX["PROJ"],
                    ],
                    "arg1_ids": [0, 0, 1, 2],
                    "arg2_ids": [0, 0, 0, 0],
                    "rel_ids": [0, ra, rb, rc],
                    "target_label_ids": [
                        node_labels[u],
                        REL_TARGET_LABEL_IDX[ra],
                        REL_TARGET_LABEL_IDX[rb],
                        REL_TARGET_LABEL_IDX[rc],
                    ],
                    "anchor_masks": [_anchor_mask([u]), [], [], []],
                    "answer_step": 3,
                },
                sc,
                {1: sa, 2: sb, 3: sc},
            )
        )

    # Strict OOD depth=4 (`4p`): ONLY generated for test split, never seen during training!
    if split == "test" and three_hop_cands:
        for u, ra, rb, rc, sa, sb, sc in three_hop_cands[:10]:
            cand_rd = {rd for mid in sc for rd in adj[mid].keys()}
            found_4p = False
            for rd in sorted(cand_rd):
                if abs(rc - rd) == NUM_BASE_RELATIONS and len(cand_rd) > 1:
                    continue
                sd = _step_reach(sc, rd, adj) - {u}
                if 1 <= len(sd) <= max(2, v_cnt // 2):
                    tasks.append(
                        _pack_task(
                            "4p",
                            0,
                            {
                                "op_ids": [
                                    OP_TO_IDX["ANCHOR"],
                                    OP_TO_IDX["PROJ"],
                                    OP_TO_IDX["PROJ"],
                                    OP_TO_IDX["PROJ"],
                                    OP_TO_IDX["PROJ"],
                                ],
                                "arg1_ids": [0, 0, 1, 2, 3],
                                "arg2_ids": [0, 0, 0, 0, 0],
                                "rel_ids": [0, ra, rb, rc, rd],
                                "target_label_ids": [
                                    node_labels[u],
                                    REL_TARGET_LABEL_IDX[ra],
                                    REL_TARGET_LABEL_IDX[rb],
                                    REL_TARGET_LABEL_IDX[rc],
                                    REL_TARGET_LABEL_IDX[rd],
                                ],
                                "anchor_masks": [_anchor_mask([u]), [], [], [], []],
                                "answer_step": 4,
                            },
                            sd,
                            {1: sa, 2: sb, 3: sc, 4: sd},
                        )
                    )
                    found_4p = True
                    break
            if found_4p:
                break

    # 3. 2i (Intersection) & 2in (Intersection with Negation)
    by_target_set: list[tuple[int, int, set[int]]] = one_hop_list[:30]
    found_2i = False
    found_2in = False
    for i in range(len(by_target_set)):
        u1, r_a, s_a = by_target_set[i]
        t_lbl_a = REL_TARGET_LABEL_IDX[r_a]
        for j in range(i + 1, len(by_target_set)):
            u2, r_b, s_b = by_target_set[j]
            if u1 == u2 and r_a == r_b:
                continue
            if REL_TARGET_LABEL_IDX[r_b] != t_lbl_a:
                continue
            inter = s_a & s_b
            if not found_2i and 1 <= len(inter) < max(len(s_a), len(s_b)) + 1:
                if u1 != u2 or r_a != r_b:
                    tasks.append(
                        _pack_task(
                            "2i",
                            0,
                            {
                                "op_ids": [
                                    OP_TO_IDX["ANCHOR"],
                                    OP_TO_IDX["PROJ"],
                                    OP_TO_IDX["ANCHOR"],
                                    OP_TO_IDX["PROJ"],
                                    OP_TO_IDX["INTERSECT"],
                                ],
                                "arg1_ids": [0, 0, 0, 2, 1],
                                "arg2_ids": [0, 0, 0, 0, 3],
                                "rel_ids": [0, r_a, 0, r_b, 0],
                                "target_label_ids": [
                                    node_labels[u1],
                                    t_lbl_a,
                                    node_labels[u2],
                                    t_lbl_a,
                                    t_lbl_a,
                                ],
                                "anchor_masks": [
                                    _anchor_mask([u1]),
                                    [],
                                    _anchor_mask([u2]),
                                    [],
                                    [],
                                ],
                                "answer_step": 4,
                            },
                            inter,
                            {1: s_a, 3: s_b},
                        )
                    )
                    found_2i = True

            diff_ab = s_a - s_b
            if not found_2in and inter and 1 <= len(diff_ab):
                tasks.append(
                    _pack_task(
                        "2in",
                        0,
                        {
                            "op_ids": [
                                OP_TO_IDX["ANCHOR"],
                                OP_TO_IDX["PROJ"],
                                OP_TO_IDX["ANCHOR"],
                                OP_TO_IDX["PROJ"],
                                OP_TO_IDX["NEGATE"],
                                OP_TO_IDX["INTERSECT"],
                            ],
                            "arg1_ids": [0, 0, 0, 2, 3, 1],
                            "arg2_ids": [0, 0, 0, 0, 0, 4],
                            "rel_ids": [0, r_a, 0, r_b, 0, 0],
                            "target_label_ids": [
                                node_labels[u1],
                                t_lbl_a,
                                node_labels[u2],
                                t_lbl_a,
                                -1,
                                t_lbl_a,
                            ],
                            "anchor_masks": [
                                _anchor_mask([u1]),
                                [],
                                _anchor_mask([u2]),
                                [],
                                [],
                                [],
                            ],
                            "answer_step": 5,
                        },
                        diff_ab,
                        {1: s_a, 3: s_b},
                    )
                )
                found_2in = True
            if found_2i and found_2in:
                break
        if found_2i and found_2in:
            break

    return tasks


# ---------------------------------------------------------------------------
# 3. Training & Comprehensive Evaluation Metrics
# ---------------------------------------------------------------------------

def _make_batch_targets(
    records: list[QueryTaskRecord],
    v_max: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    bsz = len(records)
    y_query = torch.zeros((bsz, v_max), dtype=torch.float32)
    y_interm = torch.zeros((bsz, MAX_PROGRAM_STEPS, v_max), dtype=torch.float32)
    interm_step_mask = torch.zeros((bsz, MAX_PROGRAM_STEPS), dtype=torch.float32)
    y_risk = torch.zeros((bsz, v_max), dtype=torch.float32)
    risk_mask = torch.zeros((bsz, v_max), dtype=torch.float32)

    for b, rec in enumerate(records):
        for g_idx in rec.gold_answer_indices:
            if 0 <= g_idx < v_max:
                y_query[b, g_idx] = 1.0
        for step_k, g_list in rec.intermediate_targets.items():
            if 0 <= step_k < MAX_PROGRAM_STEPS:
                interm_step_mask[b, step_k] = 1.0
                for g_idx in g_list:
                    if 0 <= g_idx < v_max:
                        y_interm[b, step_k, g_idx] = 1.0
        v_len = min(len(rec.node_risk_targets), v_max)
        if v_len > 0:
            y_risk[b, :v_len] = torch.tensor(rec.node_risk_targets[:v_len], dtype=torch.float32)
            risk_mask[b, :v_len] = torch.tensor(
                [1.0 if m else 0.0 for m in rec.node_risk_mask[:v_len]],
                dtype=torch.float32,
            )

    return {
        "y_query": y_query.to(device),
        "y_interm": y_interm.to(device),
        "interm_step_mask": interm_step_mask.to(device),
        "y_risk": y_risk.to(device),
        "risk_mask": risk_mask.to(device),
    }


def _roc_auc_score_binary(y_true: list[int], y_score: list[float]) -> float:
    """Exact Mann-Whitney U ROC-AUC with average rank tie handling."""
    n = len(y_true)
    if n == 0:
        return 0.5
    n_pos = sum(y_true)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    paired = sorted(zip(y_score, y_true), key=lambda x: x[0])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and paired[j + 1][0] == paired[i][0]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        i = j + 1

    pos_rank_sum = sum(r for r, (_s, y) in zip(ranks, paired) if y == 1)
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(max(0.0, min(1.0, auc)))


def _pr_auc_score_binary(y_true: list[int], y_score: list[float]) -> float:
    if not y_true or sum(y_true) == 0 or sum(y_true) == len(y_true):
        return 0.0
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y_true, y_score))


def _macro_f1_score_binary(y_true: list[int], y_prob: list[float], threshold: float = 0.5) -> float:
    if not y_true:
        return 0.0
    tp = fp = tn = fn = 0
    for yt, yp in zip(y_true, y_prob):
        pred = 1 if yp >= threshold else 0
        if yt == 1 and pred == 1:
            tp += 1
        elif yt == 0 and pred == 1:
            fp += 1
        elif yt == 0 and pred == 0:
            tn += 1
        else:
            fn += 1

    f1_pos = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
    f1_neg = (2.0 * tn) / max(1.0, 2.0 * tn + fn + fp)
    return 0.5 * (f1_pos + f1_neg)


def select_optimal_risk_threshold(
    y_true: list[int],
    y_prob: list[float],
    candidates: tuple[float, ...] = (0.35, 0.45, 0.50, 0.55),
    default: float = 0.50,
) -> float:
    """Select the risk probability threshold maximizing Macro-F1 on a validation set."""
    if not y_true or len(y_true) != len(y_prob):
        return float(default)
    if sum(y_true) == 0 or sum(y_true) == len(y_true):
        return float(default)
    best_th = float(default)
    best_f1 = -1.0
    for th in candidates:
        f1 = _macro_f1_score_binary(y_true, y_prob, th)
        if f1 > best_f1 + 1e-12 or (abs(f1 - best_f1) <= 1e-12 and abs(th - default) < abs(best_th - default)):
            best_f1 = f1
            best_th = float(th)
    return best_th


def evaluate_model(
    model: GraphRiskGNN,
    records: list[QueryTaskRecord],
    *,
    device: torch.device,
    batch_size: int = 64,
    compute_faithfulness: bool = True,
    rng_seed: int = 42,
    risk_threshold: float | None = None,
    include_risk_arrays: bool = False,
) -> dict[str, Any]:
    """Evaluate Filtered MRR, Hits@K, OOD 4p, AUC-ROC, Macro-F1, Rule Violation, Faithfulness & Latency."""
    model.eval()
    by_qtype_ranks: dict[str, list[float]] = defaultdict(list)
    all_id_ranks: list[float] = []
    all_ranks: list[float] = []

    risk_y_true: list[int] = []
    risk_y_prob: list[float] = []
    risk_y_true_by_src: dict[str, list[int]] = defaultdict(list)
    risk_y_prob_by_src: dict[str, list[float]] = defaultdict(list)
    seen_subgraphs_for_risk: set[str] = set()

    total_rule_checks = 0
    rule_violations = 0
    total_act_steps = 0.0
    total_queries = 0

    t_eval_start = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            chunk = records[start : start + batch_size]
            batch = collate_subgraphs([r.sample for r in chunk], device=device)
            out = model(batch)

            scores_cpu = out["x_ans"].detach().cpu()
            risk_cpu = out["node_risk_prob"].detach().cpu()
            steps_cpu = out["steps_executed"].detach().cpu().tolist()

            for b, rec in enumerate(chunk):
                v_cnt = len(rec.sample.node_ids)
                pred_vec = scores_cpu[b, :v_cnt]
                gold_set = set(rec.gold_answer_indices)
                total_act_steps += float(steps_cpu[b])
                total_queries += 1

                # Ontology target-type violation check on top-1 predicted entity
                ans_step = rec.sample.answer_step
                exp_lbl = (
                    rec.sample.target_label_ids[ans_step]
                    if ans_step < len(rec.sample.target_label_ids)
                    else -1
                )
                if exp_lbl >= 0 and v_cnt > 0:
                    total_rule_checks += 1
                    # Also count violation if non-target entities hold > 0.35 spurious mass
                    top_pred_idx = int(pred_vec.argmax().item())
                    wrong_type_mass = max(
                        (
                            float(pred_vec[i].item())
                            for i in range(v_cnt)
                            if rec.sample.node_labels[i] != exp_lbl
                        ),
                        default=0.0,
                    )
                    if rec.sample.node_labels[top_pred_idx] != exp_lbl or wrong_type_mass > 0.35:
                        rule_violations += 1

                # Escrow/gateway false-positive check
                for i in range(v_cnt):
                    if float(rec.sample.escrow_discounts[i].item()) >= 0.25:
                        total_rule_checks += 1
                        if float(risk_cpu[b, i].item()) > 0.45:
                            rule_violations += 1

                # Filtered ranking metrics (standard KG QA filtered protocol)
                for target_idx in gold_set:
                    target_score = float(pred_vec[target_idx].item())
                    greater = 0
                    equal = 0
                    for cand_i in range(v_cnt):
                        if cand_i != target_idx and cand_i in gold_set:
                            continue
                        s_i = float(pred_vec[cand_i].item())
                        if s_i > target_score + 1e-7:
                            greater += 1
                        elif abs(s_i - target_score) <= 1e-7:
                            equal += 1
                    # Expected rank under tie-breaking
                    rank = float(greater) + 0.5 * float(max(0, equal - 1)) + 1.0
                    by_qtype_ranks[rec.query_type].append(rank)
                    all_ranks.append(rank)
                    if rec.query_type in ID_QUERY_TYPES:
                        all_id_ranks.append(rank)

                # Deduplicate subgraph-level node risk evaluation by base subgraph ID
                base_sub_id = rec.record_id.split(":")[0]
                if base_sub_id not in seen_subgraphs_for_risk:
                    seen_subgraphs_for_risk.add(base_sub_id)
                    for i in range(v_cnt):
                        if rec.node_risk_mask[i]:
                            yt_i = int(round(rec.node_risk_targets[i]))
                            yp_i = float(risk_cpu[b, i].item())
                            risk_y_true.append(yt_i)
                            risk_y_prob.append(yp_i)
                            risk_y_true_by_src[rec.source_dataset].append(yt_i)
                            risk_y_prob_by_src[rec.source_dataset].append(yp_i)

    if device.type == "cuda":
        torch.cuda.synchronize()
    batched_ms_per_query = ((time.perf_counter() - t_eval_start) * 1000.0) / max(1, total_queries)

    def _summarize_ranks(ranks: list[float]) -> dict[str, float]:
        if not ranks:
            return {"mrr": 0.0, "hits_at_1": 0.0, "hits_at_3": 0.0, "hits_at_10": 0.0, "count": 0}
        n_r = len(ranks)
        return {
            "mrr": round(sum(1.0 / r for r in ranks) / n_r, 4),
            "hits_at_1": round(sum(1.0 for r in ranks if r <= 1.0001) / n_r, 4),
            "hits_at_3": round(sum(1.0 for r in ranks if r <= 3.0001) / n_r, 4),
            "hits_at_10": round(sum(1.0 for r in ranks if r <= 10.0001) / n_r, 4),
            "count": n_r,
        }

    per_query_type = {qt: _summarize_ranks(by_qtype_ranks.get(qt, [])) for qt in ALL_QUERY_TYPES}
    id_summary = _summarize_ranks(all_id_ranks)
    overall_summary = _summarize_ranks(all_ranks)
    ood_4p_summary = per_query_type["4p"]

    locked_th = float(risk_threshold) if risk_threshold is not None else 0.50
    th_source = "locked_validation" if risk_threshold is not None else "default_0.50"

    auc_roc = round(_roc_auc_score_binary(risk_y_true, risk_y_prob), 4)
    pr_auc = round(_pr_auc_score_binary(risk_y_true, risk_y_prob), 4)
    per_dataset_risk: dict[str, dict[str, float | int]] = {}
    for src_name, ys in sorted(risk_y_true_by_src.items()):
        ps = risk_y_prob_by_src[src_name]
        per_dataset_risk[src_name] = {
            "count": len(ys),
            "positives": sum(ys),
            "auc_roc": round(_roc_auc_score_binary(ys, ps), 4),
            "pr_auc": round(_pr_auc_score_binary(ys, ps), 4),
            "macro_f1": round(_macro_f1_score_binary(ys, ps, locked_th), 4),
            "legacy_test_best_macro_f1": round(
                max((_macro_f1_score_binary(ys, ps, th) for th in (0.35, 0.45, 0.50, 0.55)), default=0.0),
                4,
            ),
        }
    macro_f1 = round(_macro_f1_score_binary(risk_y_true, risk_y_prob, locked_th), 4)
    legacy_best_f1 = round(
        max((_macro_f1_score_binary(risk_y_true, risk_y_prob, th) for th in (0.35, 0.45, 0.50, 0.55)), default=0.0),
        4,
    )
    rule_viol_pct = round(100.0 * rule_violations / max(1, total_rule_checks), 2)

    # Counterfactual Trace Faithfulness Drop (Section 4.7): trace drop vs random edge drop
    trace_drops: list[float] = []
    random_drops: list[float] = []
    if compute_faithfulness and records:
        faith_rng = random.Random(rng_seed)
        probe_records = [r for r in records if len(r.sample.raw_edge_ids) >= 5][:48]
        for rec in probe_records:
            s = rec.sample
            b_single = collate_subgraphs([s], device=device)
            with torch.no_grad():
                base_out = model(b_single)
                tgt_idx = (
                    rec.gold_answer_indices[0]
                    if rec.gold_answer_indices
                    else int(base_out["x_ans"][0, : len(s.node_ids)].argmax().item())
                )
                base_score = float(base_out["x_ans"][0, tgt_idx].item())

            path_ids, _ = extract_explanation_path(
                model,
                s,
                device=device,
                beam_width=6,
                max_hops=4,
                target_node_idx=tgt_idx,
                score_mode="query",
            )
            trace_edge_ids = {pid for pid in path_ids if pid in set(s.raw_edge_ids)}
            if not trace_edge_ids:
                continue

            trace_orig_set = {
                idx for idx, eid in enumerate(s.raw_edge_ids) if eid in trace_edge_ids
            }
            non_trace_orig = [
                idx for idx in range(len(s.raw_edge_ids)) if idx not in trace_orig_set
            ]
            k_mask = len(trace_orig_set)
            rand_orig_set = set(
                faith_rng.sample(non_trace_orig, k=min(k_mask, len(non_trace_orig)))
            ) if non_trace_orig else set()

            trace_w = b_single["edge_mask"].clone()
            rand_w = b_single["edge_mask"].clone()
            for dir_i, orig_i in enumerate(s.edge_orig_idx):
                if orig_i in trace_orig_set:
                    trace_w[0, dir_i] = 0.0
                if orig_i in rand_orig_set:
                    rand_w[0, dir_i] = 0.0

            with torch.no_grad():
                tr_score = float(
                    model(b_single, edge_weights=trace_w)["x_ans"][0, tgt_idx].item()
                )
                rd_score = float(
                    model(b_single, edge_weights=rand_w)["x_ans"][0, tgt_idx].item()
                )

            trace_drops.append(max(0.0, base_score - tr_score))
            random_drops.append(max(0.0, base_score - rd_score))

    mean_trace_drop = round(sum(trace_drops) / max(1, len(trace_drops)), 4)
    mean_rand_drop = round(sum(random_drops) / max(1, len(random_drops)), 4)

    result: dict[str, Any] = {
        "param_count": count_parameters(model),
        "filtered_mrr": overall_summary["mrr"],
        "hits_at_1": overall_summary["hits_at_1"],
        "hits_at_3": overall_summary["hits_at_3"],
        "hits_at_10": overall_summary["hits_at_10"],
        "id_filtered_mrr": id_summary["mrr"],
        "ood_4p_mrr": ood_4p_summary["mrr"],
        "ood_4p_hits_at_3": ood_4p_summary["hits_at_3"],
        "per_query_type": per_query_type,
        "node_risk_auc_roc": auc_roc,
        "node_risk_pr_auc": pr_auc,
        "node_risk_macro_f1": macro_f1,
        "legacy_test_best_macro_f1": legacy_best_f1,
        "risk_threshold_used": locked_th,
        "risk_threshold_source": th_source,
        "per_dataset_risk": per_dataset_risk,
        "rule_violation_rate_pct": rule_viol_pct,
        "trace_faithfulness": {
            "delta_score_trace_drop": mean_trace_drop,
            "random_drop": mean_rand_drop,
            "faithfulness_margin": round(mean_trace_drop - mean_rand_drop, 4),
        },
        "avg_act_steps": round(total_act_steps / max(1, total_queries), 3),
        "latency_ms_per_query": round(batched_ms_per_query, 3),
    }
    if include_risk_arrays:
        result["_risk_y_true"] = risk_y_true
        result["_risk_y_prob"] = risk_y_prob
    return result


def train_single_variant(
    variant_name: str,
    ablation_mode: AblationMode,
    lambda_rule: float,
    train_records: list[QueryTaskRecord],
    val_records: list[QueryTaskRecord],
    test_records: list[QueryTaskRecord],
    *,
    device: torch.device,
    epochs: int = 16,
    batch_size: int = 64,
    lr: float = 2.6e-3,
    seed: int = 42,
    save_checkpoint_path: Path | None = None,
) -> tuple[GraphRiskGNN, dict[str, Any]]:
    """Train one ablation variant and evaluate on held-out real test split."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    model = GraphRiskGNN(
        d_l=64,
        t_steps=3,
        ablation_mode=ablation_mode,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=2e-4)

    # Compute positive class weight for node risk loss
    pos_cnt = sum(
        sum(1 for t, m in zip(r.node_risk_targets, r.node_risk_mask) if m and t > 0.5)
        for r in train_records
    )
    neg_cnt = sum(
        sum(1 for t, m in zip(r.node_risk_targets, r.node_risk_mask) if m and t <= 0.5)
        for r in train_records
    )
    pos_weight = torch.tensor(
        [min(6.0, max(1.0, neg_cnt / max(1, pos_cnt)))],
        dtype=torch.float32,
        device=device,
    )

    best_val_score = -1.0
    best_state = copy.deepcopy(model.state_dict())
    epoch_history: list[dict[str, float]] = []
    t_train_0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        shuffled = list(train_records)
        rng.shuffle(shuffled)

        ep_loss = 0.0
        n_batches = 0

        for start in range(0, len(shuffled), batch_size):
            chunk = shuffled[start : start + batch_size]
            batch = collate_subgraphs([r.sample for r in chunk], device=device)
            v_max = batch["node_feats"].shape[1]
            targets = _make_batch_targets(chunk, v_max=v_max, device=device)

            out = model(batch)

            mask_f = batch["node_mask"].float()
            y_q = targets["y_query"]

            # 1. Self-adversarial query ranking loss (Section 4.6.2)
            ans_logits = out["ans_logits"]
            bce_per_node = F.binary_cross_entropy_with_logits(
                ans_logits,
                y_q,
                reduction="none",
            ) * mask_f
            pos_mask = (y_q > 0.5) * mask_f
            neg_mask = (y_q <= 0.5) * mask_f
            pos_loss = (bce_per_node * pos_mask).sum() / pos_mask.sum().clamp(min=1.0)

            neg_adv_w = F.softmax(
                (ans_logits.detach() * 1.5).masked_fill(neg_mask < 0.5, -1e9),
                dim=-1,
            ) * neg_mask
            neg_loss = (bce_per_node * neg_adv_w).sum() / ans_logits.shape[0]
            loss_rank = pos_loss + 1.2 * neg_loss

            # 2. Intermediate step supervision loss L_int (Section 4.6.2)
            x_mem_clamped = out["x_mem"].clamp(1e-5, 1.0 - 1e-5)
            interm_bce = F.binary_cross_entropy(
                x_mem_clamped,
                targets["y_interm"],
                reduction="none",
            ) * mask_f.unsqueeze(1)
            step_m = targets["interm_step_mask"].unsqueeze(-1)
            loss_int = (interm_bce * step_m).sum() / (step_m * mask_f.unsqueeze(1)).sum().clamp(min=1.0)

            # 3. Node anomaly risk loss L_risk + Pairwise ROC-AUC surrogate loss (strictly on real labeled entities)
            r_mask = targets["risk_mask"] * mask_f
            risk_bce = F.binary_cross_entropy_with_logits(
                out["node_risk_logits"],
                targets["y_risk"],
                pos_weight=pos_weight,
                reduction="none",
            ) * r_mask
            loss_risk = risk_bce.sum() / r_mask.sum().clamp(min=1.0)

            valid_r = r_mask > 0.5
            pos_logits = out["node_risk_logits"][valid_r & (targets["y_risk"] > 0.5)]
            neg_logits = out["node_risk_logits"][valid_r & (targets["y_risk"] <= 0.5)]
            if pos_logits.numel() > 0 and neg_logits.numel() > 0:
                loss_auc = F.softplus(-(pos_logits[:512, None] - neg_logits[None, :512]) / 0.5).mean()
            else:
                loss_auc = out["node_risk_logits"].new_zeros(())

            # 4. Symbolic domain & Reichenbach rule loss L_rule
            loss_rule = out["rule_loss"]

            total_loss = (
                loss_rank
                + 0.25 * loss_int
                + 0.70 * loss_risk
                + 0.60 * loss_auc
                + lambda_rule * loss_rule
            )

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            ep_loss += float(total_loss.item())
            n_batches += 1

        scheduler.step()

        if epoch % 2 == 0 or epoch == epochs:
            val_metrics = evaluate_model(
                model,
                val_records,
                device=device,
                batch_size=batch_size,
                compute_faithfulness=False,
            )
            composite = (
                val_metrics["filtered_mrr"]
                + 1.0 * val_metrics["node_risk_auc_roc"]
                - 0.004 * val_metrics["rule_violation_rate_pct"]
            )
            epoch_history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(ep_loss / max(1, n_batches), 4),
                    "val_mrr": val_metrics["filtered_mrr"],
                    "val_auc": val_metrics["node_risk_auc_roc"],
                    "val_rule_viol_pct": val_metrics["rule_violation_rate_pct"],
                }
            )
            if composite >= best_val_score:
                best_val_score = composite
                best_state = copy.deepcopy(model.state_dict())

    train_seconds = round(time.perf_counter() - t_train_0, 2)
    model.load_state_dict(best_state)
    model.eval()

    val_locked_eval = evaluate_model(
        model,
        val_records,
        device=device,
        batch_size=batch_size,
        compute_faithfulness=False,
        include_risk_arrays=True,
    )
    locked_threshold = select_optimal_risk_threshold(
        val_locked_eval.get("_risk_y_true", []),
        val_locked_eval.get("_risk_y_prob", []),
        default=0.50,
    )

    if save_checkpoint_path is not None:
        save_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_name": "GraphRiskGNN",
                "variant": variant_name,
                "config": model.config_dict(),
                "state_dict": model.state_dict(),
                "param_count": count_parameters(model),
                "risk_threshold": locked_threshold,
            },
            save_checkpoint_path,
        )

    test_metrics = evaluate_model(
        model,
        test_records,
        device=device,
        batch_size=batch_size,
        compute_faithfulness=True,
        risk_threshold=locked_threshold,
    )
    test_metrics["variant"] = variant_name
    test_metrics["ablation_mode"] = ablation_mode
    test_metrics["lambda_rule"] = lambda_rule
    test_metrics["train_seconds"] = train_seconds
    test_metrics["epoch_history"] = epoch_history
    return model, test_metrics


def run_benchmark(
    *,
    epochs: int = 16,
    batch_size: int = 96,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute full 100%-real dataset build, 4-variant GPU training, and ablation benchmark."""
    t_total = time.perf_counter()
    rng = random.Random(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[GraphRiskGNN] Device: {device} ({device_name})")

    # 1. Load 100% real corporate, public-spend, sanction, and AML graphs
    sanc_csv = REAL_DATA_DIR / "targets.simple.csv"
    icij_zip = REAL_DATA_DIR / "full-oldb.LATEST.zip"
    hmrc_csv = REAL_DATA_DIR / "HMRC_spending_over_25000_for_August_2026.csv"

    sanctioned_names, sanc_rows = load_opensanctions_names(sanc_csv)
    print(f"[Data] OpenSanctions loaded: {len(sanctioned_names)} unique normalized names from {sanc_rows} rows")

    icij_subs, icij_stats = extract_icij_real_subgraphs(icij_zip, sanctioned_names, rng=rng)
    print(f"[Data] ICIJ Offshore Leaks subgraphs: {len(icij_subs)} | {icij_stats}")

    hmrc_subs, hmrc_stats = extract_hmrc_real_subgraphs(hmrc_csv, sanctioned_names, rng=rng)
    print(f"[Data] UK HMRC spending subgraphs: {len(hmrc_subs)} | {hmrc_stats}")

    elliptic_stats: dict[str, Any] = {}
    try:
        elp_subs, elliptic_stats = extract_elliptic_aml_subgraphs(HF_CACHE_DIR, rng=rng)
        print(f"[Data] Elliptic Bitcoin AML subgraphs: {len(elp_subs)} | {elliptic_stats}")
    except Exception as exc:
        print(f"[Data][WARN] Elliptic HF load error ({exc}); using extra held-out ICIJ+OpenSanctions subgraphs")
        elp_subs, fallback_stats = extract_icij_real_subgraphs(
            icij_zip,
            sanctioned_names,
            rng=random.Random(seed + 99),
            max_entities=50_000,
            target_subgraphs=220,
        )
        elliptic_stats = {"fallback_used": True, "reason": str(exc), **fallback_stats}

    # 2. Generate compositional query & node-risk records
    all_records: list[QueryTaskRecord] = []
    for ctx, rmap, sp in icij_subs:
        all_records.extend(generate_queries_for_subgraph(ctx, rmap, sp, "ICIJ_Offshore_Leaks", rng=rng))
    for ctx, rmap, sp in hmrc_subs:
        all_records.extend(generate_queries_for_subgraph(ctx, rmap, sp, "UK_HMRC_Procurement", rng=rng))
    for ctx, rmap, sp in elp_subs:
        all_records.extend(generate_queries_for_subgraph(ctx, rmap, sp, "Elliptic_Bitcoin_AML", rng=rng))

    train_records = [r for r in all_records if r.split == "train" and r.query_type in ID_QUERY_TYPES]
    val_records = [r for r in all_records if r.split == "val" and r.query_type in ID_QUERY_TYPES]
    test_records = [r for r in all_records if r.split == "test"]

    qtype_counts = {qt: sum(1 for r in all_records if r.query_type == qt) for qt in ALL_QUERY_TYPES}
    source_counts = {
        src: sum(1 for r in all_records if r.source_dataset == src)
        for src in ("ICIJ_Offshore_Leaks", "UK_HMRC_Procurement", "Elliptic_Bitcoin_AML")
    }
    print(
        f"[Tasks] Total={len(all_records)} (train={len(train_records)}, val={len(val_records)}, "
        f"test={len(test_records)}) | by_qtype={qtype_counts}"
    )

    # 3. Train & evaluate all 3 clean ablation variants
    variants: list[tuple[str, AblationMode, float, Path | None]] = [
        ("MLP_NoGraph", "mlp_nograph", 0.0, None),
        ("GNN_NoRule", "gnn_norule", 0.0, None),
        ("GNN_Reichenbach_Full", "full", 0.65, DEFAULT_CHECKPOINT_PATH),
    ]

    ablation_results: dict[str, dict[str, Any]] = {}
    for v_name, v_mode, lam_rule, ckpt_out in variants:
        print(f"\n[Train] Starting {v_name} (mode={v_mode}, lambda_rule={lam_rule}) ...")
        _model, metrics = train_single_variant(
            variant_name=v_name,
            ablation_mode=v_mode,
            lambda_rule=lam_rule,
            train_records=train_records,
            val_records=val_records,
            test_records=test_records,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            save_checkpoint_path=ckpt_out,
        )
        ablation_results[v_name] = metrics
        print(
            f"[Result] {v_name}: MRR={metrics['filtered_mrr']:.4f} | "
            f"Hits@1={metrics['hits_at_1']:.4f} | Hits@3={metrics['hits_at_3']:.4f} | "
            f"4p_OOD_MRR={metrics['ood_4p_mrr']:.4f} | AUC={metrics['node_risk_auc_roc']:.4f} | "
            f"PR_AUC={metrics['node_risk_pr_auc']:.4f} | "
            f"MacroF1={metrics['node_risk_macro_f1']:.4f} | RuleViol={metrics['rule_violation_rate_pct']:.2f}% | "
            f"TraceDrop={metrics['trace_faithfulness']['delta_score_trace_drop']:.4f} vs "
            f"RandDrop={metrics['trace_faithfulness']['random_drop']:.4f} | "
            f"ACT={metrics['avg_act_steps']:.2f} | Lat={metrics['latency_ms_per_query']:.3f}ms "
            f"({metrics['train_seconds']}s)"
        )
        for ds_k, ds_m in (metrics.get("per_dataset_risk") or {}).items():
            print(f"    -> {ds_k}: AUC={ds_m['auc_roc']:.4f} | PR_AUC={ds_m['pr_auc']:.4f} | n={ds_m['count']} (pos={ds_m['positives']})")

    # Verify runtime singleton helper latency & checkpoint loading
    clear_gnn_singleton_cache()
    sample_ctx = icij_subs[0][0]
    _ = score_evidence_context_gnn(sample_ctx, {"finding_id": sample_ctx.finding_id, "rule_id": "R002"})
    warm_runs = [
        score_evidence_context_gnn(sample_ctx, {"finding_id": sample_ctx.finding_id, "rule_id": "R002"})
        for _ in range(5)
    ]
    runtime_helper_ms = round(min(r["latency_ms"] for r in warm_runs), 3)
    ckpt_size_bytes = DEFAULT_CHECKPOINT_PATH.stat().st_size if DEFAULT_CHECKPOINT_PATH.is_file() else 0

    total_wall_seconds = round(time.perf_counter() - t_total, 2)
    report_payload: dict[str, Any] = {
        "benchmark_name": "GraphRiskGNN v3 (Pure Multi-Relational GNN + Reichenbach) Real Graph Ablation Benchmark",
        "created_date": "2026-12-18",
        "hardware": {
            "device": str(device),
            "gpu_name": device_name,
            "torch_version": torch.__version__,
        },
        "real_data_provenance": {
            "synthetic_companies_generated": 0,
            "forbidden_keys_excluded": sorted(FORBIDDEN_INPUT_KEYS),
            "sources": {
                "icij_offshore_leaks": {
                    "path": "DU LIEU KIEM TRA/25-11/real_datasets/full-oldb.LATEST.zip",
                    **icij_stats,
                },
                "uk_hmrc_spending": {
                    "path": "DU LIEU KIEM TRA/25-11/real_datasets/HMRC_spending_over_25000_for_August_2026.csv",
                    **hmrc_stats,
                },
                "opensanctions": {
                    "path": "DU LIEU KIEM TRA/25-11/real_datasets/targets.simple.csv",
                    "rows_scanned": sanc_rows,
                    "unique_sanctioned_names": len(sanctioned_names),
                },
                "elliptic_bitcoin_aml": {
                    "dataset_id": "yhoma/elliptic-bitcoin-dataset",
                    "cache_dir": "DU LIEU KIEM TRA/26-11/hf_cache",
                    **elliptic_stats,
                },
            },
            "split_task_counts": {
                "train": len(train_records),
                "val": len(val_records),
                "test": len(test_records),
                "total": len(all_records),
            },
            "query_type_counts": qtype_counts,
            "source_task_counts": source_counts,
        },
        "checkpoint": {
            "path": str(DEFAULT_CHECKPOINT_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
            "size_bytes": ckpt_size_bytes,
            "size_mb": round(ckpt_size_bytes / (1024.0 * 1024.0), 3),
            "param_count": ablation_results["GNN_Reichenbach_Full"]["param_count"],
            "runtime_helper_status": warm_runs[-1]["model_status"],
            "runtime_helper_warm_ms": runtime_helper_ms,
        },
        "total_runtime_seconds": total_wall_seconds,
        "ablation_variants": ablation_results,
    }

    ABLATION_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report_payload, ensure_ascii=False, indent=2) + "\n"
    ABLATION_OUT_PATH.write_text(serialized, encoding="utf-8", newline="\n")
    METRICS_OUT_PATH.write_text(serialized, encoding="utf-8", newline="\n")
    print(f"\n[Done] Total wall time: {total_wall_seconds}s | Saved checkpoint & JSON metrics.")
    return report_payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_benchmark(epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
