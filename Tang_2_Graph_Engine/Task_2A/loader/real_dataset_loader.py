"""Tier 2A parameterized Neo4j loader for normalized real-dataset batches."""

from __future__ import annotations

import os
from typing import Any, Iterable, TypeVar

from Tang_1_Data_Ingestion.real_dataset_adapter import NormalizedGraphBatch
from Tang_2_Graph_Engine.Task_2A.schema.commerce_schema import (
    CYPHER_MERGE_PAYMENTS,
    CYPHER_MERGE_TRANSACTIONS,
)
from Tang_2_Graph_Engine.Task_2A.schema.graph_schema import (
    CYPHER_MERGE_BANK_ACCOUNT,
    CYPHER_MERGE_BLACKLIST_ENTRY,
    CYPHER_MERGE_COMPANY,
    CYPHER_MERGE_INVOICE,
    CYPHER_MERGE_INVOICE_ITEM,
    CYPHER_MERGE_PERSON,
    CYPHER_MERGE_PURCHASE_ORDER,
    CYPHER_REL_ISSUED,
    CYPHER_REL_RECEIVED_COMPANY,
    CYPHER_REL_USES_BANK,
    SCHEMA_CONSTRAINTS,
)
from Tang_2_Graph_Engine.Task_2A.schema.identity_schema import CYPHER_MERGE_IDENTITIES

_T = TypeVar("_T")

_CYPHER_TAG_COMPANIES = """
UNWIND $companies AS c
MATCH (comp:Company {tax_id: c.tax_id})
SET comp.data_source = 'web_upload_real_dataset',
    comp.dataset_tag = c.dataset_tag
"""

_CYPHER_TAG_INVOICES = """
UNWIND $invoices AS inv
MATCH (i:Invoice {invoice_key: inv.invoice_key})
SET i.data_source = 'web_upload_real_dataset',
    i.dataset_tag = inv.dataset_tag
"""

_CYPHER_REL_DIRECTS = """
UNWIND $rels AS r
MATCH (p:Person {uid: r.uid})
MATCH (c:Company {tax_id: r.tax_id})
MERGE (p)-[:DIRECTS]->(c)
"""


VALID_SHARED_EDGE_STRATEGIES: tuple[str, ...] = ("hybrid_star", "full_star", "clique", "skip")


def _env_int(name: str, default: int, low: int, high: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
    except ValueError:
        return default
    return max(low, min(parsed, high))


def get_loader_config(
    *,
    batch_size: int | None = None,
    tx_batch_size: int | None = None,
    clear_rel_batch: int | None = None,
    clear_node_batch: int | None = None,
    pairwise_group_limit: int | None = None,
    shared_edge_strategy: str | None = None,
) -> dict[str, Any]:
    """Resolve and validate Tier 2A loader configuration from args or environment."""

    def _resolve_int(explicit: int | None, env_name: str, default: int, low: int, high: int) -> int:
        if explicit is None:
            return _env_int(env_name, default, low, high)
        val = int(explicit)
        if val < 1:
            raise ValueError(f"{env_name} override must be >= 1, got {val}")
        return min(val, high)

    if shared_edge_strategy is not None:
        strategy = str(shared_edge_strategy).strip().lower()
        if strategy not in VALID_SHARED_EDGE_STRATEGIES:
            raise ValueError(
                f"Unsupported shared_edge_strategy {shared_edge_strategy!r}; "
                f"expected one of {VALID_SHARED_EDGE_STRATEGIES}"
            )
    else:
        raw_strategy = os.getenv("GRAPHAI_SHARED_EDGE_STRATEGY", "hybrid_star").strip().lower()
        strategy = raw_strategy if raw_strategy in VALID_SHARED_EDGE_STRATEGIES else "hybrid_star"

    return {
        "batch_size": _resolve_int(batch_size, "GRAPHAI_LOADER_BATCH_SIZE", 500, 50, 5000),
        "tx_batch_size": _resolve_int(tx_batch_size, "GRAPHAI_LOADER_TX_BATCH_SIZE", 500, 50, 5000),
        "clear_rel_batch": _resolve_int(clear_rel_batch, "GRAPHAI_LOADER_CLEAR_REL_BATCH", 5000, 200, 50000),
        "clear_node_batch": _resolve_int(clear_node_batch, "GRAPHAI_LOADER_CLEAR_NODE_BATCH", 2000, 100, 20000),
        "pairwise_group_limit": _resolve_int(pairwise_group_limit, "GRAPHAI_SHARED_PAIRWISE_LIMIT", 12, 2, 50),
        "shared_edge_strategy": strategy,
    }


def _build_clear_rels_cypher(clear_rel_batch: int = 5000) -> str:
    batch = int(clear_rel_batch)
    return f"""
MATCH ()-[r]->()
CALL (r) {{
    DELETE r
}} IN TRANSACTIONS OF {batch} ROWS
"""


def _build_clear_nodes_cypher(clear_node_batch: int = 2000) -> str:
    batch = int(clear_node_batch)
    return f"""
MATCH (n)
CALL (n) {{
    DETACH DELETE n
}} IN TRANSACTIONS OF {batch} ROWS
"""


def _build_aggregate_traded_with_cypher(tx_batch_size: int = 500) -> str:
    batch = int(tx_batch_size)
    return f"""
MATCH (seller:Company)-[:ISSUED]->(inv:Invoice)-[:RECEIVED_BY]->(buyer:Company)
WITH seller, buyer, count(inv) AS invoice_count, sum(inv.total_amount) AS total_value
CALL (seller, buyer, invoice_count, total_value) {{
    MERGE (seller)-[t:TRADED_WITH]->(buyer)
    SET t.invoice_count = invoice_count,
        t.total_value = total_value
}} IN TRANSACTIONS OF {batch} ROWS
"""


def _build_shared_rel_cypher(
    match_clause: str,
    key_var: str,
    rel_type: str,
    prop_name: str,
    *,
    strategy: str = "hybrid_star",
    pairwise_limit: int = 12,
    tx_batch_size: int = 500,
) -> str | None:
    """Build a lossless, sub-transactional shortcut-inference query for shared attributes.

    - ``hybrid_star``: small groups (<= pairwise_limit) get full pairwise shortcuts;
      mega-hubs receive a full spanning star over all 1..N-1 companies (0 truncated).
    - ``full_star``: all groups with > 1 company get a full spanning star.
    - ``clique``: full O(N^2) pairwise shortcuts in sub-transactions.
    - ``skip``: skip shortcut edges while keeping canonical relationships intact.
    """
    if strategy not in VALID_SHARED_EDGE_STRATEGIES:
        raise ValueError(f"Unsupported shared_edge_strategy {strategy!r}")
    if strategy == "skip":
        return None

    batch = int(tx_batch_size)
    limit = int(pairwise_limit)
    if strategy == "full_star":
        pair_expr = "[{i: 0, js: range(1, size(companies) - 1)}] AS pair_groups"
    elif strategy == "clique":
        pair_expr = "[i IN range(0, size(companies) - 2) | {i: i, js: range(i + 1, size(companies) - 1)}] AS pair_groups"
    else:
        pair_expr = f"""CASE
         WHEN size(companies) <= {limit}
         THEN [i IN range(0, size(companies) - 2) | {{i: i, js: range(i + 1, size(companies) - 1)}}]
         ELSE [{{i: 0, js: range(1, size(companies) - 1)}}]
     END AS pair_groups"""

    return f"""
{match_clause}
WITH {key_var}, c ORDER BY c.tax_id
WITH {key_var}, collect(DISTINCT c) AS companies
WHERE size(companies) > 1
WITH {key_var}, companies,
     {pair_expr}
UNWIND pair_groups AS grp
UNWIND grp.js AS j
WITH {key_var}, companies[grp.i] AS c1, companies[j] AS c2
WHERE c1.tax_id <> c2.tax_id
CALL ({key_var}, c1, c2) {{
    MERGE (c1)-[:{rel_type} {{{prop_name}: {key_var}}}]->(c2)
}} IN TRANSACTIONS OF {batch} ROWS
"""


_SHARED_REL_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "MATCH (c:Company)\nWHERE c.address IS NOT NULL AND trim(c.address) <> ''\nWITH c.address AS address, c",
        "address",
        "SHARED_ADDRESS",
        "address",
    ),
    (
        "MATCH (c:Company)\nWHERE c.director_name IS NOT NULL AND trim(c.director_name) <> ''\nWITH c.director_name AS director_name, c",
        "director_name",
        "SHARED_DIRECTOR",
        "director_name",
    ),
    (
        "MATCH (c:Company)-[:USES_BANK]->(b:BankAccount)\nWITH b.account_number AS account_number, c",
        "account_number",
        "SHARED_BANK_ACCOUNT",
        "account_number",
    ),
)


def _chunks(items: list[_T], size: int = 500) -> Iterable[list[_T]]:
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]


def load_normalized_batch(
    driver: Any,
    database: str,
    batch: NormalizedGraphBatch,
    *,
    clear_existing: bool = False,
    batch_size: int | None = None,
    tx_batch_size: int | None = None,
    shared_edge_strategy: str | None = None,
    pairwise_group_limit: int | None = None,
) -> dict[str, Any]:
    """Persist a validated NormalizedGraphBatch into Neo4j using idempotent MERGE."""
    cfg = get_loader_config(
        batch_size=batch_size,
        tx_batch_size=tx_batch_size,
        pairwise_group_limit=pairwise_group_limit,
        shared_edge_strategy=shared_edge_strategy,
    )
    resolved_batch = int(cfg["batch_size"])
    resolved_tx_batch = int(cfg["tx_batch_size"])
    resolved_strategy = str(cfg["shared_edge_strategy"])
    resolved_pairwise = int(cfg["pairwise_group_limit"])
    clear_rels_cypher = _build_clear_rels_cypher(int(cfg["clear_rel_batch"]))
    clear_nodes_cypher = _build_clear_nodes_cypher(int(cfg["clear_node_batch"]))
    traded_with_cypher = _build_aggregate_traded_with_cypher(resolved_tx_batch)

    with driver.session(database=database) as session:
        if clear_existing:
            session.run(clear_rels_cypher).consume()
            session.run(clear_nodes_cypher).consume()

        for constraint_cypher in SCHEMA_CONSTRAINTS:
            try:
                session.run(constraint_cypher).consume()
            except Exception:
                pass

        if batch.companies:
            company_rows = [
                {
                    "tax_id": c.tax_id,
                    "name": c.name,
                    "address": c.address,
                    "phone": None,
                    "email": None,
                    "director_name": c.director_name,
                    "charter_capital": None,
                    "registration_date": None,
                    "industry_code": None,
                    "is_active": True,
                    "dataset_tag": c.dataset_tag,
                }
                for c in batch.companies
            ]
            for chunk in _chunks(company_rows, resolved_batch):
                session.run(CYPHER_MERGE_COMPANY, companies=chunk).consume()
                session.run(_CYPHER_TAG_COMPANIES, companies=chunk).consume()

        if batch.persons:
            person_rows = [
                {"uid": p.uid, "name": p.name, "address": p.country, "phone": None}
                for p in batch.persons
            ]
            for chunk in _chunks(person_rows, resolved_batch):
                session.run(CYPHER_MERGE_PERSON, persons=chunk).consume()

        if batch.bank_accounts:
            acct_rows = [{"account_number": b.account_number, "bank_name": b.bank_name} for b in batch.bank_accounts]
            rel_rows = [{"tax_id": b.tax_id, "account_number": b.account_number} for b in batch.bank_accounts]
            for chunk in _chunks(acct_rows, resolved_batch):
                session.run(CYPHER_MERGE_BANK_ACCOUNT, accounts=chunk).consume()
            for chunk in _chunks(rel_rows, resolved_batch):
                session.run(CYPHER_REL_USES_BANK, rels=chunk).consume()

        if batch.addresses:
            addr_rows = [a.model_dump() for a in batch.addresses]
            for chunk in _chunks(addr_rows, resolved_batch):
                session.run(CYPHER_MERGE_IDENTITIES, rows=chunk).consume()

        if batch.directs_rels:
            dir_rows = [d.model_dump() for d in batch.directs_rels]
            for chunk in _chunks(dir_rows, resolved_batch):
                session.run(_CYPHER_REL_DIRECTS, rels=chunk).consume()

        if batch.invoices:
            inv_rows = [
                {
                    "invoice_key": inv.invoice_key,
                    "seller_tax_id": inv.seller_tax_id,
                    "invoice_series": inv.invoice_series,
                    "invoice_number": inv.invoice_number,
                    "invoice_name": inv.invoice_name,
                    "issue_date": inv.issue_date,
                    "total_before_tax": inv.total_before_tax,
                    "total_tax": inv.total_tax,
                    "total_amount": inv.total_amount,
                    "payment_method": inv.payment_method,
                    "currency": inv.currency,
                    "tax_authority_code": None,
                    "has_tax_authority_code": False,
                    "seller_signed": False,
                    "tax_signed": False,
                    "is_fully_certified": False,
                    "schema_version": "3.0",
                    "transaction_type": inv.transaction_type,
                    "lifecycle_status": inv.lifecycle_status,
                    "dataset_tag": inv.dataset_tag,
                }
                for inv in batch.invoices
            ]
            rel_issued = [{"seller_tax_id": inv.seller_tax_id, "invoice_key": inv.invoice_key} for inv in batch.invoices]
            rel_received = [{"invoice_key": inv.invoice_key, "buyer_tax_id": inv.buyer_tax_id} for inv in batch.invoices]
            for chunk in _chunks(inv_rows, resolved_batch):
                session.run(CYPHER_MERGE_INVOICE, invoices=chunk).consume()
                session.run(_CYPHER_TAG_INVOICES, invoices=chunk).consume()
            for chunk in _chunks(rel_issued, resolved_batch):
                session.run(CYPHER_REL_ISSUED, rels=chunk).consume()
            for chunk in _chunks(rel_received, resolved_batch):
                session.run(CYPHER_REL_RECEIVED_COMPANY, rels=chunk).consume()

        if batch.invoice_items:
            item_rows = [it.model_dump() for it in batch.invoice_items]
            for chunk in _chunks(item_rows, resolved_batch):
                session.run(CYPHER_MERGE_INVOICE_ITEM, items=chunk).consume()

        if batch.purchase_orders:
            po_rows = [po.model_dump() for po in batch.purchase_orders]
            for chunk in _chunks(po_rows, resolved_batch):
                session.run(CYPHER_MERGE_PURCHASE_ORDER, orders=chunk).consume()

        if batch.transactions:
            tx_rows = [tx.model_dump() for tx in batch.transactions]
            for chunk in _chunks(tx_rows, resolved_batch):
                session.run(CYPHER_MERGE_TRANSACTIONS, rows=chunk).consume()

        if batch.payments:
            pay_rows = [
                {
                    "transaction_key": p.transaction_key,
                    "payment_id": p.payment_id,
                    "allocation_id": p.allocation_id,
                    "payment_date": p.payment_date,
                    "amount": p.amount,
                    "allocated_amount": p.allocated_amount,
                    "currency": p.currency,
                    "method": p.method,
                    "reference": p.reference,
                    "from_account_number": p.from_account_number,
                    "from_account": p.from_account_number,
                    "to_account_number": p.to_account_number,
                    "to_account": p.to_account_number,
                }
                for p in batch.payments
            ]
            for chunk in _chunks(pay_rows, resolved_batch):
                session.run(CYPHER_MERGE_PAYMENTS, rows=chunk).consume()

        if batch.blacklist_entries:
            bl_rows = [b.model_dump() for b in batch.blacklist_entries]
            for chunk in _chunks(bl_rows, resolved_batch):
                session.run(CYPHER_MERGE_BLACKLIST_ENTRY, entries=chunk).consume()

        # Derive graph shortcuts used by Tier 2B detectors and Tier 3 retrieval (lossless for mega-hubs)
        post_queries: list[str] = [traded_with_cypher]
        for match_clause, key_var, rel_type, prop_name in _SHARED_REL_SPECS:
            shared_cypher = _build_shared_rel_cypher(
                match_clause,
                key_var,
                rel_type,
                prop_name,
                strategy=resolved_strategy,
                pairwise_limit=resolved_pairwise,
                tx_batch_size=resolved_tx_batch,
            )
            if shared_cypher is not None:
                post_queries.append(shared_cypher)
        for post_cypher in post_queries:
            session.run(post_cypher).consume()

    return {
        "dataset_kind": batch.dataset_kind,
        "dataset_tag": batch.dataset_tag,
        "clear_existing": clear_existing,
        "loader_config": cfg,
        "companies_merged": len(batch.companies),
        "persons_merged": len(batch.persons),
        "addresses_merged": len(batch.addresses),
        "bank_accounts_merged": len(batch.bank_accounts),
        "invoices_merged": len(batch.invoices),
        "items_merged": len(batch.invoice_items),
        "purchase_orders_merged": len(batch.purchase_orders),
        "transactions_merged": len(batch.transactions),
        "payments_merged": len(batch.payments),
        "blacklist_merged": len(batch.blacklist_entries),
        "skipped_rows": batch.skipped_rows,
        "sample_company_ids": [c.tax_id for c in batch.companies[:8]],
    }
