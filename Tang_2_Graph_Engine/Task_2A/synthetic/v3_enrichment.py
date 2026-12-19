"""Derive deterministic Knowledge Graph v3 datasets from the legacy generator."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any


def _sector(industry_code: str | None) -> str:
    code = str(industry_code or "")
    if code.startswith(("47", "56")):
        return "RETAIL"
    if code.startswith(("41", "42", "43", "4663")):
        return "CONSTRUCTION"
    if code.startswith(("49", "50", "51", "52", "53")):
        return "LOGISTICS"
    if code.startswith(("86", "87")):
        return "HEALTHCARE"
    if code == "4661":
        return "FUEL"
    if code.startswith("62"):
        return "TECHNOLOGY"
    return "GENERAL"


def _canonical_cycle(nodes: list[str]) -> tuple[str, ...]:
    rotations = [tuple(nodes[index:] + nodes[:index]) for index in range(len(nodes))]
    return min(rotations)


def _detect_invoice_cycles(
    invoices: list[dict[str, Any]],
    buyer_by_invoice: dict[str, dict[str, Any]],
) -> list[tuple[str, ...]]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for inv in invoices:
        seller_id = inv.get("seller_tax_id")
        buyer_id = buyer_by_invoice.get(inv.get("invoice_key", ""), {}).get("buyer_tax_id")
        if seller_id and buyer_id and seller_id != buyer_id:
            adjacency[seller_id].add(buyer_id)

    cycles: set[tuple[str, ...]] = set()

    def dfs(start: str, current: str, path: list[str]) -> None:
        # ponytail: enrichment needs two cycles; stream more if scenarios expand.
        if len(cycles) >= 2:
            return
        for neighbour in sorted(adjacency.get(current, set())):
            if neighbour < start:
                continue
            if neighbour == start:
                if len(path) >= 3:
                    cycles.add(_canonical_cycle(path))
                continue
            if neighbour in path or len(path) >= 15:
                continue
            dfs(start, neighbour, path + [neighbour])

    for start in sorted(adjacency):
        dfs(start, start, [start])
        if len(cycles) >= 2:
            break

    return sorted(cycles)


def _resolve_company_accounts(
    companies: list[dict[str, Any]],
    rel_uses_bank: list[dict[str, Any]] | None = None,
    seed: int = 42,
) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if rel_uses_bank is None:
        import inspect
        frame = inspect.currentframe()
        try:
            caller_frame = frame.f_back if frame else None
            if caller_frame and "self" in caller_frame.f_locals:
                gen_self = caller_frame.f_locals["self"]
                if hasattr(gen_self, "rel_uses_bank") and gen_self.rel_uses_bank:
                    rel_uses_bank = gen_self.rel_uses_bank
        except Exception:
            pass
        finally:
            del frame

    if rel_uses_bank is None:
        bank_path = Path(__file__).resolve().parents[1] / "synthetic_data" / "rel_uses_bank.json"
        if bank_path.exists():
            try:
                import json
                with open(bank_path, "r", encoding="utf-8") as f:
                    rel_uses_bank = json.load(f)
            except Exception:
                rel_uses_bank = None

    if rel_uses_bank:
        for rel in sorted(rel_uses_bank, key=lambda r: (str(r.get("tax_id")), str(r.get("account_number")))):
            tid = rel.get("tax_id")
            acct = rel.get("account_number")
            if tid and acct and tid not in mapping:
                mapping[str(tid)] = str(acct)

    for company in companies:
        tid = str(company["tax_id"])
        if tid not in mapping:
            digest = hashlib.sha256(f"{tid}|{seed}".encode("utf-8")).hexdigest()
            digits = "".join(str(int(c, 16) % 10) for c in digest[:14])
            mapping[tid] = f"9{digits[:12]}"

    return mapping


def build_v3_datasets(
    companies: list[dict[str, Any]],
    invoices: list[dict[str, Any]],
    rel_received: list[dict[str, Any]],
    rel_uses_bank: list[dict[str, Any]] | None = None,
    *,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Build normalized identity, transaction, provenance and sector contexts."""

    company_sector = {row["tax_id"]: _sector(row.get("industry_code")) for row in companies}
    buyer_by_invoice = {row["invoice_key"]: row for row in rel_received}
    company_accounts = _resolve_company_accounts(companies, rel_uses_bank, seed)
    cycles = _detect_invoice_cycles(invoices, buyer_by_invoice)

    supported_edges: set[tuple[str, str]] = set()
    unsupported_edges: set[tuple[str, str]] = set()
    if cycles:
        c0 = cycles[0]
        supported_edges = {(c0[i], c0[(i + 1) % len(c0)]) for i in range(len(c0))}
        if len(cycles) > 1:
            c1 = cycles[1]
            unsupported_edges = {(c1[i], c1[(i + 1) % len(c1)]) for i in range(len(c1))}

    reference_data = [
        {"kind": "InvoiceType", "code": "VAT_INVOICE", "name": "Hóa đơn GTGT", "description": "VAT invoice"},
        {"kind": "InvoiceType", "code": "SALES_INVOICE", "name": "Hóa đơn bán hàng", "description": "Sales invoice"},
        {"kind": "IssuanceMode", "code": "TAX_AUTHORITY_CODED", "name": "Có mã CQT", "description": "Tax-authority coded"},
        {"kind": "IssuanceMode", "code": "NON_CODED", "name": "Không mã CQT", "description": "Non-coded"},
    ]
    for code, name in (
        ("GENERAL", "Tổng hợp"), ("RETAIL", "Bán lẻ/POS"),
        ("CONSTRUCTION", "Xây dựng"), ("LOGISTICS", "Logistics"),
        ("HEALTHCARE", "Y tế"), ("FUEL", "Nhiên liệu"),
        ("TECHNOLOGY", "Công nghệ"),
    ):
        reference_data.append({"kind": "Sector", "code": code, "name": name, "description": None})

    identities = []
    company_sectors = []
    for company in companies:
        address = str(company.get("address") or "").strip()
        address_key = hashlib.sha256(address.lower().encode("utf-8")).hexdigest()[:20]
        director_name = company.get("director_name")
        director_uid = None
        if director_name:
            director_uid = "DIR-" + hashlib.sha256(
                str(director_name).lower().encode("utf-8")
            ).hexdigest()[:16]
        identities.append({
            "tax_id": company["tax_id"], "address_key": address_key,
            "raw_text": address, "normalized_text": " ".join(address.lower().split()),
            "director_uid": director_uid, "director_name": director_name,
        })
        company_sectors.append({
            "tax_id": company["tax_id"],
            "sector_codes": [company_sector[company["tax_id"]]],
        })

    invoice_semantics = []
    transactions = []
    payments = []
    events = []
    provenance = []
    retail = []
    construction = []
    previous_by_seller: dict[str, str] = {}
    adjustment_count = 0
    for index, invoice in enumerate(invoices):
        key = invoice["invoice_key"]
        seller_id = invoice["seller_tax_id"]
        buyer = buyer_by_invoice.get(key, {})
        buyer_id = buyer.get("buyer_tax_id")
        sector = company_sector.get(seller_id, "GENERAL")
        type_code = "VAT_INVOICE" if str(invoice.get("invoice_series", "")).startswith("1") else "SALES_INVOICE"
        mode_code = "TAX_AUTHORITY_CODED" if invoice.get("tax_authority_code") else "NON_CODED"
        transaction_key = f"TX|{key}"
        previous_invoice_key = None
        if seller_id in previous_by_seller and adjustment_count < 10:
            previous_invoice_key = previous_by_seller[seller_id]
            adjustment_count += 1
        previous_by_seller[seller_id] = key
        lifecycle_status = "ADJUSTMENT" if previous_invoice_key else "VALID"
        invoice_semantics.append({
            "invoice_key": key, "invoice_type_code": type_code,
            "issuance_mode_code": mode_code, "sector_codes": [sector],
        })
        transactions.append({
            "transaction_key": transaction_key,
            "transaction_type": "DOMESTIC_SALE",
            "transaction_date": invoice["issue_date"],
            "currency": invoice.get("currency", "VND"),
            "total_amount": invoice.get("total_amount", 0),
            "seller_tax_id": seller_id,
            "buyer_tax_id": buyer_id,
            "invoice_keys": [key],
        })

        edge = (seller_id, buyer_id) if buyer_id else None
        if edge and edge in unsupported_edges:
            # Invoice cycle without supporting money flow (missing payment / invoice-only)
            from_account = None
            to_account = None
            method = "TM"
            reference = f"CASH|{key}"
        elif edge and edge in supported_edges:
            # Invoice cycle supported by revolving money flow
            from_account = company_accounts.get(buyer_id)
            to_account = company_accounts.get(seller_id)
            method = "CK"
            reference = f"UNC|{key}"
        elif buyer_id and buyer_id in company_accounts and seller_id in company_accounts:
            # Benign operational B2B trade (valid payments, no cycle)
            from_account = company_accounts.get(buyer_id)
            to_account = company_accounts.get(seller_id)
            method = "CK"
            reference = f"UNC|{key}"
        else:
            from_account = None
            to_account = company_accounts.get(seller_id)
            method = invoice.get("payment_method", "TM/CK")
            reference = key

        payments.append({
            "payment_id": f"PAY|{key}",
            "transaction_key": transaction_key,
            "allocation_id": f"ALLOC|{key}",
            "payment_date": invoice["issue_date"],
            "amount": invoice.get("total_amount", 0),
            "allocated_amount": invoice.get("total_amount", 0),
            "currency": invoice.get("currency", "VND"),
            "method": method,
            "reference": reference,
            "from_account_number": from_account,
            "to_account_number": to_account,
        })
        events.append({
            "event_id": f"EVT|ISSUED|{key}", "transaction_key": transaction_key,
            "event_type": "INVOICE_ADJUSTED" if previous_invoice_key else "INVOICE_ISSUED",
            "occurred_at": f"{invoice['issue_date']}T00:00:00Z",
            "status": "COMPLETED", "amount": invoice.get("total_amount", 0),
        })
        provenance.append({
            "source_id": "SYNTHETIC-GENERATOR", "source_format": "JSON",
            "source_file": "invoices.json", "run_id": "SYNTHETIC-SEED-RUN",
            "started_at": "2025-01-01T00:00:00Z", "parser_version": "3.0",
            "version_id": f"VER|{key}|1", "invoice_key": key,
            "content_sha256": hashlib.sha256(str(sorted(invoice.items())).encode("utf-8")).hexdigest(),
            "lifecycle_status": lifecycle_status, "valid_from": f"{invoice['issue_date']}T00:00:00Z",
            "previous_invoice_key": previous_invoice_key,
            "reason": "Synthetic adjustment lineage" if previous_invoice_key else None,
        })
        if sector == "RETAIL" and len(retail) < 25:
            retail.append({
                "location_id": f"STORE|{seller_id}", "location_name": f"Điểm bán {seller_id}",
                "device_id": f"POS|{seller_id}", "serial_number": f"SN-{seller_id}",
                "receipt_id": f"RCPT|{key}", "issued_at": f"{invoice['issue_date']}T00:00:00Z",
                "amount": invoice.get("total_amount", 0), "invoice_key": key,
            })
        if sector == "CONSTRUCTION" and len(construction) < 25:
            construction.append({
                "project_id": f"PROJECT|{seller_id}", "project_name": f"Dự án {seller_id}",
                "package_id": f"PACKAGE|{key}", "package_name": "Gói công việc tổng hợp",
                "acceptance_id": f"ACCEPT|{key}", "accepted_date": invoice["issue_date"],
                "accepted_amount": invoice.get("total_before_tax", 0),
                "progress_id": f"PROGRESS|{key}", "progress_amount": invoice.get("total_before_tax", 0),
                "due_date": invoice["issue_date"], "invoice_key": key,
            })

    return {
        "reference_data.json": reference_data,
        "identities.json": identities,
        "company_sectors.json": company_sectors,
        "invoice_semantics.json": invoice_semantics,
        "commercial_transactions.json": transactions,
        "payments.json": payments,
        "business_events.json": events,
        "provenance.json": provenance,
        "retail_context.json": retail,
        "construction_context.json": construction,
    }
