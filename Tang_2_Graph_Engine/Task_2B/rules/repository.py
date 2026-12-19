"""Read-only Neo4j data access used by milestone 2B risk detectors."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Protocol, runtime_checkable

from neo4j import GraphDatabase

from Tang_2_Graph_Engine.Task_2A.config.neo4j_config import Neo4jConfig


@dataclass(frozen=True, slots=True)
class InvoiceRef:
    invoice_key: str
    issue_date: date | None
    total_amount: float


@dataclass(frozen=True, slots=True)
class TradeEdge:
    seller_tax_id: str
    buyer_tax_id: str
    invoices: tuple[InvoiceRef, ...]

    @property
    def invoice_count(self) -> int:
        return len(self.invoices)

    @property
    def total_amount(self) -> float:
        return sum(invoice.total_amount for invoice in self.invoices)


@dataclass(frozen=True, slots=True)
class SharedBankGroup:
    account_number: str
    bank_name: str | None
    company_tax_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class B2BInvoice:
    invoice_key: str
    seller_tax_id: str
    buyer_tax_id: str
    issue_date: date | None
    total_amount: float
    total_before_tax: float | None = None
    invoice_number: str | None = None
    invoice_series: str | None = None


@dataclass(frozen=True, slots=True)
class CompanyProfile:
    tax_id: str
    name: str | None
    address: str | None
    director_name: str | None
    charter_capital: float | None
    registration_date: date | None
    is_active: bool | None
    bank_accounts: tuple[str, ...]
    outgoing_invoice_count: int
    outgoing_total_amount: float
    incoming_invoice_count: int
    incoming_total_amount: float


@dataclass(frozen=True, slots=True)
class InvoiceItemFingerprint:
    line_number: int
    item_code: str | None
    item_name: str | None
    unit: str | None
    quantity: float | None
    unit_price: float | None
    total_amount: float | None
    tax_rate: str | None


@dataclass(frozen=True, slots=True)
class DuplicateInvoiceCandidate:
    invoice_key: str
    seller_tax_id: str
    buyer_tax_id: str
    issue_date: date | None
    total_before_tax: float | None
    total_tax: float | None
    total_amount: float
    items: tuple[InvoiceItemFingerprint, ...]


@dataclass(frozen=True, slots=True)
class BlacklistMatch:
    entry_key: str
    tax_id: str
    company_name: str | None
    status: str | None
    source: str | None
    effective_date: date | None
    reason: str | None
    related_invoice_keys: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ThreeWayRecord:
    invoice_key: str
    invoice_amount: float
    seller_tax_id: str
    buyer_tax_id: str
    po_number: str
    po_amount: float
    receipt_number: str | None
    accepted_amount: float | None


@dataclass(frozen=True, slots=True)
class RetailContextRecord:
    receipt_id: str
    invoice_key: str
    device_id: str
    location_id: str
    issued_at: datetime | None
    receipt_amount: float
    invoice_amount: float
    seller_tax_id: str
    has_tax_authority_code: bool | None


@dataclass(frozen=True, slots=True)
class ConstructionContextRecord:
    project_id: str
    package_id: str
    acceptance_id: str | None
    progress_id: str
    invoice_key: str
    seller_tax_id: str
    invoice_date: date | None
    accepted_date: date | None
    invoice_amount: float
    accepted_amount: float | None
    progress_amount: float


@dataclass(frozen=True, slots=True)
class PaymentRecord:
    payment_id: str
    transaction_key: str
    invoice_key: str
    seller_tax_id: str
    buyer_tax_id: str
    from_account: str | None
    to_account: str | None
    payment_date: date | None
    amount: float
    currency: str = "VND"
    method: str | None = None
    reference: str | None = None


@runtime_checkable
class GraphRepository(Protocol):
    """Small read-only contract; fake implementations can be used in tests."""

    def trade_edges(self) -> list[TradeEdge]: ...

    def shared_bank_groups(self) -> list[SharedBankGroup]: ...

    def b2b_invoices(self) -> list[B2BInvoice]: ...

    def company_profiles(self) -> list[CompanyProfile]: ...

    def duplicate_invoice_candidates(self) -> list[DuplicateInvoiceCandidate]: ...

    def blacklist_matches(self) -> list[BlacklistMatch]: ...

    def three_way_records(self) -> list[ThreeWayRecord]: ...

TRADE_EDGES_QUERY = """
MATCH (seller:Company)-[:ISSUED]->(inv:Invoice)-[:RECEIVED_BY]->(buyer:Company)
RETURN seller.tax_id AS seller_tax_id,
       buyer.tax_id AS buyer_tax_id,
       collect({
           invoice_key: inv.invoice_key,
           issue_date: inv.issue_date,
           total_amount: coalesce(inv.total_amount, 0)
       }) AS invoices
ORDER BY seller_tax_id, buyer_tax_id
"""

SHARED_BANK_GROUPS_QUERY = """
MATCH (company:Company)-[:USES_BANK]->(account:BankAccount)
WITH account, collect(DISTINCT company.tax_id) AS company_tax_ids
WHERE size(company_tax_ids) > 1
RETURN account.account_number AS account_number,
       account.bank_name AS bank_name,
       company_tax_ids
ORDER BY account_number
"""

B2B_INVOICES_QUERY = """
MATCH (seller:Company)-[:ISSUED]->(inv:Invoice)-[:RECEIVED_BY]->(buyer:Company)
RETURN inv.invoice_key AS invoice_key,
       seller.tax_id AS seller_tax_id,
       buyer.tax_id AS buyer_tax_id,
       inv.issue_date AS issue_date,
       coalesce(inv.total_amount, 0) AS total_amount,
       inv.total_before_tax AS total_before_tax,
       inv.invoice_number AS invoice_number,
       inv.invoice_series AS invoice_series
ORDER BY seller_tax_id, buyer_tax_id, issue_date, invoice_key
"""

COMPANY_PROFILES_QUERY = """
MATCH (company:Company)
CALL (company) {
    OPTIONAL MATCH (company)-[:USES_BANK]->(account:BankAccount)
    RETURN collect(DISTINCT account.account_number) AS bank_accounts
}
CALL (company) {
    OPTIONAL MATCH (company)-[:ISSUED]->(outgoing:Invoice)
    RETURN count(DISTINCT outgoing) AS outgoing_invoice_count,
           coalesce(sum(outgoing.total_amount), 0) AS outgoing_total_amount
}
CALL (company) {
    OPTIONAL MATCH (incoming:Invoice)-[:RECEIVED_BY]->(company)
    RETURN count(DISTINCT incoming) AS incoming_invoice_count,
           coalesce(sum(incoming.total_amount), 0) AS incoming_total_amount
}
RETURN company.tax_id AS tax_id,
       company.name AS name,
       company.address AS address,
       company.director_name AS director_name,
       company.charter_capital AS charter_capital,
       company.registration_date AS registration_date,
       company.is_active AS is_active,
       bank_accounts,
       outgoing_invoice_count,
       outgoing_total_amount,
       incoming_invoice_count,
       incoming_total_amount
ORDER BY tax_id
"""

DUPLICATE_INVOICE_CANDIDATES_QUERY = """
MATCH (seller:Company)-[:ISSUED]->(inv:Invoice)-[:RECEIVED_BY]->(buyer:Company)
OPTIONAL MATCH (inv)-[:CONTAINS]->(item:InvoiceItem)
WITH seller, buyer, inv, item
ORDER BY item.line_number, item.item_key
WITH seller, buyer, inv, collect(CASE WHEN item IS NULL THEN null ELSE {
    line_number: item.line_number,
    item_code: item.item_code,
    item_name: item.item_name,
    unit: item.unit,
    quantity: item.quantity,
    unit_price: item.unit_price,
    total_amount: item.total_amount,
    tax_rate: item.tax_rate
} END) AS raw_items
RETURN inv.invoice_key AS invoice_key,
       seller.tax_id AS seller_tax_id,
       buyer.tax_id AS buyer_tax_id,
       inv.issue_date AS issue_date,
       inv.total_before_tax AS total_before_tax,
       inv.total_tax AS total_tax,
       coalesce(inv.total_amount, 0) AS total_amount,
       [value IN raw_items WHERE value IS NOT NULL] AS items
ORDER BY seller_tax_id, buyer_tax_id, issue_date, invoice_key
"""

BLACKLIST_MATCHES_QUERY = """
MATCH (company:Company)-[:LISTED_IN]->(entry:BlacklistEntry)
CALL (company) {
    OPTIONAL MATCH (company)-[:ISSUED]->(outgoing:Invoice)
    RETURN collect(DISTINCT outgoing.invoice_key) AS outgoing_keys
}
CALL (company) {
    OPTIONAL MATCH (incoming:Invoice)-[:RECEIVED_BY]->(company)
    RETURN collect(DISTINCT incoming.invoice_key) AS incoming_keys
}
RETURN entry.entry_key AS entry_key,
       company.tax_id AS tax_id,
       company.name AS company_name,
       entry.status AS status,
       entry.source AS source,
       entry.effective_date AS effective_date,
       entry.reason AS reason,
       outgoing_keys + incoming_keys AS related_invoice_keys
ORDER BY tax_id, entry_key
"""

THREE_WAY_RECORDS_QUERY = """
MATCH (seller:Company)-[:ISSUED]->(invoice:Invoice)-[:RECEIVED_BY]->(buyer:Company)
MATCH (invoice)-[:REFERENCES_PO]->(po:PurchaseOrder)
OPTIONAL MATCH (receipt:GoodsReceipt)-[:FULFILLS]->(po)
RETURN invoice.invoice_key AS invoice_key,
       coalesce(invoice.total_before_tax, invoice.total_amount, 0) AS invoice_amount,
       seller.tax_id AS seller_tax_id,
       buyer.tax_id AS buyer_tax_id,
       po.po_number AS po_number,
       coalesce(po.total_amount, 0) AS po_amount,
       receipt.receipt_number AS receipt_number,
       receipt.accepted_amount AS accepted_amount
ORDER BY invoice_key, po_number, receipt_number
"""

RETAIL_CONTEXT_QUERY = """
MATCH (location:RetailLocation)-[:HAS_DEVICE]->(device:POSDevice)-[:GENERATED]->(receipt:SaleReceipt)
MATCH (receipt)-[:REPRESENTED_BY]->(invoice:Invoice)
OPTIONAL MATCH (seller:Company)-[:ISSUED]->(invoice)
RETURN receipt.receipt_id AS receipt_id,
       invoice.invoice_key AS invoice_key,
       device.device_id AS device_id,
       location.location_id AS location_id,
       receipt.issued_at AS issued_at,
       coalesce(receipt.amount, 0) AS receipt_amount,
       coalesce(invoice.total_amount, 0) AS invoice_amount,
       seller.tax_id AS seller_tax_id,
       invoice.has_tax_authority_code AS has_tax_authority_code
ORDER BY device_id, issued_at, receipt_id
"""

CONSTRUCTION_CONTEXT_QUERY = """
MATCH (project:ConstructionProject)-[:HAS_WORK_PACKAGE]->(package:WorkPackage)
MATCH (package)-[:HAS_PROGRESS_PAYMENT]->(progress:ProgressPayment)-[:INVOICED_BY]->(invoice:Invoice)
OPTIONAL MATCH (package)-[:HAS_ACCEPTANCE]->(acceptance:AcceptanceRecord)
OPTIONAL MATCH (seller:Company)-[:ISSUED]->(invoice)
RETURN project.project_id AS project_id,
       package.package_id AS package_id,
       acceptance.acceptance_id AS acceptance_id,
       progress.progress_id AS progress_id,
       invoice.invoice_key AS invoice_key,
       seller.tax_id AS seller_tax_id,
       invoice.issue_date AS invoice_date,
       acceptance.accepted_date AS accepted_date,
       coalesce(invoice.total_before_tax, invoice.total_amount, 0) AS invoice_amount,
       acceptance.accepted_amount AS accepted_amount,
       coalesce(progress.amount, 0) AS progress_amount
ORDER BY project_id, package_id, progress_id, invoice_key
"""

PAYMENT_RECORDS_QUERY = """
MATCH (seller:Company)-[:ISSUED]->(inv:Invoice)-[:RECEIVED_BY]->(buyer:Company)
MATCH (tx:CommercialTransaction)-[:DOCUMENTED_BY]->(inv)
MATCH (payment:Payment)-[:SETTLES]->(tx)
OPTIONAL MATCH (payment)-[:FROM_ACCOUNT]->(from_ba:BankAccount)
OPTIONAL MATCH (payment)-[:TO_ACCOUNT]->(to_ba:BankAccount)
RETURN payment.payment_id AS payment_id,
       tx.transaction_key AS transaction_key,
       inv.invoice_key AS invoice_key,
       seller.tax_id AS seller_tax_id,
       buyer.tax_id AS buyer_tax_id,
       from_ba.account_number AS from_account,
       to_ba.account_number AS to_account,
       payment.payment_date AS payment_date,
       coalesce(payment.amount, 0) AS amount,
       coalesce(payment.currency, 'VND') AS currency,
       payment.method AS method,
       payment.reference AS reference
ORDER BY seller_tax_id, buyer_tax_id, payment_date, payment_id
"""

PARAMETRIC_PAYMENT_CYCLE_QUERY = """
MATCH (seller:Company)-[:ISSUED]->(inv:Invoice)-[:RECEIVED_BY]->(buyer:Company)
MATCH (tx:CommercialTransaction)-[:DOCUMENTED_BY]->(inv)
MATCH (payment:Payment)-[:SETTLES]->(tx)
MATCH (payment)-[:FROM_ACCOUNT]->(from_ba:BankAccount)
MATCH (payment)-[:TO_ACCOUNT]->(to_ba:BankAccount)
WHERE payment.payment_date IS NOT NULL
  AND ($start_date IS NULL OR payment.payment_date >= date($start_date))
  AND ($end_date IS NULL OR payment.payment_date <= date($end_date))
RETURN payment.payment_id AS payment_id,
       tx.transaction_key AS transaction_key,
       inv.invoice_key AS invoice_key,
       seller.tax_id AS seller_tax_id,
       buyer.tax_id AS buyer_tax_id,
       from_ba.account_number AS from_account,
       to_ba.account_number AS to_account,
       payment.payment_date AS payment_date,
       payment.amount AS amount,
       payment.currency AS currency,
       payment.reference AS reference
ORDER BY payment_date, payment_id
LIMIT $limit
"""


def _as_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value


    if hasattr(value, "to_native"):
        native = value.to_native()
        return native.date() if isinstance(native, datetime) else native
    if hasattr(value, "iso_format"):
        return date.fromisoformat(value.iso_format())
    return date.fromisoformat(str(value))


def _as_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if hasattr(value, "to_native"):
        native = value.to_native()
        return native if isinstance(native, datetime) else None
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


class Neo4jGraphRepository:
    """
    Production read-only repository.

    Queries deliberately never return ``risk_label`` or any ground-truth
    field. Ground truth belongs exclusively to the evaluator, preventing
    target leakage into detector decisions.
    """

    def __init__(self, config: Neo4jConfig | None = None, *, driver: Any | None = None):
        self.config = config or Neo4jConfig()
        self._owns_driver = driver is None
        self._driver = driver or GraphDatabase.driver(
            self.config.uri,
            auth=(self.config.username, self.config.password),
        )

    def __enter__(self) -> "Neo4jGraphRepository":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def verify_connectivity(self) -> None:
        self._driver.verify_connectivity()

    def close(self) -> None:
        if self._owns_driver:
            self._driver.close()

    def _read(self, query: str) -> list[dict[str, Any]]:
        with self._driver.session(database=self.config.database) as session:
            return session.execute_read(
                lambda transaction: [dict(record) for record in transaction.run(query)]
            )

    def trade_edges(self) -> list[TradeEdge]:
        edges: list[TradeEdge] = []
        for row in self._read(TRADE_EDGES_QUERY):
            invoices = tuple(
                sorted(
                    (
                        InvoiceRef(
                            invoice_key=str(item["invoice_key"]),
                            issue_date=_as_date(item.get("issue_date")),
                            total_amount=float(item.get("total_amount") or 0),
                        )
                        for item in row.get("invoices", [])
                    ),
                    key=lambda invoice: invoice.invoice_key,
                )
            )
            edges.append(
                TradeEdge(
                    seller_tax_id=str(row["seller_tax_id"]),
                    buyer_tax_id=str(row["buyer_tax_id"]),
                    invoices=invoices,
                )
            )
        return edges

    def shared_bank_groups(self) -> list[SharedBankGroup]:
        return [
            SharedBankGroup(
                account_number=str(row["account_number"]),
                bank_name=str(row["bank_name"]) if row.get("bank_name") is not None else None,
                company_tax_ids=tuple(sorted(str(value) for value in row["company_tax_ids"])),
            )
            for row in self._read(SHARED_BANK_GROUPS_QUERY)
        ]

    def b2b_invoices(self) -> list[B2BInvoice]:
        return [
            B2BInvoice(
                invoice_key=str(row["invoice_key"]),
                seller_tax_id=str(row["seller_tax_id"]),
                buyer_tax_id=str(row["buyer_tax_id"]),
                issue_date=_as_date(row.get("issue_date")),
                total_amount=float(row.get("total_amount") or 0),
                total_before_tax=(
                    float(row["total_before_tax"])
                    if row.get("total_before_tax") is not None
                    else None
                ),
                invoice_number=(
                    str(row["invoice_number"]) if row.get("invoice_number") is not None else None
                ),
                invoice_series=(
                    str(row["invoice_series"]) if row.get("invoice_series") is not None else None
                ),
            )
            for row in self._read(B2B_INVOICES_QUERY)
        ]

    def company_profiles(self) -> list[CompanyProfile]:
        return [
            CompanyProfile(
                tax_id=str(row["tax_id"]),
                name=str(row["name"]) if row.get("name") is not None else None,
                address=str(row["address"]) if row.get("address") is not None else None,
                director_name=(
                    str(row["director_name"]) if row.get("director_name") is not None else None
                ),
                charter_capital=(
                    float(row["charter_capital"])
                    if row.get("charter_capital") is not None
                    else None
                ),
                registration_date=_as_date(row.get("registration_date")),
                is_active=(bool(row["is_active"]) if row.get("is_active") is not None else None),
                bank_accounts=tuple(
                    sorted(str(value) for value in row.get("bank_accounts", []) if value is not None)
                ),
                outgoing_invoice_count=int(row.get("outgoing_invoice_count") or 0),
                outgoing_total_amount=float(row.get("outgoing_total_amount") or 0),
                incoming_invoice_count=int(row.get("incoming_invoice_count") or 0),
                incoming_total_amount=float(row.get("incoming_total_amount") or 0),
            )
            for row in self._read(COMPANY_PROFILES_QUERY)
        ]

    def duplicate_invoice_candidates(self) -> list[DuplicateInvoiceCandidate]:
        candidates: list[DuplicateInvoiceCandidate] = []
        for row in self._read(DUPLICATE_INVOICE_CANDIDATES_QUERY):
            items = tuple(
                InvoiceItemFingerprint(
                    line_number=int(item.get("line_number") or 0),
                    item_code=(
                        str(item["item_code"]) if item.get("item_code") is not None else None
                    ),
                    item_name=(
                        str(item["item_name"]) if item.get("item_name") is not None else None
                    ),
                    unit=str(item["unit"]) if item.get("unit") is not None else None,
                    quantity=(
                        float(item["quantity"]) if item.get("quantity") is not None else None
                    ),
                    unit_price=(
                        float(item["unit_price"]) if item.get("unit_price") is not None else None
                    ),
                    total_amount=(
                        float(item["total_amount"])
                        if item.get("total_amount") is not None
                        else None
                    ),
                    tax_rate=(
                        str(item["tax_rate"]) if item.get("tax_rate") is not None else None
                    ),
                )
                for item in row.get("items", [])
            )
            candidates.append(
                DuplicateInvoiceCandidate(
                    invoice_key=str(row["invoice_key"]),
                    seller_tax_id=str(row["seller_tax_id"]),
                    buyer_tax_id=str(row["buyer_tax_id"]),
                    issue_date=_as_date(row.get("issue_date")),
                    total_before_tax=(
                        float(row["total_before_tax"])
                        if row.get("total_before_tax") is not None
                        else None
                    ),
                    total_tax=(
                        float(row["total_tax"]) if row.get("total_tax") is not None else None
                    ),
                    total_amount=float(row.get("total_amount") or 0),
                    items=items,
                )
            )
        return candidates

    def blacklist_matches(self) -> list[BlacklistMatch]:
        return [
            BlacklistMatch(
                entry_key=str(row["entry_key"]),
                tax_id=str(row["tax_id"]),
                company_name=(
                    str(row["company_name"]) if row.get("company_name") is not None else None
                ),
                status=str(row["status"]) if row.get("status") is not None else None,
                source=str(row["source"]) if row.get("source") is not None else None,
                effective_date=_as_date(row.get("effective_date")),
                reason=str(row["reason"]) if row.get("reason") is not None else None,
                related_invoice_keys=tuple(
                    sorted(
                        {
                            str(value)
                            for value in row.get("related_invoice_keys", [])
                            if value is not None
                        }
                    )
                ),
            )
            for row in self._read(BLACKLIST_MATCHES_QUERY)
        ]

    def three_way_records(self) -> list[ThreeWayRecord]:
        return [
            ThreeWayRecord(
                invoice_key=str(row["invoice_key"]),
                invoice_amount=float(row.get("invoice_amount") or 0),
                seller_tax_id=str(row["seller_tax_id"]),
                buyer_tax_id=str(row["buyer_tax_id"]),
                po_number=str(row["po_number"]),
                po_amount=float(row.get("po_amount") or 0),
                receipt_number=(
                    str(row["receipt_number"])
                    if row.get("receipt_number") is not None
                    else None
                ),
                accepted_amount=(
                    float(row["accepted_amount"])
                    if row.get("accepted_amount") is not None
                    else None
                ),
            )
            for row in self._read(THREE_WAY_RECORDS_QUERY)
        ]

    def retail_context_records(self) -> list[RetailContextRecord]:
        return [
            RetailContextRecord(
                receipt_id=str(row["receipt_id"]),
                invoice_key=str(row["invoice_key"]),
                device_id=str(row["device_id"]),
                location_id=str(row["location_id"]),
                issued_at=_as_datetime(row.get("issued_at")),
                receipt_amount=float(row.get("receipt_amount") or 0),
                invoice_amount=float(row.get("invoice_amount") or 0),
                seller_tax_id=str(row.get("seller_tax_id") or ""),
                has_tax_authority_code=(
                    bool(row["has_tax_authority_code"])
                    if row.get("has_tax_authority_code") is not None else None
                ),
            )
            for row in self._read(RETAIL_CONTEXT_QUERY)
        ]

    def construction_context_records(self) -> list[ConstructionContextRecord]:
        return [
            ConstructionContextRecord(
                project_id=str(row["project_id"]),
                package_id=str(row["package_id"]),
                acceptance_id=(str(row["acceptance_id"]) if row.get("acceptance_id") else None),
                progress_id=str(row["progress_id"]),
                invoice_key=str(row["invoice_key"]),
                seller_tax_id=str(row.get("seller_tax_id") or ""),
                invoice_date=_as_date(row.get("invoice_date")),
                accepted_date=_as_date(row.get("accepted_date")),
                invoice_amount=float(row.get("invoice_amount") or 0),
                accepted_amount=(float(row["accepted_amount"]) if row.get("accepted_amount") is not None else None),
                progress_amount=float(row.get("progress_amount") or 0),
            )
            for row in self._read(CONSTRUCTION_CONTEXT_QUERY)
        ]

    def payment_records(self) -> list[PaymentRecord]:
        return [
            PaymentRecord(
                payment_id=str(row["payment_id"]),
                transaction_key=str(row["transaction_key"]),
                invoice_key=str(row["invoice_key"]),
                seller_tax_id=str(row["seller_tax_id"]),
                buyer_tax_id=str(row["buyer_tax_id"]),
                from_account=str(row["from_account"]) if row.get("from_account") is not None else None,
                to_account=str(row["to_account"]) if row.get("to_account") is not None else None,
                payment_date=_as_date(row.get("payment_date")),
                amount=float(row.get("amount") or 0),
                currency=str(row.get("currency") or "VND"),
                method=str(row["method"]) if row.get("method") is not None else None,
                reference=str(row["reference"]) if row.get("reference") is not None else None,
            )
            for row in self._read(PAYMENT_RECORDS_QUERY)
        ]

    def find_payment_cycles_parametric(
        self,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        with self._driver.session(database=self.config.database) as session:
            params = {
                "start_date": start_date,
                "end_date": end_date,
                "limit": limit,
            }
            return session.execute_read(
                lambda tx: [dict(record) for record in tx.run(PARAMETRIC_PAYMENT_CYCLE_QUERY, params)]
            )
