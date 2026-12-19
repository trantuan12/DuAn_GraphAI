"""Load parsed and synthetic invoice data into Neo4j."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from neo4j import GraphDatabase

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Tang_2_Graph_Engine.Task_2A.config.neo4j_config import Neo4jConfig
from Tang_2_Graph_Engine.Task_2A.schema.graph_schema import (
    CYPHER_AGGREGATE_TRADED_WITH,
    CYPHER_INFER_SHARED_ADDRESS,
    CYPHER_INFER_SHARED_BANK,
    CYPHER_INFER_SHARED_DIRECTOR,
    CYPHER_MERGE_BANK_ACCOUNT,
    CYPHER_MERGE_BLACKLIST_ENTRY,
    CYPHER_MERGE_COMPANY,
    CYPHER_MERGE_GOODS_RECEIPT,
    CYPHER_MERGE_INVOICE,
    CYPHER_MERGE_INVOICE_ITEM,
    CYPHER_MERGE_PERSON,
    CYPHER_MERGE_PURCHASE_ORDER,
    CYPHER_REL_ISSUED,
    CYPHER_REL_RECEIVED_COMPANY,
    CYPHER_REL_RECEIVED_PERSON,
    CYPHER_REL_USES_BANK,
    CYPHER_REMOVE_GROUND_TRUTH_LABELS,
    CYPHER_LINK_COMPANY_SECTORS,
    CYPHER_LINK_INVOICE_SEMANTICS,
    CYPHER_MERGE_BUSINESS_EVENTS,
    CYPHER_MERGE_CONSTRUCTION_CONTEXT,
    CYPHER_MERGE_IDENTITIES,
    CYPHER_MERGE_PAYMENTS,
    CYPHER_MERGE_PROVENANCE,
    CYPHER_MERGE_REFERENCE_DATA,
    CYPHER_MERGE_RETAIL_CONTEXT,
    CYPHER_MERGE_TRANSACTIONS,
    initialize_schema,
    clear_all_data,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
)
logger = logging.getLogger("GraphLoader")


def build_invoice_key(seller_tax_id: str, invoice_series: str, invoice_number: str) -> str:
    """Tạo cùng một khóa hóa đơn cho dữ liệu thật và synthetic."""
    parts = (seller_tax_id.strip(), invoice_series.strip(), invoice_number.strip())
    if not all(parts):
        raise ValueError("Hóa đơn phải có MST bên bán, ký hiệu và số hóa đơn")
    return "|".join(parts)


class GraphLoader:
    """
    Pipeline nạp dữ liệu JSON vào Neo4j theo batch.
    Hỗ trợ nạp cả dữ liệu thực tế từ Tầng 1 và dữ liệu synthetic.
    """

    def __init__(self, config: Neo4jConfig | None = None):
        self.config = config or Neo4jConfig()
        self.driver = None
        self.stats = {
            "companies": 0,
            "persons": 0,
            "bank_accounts": 0,
            "invoices": 0,
            "invoice_items": 0,
            "purchase_orders": 0,
            "goods_receipts": 0,
            "blacklist_entries": 0,
            "relationships": 0,
            "inferred_rels": 0,
            "reference_nodes": 0,
            "identities": 0,
            "transactions": 0,
            "payments": 0,
            "payment_account_links": 0,
            "unresolved_payment_accounts": 0,
            "business_events": 0,
            "provenance_records": 0,
            "retail_records": 0,
            "construction_records": 0,
        }

    def connect(self) -> None:
        """Kết nối tới Neo4j."""
        self.driver = GraphDatabase.driver(
            self.config.uri,
            auth=(self.config.username, self.config.password)
        )
        self.driver.verify_connectivity()
        logger.info(f"✅ Kết nối Neo4j thành công: {self.config.uri}")

    def close(self) -> None:
        """Đóng kết nối."""
        if self.driver:
            self.driver.close()
            logger.info("🔌 Đã đóng kết nối Neo4j")

    def _batch_execute(self, cypher: str, data: List[Dict], param_name: str, label: str) -> int:
        """Chạy Cypher query theo batch để tối ưu hiệu suất."""
        if not data:
            return 0
        if self.driver is None:
            raise RuntimeError("Chưa kết nối Neo4j; hãy gọi connect() trước")

        batch_size = self.config.batch_size
        total = len(data)
        loaded = 0

        with self.driver.session(database=self.config.database) as session:
            for i in range(0, total, batch_size):
                batch = data[i:i + batch_size]
                session.execute_write(
                    lambda tx, q=cypher, p=param_name, b=batch: tx.run(q, {p: b}).consume()
                )
                loaded += len(batch)
                if loaded % 1000 == 0 or loaded == total:
                    logger.info(f"  [{label}] {loaded:>6,d}/{total:,d}")

        return loaded

    def verify_payment_accounts(
        self,
        payments: List[Dict[str, Any]],
        existing_accounts: set[str] | None = None,
        *,
        strict: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Xác minh các tài khoản ngân hàng tham chiếu trong Payment.
        Nếu tài khoản tham chiếu không tồn tại trong graph, không được tạo node rỗng/im lặng.
        Trả về danh sách các thanh toán có tài khoản chưa được định danh.
        """
        if existing_accounts is None and self.driver is not None:
            with self.driver.session(database=self.config.database) as session:
                res = session.run("MATCH (b:BankAccount) RETURN b.account_number AS acct")
                existing_accounts = {str(r["acct"]) for r in res}
        elif existing_accounts is None:
            existing_accounts = set()

        unresolved = []
        for payment in payments:
            from_acc = payment.get("from_account_number") or payment.get("from_account")
            to_acc = payment.get("to_account_number") or payment.get("to_account")
            missing = []
            if from_acc and str(from_acc) not in existing_accounts:
                missing.append(f"from_account:{from_acc}")
            if to_acc and str(to_acc) not in existing_accounts:
                missing.append(f"to_account:{to_acc}")
            if missing:
                unresolved.append({
                    "payment_id": payment.get("payment_id"),
                    "transaction_key": payment.get("transaction_key"),
                    "missing_accounts": missing,
                })

        if unresolved:
            logger.warning(
                f"⚠️ Phát hiện {len(unresolved)} thanh toán tham chiếu tài khoản chưa tồn tại trong Graph"
            )
            if strict:
                raise ValueError(
                    f"Tài khoản thanh toán tham chiếu không tồn tại trong Graph: {unresolved[:5]}"
                )
        return unresolved

    def load_synthetic_data(self, synthetic_dir: str | Path) -> Dict[str, int]:
        """Nạp toàn bộ dữ liệu synthetic từ thư mục JSON vào Neo4j."""
        data_dir = Path(synthetic_dir)
        if not data_dir.exists():
            raise FileNotFoundError(f"Thư mục synthetic_data không tồn tại: {data_dir}")

        logger.info("=" * 70)
        logger.info("GRAPHAI - NẠP DỮ LIỆU SYNTHETIC VÀO NEO4J")
        logger.info("=" * 70)

        start_time = time.time()
        self.stats = {key: 0 for key in self.stats}
        self._verify_manifest(data_dir)


        companies = self._load_json(data_dir / "companies.json")
        persons = self._load_json(data_dir / "persons.json")
        bank_accounts = self._load_json(data_dir / "bank_accounts.json")
        invoices = self._load_json(data_dir / "invoices.json")
        invoice_items = self._load_json(data_dir / "invoice_items.json")
        purchase_orders = self._load_optional_json(data_dir / "purchase_orders.json")
        goods_receipts = self._load_optional_json(data_dir / "goods_receipts.json")
        blacklist_entries = self._load_optional_json(data_dir / "blacklist_entries.json")
        rel_issued = self._load_json(data_dir / "rel_issued.json")
        rel_received = self._load_json(data_dir / "rel_received.json")
        rel_uses_bank = self._load_json(data_dir / "rel_uses_bank.json")
        reference_data = self._load_optional_json(data_dir / "reference_data.json")
        identities = self._load_optional_json(data_dir / "identities.json")
        company_sectors = self._load_optional_json(data_dir / "company_sectors.json")
        invoice_semantics = self._load_optional_json(data_dir / "invoice_semantics.json")
        transactions = self._load_optional_json(data_dir / "commercial_transactions.json")
        payments = self._load_optional_json(data_dir / "payments.json")
        business_events = self._load_optional_json(data_dir / "business_events.json")
        provenance = self._load_optional_json(data_dir / "provenance.json")
        retail_context = self._load_optional_json(data_dir / "retail_context.json")
        construction_context = self._load_optional_json(data_dir / "construction_context.json")


        logger.info("\n📥 [BƯỚC 1/4] Nạp Nodes...")
        self.stats["reference_nodes"] = self._batch_execute(
            CYPHER_MERGE_REFERENCE_DATA, reference_data, "rows", "ReferenceData"
        )
        self.stats["companies"] = self._batch_execute(
            CYPHER_MERGE_COMPANY, companies, "companies", "Company"
        )
        self.stats["persons"] = self._batch_execute(
            CYPHER_MERGE_PERSON, persons, "persons", "Person"
        )
        self.stats["bank_accounts"] = self._batch_execute(
            CYPHER_MERGE_BANK_ACCOUNT, bank_accounts, "accounts", "BankAccount"
        )
        self.stats["invoices"] = self._batch_execute(
            CYPHER_MERGE_INVOICE, invoices, "invoices", "Invoice"
        )
        self.stats["invoice_items"] = self._batch_execute(
            CYPHER_MERGE_INVOICE_ITEM, invoice_items, "items", "InvoiceItem"
        )
        self.stats["purchase_orders"] = self._batch_execute(
            CYPHER_MERGE_PURCHASE_ORDER, purchase_orders, "orders", "PurchaseOrder"
        )
        self.stats["goods_receipts"] = self._batch_execute(
            CYPHER_MERGE_GOODS_RECEIPT, goods_receipts, "receipts", "GoodsReceipt"
        )
        self.stats["blacklist_entries"] = self._batch_execute(
            CYPHER_MERGE_BLACKLIST_ENTRY,
            blacklist_entries,
            "entries",
            "BlacklistEntry",
        )
        self.stats["identities"] = self._batch_execute(
            CYPHER_MERGE_IDENTITIES, identities, "rows", "Identity"
        )
        self._batch_execute(
            CYPHER_LINK_COMPANY_SECTORS, company_sectors, "rows", "CompanySector"
        )
        self._batch_execute(
            CYPHER_LINK_INVOICE_SEMANTICS, invoice_semantics, "rows", "InvoiceSemantic"
        )
        self.stats["transactions"] = self._batch_execute(
            CYPHER_MERGE_TRANSACTIONS, transactions, "rows", "CommercialTransaction"
        )
        existing_account_set = {str(a["account_number"]) for a in bank_accounts}
        unresolved_payments = self.verify_payment_accounts(payments, existing_account_set)
        self.stats["unresolved_payment_accounts"] = len(unresolved_payments)
        self.stats["payments"] = self._batch_execute(
            CYPHER_MERGE_PAYMENTS, payments, "rows", "Payment"
        )
        self.stats["business_events"] = self._batch_execute(
            CYPHER_MERGE_BUSINESS_EVENTS, business_events, "rows", "BusinessEvent"
        )
        self.stats["provenance_records"] = self._batch_execute(
            CYPHER_MERGE_PROVENANCE, provenance, "rows", "Provenance"
        )
        self.stats["retail_records"] = self._batch_execute(
            CYPHER_MERGE_RETAIL_CONTEXT, retail_context, "rows", "RetailContext"
        )
        self.stats["construction_records"] = self._batch_execute(
            CYPHER_MERGE_CONSTRUCTION_CONTEXT,
            construction_context,
            "rows",
            "ConstructionContext",
        )
        with self.driver.session(database=self.config.database) as session:
            account_links = session.run(
                "MATCH (p:Payment)-[r:FROM_ACCOUNT|TO_ACCOUNT]->(:BankAccount) "
                "WHERE p.payment_id IN $payment_ids RETURN count(r) AS count",
                payment_ids=[payment["payment_id"] for payment in payments],
            ).single()
            self.stats["payment_account_links"] = account_links["count"]
            scrub_summary = session.run(CYPHER_REMOVE_GROUND_TRUTH_LABELS).consume()
            self.stats["ground_truth_properties_removed"] = scrub_summary.counters.properties_set


        logger.info("\n🔗 [BƯỚC 2/4] Nạp Relationships...")
        rel_count = 0
        rel_count += self._batch_execute(
            CYPHER_REL_ISSUED, rel_issued, "rels", "ISSUED"
        )

        rel_received_company = [r for r in rel_received if r.get("buyer_type") == "Company"]
        rel_received_person = [r for r in rel_received if r.get("buyer_type") == "Person"]
        rel_count += self._batch_execute(
            CYPHER_REL_RECEIVED_COMPANY, rel_received_company, "rels", "RECEIVED_BY(Company)"
        )
        rel_count += self._batch_execute(
            CYPHER_REL_RECEIVED_PERSON, rel_received_person, "rels", "RECEIVED_BY(Person)"
        )
        rel_count += self._batch_execute(
            CYPHER_REL_USES_BANK, rel_uses_bank, "rels", "USES_BANK"
        )
        self.stats["relationships"] = rel_count


        logger.info("\n🔍 [BƯỚC 3/4] Suy diễn quan hệ ẩn (Inferred Relationships)...")
        self.refresh_inferred_relationships()


        elapsed = time.time() - start_time
        logger.info(f"\n🏁 [BƯỚC 4/4] HOÀN TẤT trong {elapsed:.1f} giây")
        logger.info("=" * 70)
        logger.info("📊 THỐNG KÊ NẠP DỮ LIỆU:")
        for key, val in self.stats.items():
            logger.info(f"  {key:>20s}: {val:>6,d}")
        logger.info("=" * 70)

        return self.stats

    def refresh_inferred_relationships(self) -> int:
        """Xóa quan hệ suy diễn cũ và tính lại từ trạng thái graph hiện tại."""
        if self.driver is None:
            raise RuntimeError("Chưa kết nối Neo4j; hãy gọi connect() trước")
        inferred_types = (
            "SHARED_ADDRESS", "SHARED_DIRECTOR", "SHARED_BANK_ACCOUNT", "TRADED_WITH"
        )
        def refresh(tx):
            for rel_type in inferred_types:
                tx.run(f"MATCH ()-[r:{rel_type}]->() DELETE r").consume()

            inferred_count = 0
            for label, cypher in [
                ("SHARED_ADDRESS", CYPHER_INFER_SHARED_ADDRESS),
                ("SHARED_DIRECTOR", CYPHER_INFER_SHARED_DIRECTOR),
                ("SHARED_BANK_ACCOUNT", CYPHER_INFER_SHARED_BANK),
                ("TRADED_WITH", CYPHER_AGGREGATE_TRADED_WITH),
            ]:
                result = tx.run(cypher)
                summary = result.consume()
                count = summary.counters.relationships_created
                inferred_count += count
                logger.info(f"  [{label}] +{count} quan hệ suy diễn")
            return inferred_count

        with self.driver.session(database=self.config.database) as session:
            inferred_count = session.execute_write(refresh)
        self.stats["inferred_rels"] = inferred_count
        return inferred_count





    def load_real_invoices(self, parsed_results_dir: str | Path, *, strict: bool = True) -> int:
        """
        Nạp hóa đơn thực tế đã bóc tách ở Tầng 1 vào Neo4j.
        Chuyển đổi InvoiceRecord JSON → Cypher MERGE queries.
        """
        results_dir = Path(parsed_results_dir)
        if not results_dir.exists():
            logger.warning(f"⚠️ Thư mục parsed_results không tồn tại: {results_dir}")
            return 0

        json_files = list(results_dir.glob("*_parsed.json"))
        logger.info(f"\n📄 Nạp {len(json_files)} hóa đơn thực tế từ Tầng 1...")

        count = 0
        errors = []
        for json_file in json_files:
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    record = json.load(f)
                self._load_single_invoice_record(record)
                count += 1
                logger.info(f"  ✅ {json_file.name}")
            except Exception as e:
                logger.error(f"  ❌ {json_file.name}: {e}")
                errors.append(f"{json_file.name}: {e}")

        logger.info(f"  Đã nạp {count}/{len(json_files)} hóa đơn thực tế vào Neo4j")
        if errors and strict:
            raise RuntimeError("Nạp hóa đơn thật không hoàn tất: " + "; ".join(errors))
        return count

    def _load_single_invoice_record(self, record: Dict[str, Any]) -> None:
        """Nạp một hóa đơn trong một transaction để tránh dữ liệu dở dang."""
        if self.driver is None:
            raise RuntimeError("Chưa kết nối Neo4j; hãy gọi connect() trước")
        with self.driver.session(database=self.config.database) as session:
            session.execute_write(self._write_single_invoice, record)

    @staticmethod
    def _run(tx: Any, cypher: str, parameters: Dict[str, Any]) -> None:
        tx.run(cypher, parameters).consume()

    @classmethod
    def _write_single_invoice(cls, tx: Any, record: Dict[str, Any]) -> None:
        seller = record.get("seller") or {}
        buyer = record.get("buyer") or {}
        items = record.get("items") or []
        integrity = record.get("integrity_check") or {}

        seller_tax_id = (seller.get("tax_id") or "").strip()
        invoice_series = str(record.get("invoice_series") or "").strip()
        invoice_number = str(record.get("invoice_number") or "").strip()
        issue_date = record.get("issue_date")
        if not issue_date:
            raise ValueError("Hóa đơn thiếu issue_date")
        invoice_key = build_invoice_key(seller_tax_id, invoice_series, invoice_number)

        company_defaults = {
            "director_name": None,
            "charter_capital": None,
            "registration_date": None,
            "industry_code": None,
            "is_active": None,
            "risk_label": "REAL_DATA",
        }
        seller_data = {
            **company_defaults,
            "tax_id": seller_tax_id,
            "name": seller.get("name"),
            "address": seller.get("address"),
            "phone": seller.get("phone"),
            "email": seller.get("email"),
        }
        cls._run(tx, CYPHER_MERGE_COMPANY, {"companies": [seller_data]})

        if seller.get("bank_account"):
            cls._run(tx, CYPHER_MERGE_BANK_ACCOUNT, {"accounts": [{
                "account_number": seller["bank_account"],
                "bank_name": seller.get("bank_name"),
            }]})
            cls._run(tx, CYPHER_REL_USES_BANK, {"rels": [{
                "tax_id": seller_tax_id,
                "account_number": seller["bank_account"],
            }]})

        buyer_uid = None
        if buyer.get("tax_id"):
            buyer_data = {
                **company_defaults,
                "tax_id": buyer["tax_id"],
                "name": buyer.get("name") or buyer.get("buyer_legal_name"),
                "address": buyer.get("address"),
                "phone": buyer.get("phone"),
                "email": buyer.get("email"),
            }
            cls._run(tx, CYPHER_MERGE_COMPANY, {"companies": [buyer_data]})
        else:
            buyer_name = buyer.get("buyer_legal_name") or buyer.get("name") or "Không xác định"
            buyer_address = buyer.get("address") or ""
            buyer_uid = buyer.get("uid") or hashlib.sha256(
                f"{buyer_name}||{buyer_address}".lower().encode("utf-8")
            ).hexdigest()[:16]
            cls._run(tx, CYPHER_MERGE_PERSON, {"persons": [{
                "uid": buyer_uid,
                "name": buyer_name,
                "address": buyer_address,
                "phone": buyer.get("phone"),
            }]})

        cls._run(tx, CYPHER_MERGE_INVOICE, {"invoices": [{
            "invoice_key": invoice_key,
            "seller_tax_id": seller_tax_id,
            "invoice_series": invoice_series,
            "invoice_number": invoice_number,
            "invoice_name": record.get("invoice_name", "Hóa đơn giá trị gia tăng"),
            "issue_date": issue_date,
            "total_before_tax": record.get("total_before_tax", 0),
            "total_tax": record.get("total_tax", 0),
            "total_amount": record.get("total_amount", 0),
            "payment_method": record.get("payment_method", "TM/CK"),
            "currency": record.get("currency", "VND"),
            "tax_authority_code": record.get("tax_authority_code"),
            "has_tax_authority_code": integrity.get("has_tax_authority_code", False),
            "seller_signed": integrity.get("seller_signed", False),
            "tax_signed": integrity.get("tax_signed", False),
            "is_fully_certified": integrity.get("is_fully_certified", False),
            "risk_label": "REAL_DATA",
            "schema_version": record.get("schema_version", "2.1"),
            "transaction_type": record.get("transaction_type"),
            "lifecycle_status": record.get("lifecycle_status", "VALID"),
        }]})

        cls._run(tx, CYPHER_LINK_INVOICE_SEMANTICS, {"rows": [{
            "invoice_key": invoice_key,
            "invoice_type_code": record.get("legal_invoice_type"),
            "issuance_mode_code": record.get("issuance_mode"),
            "sector_codes": record.get("sector_codes") or [],
        }]})

        provenance = record.get("provenance") or {}
        lineage = record.get("lineage") or {}
        if provenance:
            reference_series = lineage.get("reference_series")
            reference_number = lineage.get("reference_number")
            previous_invoice_key = (
                build_invoice_key(seller_tax_id, str(reference_series), str(reference_number))
                if reference_series and reference_number
                else None
            )
            content_hash = provenance.get("content_sha256") or hashlib.sha256(
                json.dumps(record, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()
            parsed_at = provenance.get("parsed_at") or f"{issue_date}T00:00:00Z"
            cls._run(tx, CYPHER_MERGE_PROVENANCE, {"rows": [{
                "source_id": f"SOURCE|{content_hash[:20]}",
                "source_format": provenance.get("source_format", record.get("source_format", "JSON")),
                "source_file": provenance.get("source_file"),
                "run_id": f"INGEST|{content_hash[:20]}",
                "started_at": parsed_at,
                "parser_version": provenance.get("parser_version", record.get("schema_version", "3.0")),
                "version_id": f"VERSION|{invoice_key}|{content_hash[:12]}",
                "invoice_key": invoice_key,
                "content_sha256": content_hash,
                "lifecycle_status": record.get("lifecycle_status", "VALID"),
                "valid_from": parsed_at,
                "previous_invoice_key": previous_invoice_key,
                "reason": lineage.get("reason"),
            }]})

        item_rows = []
        for idx, item in enumerate(items, 1):
            item_rows.append({
                "item_key": f"{invoice_key}|L{idx}",
                "invoice_key": invoice_key,
                "line_number": item.get("line_number", idx),
                "item_name": item.get("item_name"),
                "item_code": item.get("item_code"),
                "unit": item.get("unit"),
                "quantity": item.get("quantity"),
                "unit_price": item.get("unit_price"),
                "total_amount": item.get("total_amount"),
                "tax_rate": item.get("tax_rate"),
            })
        cls._run(tx, """
MATCH (:Invoice {invoice_key: $invoice_key})-[:CONTAINS]->(item:InvoiceItem)
WHERE NOT item.item_key IN $item_keys
DETACH DELETE item
""", {"invoice_key": invoice_key, "item_keys": [row["item_key"] for row in item_rows]})
        if item_rows:
            cls._run(tx, CYPHER_MERGE_INVOICE_ITEM, {"items": item_rows})

        cls._run(tx, CYPHER_REL_ISSUED, {"rels": [{
            "seller_tax_id": seller_tax_id,
            "invoice_key": invoice_key,
        }]})
        cls._run(tx, """
MATCH (:Invoice {invoice_key: $invoice_key})-[previous:RECEIVED_BY]->()
DELETE previous
""", {"invoice_key": invoice_key})
        if buyer.get("tax_id"):
            cls._run(tx, CYPHER_REL_RECEIVED_COMPANY, {"rels": [{
                "invoice_key": invoice_key,
                "buyer_tax_id": buyer["tax_id"],
            }]})
        else:
            cls._run(tx, CYPHER_REL_RECEIVED_PERSON, {"rels": [{
                "invoice_key": invoice_key,
                "buyer_uid": buyer_uid,
            }]})





    @staticmethod
    def _load_json(filepath: Path) -> List[Dict]:
        """Đọc file JSON, trả về list of dict."""
        if not filepath.exists():
            raise FileNotFoundError(f"Thiếu file dataset bắt buộc: {filepath}")
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(f"File phải chứa JSON array: {filepath}")
        return data

    @staticmethod
    def _load_optional_json(filepath: Path) -> List[Dict]:
        """Đọc dataset mở rộng nếu có; dataset 2A cũ vẫn nạp được."""
        if not filepath.exists():
            return []
        return GraphLoader._load_json(filepath)

    @staticmethod
    def _verify_manifest(data_dir: Path) -> None:
        """Xác minh checksum để không nạp nhầm dataset thiếu hoặc đã bị sửa."""
        manifest_path = data_dir / "generation_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                "Thiếu generation_manifest.json; hãy chạy lại graph_data_generator.py"
            )
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("schema_version") not in {"2.0", "2.1", "3.0"}:
            raise ValueError(f"Schema dataset không hỗ trợ: {manifest.get('schema_version')}")
        checksums = manifest.get("sha256") or {}
        required = {
            "companies.json", "persons.json", "bank_accounts.json", "invoices.json",
            "invoice_items.json", "rel_issued.json", "rel_received.json",
            "rel_uses_bank.json", "fraud_ground_truth.json", "fraud_summary.json",
        }
        if manifest.get("schema_version") in {"2.1", "3.0"}:
            required.update({
                "purchase_orders.json",
                "goods_receipts.json",
                "blacklist_entries.json",
            })
        if not required.issubset(checksums):
            raise ValueError("Manifest thiếu checksum của một hoặc nhiều file bắt buộc")
        for filename, expected in checksums.items():
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise ValueError(f"Tên file manifest không hợp lệ: {filename}")
            filepath = data_dir / filename
            if not filepath.exists():
                raise FileNotFoundError(f"Manifest tham chiếu file không tồn tại: {filename}")
            actual = hashlib.sha256(filepath.read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"Checksum không khớp: {filename}")

    def get_graph_stats(self) -> Dict[str, Any]:
        """Truy vấn thống kê đồ thị hiện tại trên Neo4j."""
        stats = {}
        with self.driver.session(database=self.config.database) as session:

            for label in [
                "Company", "Person", "Invoice", "InvoiceItem", "BankAccount",
                "PurchaseOrder", "GoodsReceipt", "BlacklistEntry",
                "Address", "Sector", "InvoiceType", "IssuanceMode",
                "CommercialTransaction", "Payment", "PaymentAllocation", "BusinessEvent",
                "DataSource", "IngestionRun", "InvoiceVersion", "RetailLocation",
                "POSDevice", "SaleReceipt", "ConstructionProject", "WorkPackage",
                "AcceptanceRecord", "ProgressPayment",
            ]:
                result = session.run(f"MATCH (n:{label}) RETURN count(n) AS cnt")
                stats[f"node_{label}"] = result.single()["cnt"]


            for rel_type in ["ISSUED", "RECEIVED_BY", "CONTAINS", "USES_BANK",
                             "SHARED_ADDRESS", "SHARED_DIRECTOR", "SHARED_BANK_ACCOUNT",
                             "TRADED_WITH", "PLACED", "ORDERED_FROM", "REFERENCES_PO",
                             "RECORDED", "FULFILLS", "LISTED_IN", "REGISTERED_AT",
                             "DIRECTS", "OPERATES_IN", "HAS_INVOICE_TYPE", "ISSUED_VIA",
                             "CLASSIFIED_IN", "SELLER_IN", "BUYER_IN", "DOCUMENTED_BY",
                             "SETTLES", "HAS_ALLOCATION", "ALLOCATED_TO", "HAS_EVENT",
                             "FROM_ACCOUNT", "TO_ACCOUNT",
                             "HAS_VERSION", "ADJUSTS", "HAS_DEVICE", "GENERATED",
                             "REPRESENTED_BY", "HAS_WORK_PACKAGE", "HAS_ACCEPTANCE",
                             "HAS_PROGRESS_PAYMENT", "INVOICED_BY"]:
                result = session.run(
                    "MATCH ()-[r]->() WHERE type(r) = $rel_type RETURN count(r) AS cnt",
                    rel_type=rel_type,
                )
                stats[f"rel_{rel_type}"] = result.single()["cnt"]

        return stats






def main() -> int:
    parser = argparse.ArgumentParser(description="Nạp dữ liệu GraphAI vào Neo4j")
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Xóa toàn bộ graph trước khi nạp (không bật mặc định)",
    )
    parser.add_argument("--skip-synthetic", action="store_true")
    parser.add_argument("--skip-real", action="store_true")
    args = parser.parse_args()

    print("=" * 70)
    print("GRAPHAI - GRAPH DATA LOADER (NẠP DỮ LIỆU VÀO NEO4J)")
    print("=" * 70)

    config = Neo4jConfig()
    loader = GraphLoader(config)

    try:
        loader.connect()


        print("\n[1/4] Khởi tạo Graph Schema...")
        initialize_schema(config)


        if args.clear:
            print("\n[2/4] Xóa dữ liệu cũ theo tùy chọn --clear...")
            clear_all_data(config, confirm=True)
            initialize_schema(config)
        else:
            print("\n[2/4] Giữ nguyên dữ liệu hiện có (idempotent MERGE)")


        synthetic_dir = Path(__file__).resolve().parent.parent / "synthetic_data"
        if args.skip_synthetic:
            print("\n[3/4] Bỏ qua dữ liệu synthetic")
        elif synthetic_dir.exists():
            print("\n[3/4] Nạp dữ liệu Synthetic...")
            loader.load_synthetic_data(synthetic_dir)
        else:
            print(f"\n[3/4] ⚠️ Chưa có dữ liệu synthetic tại {synthetic_dir}")
            print(
                "       Chạy: python "
                "Tang_2_Graph_Engine/Task_2A/synthetic/graph_data_generator.py"
            )


        real_dir = PROJECT_ROOT / "Tang_1_Data_Ingestion" / "parsed_results"
        if args.skip_real:
            print("\n[4/4] Bỏ qua hóa đơn thực tế")
        else:
            print(f"\n[4/4] Nạp hóa đơn thực tế từ Tầng 1...")
            loader.load_real_invoices(real_dir)


        if not args.skip_real or args.skip_synthetic:
            print("\n[5/5] Đồng bộ quan hệ suy diễn từ graph cuối cùng...")
            loader.refresh_inferred_relationships()


        print("\n" + "=" * 70)
        print("📊 THỐNG KÊ ĐỒ THỊ NEO4J SAU KHI NẠP:")
        graph_stats = loader.get_graph_stats()
        for key, val in graph_stats.items():
            print(f"  {key:>30s}: {val:>6,d}")
        print("=" * 70)
        return 0

    except Exception as e:
        print(f"\n❌ LỖI: {e}")
        print(
            "Hãy đảm bảo Neo4j đang chạy: docker compose -f "
            "Tang_2_Graph_Engine/Task_2A/docker-compose.yml up -d"
        )
        return 1
    finally:
        loader.close()


if __name__ == "__main__":
    raise SystemExit(main())
