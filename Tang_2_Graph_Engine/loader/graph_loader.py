"""
GraphAI - Tầng 2: Pipeline Nạp Dữ Liệu vào Neo4j (Graph Loader)
Tác giả: Trần Anh Tuấn (MSSV: 24022484)

Module này đọc dữ liệu JSON từ:
1. Tầng 1 (parsed_results/ - hóa đơn thực tế đã bóc tách)
2. Synthetic Generator (synthetic_data/ - dữ liệu giả lập)
và nạp vào cơ sở dữ liệu đồ thị Neo4j thông qua Cypher batch queries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# Cấu hình UTF-8 cho Windows Console
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from neo4j import GraphDatabase

# Thêm đường dẫn cha để import config & schema
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.neo4j_config import Neo4jConfig
from schema.graph_schema import (
    CYPHER_AGGREGATE_TRADED_WITH,
    CYPHER_INFER_SHARED_ADDRESS,
    CYPHER_INFER_SHARED_BANK,
    CYPHER_INFER_SHARED_DIRECTOR,
    CYPHER_MERGE_BANK_ACCOUNT,
    CYPHER_MERGE_COMPANY,
    CYPHER_MERGE_INVOICE,
    CYPHER_MERGE_INVOICE_ITEM,
    CYPHER_MERGE_PERSON,
    CYPHER_REL_ISSUED,
    CYPHER_REL_RECEIVED_COMPANY,
    CYPHER_REL_RECEIVED_PERSON,
    CYPHER_REL_USES_BANK,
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
            "relationships": 0,
            "inferred_rels": 0,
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

    # =========================================================================
    # NẠP DỮ LIỆU SYNTHETIC
    # =========================================================================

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

        # Đọc dữ liệu JSON
        companies = self._load_json(data_dir / "companies.json")
        persons = self._load_json(data_dir / "persons.json")
        bank_accounts = self._load_json(data_dir / "bank_accounts.json")
        invoices = self._load_json(data_dir / "invoices.json")
        invoice_items = self._load_json(data_dir / "invoice_items.json")
        rel_issued = self._load_json(data_dir / "rel_issued.json")
        rel_received = self._load_json(data_dir / "rel_received.json")
        rel_uses_bank = self._load_json(data_dir / "rel_uses_bank.json")

        # Nạp Nodes
        logger.info("\n📥 [BƯỚC 1/4] Nạp Nodes...")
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

        # Nạp Relationships
        logger.info("\n🔗 [BƯỚC 2/4] Nạp Relationships...")
        rel_count = 0
        rel_count += self._batch_execute(
            CYPHER_REL_ISSUED, rel_issued, "rels", "ISSUED"
        )
        # Tách received theo Company vs Person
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

        # Suy diễn quan hệ ẩn
        logger.info("\n🔍 [BƯỚC 3/4] Suy diễn quan hệ ẩn (Inferred Relationships)...")
        self.refresh_inferred_relationships()

        # Thống kê cuối cùng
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
        with self.driver.session(database=self.config.database) as session:
            for rel_type in inferred_types:
                session.run(f"MATCH ()-[r:{rel_type}]->() DELETE r").consume()

            inferred_count = 0
            for label, cypher in [
                ("SHARED_ADDRESS", CYPHER_INFER_SHARED_ADDRESS),
                ("SHARED_DIRECTOR", CYPHER_INFER_SHARED_DIRECTOR),
                ("SHARED_BANK_ACCOUNT", CYPHER_INFER_SHARED_BANK),
                ("TRADED_WITH", CYPHER_AGGREGATE_TRADED_WITH),
            ]:
                result = session.run(cypher)
                summary = result.consume()
                count = summary.counters.relationships_created
                inferred_count += count
                logger.info(f"  [{label}] +{count} quan hệ suy diễn")
        self.stats["inferred_rels"] = inferred_count
        return inferred_count

    # =========================================================================
    # NẠP DỮ LIỆU THỰC TẾ TỪ TẦNG 1
    # =========================================================================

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
            "is_active": True,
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
        if item_rows:
            cls._run(tx, CYPHER_MERGE_INVOICE_ITEM, {"items": item_rows})

        cls._run(tx, CYPHER_REL_ISSUED, {"rels": [{
            "seller_tax_id": seller_tax_id,
            "invoice_key": invoice_key,
        }]})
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

    # =========================================================================
    # TIỆN ÍCH
    # =========================================================================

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
    def _verify_manifest(data_dir: Path) -> None:
        """Xác minh checksum để không nạp nhầm dataset thiếu hoặc đã bị sửa."""
        manifest_path = data_dir / "generation_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                "Thiếu generation_manifest.json; hãy chạy lại graph_data_generator.py"
            )
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("schema_version") != "2.0":
            raise ValueError(f"Schema dataset không hỗ trợ: {manifest.get('schema_version')}")
        checksums = manifest.get("sha256") or {}
        required = {
            "companies.json", "persons.json", "bank_accounts.json", "invoices.json",
            "invoice_items.json", "rel_issued.json", "rel_received.json",
            "rel_uses_bank.json", "fraud_ground_truth.json", "fraud_summary.json",
        }
        if not required.issubset(checksums):
            raise ValueError("Manifest thiếu checksum của một hoặc nhiều file bắt buộc")
        for filename, expected in checksums.items():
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
            # Đếm nodes theo label
            for label in ["Company", "Person", "Invoice", "InvoiceItem", "BankAccount"]:
                result = session.run(f"MATCH (n:{label}) RETURN count(n) AS cnt")
                stats[f"node_{label}"] = result.single()["cnt"]

            # Đếm relationships theo type
            for rel_type in ["ISSUED", "RECEIVED_BY", "CONTAINS", "USES_BANK",
                             "SHARED_ADDRESS", "SHARED_DIRECTOR", "SHARED_BANK_ACCOUNT",
                             "TRADED_WITH"]:
                result = session.run(f"MATCH ()-[r:{rel_type}]->() RETURN count(r) AS cnt")
                stats[f"rel_{rel_type}"] = result.single()["cnt"]

        return stats


# ==============================================================================
# CHẠY ĐỘC LẬP
# ==============================================================================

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

        # Khởi tạo schema
        print("\n[1/4] Khởi tạo Graph Schema...")
        initialize_schema(config)

        # Chỉ xóa khi người vận hành yêu cầu rõ ràng.
        if args.clear:
            print("\n[2/4] Xóa dữ liệu cũ theo tùy chọn --clear...")
            clear_all_data(config, confirm=True)
            initialize_schema(config)
        else:
            print("\n[2/4] Giữ nguyên dữ liệu hiện có (idempotent MERGE)")

        # Nạp dữ liệu synthetic
        synthetic_dir = Path(__file__).resolve().parent.parent / "synthetic_data"
        if args.skip_synthetic:
            print("\n[3/4] Bỏ qua dữ liệu synthetic")
        elif synthetic_dir.exists():
            print("\n[3/4] Nạp dữ liệu Synthetic...")
            loader.load_synthetic_data(synthetic_dir)
        else:
            print(f"\n[3/4] ⚠️ Chưa có dữ liệu synthetic tại {synthetic_dir}")
            print("       Chạy: python Tang_2_Graph_Engine/synthetic/graph_data_generator.py")

        # Nạp dữ liệu thực tế từ Tầng 1
        real_dir = Path(__file__).resolve().parent.parent.parent / "Tang_1_Data_Ingestion" / "parsed_results"
        if args.skip_real:
            print("\n[4/4] Bỏ qua hóa đơn thực tế")
        else:
            print(f"\n[4/4] Nạp hóa đơn thực tế từ Tầng 1...")
            loader.load_real_invoices(real_dir)

        # Dữ liệu thật có thể thêm Company/Invoice nên phải tính lại quan hệ suy diễn.
        if not args.skip_real or args.skip_synthetic:
            print("\n[5/5] Đồng bộ quan hệ suy diễn từ graph cuối cùng...")
            loader.refresh_inferred_relationships()

        # Thống kê đồ thị
        print("\n" + "=" * 70)
        print("📊 THỐNG KÊ ĐỒ THỊ NEO4J SAU KHI NẠP:")
        graph_stats = loader.get_graph_stats()
        for key, val in graph_stats.items():
            print(f"  {key:>30s}: {val:>6,d}")
        print("=" * 70)
        return 0

    except Exception as e:
        print(f"\n❌ LỖI: {e}")
        print("Hãy đảm bảo Neo4j đang chạy (docker-compose up -d)")
        return 1
    finally:
        loader.close()


if __name__ == "__main__":
    raise SystemExit(main())
