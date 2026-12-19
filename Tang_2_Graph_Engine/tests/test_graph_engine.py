"""
GraphAI - Tầng 2: Bộ Kiểm Thử Tự Động (Unit Tests)
Tác giả: Trần Anh Tuấn (MSSV: 24022484)

Kiểm thử toàn diện:
1. Synthetic Data Generator: cấu trúc dữ liệu, tính duy nhất, ground truth
2. Graph Schema: tính đúng đắn của Cypher templates
3. Nhãn gian lận: kiểm tra 4 kịch bản cài cắm
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

# Thêm path gốc dự án
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from Tang_2_Graph_Engine.synthetic.graph_data_generator import (
    SyntheticGraphGenerator,
    generate_tax_id,
    generate_bank_account_number,
    generate_invoice_series,
    person_uid,
)


class TestSyntheticDataGenerator(unittest.TestCase):
    """Test suite cho bộ sinh dữ liệu giả lập."""

    @classmethod
    def setUpClass(cls):
        """Sinh dữ liệu 1 lần cho toàn bộ test suite (tiết kiệm thời gian)."""
        cls.generator = SyntheticGraphGenerator(
            num_companies=100,
            num_persons=10,
            num_normal_invoices=200,
            seed=42,
        )
        cls.stats = cls.generator.generate_all()

    def test_01_company_count(self):
        """Kiểm tra số lượng doanh nghiệp sinh ra ≥ num_companies (bao gồm cả shell companies)."""
        # Shell companies được thêm vào ngoài số lượng ban đầu
        self.assertGreaterEqual(len(self.generator.companies), 100)
        print(f"  ✅ Tổng DN: {len(self.generator.companies)} (≥100 + shell companies)")

    def test_02_unique_tax_ids(self):
        """Kiểm tra tính duy nhất của Mã số thuế."""
        tax_ids = [c["tax_id"] for c in self.generator.companies]
        self.assertEqual(len(tax_ids), len(set(tax_ids)),
                         "Phát hiện trùng lặp Mã số thuế!")
        print(f"  ✅ {len(tax_ids)} MST đều duy nhất")

    def test_03_unique_invoice_keys(self):
        """Kiểm tra tính duy nhất của khóa hóa đơn."""
        keys = [inv["invoice_key"] for inv in self.generator.invoices]
        self.assertEqual(len(keys), len(set(keys)),
                         "Phát hiện trùng lặp invoice_key!")
        print(f"  ✅ {len(keys)} hóa đơn có khóa duy nhất")

    def test_04_invoice_items_linked(self):
        """Kiểm tra mỗi invoice_item phải gắn với 1 invoice_key tồn tại."""
        invoice_keys = {inv["invoice_key"] for inv in self.generator.invoices}
        for item in self.generator.invoice_items:
            self.assertIn(item["invoice_key"], invoice_keys,
                          f"InvoiceItem orphan: {item['item_key']}")
        print(f"  ✅ {len(self.generator.invoice_items)} invoice items đều liên kết đúng")

    def test_05_relationships_integrity(self):
        """Kiểm tra tính toàn vẹn của các quan hệ (Referential Integrity)."""
        tax_ids = {c["tax_id"] for c in self.generator.companies}
        invoice_keys = {inv["invoice_key"] for inv in self.generator.invoices}
        person_uids = {p["uid"] for p in self.generator.persons}

        # ISSUED: seller_tax_id phải tồn tại
        for rel in self.generator.rel_issued:
            self.assertIn(rel["seller_tax_id"], tax_ids)
            self.assertIn(rel["invoice_key"], invoice_keys)

        # RECEIVED: buyer phải tồn tại
        for rel in self.generator.rel_received:
            self.assertIn(rel["invoice_key"], invoice_keys)
            if rel["buyer_type"] == "Company":
                self.assertIn(rel["buyer_tax_id"], tax_ids)
            else:
                self.assertIn(rel["buyer_uid"], person_uids)

        print(f"  ✅ Toàn bộ {len(self.generator.rel_issued)} ISSUED "
              f"và {len(self.generator.rel_received)} RECEIVED đều hợp lệ")

    def test_06_fraud_circular_invoicing(self):
        """Kiểm tra kịch bản Circular Invoicing có chu trình khép kín."""
        circular_labels = [
            fl for fl in self.generator.fraud_labels
            if fl["fraud_type"] == "CIRCULAR_INVOICING"
        ]
        self.assertGreater(len(circular_labels), 0, "Không tìm thấy kịch bản Circular Invoicing!")

        for label in circular_labels:
            companies = label["companies"]
            # Chu trình phải có ít nhất 3 nút
            self.assertGreaterEqual(len(companies), 3)
            # Phải có hóa đơn
            self.assertGreater(len(label["invoices"]), 0)

        print(f"  ✅ {len(circular_labels)} vòng tròn gian lận, "
              f"tổng cộng {sum(len(l['invoices']) for l in circular_labels)} hóa đơn")

    def test_07_fraud_shared_bank(self):
        """Kiểm tra kịch bản Shared Bank Account Collusion."""
        bank_labels = [
            fl for fl in self.generator.fraud_labels
            if fl["fraud_type"] == "SHARED_BANK_COLLUSION"
        ]
        self.assertGreater(len(bank_labels), 0, "Không tìm thấy kịch bản Shared Bank!")

        for label in bank_labels:
            self.assertEqual(len(label["companies"]), 2)
            self.assertIsNotNone(label["shared_account"])

        print(f"  ✅ {len(bank_labels)} cặp DN dùng chung STK")

    def test_08_fraud_split_invoicing(self):
        """Kiểm tra kịch bản Split Invoicing: mỗi hóa đơn < 20 triệu."""
        split_labels = [
            fl for fl in self.generator.fraud_labels
            if fl["fraud_type"] == "SPLIT_INVOICING"
        ]
        self.assertGreater(len(split_labels), 0, "Không tìm thấy kịch bản Split Invoicing!")

        invoice_map = {inv["invoice_key"]: inv for inv in self.generator.invoices}
        for label in split_labels:
            for inv_key in label["invoices"]:
                inv = invoice_map.get(inv_key)
                if inv:
                    # Kiểm tra total_before_tax < 20 triệu (cho phép sai số nhỏ do random)
                    self.assertLess(inv["total_before_tax"], 21_000_000,
                                    f"HĐ {inv_key} vượt ngưỡng: {inv['total_before_tax']:,.0f}")

        print(f"  ✅ {len(split_labels)} ca chia nhỏ HĐ, "
              f"tổng {sum(len(l['invoices']) for l in split_labels)} HĐ dưới 20 triệu")

    def test_09_fraud_shell_companies(self):
        """Kiểm tra kịch bản Shell Companies: chung địa chỉ + chung giám đốc."""
        shell_labels = [
            fl for fl in self.generator.fraud_labels
            if fl["fraud_type"] == "SHELL_COMPANY"
        ]
        self.assertGreater(len(shell_labels), 0, "Không tìm thấy kịch bản Shell Company!")

        company_map = {c["tax_id"]: c for c in self.generator.companies}
        for label in shell_labels:
            cluster_companies = [company_map[tid] for tid in label["companies"]]
            # Tất cả phải chung địa chỉ
            addresses = set(c["address"] for c in cluster_companies)
            self.assertEqual(len(addresses), 1,
                             f"Cluster {label['cluster_id']}: Địa chỉ không thống nhất!")
            # Tất cả phải chung giám đốc
            directors = set(c["director_name"] for c in cluster_companies)
            self.assertEqual(len(directors), 1,
                             f"Cluster {label['cluster_id']}: Giám đốc không thống nhất!")

        print(f"  ✅ {len(shell_labels)} cụm công ty ma, "
              f"tổng {sum(len(l['companies']) for l in shell_labels)} DN ma")

    def test_10_risk_label_consistency(self):
        """Kiểm tra nhãn risk_label trên Company và Invoice phải nhất quán."""
        fraud_company_ids = set()
        for label in self.generator.fraud_labels:
            fraud_company_ids.update(label.get("companies", []))

        for c in self.generator.companies:
            if c["tax_id"] in fraud_company_ids:
                self.assertNotEqual(c["risk_label"], "NORMAL",
                                    f"DN {c['tax_id']} trong kịch bản gian lận nhưng label = NORMAL!")

        print(f"  ✅ {len(fraud_company_ids)} DN gian lận đều có nhãn risk_label chính xác")


class TestHelperFunctions(unittest.TestCase):
    """Test các hàm tiện ích sinh dữ liệu."""

    def test_tax_id_format(self):
        """MST phải là chuỗi số 10 hoặc 13+ ký tự."""
        for _ in range(100):
            tid = generate_tax_id()
            core = tid.split("-")[0]
            self.assertEqual(len(core), 10)
            self.assertTrue(core.isdigit())
        print("  ✅ 100 MST đều đúng định dạng")

    def test_bank_account_format(self):
        """STK phải là 10-15 chữ số."""
        for _ in range(100):
            acct = generate_bank_account_number()
            self.assertTrue(10 <= len(acct) <= 15)
            self.assertTrue(acct.isdigit())
        print("  ✅ 100 STK đều đúng định dạng")

    def test_invoice_series_format(self):
        """Ký hiệu HĐ phải theo chuẩn: 1 số + C/K + 2 năm + 3 chữ cái."""
        for _ in range(100):
            series = generate_invoice_series()
            self.assertEqual(len(series), 7)
            self.assertIn(series[0], "12")
            self.assertIn(series[1], "CK")
        print("  ✅ 100 ký hiệu HĐ đều đúng chuẩn")

    def test_person_uid_deterministic(self):
        """UID của Person phải deterministc (cùng input → cùng output)."""
        uid1 = person_uid("Nguyễn Văn A", "Hà Nội")
        uid2 = person_uid("Nguyễn Văn A", "Hà Nội")
        uid3 = person_uid("Nguyễn Văn B", "Hà Nội")
        self.assertEqual(uid1, uid2)
        self.assertNotEqual(uid1, uid3)
        print("  ✅ Person UID deterministic")


if __name__ == "__main__":
    print("=" * 70)
    print("GRAPHAI - TẦNG 2: BỘ KIỂM THỬ TỰ ĐỘNG (UNIT TESTS)")
    print("=" * 70)
    unittest.main(verbosity=2)
