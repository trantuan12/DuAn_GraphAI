"""Tests for the XML invoice parser."""

import sys
import unittest
from pathlib import Path


if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from Tang_1_Data_Ingestion.invoice_parser import (
    CompanyParty,
    InvoiceItem,
    InvoiceRecord,
    parse_einvoice_xml,
)


class TestInvoiceXMLParser(unittest.TestCase):
    """Bộ kiểm thử tính đúng đắn của bóc tách XML hóa đơn chuẩn TT78."""

    @classmethod
    def setUpClass(cls):

        current_dir = Path(__file__).resolve().parent
        cls.sample_xml = current_dir / "fixtures" / "demo.xml"
        if not cls.sample_xml.exists():
            raise FileNotFoundError(f"Không tìm thấy file mẫu: {cls.sample_xml}")
        cls.record = parse_einvoice_xml(cls.sample_xml)

    def test_invoice_general_info(self):
        """Kiểm tra bóc tách thông tin chung hóa đơn."""
        self.assertEqual(self.record.invoice_name, "Hóa đơn giá trị gia tăng")
        self.assertEqual(self.record.invoice_template_type, "1")
        self.assertEqual(self.record.invoice_series, "C26TST")
        self.assertEqual(self.record.invoice_number, "000017")
        self.assertEqual(str(self.record.issue_date), "2026-01-10")
        self.assertEqual(self.record.currency, "VND")
        self.assertEqual(self.record.payment_method, "TM/CK")
        self.assertEqual(self.record.solution_provider_tax_id, "0000000002")

    def test_seller_party_info(self):
        """Kiểm tra bóc tách Bên Bán (Doanh nghiệp)."""
        seller = self.record.seller
        self.assertEqual(seller.tax_id, "0000000001")
        self.assertEqual(seller.name, "CÔNG TY MẪU")
        self.assertTrue(seller.is_corporate)
        self.assertIn("Đường Mẫu", seller.address)
        self.assertEqual(seller.bank_account, "0000000012")
        self.assertIn("Ngân hàng mẫu", seller.bank_name)

    def test_buyer_party_info(self):
        """Kiểm tra bóc tách Bên Mua (Cá nhân người mua lẻ)."""
        buyer = self.record.buyer
        self.assertFalse(buyer.is_corporate)
        self.assertEqual(buyer.buyer_legal_name, "Khách hàng mẫu")
        self.assertEqual(buyer.display_name, "Khách hàng mẫu")
        self.assertIn("Phố Mẫu", buyer.address)

    def test_invoice_items(self):
        """Kiểm tra bóc tách danh sách chi tiết hàng hóa / dịch vụ."""
        items = self.record.items
        self.assertEqual(len(items), 2)


        item1 = items[0]
        self.assertEqual(item1.line_number, 1)
        self.assertEqual(item1.item_name, "Dịch vụ mẫu A")
        self.assertEqual(item1.unit, "Lần")
        self.assertEqual(item1.quantity, 1.0)
        self.assertEqual(item1.unit_price, 10000.0)
        self.assertEqual(item1.total_amount, 10000.0)
        self.assertEqual(item1.tax_rate, "KCT")


        item2 = items[1]
        self.assertEqual(item2.line_number, 2)
        self.assertEqual(item2.quantity, 1.0)
        self.assertEqual(item2.unit_price, 20000.0)
        self.assertEqual(item2.total_amount, 20000.0)

    def test_payment_and_tax_amounts(self):
        """Kiểm tra các chỉ tiêu tổng tiền và thuế."""
        self.assertEqual(self.record.total_before_tax, 30000.0)
        self.assertEqual(self.record.total_tax, 0.0)
        self.assertEqual(self.record.total_amount, 30000.0)
        self.assertIn("Ba mươi nghìn", self.record.total_amount_in_words)

    def test_integrity_and_signatures(self):
        """Kiểm tra chữ ký số và tính hợp lệ chuẩn thuế."""
        self.assertIsNotNone(self.record.tax_authority_code)
        self.assertEqual(self.record.tax_authority_code, "DE000000000000000000000000000001")


        self.assertTrue(self.record.signatures.has_seller_signature)
        self.assertIn("CÔNG TY MẪU", self.record.signatures.seller_subject_dn)
        self.assertIsNotNone(self.record.signatures.seller_signing_time)


        self.assertTrue(self.record.signatures.has_tax_signature)
        self.assertIn("CỤC THUẾ", self.record.signatures.tax_subject_dn)
        self.assertIsNotNone(self.record.signatures.tax_signing_time)


        self.assertTrue(self.record.integrity_check.is_structurally_complete)
        self.assertFalse(self.record.integrity_check.is_fully_certified)
        self.assertEqual(self.record.integrity_check.signature_verification_status, "VALID_UNTRUSTED")
        self.assertEqual(len(self.record.integrity_check.signature_verification_details), 2)
        self.assertTrue(all(detail["status"] == "VALID_UNTRUSTED"
                            for detail in self.record.integrity_check.signature_verification_details))


if __name__ == "__main__":
    unittest.main()
