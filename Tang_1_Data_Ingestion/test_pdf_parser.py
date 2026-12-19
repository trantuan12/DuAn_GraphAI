"""Trust-boundary checks for supported PDF templates and signature claims."""

import re
from tempfile import TemporaryDirectory
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from Tang_1_Data_Ingestion.demo_inputs import EVN, MINVOICE, demo_pdf

from Tang_1_Data_Ingestion.invoice_parser import parse_einvoice_xml
from Tang_1_Data_Ingestion.pdf_parser import parse_einvoice_pdf


class TestPDFParser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.path = Path(directory.name) / "demo.pdf"
        cls.path.write_bytes(demo_pdf())
        cls.layout = MINVOICE

    def parse_text(self, text):
        page = Mock()
        page.extract_text.return_value = text
        with patch("Tang_1_Data_Ingestion.pdf_parser.PdfReader") as reader:
            reader.return_value.pages = [page]
            return parse_einvoice_pdf(self.path)

    def test_provider_markers_alone_cannot_create_invoice(self):
        for marker in ("INET", "MINVOICE", "M-INVOICE", "ĐIỆN LỰC"):
            with self.subTest(marker=marker), self.assertRaises(ValueError):
                self.parse_text(marker)

    def test_changed_party_items_and_amounts_come_from_text(self):
        text = (self.layout.replace("CÔNG TY MẪU", "CÔNG TY KHÁC INET")
                .replace("0000000001", "0000000009").replace("Khách hàng mẫu", "Khách hàng mới")
                .replace("demo.invalid", "example.vn").replace("10.000", "15.000")
                .replace("20.000", "25.000").replace("30.000", "40.000"))
        record = self.parse_text(text)
        self.assertEqual(record.seller.name, "CÔNG TY KHÁC INET")
        self.assertEqual(record.seller.tax_id, "0000000009")
        self.assertEqual(record.buyer.display_name, "Khách hàng mới")
        self.assertEqual([item.total_amount for item in record.items], [15000, 25000])
        self.assertIn("example.vn", record.items[0].item_name)
        self.assertEqual(record.total_amount, 40000)

    def test_missing_required_fields_are_rejected(self):
        variants = [self.layout.replace("0000000001", ""),
                    re.sub(r"Ngày\s+10 tháng\s+01 năm\s+2026", "", self.layout),
                    self.layout.replace("(Total of payment)", "(missing total)"),
                    re.sub(r"^.*Dịch vụ.*$", "", self.layout, flags=re.MULTILINE)]
        for index, text in enumerate(variants):
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.parse_text(text)

    def test_evn_party_fields_are_extracted_without_defaults(self):
        changed = (EVN.replace("0000000001", "0000000004")
                   .replace("Khách hàng mẫu", "Người mua khác")
                   .replace("0000000003", "0000000005")
                   .replace("0000000002", "0000000006")
                   .replace("ĐIỆN LỰC MẪU", "ĐIỆN LỰC KHÁC"))
        record = self.parse_text(changed)
        self.assertEqual(record.seller.tax_id, "0000000004")
        self.assertIn("ĐIỆN LỰC KHÁC", record.seller.name)
        self.assertEqual(record.seller.bank_account, "0000000005")
        self.assertEqual(record.seller.phone, "0000000006")
        self.assertEqual(record.buyer.display_name, "Người mua khác")
        with self.assertRaises(ValueError):
            self.parse_text(changed.replace("0000000004", ""))

    def test_pdf_text_signature_never_certifies_document(self):
        record = self.parse_text(self.layout)
        self.assertTrue(record.signatures.has_seller_signature)
        self.assertFalse(record.signatures.has_tax_signature)
        self.assertFalse(record.integrity_check.is_fully_certified)
        self.assertEqual(record.integrity_check.signature_verification_status, "NOT_VERIFIED")
        unsigned = self.parse_text(self.layout.replace("Signature Valid", ""))
        self.assertFalse(unsigned.signatures.has_seller_signature)
        self.assertFalse(unsigned.integrity_check.seller_signed)

    def test_xml_signature_blocks_and_normalization_are_unverified(self):
        xml = """<HDon><TTChung/><NBan><Ten>A &amp; B</Ten></NBan>
        <MCCQT>DE00000000000000000000000000000001</MCCQT><DSCKS>
        <NBan><Signature><SignatureValue>FAKE</SignatureValue></Signature></NBan>
        <CQT><Signature><SignatureValue>FAKE</SignatureValue></Signature></CQT></DSCKS></HDon>"""
        record = parse_einvoice_xml(xml)
        self.assertTrue(record.integrity_check.seller_signed)
        self.assertTrue(record.integrity_check.tax_signed)
        self.assertFalse(record.integrity_check.is_structurally_complete)
        self.assertFalse(record.integrity_check.is_fully_certified)
        self.assertEqual(record.integrity_check.signature_verification_status, "INVALID")
        repaired = parse_einvoice_xml(xml.replace("&amp;", "&"))
        self.assertFalse(repaired.integrity_check.is_fully_certified)
        self.assertTrue(any("bytes gốc" in note for note in repaired.integrity_check.validation_messages))


if __name__ == "__main__":
    unittest.main()
