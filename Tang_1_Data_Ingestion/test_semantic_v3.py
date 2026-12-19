"""Regression tests for schema-v3 semantic normalization."""

from __future__ import annotations

import unittest
import hashlib
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from Tang_1_Data_Ingestion.invoice_parser import parse_einvoice_xml
from Tang_1_Data_Ingestion.normalization.invoice_classifier import classify_invoice
from Tang_1_Data_Ingestion.pdf_parser import parse_einvoice_pdf


class TestSemanticV3(unittest.TestCase):
    def test_classifier_is_deterministic_and_multisector(self):
        result = classify_invoice(
            template_type="1",
            invoice_name="Hóa đơn máy tính tiền",
            tax_authority_code="ABC",
            item_names=["Xi măng xây dựng", "Dịch vụ vận chuyển"],
        )
        self.assertEqual(result["legal_invoice_type"], "VAT_INVOICE")
        self.assertEqual(result["issuance_mode"], "CASH_REGISTER")
        self.assertEqual(result["sector_codes"], ["CONSTRUCTION", "LOGISTICS"])

    def test_parser_extracts_lineage_and_provenance(self):
        xml = b"""<HDon><DLHDon Id="INV-2"><TTChung><THDon>Hoa don GTGT</THDon>
        <KHMSHDon>1</KHMSHDon><KHHDon>C26ABC</KHHDon><SHDon>2</SHDon>
        <NLap>2026-10-15</NLap><TTHDLQuan><TCHDon>1</TCHDon><KHMSHDon>1</KHMSHDon>
        <KHHDon>C26ABC</KHHDon><SHDon>1</SHDon><NLap>2026-10-14</NLap><LDo>Sai gia</LDo>
        </TTHDLQuan></TTChung><NDHDon><NBan><MST>0101234567</MST><Ten>A</Ten></NBan>
        <NMua><MST>0107654321</MST><Ten>B</Ten></NMua><DSHHDVu><HHDVu><STT>1</STT>
        <THHDVu>Xi mang xay dung</THHDVu><ThTien>100</ThTien></HHDVu></DSHHDVu>
        <TToan><TgTCThue>100</TgTCThue><TgTThue>10</TgTThue><TgTTTBSo>110</TgTTTBSo></TToan>
        </NDHDon></DLHDon></HDon>"""
        record = parse_einvoice_xml(xml)
        self.assertEqual(record.schema_version, "3.0")
        self.assertEqual(record.lineage.status, "ADJUSTMENT")
        self.assertEqual(record.lineage.reference_number, "1")
        self.assertEqual(record.lifecycle_status, "ADJUSTMENT")
        self.assertEqual(len(record.provenance.content_sha256 or ""), 64)
        self.assertEqual(record.legal_invoice_type, "VAT_INVOICE")
        self.assertEqual(record.sector_codes, ["CONSTRUCTION"])
        self.assertEqual(record.provenance.content_sha256, hashlib.sha256(xml).hexdigest())

    def test_ampersand_repair_preserves_entities_and_cdata(self):
        xml = """<HDon><TTChung/><NBan><Ten>A &amp; B & C &#38; &#x26;</Ten></NBan>
        <NMua><Ten><![CDATA[D & E]]></Ten></NMua><!-- F & G -->
        <DSHHDVu><HHDVu><THHDVu>Setup & Support</THHDVu></HHDVu></DSHHDVu></HDon>"""
        record = parse_einvoice_xml(xml)
        self.assertEqual(record.seller.name, "A & B & C & &")
        self.assertEqual(record.buyer.name, "D & E")
        self.assertEqual(record.items[0].item_name, "Setup & Support")
        self.assertEqual(record.provenance.normalization_actions, ["ESCAPED_BARE_AMPERSANDS:2"])
        self.assertEqual(record.provenance.content_sha256, hashlib.sha256(xml.encode()).hexdigest())

    def test_security_rejects_declarations_across_input_encodings(self):
        xml = '<!DOCTYPE HDon [<!ENTITY e "expanded">]><HDon><TTChung/></HDon>'
        for encoding in ("utf-8", "utf-16", "utf-32"):
            with self.subTest(encoding=encoding):
                with self.assertRaisesRegex(ValueError, "DOCTYPE/ENTITY"):
                    parse_einvoice_xml(xml.encode(encoding))
        with self.assertRaisesRegex(ValueError, "DOCTYPE/ENTITY"):
            parse_einvoice_xml('<!ENTITY e "expanded"><HDon><TTChung/></HDon>')

    def test_unknown_entities_and_broken_structure_are_rejected(self):
        for xml in ("<HDon><TTChung/><NBan><Ten>&unknown;</Ten></NBan></HDon>",
                    "<HDon><TTChung/><NBan>A & B</HDon>"):
            with self.subTest(xml=xml), self.assertRaises(ValueError):
                parse_einvoice_xml(xml)

    def test_file_provenance_hashes_original_bytes(self):
        xml = b"<HDon><TTChung/><NBan><Ten>A & B</Ten></NBan></HDon>"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invoice.xml"
            path.write_bytes(xml)
            record = parse_einvoice_xml(path)
            self.assertEqual(record.provenance.source_file, str(path.resolve()))
            self.assertEqual(record.provenance.content_sha256, hashlib.sha256(xml).hexdigest())

    def test_pdf_provenance_and_unknown_template_rejection(self):
        from tempfile import TemporaryDirectory
        from Tang_1_Data_Ingestion.demo_inputs import demo_pdf

        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "demo.pdf"
        path.write_bytes(demo_pdf())
        record = parse_einvoice_pdf(path)
        self.assertEqual(record.provenance.source_format, "PDF")
        self.assertEqual(record.provenance.content_sha256, hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(record.legal_invoice_type, "VAT_INVOICE")
        with patch("Tang_1_Data_Ingestion.pdf_parser.PdfReader") as reader:
            page = Mock()
            reader.return_value.pages = [page]
            page.extract_text.return_value = "Unrecognized invoice format"
            with self.assertRaisesRegex(ValueError, "Chưa hỗ trợ"):
                parse_einvoice_pdf(path)


if __name__ == "__main__":
    unittest.main()
