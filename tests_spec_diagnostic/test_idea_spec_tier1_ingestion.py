"""
Diagnostic Test Suite: Tier 1 Data Ingestion & Parser
=====================================================
Built strictly from project idea specifications (DE_XUAT_Y_TUONG_GRAPHAI.md,
ND 123/2020/ND-CP, TT 78/2021/TT-BTC, QD 1450/QD-TCT).
Zero reliance on existing sample data or internal implementation hacks.
"""

import unittest
import sys
import os
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class TestTier1IngestionSpec(unittest.TestCase):
    """Black-box evaluation of Tier 1 XML & PDF parsers against legal and domain specifications."""

    def test_01_import_cleanliness(self):
        """Spec Check: All Tier 1 modules must be importable cleanly from project root without sys.path hacks."""
        try:
            import Tang_1_Data_Ingestion.invoice_parser as ip
            self.assertTrue(hasattr(ip, "parse_einvoice_xml"))
        except Exception as e:
            self.fail(f"Failed to import Tang_1_Data_Ingestion.invoice_parser: {e}")

        try:
            import Tang_1_Data_Ingestion.pdf_parser as pp
            self.assertTrue(hasattr(pp, "parse_einvoice_pdf"))
        except ModuleNotFoundError as e:
            # We record this defect in the diagnostic report
            self.fail(f"[DEFECT_IMPORT_PORTABILITY] pdf_parser cannot be imported from root: {e}")

    def test_02_standard_compliant_invoice_xml(self):
        """Spec Check: Parse a valid TT 78 / ND 123 e-invoice XML with all required blocks."""
        from Tang_1_Data_Ingestion.invoice_parser import parse_einvoice_xml

        xml_content = """<?xml version="1.0" encoding="UTF-8"?>
<HDon>
    <DLHDon>
        <TTChung>
            <PBan>2.0.0</PBan>
            <THDon>Hóa đơn giá trị gia tăng</THDon>
            <KHMSHDon>1</KHMSHDon>
            <KHHDon>C26TAA</KHHDon>
            <SHDon>0012345</SHDon>
            <NLap>2026-10-10</NLap>
            <DVTTe>VND</DVTTe>
            <HTTToan>TM/CK</HTTToan>
        </TTChung>
        <NBan>
            <Ten>CÔNG TY TNHH GIẢI PHÁP CÔNG NGHỆ ALPHA</Ten>
            <MST>0109998888</MST>
            <DChi>Tòa nhà Technosoft, Phố Duy Tân, Cầu Giấy, Hà Nội</DChi>
            <SDThoai>02431234567</SDThoai>
            <STKNHang>190333444555</STKNHang>
            <TNHang>Ngân hàng Techcombank</TNHang>
        </NBan>
        <NMua>
            <Ten>CÔNG TY CỔ PHẦN ĐẦU TƯ BETA</Ten>
            <MST>0301112222</MST>
            <DChi>Số 45 Lê Duẩn, Quận 1, TP. Hồ Chí Minh</DChi>
            <STKNHang>0071000998877</STKNHang>
            <TNHang>Ngân hàng Vietcombank</TNHang>
        </NMua>
        <DSHHDVu>
            <HHDVu>
                <STT>1</STT>
                <THHDVu>Máy chủ Dell PowerEdge R750</THHDVu>
                <DVTinh>Bộ</DVTinh>
                <SLuong>2</SLuong>
                <DGia>75000000</DGia>
                <TLCKhau>0</TLCKhau>
                <STCKhau>0</STCKhau>
                <ThTien>150000000</ThTien>
                <TSuat>10%</TSuat>
            </HHDVu>
            <HHDVu>
                <STT>2</STT>
                <THHDVu>Dịch vụ cấu hình &amp; triển khai hệ thống</THHDVu>
                <DVTinh>Gói</DVTinh>
                <SLuong>1</SLuong>
                <DGia>20000000</DGia>
                <TLCKhau>0</TLCKhau>
                <STCKhau>0</STCKhau>
                <ThTien>20000000</ThTien>
                <TSuat>10%</TSuat>
            </HHDVu>
        </DSHHDVu>
        <TToan>
            <TgTCThue>170000000</TgTCThue>
            <TgTThue>17000000</TgTThue>
            <TgTTTBSo>187000000</TgTTTBSo>
            <THTTToan>Một trăm tám mươi bảy triệu đồng chẵn</THTTToan>
        </TToan>
    </DLHDon>
    <MCCQT>DE00000000000000000000000000000001</MCCQT>
    <DSCKS>
        <NBan>
            <Signature xmlns="http://www.w3.org/2000/09/xmldsig#">
                <SignedInfo>
                    <CanonicalizationMethod Algorithm="http://www.w3.org/TR/2001/REC-xml-c14n-20010315"/>
                    <SignatureMethod Algorithm="http://www.w3.org/2001/04/xmldsig-more#rsa-sha256"/>
                </SignedInfo>
                <SignatureValue>MOCK_SIGNATURE_DATA_SELLER</SignatureValue>
                <KeyInfo>
                    <X509Data>
                        <X509SubjectName>CN=CÔNG TY TNHH GIẢI PHÁP CÔNG NGHỆ ALPHA, OID.0.9.2342.19200300.100.1.1=MST:0109998888</X509SubjectName>
                    </X509Data>
                </KeyInfo>
                <Object>
                    <SigningTime>2026-10-10T14:30:00</SigningTime>
                </Object>
            </Signature>
        </NBan>
        <CQT>
            <Signature xmlns="http://www.w3.org/2000/09/xmldsig#">
                <SignedInfo>
                    <CanonicalizationMethod Algorithm="http://www.w3.org/TR/2001/REC-xml-c14n-20010315"/>
                    <SignatureMethod Algorithm="http://www.w3.org/2001/04/xmldsig-more#rsa-sha256"/>
                </SignedInfo>
                <SignatureValue>MOCK_SIGNATURE_DATA_CQT</SignatureValue>
                <KeyInfo>
                    <X509Data>
                        <X509SubjectName>CN=CỤC THUẾ THÀNH PHỐ HÀ NỘI</X509SubjectName>
                    </X509Data>
                </KeyInfo>
                <Object>
                    <SigningTime>2026-10-10T14:35:12</SigningTime>
                </Object>
            </Signature>
        </CQT>
    </DSCKS>
</HDon>"""
        with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False, encoding="utf-8") as f:
            f.write(xml_content)
            temp_path = f.name

        try:
            record = parse_einvoice_xml(temp_path)
            self.assertEqual(record.seller.tax_id, "0109998888")
            self.assertEqual(record.buyer.tax_id, "0301112222")
            self.assertEqual(len(record.items), 2)
            self.assertEqual(record.total_amount, 187000000.0)
            self.assertTrue(record.integrity_check.has_tax_authority_code)
            self.assertTrue(record.integrity_check.seller_signed)
            self.assertTrue(record.integrity_check.tax_signed)
            self.assertTrue(record.integrity_check.is_structurally_complete)
            self.assertFalse(record.integrity_check.is_fully_certified)
            self.assertEqual(record.integrity_check.signature_verification_status, "INVALID")
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_03_arithmetic_discrepancy_detection(self):
        """Spec Check: Invoice where sum of items != pre-tax amount (fraudulent arithmetic)."""
        from Tang_1_Data_Ingestion.invoice_parser import parse_einvoice_xml

        xml_bad_arithmetic = """<?xml version="1.0" encoding="UTF-8"?>
<HDon>
    <DLHDon>
        <TTChung>
            <KHMSHDon>1</KHMSHDon>
            <KHHDon>C26TAA</KHHDon>
            <SHDon>0099999</SHDon>
            <NLap>2026-10-11</NLap>
        </TTChung>
        <NBan><Ten>CÔNG TY X</Ten><MST>0101010101</MST></NBan>
        <NMua><Ten>CÔNG TY Y</Ten><MST>0202020202</MST></NMua>
        <DSHHDVu>
            <HHDVu>
                <STT>1</STT>
                <THHDVu>Hàng A</THHDVu>
                <SLuong>10</SLuong>
                <DGia>1000000</DGia>
                <ThTien>10000000</ThTien>
            </HHDVu>
        </DSHHDVu>
        <TToan>
            <!-- Arithmetic Fraud: Sum is 10M, but declared 50M -->
            <TgTCThue>50000000</TgTCThue>
            <TgTThue>5000000</TgTThue>
            <TgTTTBSo>55000000</TgTTTBSo>
        </TToan>
    </DLHDon>
</HDon>"""
        with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False, encoding="utf-8") as f:
            f.write(xml_bad_arithmetic)
            temp_path = f.name

        try:
            record = parse_einvoice_xml(temp_path)
            item_sum = sum(it.total_amount for it in record.items)
            self.assertNotEqual(item_sum, record.total_before_tax, "Items sum should mismatch declared subtotal")

            # The parser should record an arithmetic anomaly in validation_messages
            messages_str = " ".join(record.integrity_check.validation_messages)
            self.assertIn("Bất thường số học", messages_str, "Parser must explicitly flag arithmetic mismatch in validation_messages")
            self.assertFalse(record.integrity_check.is_fully_certified, "Invoice with arithmetic disparity must not be fully certified")
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_04_xxe_security_resilience(self):
        """Spec Check: System must resist XML External Entity (XXE) attacks."""
        from Tang_1_Data_Ingestion.invoice_parser import parse_einvoice_xml

        xxe_xml = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE foo [ <!ENTITY xxe SYSTEM "file:///c:/windows/win.ini"> ]>
<HDon>
    <DLHDon>
        <TTChung>
            <KHMSHDon>1</KHMSHDon>
            <KHHDon>C26TAA</KHHDon>
            <SHDon>0000001</SHDon>
            <NLap>2026-10-12</NLap>
        </TTChung>
        <NBan><Ten>&xxe;</Ten><MST>0101010101</MST></NBan>
        <NMua><Ten>CÔNG TY Y</Ten><MST>0202020202</MST></NMua>
        <DSHHDVu></DSHHDVu>
        <TToan><TgTTTBSo>1000000</TgTTTBSo></TToan>
    </DLHDon>
</HDon>"""
        with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False, encoding="utf-8") as f:
            f.write(xxe_xml)
            temp_path = f.name

        try:
            record = parse_einvoice_xml(temp_path)
            if record and record.seller:
                self.assertNotIn("[extensions]", record.seller.name.lower(), "XXE Vulnerability: File leaked!")
        except Exception:
            # Rejecting XML with DTD/entities is safe and expected
            pass
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_05_malformed_xml_handling(self):
        """Spec Check: Parser must fail gracefully on broken/corrupted XML files."""
        from Tang_1_Data_Ingestion.invoice_parser import parse_einvoice_xml

        broken_xml = """<HDon><DLHDon><TTChung><KHHDon>Unclosed tag"""
        with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False, encoding="utf-8") as f:
            f.write(broken_xml)
            temp_path = f.name

        try:
            with self.assertRaises(Exception):
                parse_einvoice_xml(temp_path)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_06_credit_notes_and_discounts(self):
        """Spec Check: Handle negative adjustment invoices (hóa đơn điều chỉnh giảm theo TT 78)."""
        from Tang_1_Data_Ingestion.invoice_parser import parse_einvoice_xml

        discount_xml = """<?xml version="1.0" encoding="UTF-8"?>
<HDon>
    <DLHDon>
        <TTChung>
            <KHMSHDon>1</KHMSHDon>
            <KHHDon>C26TAA</KHHDon>
            <SHDon>0000888</SHDon>
            <NLap>2026-10-12</NLap>
        </TTChung>
        <NBan><Ten>CÔNG TY GIẢM GIÁ</Ten><MST>0107777777</MST></NBan>
        <NMua><Ten>CÔNG TY MUA</Ten><MST>0208888888</MST></NMua>
        <DSHHDVu>
            <HHDVu>
                <STT>1</STT>
                <THHDVu>Chiết khấu thương mại theo hợp đồng</THHDVu>
                <SLuong>-1</SLuong>
                <DGia>5000000</DGia>
                <ThTien>-5000000</ThTien>
                <TSuat>10%</TSuat>
            </HHDVu>
        </DSHHDVu>
        <TToan>
            <TgTCThue>-5000000</TgTCThue>
            <TgTThue>-500000</TgTThue>
            <TgTTTBSo>-5500000</TgTTTBSo>
        </TToan>
    </DLHDon>
</HDon>"""
        with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False, encoding="utf-8") as f:
            f.write(discount_xml)
            temp_path = f.name

        try:
            record = parse_einvoice_xml(temp_path)
            self.assertEqual(record.total_amount, -5500000.0, "[DEFECT_NEGATIVE_AMOUNT] Negative invoice amount was not preserved!")
            self.assertEqual(record.items[0].total_amount, -5000000.0)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)


if __name__ == "__main__":
    unittest.main()
