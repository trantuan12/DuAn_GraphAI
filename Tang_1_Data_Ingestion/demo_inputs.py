"""Synthetic invoice inputs for parser and HTTP tests."""

from io import BytesIO

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


MINVOICE = """HÓA ĐƠN GIÁ TRỊ GIA TĂNG
M-INVOICE
Ngày 10 tháng 01 năm 2026
Ký hiệu (Serial): 1C26TST
Số (No): 000017
Đơn vị bán hàng (Seller): CÔNG TY MẪU
Mã số thuế (Tax Code): 0000000001
Họ và tên người mua hàng (Buyer): Khách hàng mẫu
Hình thức thanh toán (Payment method): CK
Đơn vị tiền tệ: VND
STT
1  Dịch vụ A demo.invalid  Lần  1  10.000  10.000  KCT  0
2  Dịch vụ B  Lần  1  20.000  20.000  KCT  0
Tổng tiền thanh toán (Total of payment): 30.000  0  30.000
Signature Valid
CÔNG TY MẪU
"""

EVN = """HÓA ĐƠN GIÁ TRỊ GIA TĂNG
CÔNG TY ĐIỆN LỰC MẪU
Mã số thuế (Tax Code): 0000000001
Địa chỉ (Address): Phố Mẫu
Điện thoại (Phone Number): 0000000002
Số TK: 0000000003
Họ tên người mua hàng
Tên đơn vị (Company name): Khách hàng mẫu
Ký hiệu (Serial): 1C26TST
Số (No): 000017
Ngày 10 tháng 01 năm 2026
Đồng tiền thanh toán (Payment currency): VND
Hình thức thanh toán (Payment method): CK
1 Điện tiêu thụ mẫu kWh 10 - 10.000
Thuế suất GTGT (VAT rate): 10%
Cộng tiền hàng (Total amount): 10.000
Tiền thuế GTGT (VAT amount): 1.000
Tổng cộng tiền thanh toán: 11.000
"""


def demo_pdf():
    """Build a minimal text layer for extraction without embedding customer files."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=595, height=842)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type0"),
        NameObject("/BaseFont"): NameObject("/Demo"),
        NameObject("/Encoding"): NameObject("/Identity-H"),
    })
    page["/Resources"][NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font})
    stream = DecodedStreamObject()
    lines = [f"<{line.encode('utf-16-be').hex()}> Tj T*" for line in EVN.splitlines()]
    stream.set_data(("BT /F1 10 Tf 40 800 Td 14 TL\n" + "\n".join(lines) + "\nET").encode())
    page.replace_contents(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()
