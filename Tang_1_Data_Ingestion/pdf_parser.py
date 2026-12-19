"""Extract supported PDF layouts without inventing missing invoice data."""

from __future__ import annotations

import hashlib
import math
import re
from datetime import date, datetime
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

from Tang_1_Data_Ingestion.invoice_parser import (
    CompanyParty, InvoiceIntegrityCheck, InvoiceItem, InvoiceRecord,
    InvoiceSignatureInfo, TaxBreakdown,
)
from Tang_1_Data_Ingestion.models import DocumentProvenance
from Tang_1_Data_Ingestion.normalization.invoice_classifier import classify_invoice


def _capture(pattern: str, text: str, field: str, *, required: bool = True) -> str | None:
    match = re.search(pattern, text, re.MULTILINE)
    value = " ".join(match.group(1).split()) if match else ""
    if not value and required:
        raise ValueError(f"PDF thiếu hoặc không đọc được trường bắt buộc: {field}")
    return value or None


def _clean_number(value: str) -> float:
    """Vietnamese notation: dots group thousands; comma is decimal."""
    if not re.fullmatch(r"[+-]?(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?", value):
        raise ValueError(f"Số tiền/số lượng PDF không hợp lệ: {value}")
    result = float(value.replace(".", "").replace(",", "."))
    if not math.isfinite(result):
        raise ValueError("Số tiền/số lượng PDF vượt giới hạn")
    return result


def _parse_vietnamese_date(text: str) -> date:
    match = re.search(r"Ngày\s*(?:\(Date\))?\s*(\d{1,2})\s*tháng\s*(?:\(month\))?\s*(\d{1,2})\s*năm\s*(?:\(year\))?\s*(\d{4})", text, re.IGNORECASE)
    if not match:
        raise ValueError("PDF thiếu ngày lập hóa đơn")
    day, month, year = map(int, match.groups())
    return date(year, month, day)


def _signature_metadata(text: str) -> InvoiceSignatureInfo:
    signer = _capture(r"Được ký bởi:[ \t]*([^\n]+)", text, "signer", required=False)
    if signer is None:
        signer = _capture(r"Signature Valid[^\S\n]*\n[ \t]*([^\n]+)", text, "signer", required=False)
    raw_time = _capture(r"Ngày ký:[ \t]*(\d{1,2}/[ \t]*\d{1,2}/[ \t]*\d{4}[ \t]+\d{2}:\d{2}:\d{2})", text, "signing_time", required=False)
    signing_time = None
    if raw_time:
        try:
            signing_time = datetime.strptime(re.sub(r"/[ \t]*", "/", raw_time), "%d/%m/%Y %H:%M:%S")
        except ValueError:
            pass
    return InvoiceSignatureInfo(has_seller_signature=bool(signer), seller_subject_dn=signer,
                                seller_signing_time=signing_time)


def _integrity(record: InvoiceRecord) -> InvoiceIntegrityCheck:
    arithmetic_ok = (abs(sum(item.total_amount for item in record.items) - record.total_before_tax) <= 1
                     and abs(record.total_before_tax + record.total_tax - record.total_amount) <= 1)
    messages = ["Chỉ trích xuất text PDF; dấu hiệu chữ ký không xác minh mật mã/chứng thư hoặc tính xác thực của tài liệu."]
    if not arithmetic_ok:
        messages.append("Bất thường số học: chi tiết hàng hóa, tiền thuế và tổng thanh toán không khớp.")
    return InvoiceIntegrityCheck(
        has_tax_authority_code=bool(record.tax_authority_code), tax_authority_code=record.tax_authority_code,
        seller_signed=record.signatures.has_seller_signature, tax_signed=record.signatures.has_tax_signature,
        buyer_signed=record.signatures.has_buyer_signature, is_structurally_complete=arithmetic_ok,
        is_fully_certified=False, validation_messages=messages,
    )


def _parse_evn_pdf(text: str) -> InvoiceRecord:
    seller_text, separator, buyer_text = text.partition("Họ tên người mua hàng")
    if not separator:
        raise ValueError("PDF EVN thiếu khối người mua")
    seller = CompanyParty(
        name=_capture(r"(CÔNG TY[\s\S]+?)\nMã số thuế", seller_text, "seller.name"),
        tax_id=_capture(r"Mã số thuế \(Tax Code\):[ \t]*([\d-]+)", seller_text, "seller.tax_id"),
        address=_capture(r"Địa chỉ \(Address\):[ \t]*([\s\S]+?)\nĐiện thoại", seller_text, "seller.address"),
        phone=_capture(r"Điện thoại \(Phone Number\):[ \t]*([^\n]+)", seller_text, "phone", required=False),
        bank_account=_capture(r"Số TK:[ \t]*(\d+)", seller_text, "bank_account", required=False),
        bank_name=_capture(r"Tại NH:[ \t]*([^\n]+)", seller_text, "bank_name", required=False),
    )
    buyer = CompanyParty(
        buyer_legal_name=_capture(r"Tên đơn vị \(Company name\):[ \t]*([^\n]+)", buyer_text, "buyer.name"),
        tax_id=_capture(r"Mã số thuế \(Tax code\):[ \t]*(\d[\d-]*)", buyer_text, "buyer.tax_id", required=False),
        address=_capture(r"Địa chỉ \(Address\):[ \t]*([^\n]+)", buyer_text, "buyer.address", required=False),
    )
    item = re.search(r"\n1[ \t]+(Điện tiêu thụ[\s\S]+?)\s+(kWh)\s+([\d.,]+)\s+-\s+([\d.,]+)", text)
    if not item:
        raise ValueError("PDF EVN thiếu chi tiết điện tiêu thụ")
    tax_rate = _capture(r"Thuế suất GTGT \(VAT rate\):[ \t]*(\d+%)", text, "tax_rate")
    subtotal = _clean_number(_capture(r"Cộng tiền hàng \(Total amount\):\s*([\d.,]+)", text, "subtotal"))
    tax = _clean_number(_capture(r"Tiền thuế GTGT \(VAT amount\):\s*([\d.,]+)", text, "tax"))
    total = _clean_number(_capture(r"Tổng cộng tiền thanh toán[^:]*:\s*([\d.,]+)", text, "total"))
    return InvoiceRecord(
        invoice_name=_capture(r"^(HÓA ĐƠN[^\n]+)", text, "invoice_name"),
        invoice_template_type=_capture(r"Ký hiệu \(Serial\):[ \t]*([12])", text, "template_type"),
        invoice_series=_capture(r"Ký hiệu \(Serial\):[ \t]*([A-Z0-9]+)", text, "invoice_series"),
        invoice_number=_capture(r"Số \(No\):[ \t]*(\d+)", text, "invoice_number"),
        issue_date=_parse_vietnamese_date(text),
        currency=_capture(r"Đồng tiền thanh toán \(Payment currency\):[ \t]*([A-Z]+)", text, "currency"),
        payment_method=_capture(r"Hình thức thanh toán \(Payment method\):[ \t]*(\S+)", text, "payment_method"),
        seller=seller, buyer=buyer,
        items=[InvoiceItem(line_number=1, item_name=" ".join(item.group(1).split()), unit=item.group(2),
                           quantity=_clean_number(item.group(3)), total_amount=_clean_number(item.group(4)), tax_rate=tax_rate)],
        tax_breakdown=[TaxBreakdown(tax_rate=tax_rate, taxable_amount=subtotal, tax_amount=tax)],
        total_before_tax=subtotal, total_tax=tax, total_amount=total,
        total_amount_in_words=_capture(r"Số tiền bằng chữ \(Amount in words\):[ \t]*([^\n]+)", text, "words", required=False),
        signatures=_signature_metadata(text),
    )


def _parse_minvoice_pdf(text: str) -> InvoiceRecord:
    seller_text, separator, buyer_text = text.partition("Họ và tên người mua hàng")
    if not separator:
        raise ValueError("PDF M-Invoice thiếu khối người mua")
    seller = CompanyParty(
        name=_capture(r"Đơn vị bán hàng[^\n]*\(Seller\):[ \t]*([^\n]+)", seller_text, "seller.name"),
        tax_id=_capture(r"Mã số thuế[^\n]*\(Tax Code\):[ \t]*([\d-]+)", seller_text, "seller.tax_id"),
        address=_capture(r"Địa chỉ[^\n]*\(Address\):[ \t]*([^\n]+)", seller_text, "seller.address", required=False),
        phone=_capture(r"Điện thoại[^\n]*\(Tel:\)[ \t]*([\d+]+)", seller_text, "phone", required=False),
        email=_capture(r"Email:[ \t]*(\S+)", seller_text, "email", required=False),
        bank_account=_capture(r"Số tài khoản[^\n]*\(Acct No\.\):[ \t]*(\d+)", seller_text, "bank_account", required=False),
        bank_name=_capture(r"Tại:[ \t]*([^\n]+)", seller_text, "bank_name", required=False),
    )
    buyer_text = buyer_text.split("STT", 1)[0]
    buyer_name = _capture(r"^.*?\(Buyer\):[ \t]*([^\n]+)", buyer_text, "buyer.name", required=False)
    company_name = _capture(r"Tên đơn vị[^\n]*\(Company's name\):[ \t]*([^\n]*)", buyer_text, "buyer.company", required=False)
    if not buyer_name and not company_name:
        raise ValueError("PDF M-Invoice thiếu tên người mua/đơn vị mua")
    buyer = CompanyParty(
        buyer_legal_name=buyer_name, name=company_name,
        tax_id=_capture(r"Mã số thuế[^\n]*\(Tax Code\):[ \t]*(\d[\d-]*)", buyer_text, "buyer.tax_id", required=False),
        address=_capture(r"Địa chỉ[^\n]*\(Address\):[ \t]*([^\n]+)", buyer_text, "buyer.address", required=False),
    )
    items = []
    # ponytail: accept explicit layout rows only; reject other table shapes until mapped.
    pattern = re.compile(r"^[ \t]*(\d+)[ \t]{2,}(.+?)[ \t]{2,}(\S+)[ \t]{2,}([\d.,-]+)[ \t]{2,}([\d.,-]+)[ \t]{2,}([\d.,-]+)[ \t]{2,}(KCT|KKKNT|\d+%?)[ \t]{2,}([\d.,-]+)[ \t]*$")
    for line in text.splitlines():
        match = pattern.match(line)
        if match:
            line_number, name, unit, quantity, price, amount, rate, _ = match.groups()
            items.append(InvoiceItem(line_number=int(line_number), item_name=name.strip(), unit=unit,
                                     quantity=_clean_number(quantity), unit_price=_clean_number(price),
                                     total_amount=_clean_number(amount), tax_rate=rate))
        elif items and re.match(r"^[ \t]+\S+", line) and not re.search(r"\s{2,}\S", line.strip()):
            items[-1].item_name += " " + line.strip()
        elif items:
            break
    if not items:
        raise ValueError("PDF M-Invoice thiếu chi tiết hàng hóa đọc được")
    totals = re.search(r"Tổng tiền thanh toán[^\n]*\(Total of payment\):[ \t]*([\d.,-]+)[ \t]{2,}([\d.,-]+)[ \t]{2,}([\d.,-]+)", text)
    if not totals:
        raise ValueError("PDF M-Invoice thiếu bảng tổng thanh toán")
    subtotal, tax, total = map(_clean_number, totals.groups())
    raw_series = _capture(r"Ký hiệu[^\n]*\(Serial\):[ \t]*([12][A-Z]\d{2}[A-Z]+)", text, "invoice_series")
    currency = _capture(r"(?:Đơn vị tiền tệ|Đồng tiền thanh toán)[^\n:]*:[ \t]*([A-Z]+)", text, "currency", required=False)
    words = _capture(r"Bằng chữ[^\n]*\(In words\):[ \t]*([^\n]+)", text, "words", required=False)
    if currency is None:
        if not words or not re.search(r"\bđồng\b", words, re.IGNORECASE):
            raise ValueError("PDF M-Invoice thiếu đơn vị tiền tệ")
        currency = "VND"
    return InvoiceRecord(
        invoice_name=_capture(r"(HÓA ĐƠN GIÁ TRỊ GIA TĂNG)", text, "invoice_name"),
        invoice_template_type=raw_series[0], invoice_series=raw_series[1:],
        invoice_number=_capture(r"Số[ \t]+\(No\):[ \t]*(\d+)", text, "invoice_number"),
        issue_date=_parse_vietnamese_date(text), currency=currency,
        payment_method=_capture(r"Hình thức thanh toán[^\n]*\(Payment method\):[ \t]*(\S+)", text, "payment_method"),
        seller=seller, buyer=buyer, items=items,
        total_before_tax=subtotal, total_tax=tax, total_amount=total, total_amount_in_words=words,
        tax_authority_code=_capture(r"Mã của cơ quan thuế:[ \t]*([0-9A-F]{30,34})", text, "tax_code", required=False),
        security_code=_capture(r"Mã tra cứu:[ \t]*([A-Z0-9]+)", text, "security_code", required=False),
        signatures=_signature_metadata(text),
    )


def parse_einvoice_pdf(file_path: str | Path) -> InvoiceRecord:
    path = Path(file_path)
    original = path.read_bytes()
    reader = PdfReader(BytesIO(original))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    if not text.strip():
        raise ValueError(f"File '{path.name}' không có Text Layer; cần OCR / Vision pipeline.")
    if "ĐIỆN LỰC" in text.upper():
        record = _parse_evn_pdf(text)
    elif "INET" in text.upper() or "MINVOICE" in text.upper() or "M-INVOICE" in text.upper():
        layout = "\n".join(page.extract_text(extraction_mode="layout") or "" for page in reader.pages)
        record = _parse_minvoice_pdf(layout)
    else:
        raise ValueError(f"Chưa hỗ trợ mẫu hóa đơn PDF: {path.name}")
    return record.model_copy(update={
        **classify_invoice(template_type=record.invoice_template_type, invoice_name=record.invoice_name,
                           tax_authority_code=record.tax_authority_code, item_names=[item.item_name for item in record.items]),
        "integrity_check": _integrity(record),
        "provenance": DocumentProvenance(source_file=str(path.resolve()), source_format="PDF",
                                          content_sha256=hashlib.sha256(original).hexdigest()),
    })
