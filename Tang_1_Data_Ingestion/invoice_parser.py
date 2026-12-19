"""
GraphAI - Module bóc tách hóa đơn điện tử XML
Chuẩn Nghị định 123/2020/NĐ-CP, Thông tư 78/2021/TT-BTC & Quyết định 1450/QĐ-TCT
Tác giả: Trần Anh Tuấn (MSSV: 24022484)
"""

from __future__ import annotations

import json
import hashlib
import logging
import os
import re
import sys
import xml.etree.ElementTree as ET
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from pydantic import BaseModel, ConfigDict, Field

from Tang_1_Data_Ingestion.models import DocumentLineage, DocumentProvenance
from Tang_1_Data_Ingestion.normalization.invoice_classifier import classify_invoice, extract_document_lineage
from Tang_1_Data_Ingestion.xml_signature import verify_xml_signatures

# Thiết lập logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
)
logger = logging.getLogger("InvoiceParser")

class CompanyParty(BaseModel):
    """
    Thông tin Bên Bán hoặc Bên Mua trong hóa đơn điện tử.
    Schema này ánh xạ sang Node (:Company) hoặc (:Person) trên Neo4j.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True, str_strip_whitespace=True)

    tax_id: Optional[str] = Field(
        default=None,
        description="Mã số thuế của doanh nghiệp / tổ chức (Khóa chính nhận diện trên Knowledge Graph)"
    )
    name: Optional[str] = Field(
        default=None,
        description="Tên chính thức của doanh nghiệp hoặc đơn vị mua/bán"
    )
    buyer_legal_name: Optional[str] = Field(
        default=None,
        description="Họ và tên người mua hàng (áp dụng cho khách hàng cá nhân / đại diện)"
    )
    address: Optional[str] = Field(
        default=None,
        description="Địa chỉ đăng ký kinh doanh hoặc địa chỉ người mua (dùng cho bài toán phát hiện trùng địa chỉ 'ma')"
    )
    phone: Optional[str] = Field(
        default=None,
        description="Số điện thoại liên hệ"
    )
    email: Optional[str] = Field(
        default=None,
        description="Địa chỉ thư điện tử"
    )
    bank_account: Optional[str] = Field(
        default=None,
        description="Số tài khoản ngân hàng (dùng để phát hiện trùng lặp tài khoản giữa NCC và nhân viên nội bộ)"
    )
    bank_name: Optional[str] = Field(
        default=None,
        description="Tên ngân hàng mở tài khoản"
    )

    @property
    def is_corporate(self) -> bool:
        """Kiểm tra đối tượng là Pháp nhân / Doanh nghiệp (có MST) hay Khách hàng cá nhân."""
        return bool(self.tax_id and len(self.tax_id.strip()) >= 10)

    @property
    def display_name(self) -> str:
        """Tên hiển thị ưu tiên."""
        return self.name or self.buyer_legal_name or "Khách hàng không định danh"


class InvoiceItem(BaseModel):
    """
    Thông tin chi tiết từng dòng hàng hóa / dịch vụ trong hóa đơn.
    Ánh xạ sang Node (:InvoiceItem) hoặc quan hệ [:CONTAINS] trên Neo4j.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True, str_strip_whitespace=True)

    line_number: int = Field(
        description="Số thứ tự dòng hàng hóa (STT)"
    )
    item_type: Optional[int] = Field(
        default=1,
        description="Tính chất (TChat): 1: HHDV thông thường, 2: Khuyến mại, 3: Chiết khấu, 4: Ghi chú"
    )
    item_code: Optional[str] = Field(
        default=None,
        description="Mã hàng hóa, dịch vụ"
    )
    item_name: str = Field(
        description="Tên hàng hóa, dịch vụ, quy cách"
    )
    unit: Optional[str] = Field(
        default=None,
        description="Đơn vị tính (DVTinh): Cái, Lần, Năm, Chiếc..."
    )
    quantity: Optional[float] = Field(
        default=None,
        description="Số lượng hàng hóa dịch vụ"
    )
    unit_price: Optional[float] = Field(
        default=None,
        description="Đơn giá chưa thuế"
    )
    discount_rate: Optional[float] = Field(
        default=0.0,
        description="Tỷ lệ chiết khấu (%)"
    )
    discount_amount: Optional[float] = Field(
        default=0.0,
        description="Số tiền chiết khấu"
    )
    total_amount: float = Field(
        description="Thành tiền chưa thuế (ThTien)"
    )
    tax_rate: Optional[str] = Field(
        default=None,
        description="Thuế suất GTGT (VD: 0%, 5%, 8%, 10%, KCT - Không chịu thuế, KKKNT)"
    )


class TaxBreakdown(BaseModel):
    """Bảng kê chi tiết từng bậc thuế suất."""
    tax_rate: str = Field(description="Mức thuế suất (0%, 5%, 8%, 10%, KCT...)")
    taxable_amount: float = Field(description="Tổng tiền chưa thuế của mức thuế này")
    tax_amount: float = Field(description="Tiền thuế GTGT tương ứng")


class InvoiceSignatureInfo(BaseModel):
    """Declared XML signature blocks or PDF text markers; authenticity unverified."""
    has_seller_signature: bool = False
    seller_subject_dn: Optional[str] = None
    seller_signing_time: Optional[datetime] = None

    has_buyer_signature: bool = False
    buyer_subject_dn: Optional[str] = None
    buyer_signing_time: Optional[datetime] = None

    has_tax_signature: bool = False
    tax_subject_dn: Optional[str] = None
    tax_signing_time: Optional[datetime] = None


class InvoiceIntegrityCheck(BaseModel):
    """Structural checks plus bounded XML cryptography; signer trust is separate."""
    has_tax_authority_code: bool = Field(
        description="Có chuỗi MCCQT trong dữ liệu, chưa xác minh với cơ quan thuế"
    )
    tax_authority_code: Optional[str] = Field(
        default=None,
        description="Chuỗi 34 ký tự mã xác thực của Tổng cục Thuế"
    )
    seller_signed: bool = Field(description="Có khối/dấu hiệu chữ ký bên bán; chưa xác minh mật mã")
    tax_signed: bool = Field(description="Có khối/dấu hiệu chữ ký cơ quan thuế; chưa xác minh mật mã")
    buyer_signed: bool = Field(description="Có khối/dấu hiệu chữ ký bên mua; chưa xác minh mật mã")
    signature_verification_status: str = "NOT_VERIFIED"
    signature_verification_details: List[Dict[str, Any]] = Field(default_factory=list)
    trust_chain_status: str = "NOT_VALIDATED"
    is_structurally_complete: bool = False
    is_fully_certified: bool = Field(
        description="Đã được xác thực đầy đủ; thiếu xác minh trust chain nên parser luôn trả False"
    )
    validation_messages: List[str] = Field(
        default_factory=list,
        description="Danh sách cảnh báo / ghi chú kiểm toán tự động"
    )


class InvoiceRecord(BaseModel):
    """
    Schema toàn diện đại diện cho 1 Hóa đơn điện tử chuẩn.
    Sẵn sàng chuyển đổi thành Cypher Query hoặc nạp vào Rule Engine.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True, str_strip_whitespace=True)

    schema_version: str = "3.0"
    legal_invoice_type: str = "OTHER_INVOICE"
    issuance_mode: str = "NON_CODED"
    transaction_type: str = "DOMESTIC_SALE"
    sector_codes: List[str] = Field(default_factory=lambda: ["GENERAL"])
    lifecycle_status: str = "VALID"
    lineage: DocumentLineage = Field(default_factory=DocumentLineage)
    provenance: DocumentProvenance = Field(default_factory=DocumentProvenance)

    # Định danh hóa đơn
    invoice_doc_id: Optional[str] = Field(
        default=None,
        description="UUID định danh nội bộ trong thẻ <DLHDon Id='...'>"
    )
    invoice_name: str = Field(
        default="Hóa đơn giá trị gia tăng",
        description="Tên loại hóa đơn (THDon)"
    )
    invoice_template_type: str = Field(
        description="Ký hiệu mẫu số hóa đơn (KHMSHDon, ví dụ: 1 = GTGT, 2 = Bán hàng)"
    )
    invoice_series: str = Field(
        description="Ký hiệu hóa đơn (KHHDon, ví dụ: C26TST)"
    )
    invoice_number: str = Field(
        description="Số hóa đơn (SHDon, ví dụ: 000017)"
    )
    issue_date: date = Field(
        description="Ngày lập hóa đơn (NLap)"
    )
    currency: str = Field(
        default="VND",
        description="Đơn vị tiền tệ (DVTTe)"
    )
    exchange_rate: float = Field(
        default=1.0,
        description="Tỷ giá hối đoái (TGia)"
    )
    payment_method: str = Field(
        default="TM/CK",
        description="Hình thức thanh toán (HTTToan)"
    )
    solution_provider_tax_id: Optional[str] = Field(
        default=None,
        description="Mã số thuế tổ chức cung cấp giải pháp HĐĐT (MSTTCGP)"
    )

    # Chủ thể giao dịch
    seller: CompanyParty = Field(description="Thông tin đơn vị Bên Bán")
    buyer: CompanyParty = Field(description="Thông tin đơn vị / cá nhân Bên Mua")

    # Danh mục hàng hóa
    items: List[InvoiceItem] = Field(
        default_factory=list,
        description="Danh sách chi tiết hàng hóa / dịch vụ"
    )

    # Chi tiết thanh toán & thuế
    tax_breakdown: List[TaxBreakdown] = Field(
        default_factory=list,
        description="Bảng kê tổng hợp tiền thuế theo từng mức thuế suất"
    )
    total_before_tax: float = Field(
        description="Tổng tiền chưa thuế GTGT (TgTCThue)"
    )
    total_tax: float = Field(
        default=0.0,
        description="Tổng tiền thuế GTGT (TgTThue)"
    )
    total_trade_discount: float = Field(
        default=0.0,
        description="Tổng tiền chiết khấu thương mại (TTCKTMai)"
    )
    total_amount: float = Field(
        description="Tổng tiền thanh toán bằng số (TgTTTBSo)"
    )
    total_amount_in_words: Optional[str] = Field(
        default=None,
        description="Tổng tiền thanh toán bằng chữ (TgTTTBChu)"
    )

    # Thông tin bảo mật & Chứng thực số
    tax_authority_code: Optional[str] = Field(
        default=None,
        description="Mã xác thực của Cơ quan Thuế cấp (MCCQT)"
    )
    qr_code_data: Optional[str] = Field(
        default=None,
        description="Chuỗi dữ liệu mã QR tra cứu (DLQRCode)"
    )
    security_code: Optional[str] = Field(
        default=None,
        description="Mã tra cứu (thẻ <TTKhac>)",
    )

    # Chữ ký số và Đánh giá tính toàn vẹn
    signatures: InvoiceSignatureInfo = Field(
        default_factory=InvoiceSignatureInfo,
        description="Chi tiết chữ ký số của các bên và CQT"
    )
    integrity_check: Optional[InvoiceIntegrityCheck] = Field(
        default=None,
        description="Kết quả kiểm tra tính toàn vẹn và chứng thực"
    )


# ==============================================================================
# 2. CÁC HÀM XỬ LÝ & BÓC TÁCH XML (CORE PARSER ENGINE)
# ==============================================================================

def _strip_namespace(tag: str) -> str:
    """Loại bỏ XML namespace URI khỏi tên thẻ (ví dụ {http://...}Signature -> Signature)."""
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _get_node_text(parent: Optional[ET.Element], tag_name: str, default: Optional[str] = None) -> Optional[str]:
    """Tìm thẻ con trực tiếp hoặc theo tên không phân biệt namespace và lấy text an toàn."""
    if parent is None:
        return default
    
    # 1. Thử tìm trực tiếp
    elem = parent.find(tag_name)
    if elem is not None and elem.text is not None and elem.text.strip():
        return elem.text.strip()

    # 2. Tìm duyệt qua toàn bộ children nếu tag có namespace
    for child in parent:
        if _strip_namespace(child.tag) == tag_name:
            if child.text is not None and child.text.strip():
                return child.text.strip()
            return default
            
    return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    """Chuyển đổi an toàn chuỗi số (hỗ trợ cả dấu phân cách và trường rỗng) sang float."""
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return float(val)
    val_str = str(val).strip().replace(",", "")
    if not val_str:
        return default
    try:
        return float(val_str)
    except ValueError:
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    """Chuyển đổi an toàn chuỗi số sang int."""
    if val is None:
        return default
    if isinstance(val, int):
        return val
    try:
        return int(_safe_float(val, default=float(default)))
    except (ValueError, TypeError):
        return default


def _parse_date(val: Optional[str]) -> date:
    """Phân tích ngày từ chuỗi chuẩn YYYY-MM-DD hoặc ISO datetime."""
    if not val:
        return date.today()
    val = val.strip()
    try:
        if "T" in val:
            return datetime.fromisoformat(val).date()
        return datetime.strptime(val, "%Y-%m-%d").date()
    except Exception:
        # Fallback định dạng ngày Việt Nam thông dụng DD/MM/YYYY nếu có
        try:
            return datetime.strptime(val, "%d/%m/%Y").date()
        except Exception:
            return date.today()


def _parse_iso_datetime(val: Optional[str]) -> Optional[datetime]:
    """Phân tích chuỗi ngày giờ ký số ISO 8601."""
    if not val:
        return None
    val = val.strip()
    try:
        return datetime.fromisoformat(val)
    except Exception:
        try:
            return datetime.strptime(val, "%Y-%m-%dT%H:%M:%S")
        except Exception:
            return None


def _find_first_descendant_by_local_name(element: ET.Element, local_name: str) -> Optional[ET.Element]:
    """Tìm phần tử con cháu đầu tiên có tên local_name bất chấp namespace."""
    for child in element.iter():
        if _strip_namespace(child.tag) == local_name:
            return child
    return None


def _extract_signature_block(sig_parent: Optional[ET.Element]) -> tuple[bool, Optional[str], Optional[datetime]]:
    """
    Trích xuất Subject DN và SigningTime từ khối chữ ký số XMLDSig.
    """
    if sig_parent is None:
        return False, None, None

    # Tìm thẻ Signature (bất kể namespace http://www.w3.org/2000/09/xmldsig#)
    sig_elem = None
    for item in sig_parent.iter():
        if _strip_namespace(item.tag) == "Signature":
            sig_elem = item
            break

    if sig_elem is None:
        return False, None, None

    # Tìm Subject Name trong X509Data
    subject_elem = _find_first_descendant_by_local_name(sig_elem, "X509SubjectName")
    subject_dn = subject_elem.text.strip() if (subject_elem is not None and subject_elem.text) else None

    # Tìm SigningTime trong SignatureProperties hoặc Object
    signing_time_elem = _find_first_descendant_by_local_name(sig_elem, "SigningTime")
    signing_time = None
    if signing_time_elem is not None and signing_time_elem.text:
        signing_time = _parse_iso_datetime(signing_time_elem.text.strip())

    return True, subject_dn, signing_time


# ==============================================================================
# 3. HÀM CHÍNH: PARSE E-INVOICE XML
# ==============================================================================

def parse_einvoice_xml(xml_source: str | Path | bytes) -> InvoiceRecord:
    """
    Hàm bóc tách Hóa đơn điện tử chuẩn Nghị định 123 / Thông tư 78 từ file XML hoặc chuỗi XML.

    Args:
        xml_source: Đường dẫn file XML (str, Path) hoặc nội dung bytes/string của XML.

    Returns:
        InvoiceRecord: Mô hình dữ liệu chuẩn Pydantic v2 chứa toàn bộ thông tin đã validate.
    """
    source_file = None
    normalization_actions = []
    try:
        if isinstance(xml_source, Path) or (
            isinstance(xml_source, str) and not xml_source.lstrip().startswith("<")
            and os.path.isfile(xml_source)
        ):
            source_file = str(Path(xml_source).resolve())
            xml_data = Path(xml_source).read_bytes()
        else:
            xml_data = xml_source if isinstance(xml_source, bytes) else str(xml_source).encode("utf-8")

        # Null removal also detects declarations in UTF-16/32 before any entity expansion.
        if re.search(rb"<!\s*(?:DOCTYPE|ENTITY)\b", xml_data.replace(b"\x00", b""), re.IGNORECASE):
            raise ValueError("XML DOCTYPE/ENTITY bị cấm vì lý do bảo mật.")

        inline_text = xml_source if source_file is None and isinstance(xml_source, str) else None
        try:
            root = ET.fromstring(inline_text if inline_text is not None else xml_data)
        except ET.ParseError:
            # ponytail: repair ASCII-compatible XML; malformed UTF-16/32 remains rejected.
            pattern = rb"(<!\[CDATA\[.*?\]\]>|<!--.*?-->|<\?.*?\?>)|&(?!#\d+;|#x[0-9a-fA-F]+;|[A-Za-z_:][\w.:-]*;)"
            repair_count = 0

            def escape_ampersand(match):
                nonlocal repair_count
                if match.group(1) is not None:
                    return match.group(1)
                repair_count += 1
                return b"&amp;"

            repaired = re.sub(pattern, escape_ampersand, xml_data, flags=re.DOTALL)
            root = ET.fromstring(repaired.decode("utf-8") if inline_text is not None else repaired)
            if repair_count:
                normalization_actions.append(f"ESCAPED_BARE_AMPERSANDS:{repair_count}")
    except Exception as e:
        logger.error(f"Lỗi khi đọc và nạp cấu trúc XML: {str(e)}")
        raise ValueError(f"Không thể phân tích file XML hóa đơn: {str(e)}") from e

    # 1. Định vị thẻ DLHDon (Dữ liệu hóa đơn)
    dl_hdon = _find_first_descendant_by_local_name(root, "DLHDon")
    if dl_hdon is None:
        dl_hdon = root  # Fallback nếu root chính là DLHDon
    
    invoice_doc_id = dl_hdon.attrib.get("Id") or dl_hdon.attrib.get("id")

    # 2. Khối <TTChung> (Thông tin chung)
    tt_chung = _find_first_descendant_by_local_name(dl_hdon, "TTChung")
    if tt_chung is None:
        raise ValueError("Hóa đơn thiếu khối bắt buộc <TTChung> (Thông tin chung).")

    invoice_name = _get_node_text(tt_chung, "THDon", "Hóa đơn giá trị gia tăng")
    invoice_template_type = _get_node_text(tt_chung, "KHMSHDon", "1")
    invoice_series = _get_node_text(tt_chung, "KHHDon", "")
    invoice_number = _get_node_text(tt_chung, "SHDon", "")
    issue_date_str = _get_node_text(tt_chung, "NLap", "")
    issue_date = _parse_date(issue_date_str)
    currency = _get_node_text(tt_chung, "DVTTe", "VND")
    exchange_rate = _safe_float(_get_node_text(tt_chung, "TGia", "1.0"), default=1.0)
    payment_method = _get_node_text(tt_chung, "HTTToan", "TM/CK")
    solution_provider_tax_id = _get_node_text(tt_chung, "MSTTCGP")

    # 3. Khối <NDHDon> (Nội dung hóa đơn)
    nd_hdon = _find_first_descendant_by_local_name(dl_hdon, "NDHDon")
    if nd_hdon is None:
        nd_hdon = dl_hdon

    # 3.1 Bên Bán (<NBan>)
    nban_elem = _find_first_descendant_by_local_name(nd_hdon, "NBan")
    seller = CompanyParty(
        tax_id=_get_node_text(nban_elem, "MST"),
        name=_get_node_text(nban_elem, "Ten"),
        address=_get_node_text(nban_elem, "DChi"),
        phone=_get_node_text(nban_elem, "SDThoai"),
        email=_get_node_text(nban_elem, "DCTDTu"),
        bank_account=_get_node_text(nban_elem, "STKNHang"),
        bank_name=_get_node_text(nban_elem, "TNHang")
    )

    # 3.2 Bên Mua (<NMua>)
    nmua_elem = _find_first_descendant_by_local_name(nd_hdon, "NMua")
    buyer = CompanyParty(
        tax_id=_get_node_text(nmua_elem, "MST"),
        name=_get_node_text(nmua_elem, "Ten"),
        buyer_legal_name=_get_node_text(nmua_elem, "HVTNMHang"),
        address=_get_node_text(nmua_elem, "DChi"),
        phone=_get_node_text(nmua_elem, "SDThoai"),
        email=_get_node_text(nmua_elem, "DCTDTu"),
        bank_account=_get_node_text(nmua_elem, "STKNHang"),
        bank_name=_get_node_text(nmua_elem, "TNHang")
    )

    # 3.3 Danh sách hàng hóa dịch vụ (<DSHHDVu> -> <HHDVu>)
    items: List[InvoiceItem] = []
    dshhdvu_elem = _find_first_descendant_by_local_name(nd_hdon, "DSHHDVu")
    if dshhdvu_elem is not None:
        for idx, item_node in enumerate(dshhdvu_elem):
            if _strip_namespace(item_node.tag) != "HHDVu":
                continue
            line_no = _safe_int(_get_node_text(item_node, "STT"), default=idx + 1)
            tchat = _safe_int(_get_node_text(item_node, "TChat"), default=1)
            mhh = _get_node_text(item_node, "MHHDVu")
            thh = _get_node_text(item_node, "THHDVu", "Hàng hóa/dịch vụ")
            dvt = _get_node_text(item_node, "DVTinh")
            sl = _safe_float(_get_node_text(item_node, "SLuong")) if _get_node_text(item_node, "SLuong") is not None else None
            dg = _safe_float(_get_node_text(item_node, "DGia")) if _get_node_text(item_node, "DGia") is not None else None
            tlck = _safe_float(_get_node_text(item_node, "TLCKhau", "0"))
            stck = _safe_float(_get_node_text(item_node, "STCKhau", "0"))
            th_tien = _safe_float(_get_node_text(item_node, "ThTien", "0"))
            tsuat = _get_node_text(item_node, "TSuat")

            items.append(
                InvoiceItem(
                    line_number=line_no,
                    item_type=tchat,
                    item_code=mhh,
                    item_name=thh,
                    unit=dvt,
                    quantity=sl,
                    unit_price=dg,
                    discount_rate=tlck,
                    discount_amount=stck,
                    total_amount=th_tien,
                    tax_rate=tsuat
                )
            )

    # 3.4 Khối thanh toán (<TToan>)
    ttoan_elem = _find_first_descendant_by_local_name(nd_hdon, "TToan")
    tax_breakdowns: List[TaxBreakdown] = []
    total_before_tax = 0.0
    total_tax = 0.0
    trade_discount = 0.0
    total_amount = 0.0
    total_words = None

    if ttoan_elem is not None:
        total_before_tax = _safe_float(_get_node_text(ttoan_elem, "TgTCThue", "0"))
        total_tax = _safe_float(_get_node_text(ttoan_elem, "TgTThue", "0"))
        trade_discount = _safe_float(_get_node_text(ttoan_elem, "TTCKTMai", "0"))
        total_amount = _safe_float(_get_node_text(ttoan_elem, "TgTTTBSo") or _get_node_text(ttoan_elem, "TgTTToan", "0"))
        total_words = _get_node_text(ttoan_elem, "TgTTTBChu") or _get_node_text(ttoan_elem, "THTTToan")

        # Bóc tách <THTTLTSuat> -> <LTSuat>
        tht_elem = _find_first_descendant_by_local_name(ttoan_elem, "THTTLTSuat")
        if tht_elem is not None:
            for lts_node in tht_elem:
                if _strip_namespace(lts_node.tag) == "LTSuat":
                    t_rate = _get_node_text(lts_node, "TSuat", "KCT")
                    t_thtien = _safe_float(_get_node_text(lts_node, "ThTien", "0"))
                    t_tthue = _safe_float(_get_node_text(lts_node, "TThue", "0"))
                    tax_breakdowns.append(
                        TaxBreakdown(
                            tax_rate=t_rate,
                            taxable_amount=t_thtien,
                            tax_amount=t_tthue
                        )
                    )

    # 4. Thông tin phụ & Bảo mật (<TTKhac>)
    security_code = None
    ttkhac_elem = _find_first_descendant_by_local_name(dl_hdon, "TTKhac")
    if ttkhac_elem is not None:
        for ttin in ttkhac_elem:
            ttruong = _get_node_text(ttin, "TTruong")
            if ttruong and "bảo mật" in ttruong.lower():
                security_code = _get_node_text(ttin, "DLieu")
                break

    # 5. Mã Cơ quan thuế (<MCCQT>) & Mã QR (<DLQRCode>)
    mccqt_elem = _find_first_descendant_by_local_name(root, "MCCQT")
    tax_authority_code = mccqt_elem.text.strip() if (mccqt_elem is not None and mccqt_elem.text) else None

    qr_elem = _find_first_descendant_by_local_name(root, "DLQRCode")
    qr_data = qr_elem.text.strip() if (qr_elem is not None and qr_elem.text) else None

    # 6. Khối Chữ ký số (<DSCKS>)
    dscks_elem = _find_first_descendant_by_local_name(root, "DSCKS")
    sig_info = InvoiceSignatureInfo()

    if dscks_elem is not None:
        # Bên bán ký
        seller_sig_node = _find_first_descendant_by_local_name(dscks_elem, "NBan")
        has_s_sig, s_dn, s_time = _extract_signature_block(seller_sig_node)
        sig_info.has_seller_signature = has_s_sig
        sig_info.seller_subject_dn = s_dn
        sig_info.seller_signing_time = s_time

        # Bên mua ký
        buyer_sig_node = _find_first_descendant_by_local_name(dscks_elem, "NMua")
        has_b_sig, b_dn, b_time = _extract_signature_block(buyer_sig_node)
        sig_info.has_buyer_signature = has_b_sig
        sig_info.buyer_subject_dn = b_dn
        sig_info.buyer_signing_time = b_time

        # Cơ quan thuế ký
        cqt_sig_node = _find_first_descendant_by_local_name(dscks_elem, "CQT")
        has_c_sig, c_dn, c_time = _extract_signature_block(cqt_sig_node)
        sig_info.has_tax_signature = has_c_sig
        sig_info.tax_subject_dn = c_dn
        sig_info.tax_signing_time = c_time

    # 7. Đánh giá tính toàn vẹn (Integrity Check)
    verification = verify_xml_signatures(xml_data, normalized=bool(normalization_actions))
    validation_notes: List[str] = [
        f"XMLDSig: {verification['status']}. Chưa xác minh trust chain, danh tính người ký, thu hồi chứng thư hoặc MCCQT với cơ quan thuế.",
        "Xác minh mật mã chỉ bao phủ các Reference; không xác thực metadata ngoài vùng ký."
    ]
    if verification.get("reason"):
        validation_notes.append(verification["reason"])
    if normalization_actions:
        validation_notes.append("XML đã được chuẩn hóa; tính toàn vẹn/chữ ký chưa được xác minh. Cần kiểm tra trên bytes gốc.")
    has_mccqt = bool(tax_authority_code and len(tax_authority_code) >= 30)

    if not has_mccqt:
        validation_notes.append("Hóa đơn không có Mã xác thực của Cơ quan Thuế (MCCQT).")
    else:
        validation_notes.append(f"Có chuỗi MCCQT: {tax_authority_code}; chưa xác minh nguồn cấp.")

    if not sig_info.has_seller_signature:
        validation_notes.append("Cảnh báo: Bên Bán chưa ký số điện tử trên hóa đơn.")
    else:
        validation_notes.append(f"Có khối chữ ký Bên Bán, thời gian khai báo: {sig_info.seller_signing_time}")

    if not sig_info.has_tax_signature:
        validation_notes.append("Cảnh báo: Cơ quan thuế chưa ký xác thực cấp mã.")
    else:
        validation_notes.append(f"Có khối chữ ký Cơ quan thuế, thời gian khai báo: {sig_info.tax_signing_time}")

    # Kiểm tra khớp số tiền
    calc_items_total = sum(item.total_amount for item in items)
    arithmetic_ok = abs(calc_items_total - total_before_tax) <= 1.0 and abs(total_before_tax + total_tax - total_amount) <= 1.0
    if abs(calc_items_total - total_before_tax) > 1.0:
        validation_notes.append(
            f"Bất thường số học: Tổng thành tiền các mặt hàng ({calc_items_total:,.0f}) "
            f"không khớp Tổng tiền trước thuế ({total_before_tax:,.0f})."
        )

    if abs(total_before_tax + total_tax - total_amount) > 1.0:
        validation_notes.append("Bất thường số học: Tiền trước thuế + tiền thuế không khớp tổng thanh toán.")
    structurally_complete = bool(
        has_mccqt and sig_info.has_seller_signature and sig_info.has_tax_signature and arithmetic_ok
        and invoice_series and invoice_number and issue_date_str and seller.tax_id
        and (buyer.name or buyer.buyer_legal_name) and items and ttoan_elem is not None
    )

    integrity_check = InvoiceIntegrityCheck(
        has_tax_authority_code=has_mccqt,
        tax_authority_code=tax_authority_code,
        seller_signed=sig_info.has_seller_signature,
        tax_signed=sig_info.has_tax_signature,
        buyer_signed=sig_info.has_buyer_signature,
        signature_verification_status=verification["status"],
        signature_verification_details=verification["signatures"],
        trust_chain_status=verification["trust_chain_status"],
        is_structurally_complete=structurally_complete,
        is_fully_certified=False,
        validation_messages=validation_notes
    )

    # Đóng gói hoàn chỉnh InvoiceRecord
    lineage = extract_document_lineage(dl_hdon)
    record = InvoiceRecord(
        **classify_invoice(
            template_type=invoice_template_type,
            invoice_name=invoice_name,
            tax_authority_code=tax_authority_code,
            item_names=[item.item_name for item in items],
        ),
        lineage=lineage,
        lifecycle_status="VALID" if lineage.status == "ORIGINAL" else lineage.status,
        provenance=DocumentProvenance(
            source_file=source_file,
            content_sha256=hashlib.sha256(xml_data).hexdigest(),
            normalization_actions=normalization_actions,
        ),
        invoice_doc_id=invoice_doc_id,
        invoice_name=invoice_name,
        invoice_template_type=invoice_template_type,
        invoice_series=invoice_series,
        invoice_number=invoice_number,
        issue_date=issue_date,
        currency=currency,
        exchange_rate=exchange_rate,
        payment_method=payment_method,
        solution_provider_tax_id=solution_provider_tax_id,
        seller=seller,
        buyer=buyer,
        items=items,
        tax_breakdown=tax_breakdowns,
        total_before_tax=total_before_tax,
        total_tax=total_tax,
        total_trade_discount=trade_discount,
        total_amount=total_amount,
        total_amount_in_words=total_words,
        tax_authority_code=tax_authority_code,
        qr_code_data=qr_data,
        security_code=security_code,
        signatures=sig_info,
        integrity_check=integrity_check
    )

    return record


# ==============================================================================
# 4. CHẠY THỬ NGHIỆM TRỰC TIẾP (CLI ENTRYPOINT)
# ==============================================================================

def main():
    """Hàm chạy test bóc tách file thực tế và xuất file JSON."""
    current_dir = Path(__file__).resolve().parent
    default_xml_path = current_dir / "fixtures" / "demo.xml"
    if not default_xml_path.exists():
        print(f"Thiếu tệp mẫu {default_xml_path}")
        return

    print("=" * 80)
    print("BÓC TÁCH HÓA ĐƠN XML (TẦNG 1 - DATA INGESTION)")
    print(f"File xử lý: {default_xml_path}")
    print("=" * 80)

    try:
        record = parse_einvoice_xml(default_xml_path)
    except Exception as e:
        print(f"[ERROR] Lỗi bóc tách: {e}")
        import traceback
        traceback.print_exc()
        return

    # In thông tin tổng quan bóc tách được
    print("\n--- THÔNG TIN CHUNG HÓA ĐƠN ---")
    print(f"- Loại hóa đơn      : {record.invoice_name} (Mẫu: {record.invoice_template_type})")
    print(f"- Ký hiệu / Số HĐ  : {record.invoice_series} - Số: {record.invoice_number}")
    print(f"- Ngày lập          : {record.issue_date.strftime('%d/%m/%Y')}")
    print(f"- Hình thức T/T     : {record.payment_method}")
    print(f"- Mã CQT (MCCQT)    : {record.tax_authority_code}")

    print("\n--- BÊN BÁN (SELLER) ---")
    print(f"- Tên đơn vị        : {record.seller.name}")
    print(f"- Mã số thuế        : {record.seller.tax_id}")
    print(f"- Địa chỉ           : {record.seller.address}")
    print(f"- Tài khoản NH      : {record.seller.bank_account} tại {record.seller.bank_name}")

    print("\n--- BÊN MUA (BUYER) ---")
    print(f"- Tên người mua     : {record.buyer.buyer_legal_name or record.buyer.name}")
    print(f"- Mã số thuế        : {record.buyer.tax_id or '(Khách hàng cá nhân - không có MST)'}")
    print(f"- Địa chỉ           : {record.buyer.address}")

    print("\n--- CHI TIẾT HÀNG HÓA / DỊCH VỤ ---")
    print(f"{'STT':<4} | {'Tên hàng hóa/Dịch vụ':<40} | {'ĐVT':<6} | {'SL':<4} | {'Đơn giá':<10} | {'Thành tiền':<10} | {'Thuế'}")
    print("-" * 90)
    for it in record.items:
        qty_str = f"{it.quantity:,.0f}" if it.quantity is not None else "-"
        price_str = f"{it.unit_price:,.0f}" if it.unit_price is not None else "-"
        print(f"{it.line_number:<4} | {it.item_name[:38]:<40} | {it.unit or '-':<6} | {qty_str:<4} | {price_str:<10} | {it.total_amount:,.0f} VND | {it.tax_rate}")

    print("\n--- TỔNG KẾT THANH TOÁN ---")
    print(f"- Tiền trước thuế   : {record.total_before_tax:,.0f} VND")
    print(f"- Tiền thuế GTGT    : {record.total_tax:,.0f} VND")
    print(f"- TỔNG CỘNG         : {record.total_amount:,.0f} VND")
    print(f"- Bằng chữ          : {record.total_amount_in_words}")

    print("\n--- KIỂM TRA CHỮ KÝ SỐ & TÍNH TOÀN VẸN ---")
    print(f"- Khối ký Bên Bán   : {'Có; chưa xác minh' if record.signatures.has_seller_signature else 'Không có'}")
    if record.signatures.has_seller_signature:
        print(f"  + Subject DN       : {record.signatures.seller_subject_dn}")
        print(f"  + Thời gian ký    : {record.signatures.seller_signing_time}")
    print(f"- Khối ký Cục Thuế  : {'Có; chưa xác minh' if record.signatures.has_tax_signature else 'Không có'}")
    if record.signatures.has_tax_signature:
        print(f"  + Subject DN       : {record.signatures.tax_subject_dn}")
        print(f"  + Thời gian ký    : {record.signatures.tax_signing_time}")
    print(f"- Xác thực chữ ký   : {record.integrity_check.signature_verification_status}")
    for msg in record.integrity_check.validation_messages:
        print(f"  - {msg}")

    # Xuất ra file JSON chuẩn
    output_json_path = current_dir / "parsed_invoice_sample.json"
    json_data = record.model_dump(mode="json")
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE] Đã lưu kết quả bóc tách vào: {output_json_path.resolve()}")
    print("=" * 80)


if __name__ == "__main__":
    main()
