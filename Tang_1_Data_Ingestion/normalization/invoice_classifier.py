"""Rule-based invoice classification with no model or network dependency."""

from __future__ import annotations

import re
import unicodedata
import xml.etree.ElementTree as ET
from typing import Any, Iterable

from Tang_1_Data_Ingestion.models import DocumentLineage


_LEGAL_TYPE_BY_TEMPLATE = {
    "1": "VAT_INVOICE",
    "2": "SALES_INVOICE",
    "3": "PUBLIC_ASSET_SALES_INVOICE",
    "4": "NATIONAL_RESERVE_SALES_INVOICE",
    "5": "OTHER_INVOICE",
    "6": "WAREHOUSE_DELIVERY_NOTE",
}

_SECTOR_KEYWORDS = {
    "RETAIL": ("ban le", "sieu thi", "tap hoa", "thuc pham", "do uong", "quan ao"),
    "CONSTRUCTION": ("xay dung", "xi mang", "sat thep", "be tong", "nghiem thu", "cong trinh"),
    "LOGISTICS": ("van chuyen", "logistics", "giao nhan", "cuoc", "kho bai"),
    "HEALTHCARE": ("thuoc", "duoc", "benh vien", "y te", "kham benh"),
    "FUEL": ("xang", "dau diesel", "nhien lieu", "petrol"),
    "ECOMMERCE": ("thuong mai dien tu", "san giao dich", "don hang online"),
}


def _plain(value: Any) -> str:
    text = unicodedata.normalize("NFD", str(value or "").lower())
    return "".join(char for char in text if unicodedata.category(char) != "Mn")


def _local_name(tag: str) -> str:
    return tag.split("}", 1)[-1]


def _descendant_text(parent: ET.Element | None, *names: str) -> str | None:
    if parent is None:
        return None
    expected = set(names)
    for node in parent.iter():
        if _local_name(node.tag) in expected and node.text and node.text.strip():
            return node.text.strip()
    return None


def classify_invoice(
    *,
    template_type: str,
    invoice_name: str,
    tax_authority_code: str | None,
    item_names: Iterable[str],
) -> dict[str, Any]:
    """Return stable semantic codes derived only from normalized invoice data."""

    template_code = re.match(r"\d+", str(template_type or ""))
    legal_type = _LEGAL_TYPE_BY_TEMPLATE.get(
        template_code.group(0) if template_code else "",
        "OTHER_INVOICE",
    )
    searchable = _plain(" ".join([invoice_name, *item_names]))

    if "may tinh tien" in searchable or "pos" in searchable:
        issuance_mode = "CASH_REGISTER"
    elif tax_authority_code:
        issuance_mode = "TAX_AUTHORITY_CODED"
    else:
        issuance_mode = "NON_CODED"

    if any(token in searchable for token in ("xuat khau", "export")):
        transaction_type = "EXPORT"
    elif any(token in searchable for token in ("nhap khau", "import")):
        transaction_type = "IMPORT"
    else:
        transaction_type = "DOMESTIC_SALE"

    sectors = [
        sector
        for sector, keywords in _SECTOR_KEYWORDS.items()
        if any(keyword in searchable for keyword in keywords)
    ]
    return {
        "legal_invoice_type": legal_type,
        "issuance_mode": issuance_mode,
        "transaction_type": transaction_type,
        "sector_codes": sorted(set(sectors)) or ["GENERAL"],
    }


def extract_document_lineage(root: ET.Element) -> DocumentLineage:
    """Extract adjusted/replaced-invoice references from common XML variants."""

    relation = next(
        (
            node
            for node in root.iter()
            if _local_name(node.tag) in {"TTHDLQuan", "TTHDCLQuan"}
        ),
        None,
    )
    if relation is None:
        return DocumentLineage()

    relation_type = _plain(_descendant_text(relation, "TCHDon", "LHDCLQuan"))
    if relation_type in {"1", "dieu chinh"} or "dieu chinh" in relation_type:
        status = "ADJUSTMENT"
    elif relation_type in {"2", "thay the"} or "thay the" in relation_type:
        status = "REPLACEMENT"
    else:
        status = "RELATED"

    return DocumentLineage(
        status=status,
        reference_template=_descendant_text(relation, "KHMSHDon"),
        reference_series=_descendant_text(relation, "KHHDon"),
        reference_number=_descendant_text(relation, "SHDon"),
        reference_date=_descendant_text(relation, "NLap"),
        reason=_descendant_text(relation, "LDo"),
    )
