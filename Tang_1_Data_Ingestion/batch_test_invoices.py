"""Parse every supported invoice file in the input directory."""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import date, datetime
from pathlib import Path
from typing import List


if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from Tang_1_Data_Ingestion.invoice_parser import InvoiceRecord, parse_einvoice_xml
from Tang_1_Data_Ingestion.pdf_parser import parse_einvoice_pdf


def parse_any_invoice(file_path: Path) -> InvoiceRecord:
    """Dispatcher tự động nhận diện định dạng file (XML hoặc PDF) và gọi parser tương ứng."""
    ext = file_path.suffix.lower()
    if ext == ".xml":
        return parse_einvoice_xml(file_path)
    elif ext == ".pdf":
        return parse_einvoice_pdf(file_path)
    else:
        raise ValueError(f"Định dạng file không hỗ trợ: {ext}")


def main():
    current_dir = Path(__file__).resolve().parent
    invoice_dir = current_dir / "HoaDonThue"
    if not invoice_dir.exists():
        print(f"Lỗi: Không tìm thấy thư mục {invoice_dir}")
        return


    files: List[Path] = []
    files.extend(invoice_dir.glob("*.xml"))
    files.extend(invoice_dir.glob("*.pdf"))

    print("=" * 105)
    print(f"BATCH INGESTION TEST - XỬ LÝ {len(files)} FILE HÓA ĐƠN")
    print(f"Thư mục nguồn: {invoice_dir.resolve()}")
    print("=" * 105)

    results: List[InvoiceRecord] = []
    output_dir = current_dir / "parsed_results"
    output_dir.mkdir(exist_ok=True)

    header = f"{'STT':<4} | {'Tên File':<20} | {'Định dạng':<9} | {'Ký hiệu - Số':<16} | {'Ngày lập':<10} | {'Bên Bán':<22} | {'Tổng tiền (VND)':<15}"
    print(header)
    print("-" * 105)

    for idx, f in enumerate(files, 1):
        try:
            record = parse_any_invoice(f)
            results.append(record)

            ext_label = f.suffix.upper()[1:]
            series_no = f"{record.invoice_series} - {record.invoice_number}"
            date_str = record.issue_date.strftime("%d/%m/%Y")
            seller_short = record.seller.name[:20] if record.seller.name else "N/A"
            amt_str = f"{record.total_amount:,.0f}"

            print(f"{idx:<4} | {f.name[:18]:<20} | {ext_label:<9} | {series_no:<16} | {date_str:<10} | {seller_short:<22} | {amt_str:<15}")


            out_file = output_dir / f"{f.stem}_parsed.json"
            with open(out_file, "w", encoding="utf-8") as jf:
                json.dump(record.model_dump(mode="json"), jf, ensure_ascii=False, indent=2)

        except Exception as e:
            print(f"{idx:<4} | {f.name[:18]:<20} | LỖI: {e}")

    print("=" * 105)
    print(f"\n[INFO] Đã xử lý thành công: {len(results)}/{len(files)} hóa đơn")
    print(f"[INFO] Kết quả JSON được lưu tại: {output_dir.resolve()}")

    print("\n[DANH SÁCH CHI TIẾT]")
    for idx, r in enumerate(results, 1):
        print(f"\n[{idx}] {r.invoice_name} - Số: {record_id(r)}")
        print(f"  - Bên Bán   : {r.seller.name} (MST: {r.seller.tax_id})")
        print(f"  - Bên Mua   : {r.buyer.buyer_legal_name or r.buyer.name} - Địa chỉ: {r.buyer.address}")
        print(f"  - Tiền hàng : {r.total_before_tax:,.0f} VND | Thuế: {r.total_tax:,.0f} VND | Tổng: {r.total_amount:,.0f} VND")
        if r.tax_authority_code:
            print(f"  - Mã CQT    : [CO MA] {r.tax_authority_code}")
        else:
            print(f"  - Mã CQT    : [KHONG MA] Theo quy định đối với ngành điện lực")
        print(f"  - Dấu hiệu chữ ký: {'Có; chưa xác minh' if r.signatures.has_seller_signature else 'Không có'} (Thời gian khai báo: {r.signatures.seller_signing_time})")


def record_id(r: InvoiceRecord) -> str:
    return f"{r.invoice_series} #{r.invoice_number}"


if __name__ == "__main__":
    main()
