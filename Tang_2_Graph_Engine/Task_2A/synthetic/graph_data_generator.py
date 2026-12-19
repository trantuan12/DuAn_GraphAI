"""Generate reproducible synthetic graph data for Tasks 2A and 2B."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from faker import Faker

try:
    from Tang_2_Graph_Engine.Task_2A.synthetic.v3_enrichment import build_v3_datasets
except ModuleNotFoundError:  # Supports direct execution from this directory.
    from v3_enrichment import build_v3_datasets


fake = Faker("vi_VN")
Faker.seed(42)
random.seed(42)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
)
logger = logging.getLogger("SyntheticGenerator")







VIETNAM_BANKS = [
    "Ngân hàng TMCP Ngoại thương Việt Nam (Vietcombank)",
    "Ngân hàng TMCP Công thương Việt Nam (Vietinbank)",
    "Ngân hàng TMCP Đầu tư và Phát triển Việt Nam (BIDV)",
    "Ngân hàng TMCP Á Châu (ACB)",
    "Ngân hàng TMCP Sài Gòn Thương Tín (Sacombank)",
    "Ngân hàng TMCP Kỹ thương Việt Nam (Techcombank)",
    "Ngân hàng TMCP Việt Nam Thịnh Vượng (VPBank)",
    "Ngân hàng TMCP Quân đội (MB Bank)",
    "Ngân hàng TMCP Tiên Phong (TPBank)",
    "Ngân hàng TMCP Hàng Hải Việt Nam (MSB)",
    "Ngân hàng TMCP Phát triển TP.HCM (HDBank)",
    "Ngân hàng TMCP Quốc tế (VIB)",
]


INDUSTRIES = [
    ("4711", "Bán lẻ lương thực, thực phẩm"),
    ("4510", "Bán buôn ô tô và xe có động cơ khác"),
    ("4663", "Bán buôn vật liệu xây dựng"),
    ("6202", "Tư vấn máy tính, quản trị hệ thống"),
    ("6201", "Lập trình, phát triển phần mềm"),
    ("4649", "Bán buôn đồ dùng gia đình khác"),
    ("4652", "Bán buôn thiết bị điện tử, viễn thông"),
    ("4530", "Bán phụ tùng, linh kiện ô tô"),
    ("4661", "Bán buôn nhiên liệu rắn, lỏng"),
    ("7010", "Quản lý doanh nghiệp, tư vấn quản lý"),
    ("4620", "Bán buôn nông, lâm sản"),
    ("4100", "Xây dựng nhà các loại"),
    ("5610", "Nhà hàng, dịch vụ ăn uống"),
    ("8559", "Giáo dục, đào tạo khác"),
    ("6910", "Hoạt động pháp luật"),
]


PRODUCT_CATALOG = {
    "4711": [
        ("Gạo tẻ thơm ST25", "Kg", 22000, 38000),
        ("Dầu ăn Neptune 5L", "Thùng", 195000, 220000),
        ("Nước mắm Phú Quốc 500ml", "Chai", 35000, 55000),
        ("Sữa Vinamilk 1L", "Hộp", 28000, 35000),
    ],
    "4663": [
        ("Xi măng Hà Tiên PCB40", "Tấn", 1800000, 2200000),
        ("Thép cuộn Hòa Phát D10", "Tấn", 14500000, 16000000),
        ("Gạch men Viglacera 600x600", "m²", 165000, 195000),
        ("Cát vàng xây dựng", "m³", 320000, 450000),
    ],
    "6202": [
        ("Dịch vụ triển khai ERP", "Gói", 150000000, 500000000),
        ("Bảo trì hệ thống CNTT tháng", "Tháng", 15000000, 45000000),
        ("Tư vấn chuyển đổi số", "Dự án", 80000000, 200000000),
    ],
    "6201": [
        ("Phát triển ứng dụng mobile", "Dự án", 200000000, 800000000),
        ("Xây dựng website thương mại", "Dự án", 50000000, 150000000),
        ("Phí bản quyền phần mềm", "Năm", 20000000, 100000000),
    ],
    "4652": [
        ("Laptop Dell Latitude 5540", "Cái", 22000000, 28000000),
        ("Máy in HP LaserJet Pro", "Cái", 8500000, 12000000),
        ("Switch Cisco 24 port", "Cái", 15000000, 25000000),
        ("Máy chủ Dell PowerEdge R750", "Cái", 85000000, 150000000),
    ],
    "4661": [
        ("Xăng RON 95-V", "Lít", 22500, 25800),
        ("Dầu Diesel 0.05S", "Lít", 19500, 22000),
        ("Dầu FO", "Tấn", 12000000, 15000000),
    ],
    "default": [
        ("Dịch vụ tư vấn chuyên môn", "Gói", 5000000, 50000000),
        ("Thiết bị văn phòng", "Bộ", 2000000, 15000000),
        ("Vật tư tiêu hao", "Lô", 1000000, 8000000),
    ],
}


SHELL_ADDRESSES = [
    "Tầng 3, Tòa nhà ABC, 123 Nguyễn Trãi, Thanh Xuân, Hà Nội",
    "Phòng 501, Lô A, KĐT Cầu Giấy, Hà Nội",
    "Tầng 12, Tòa Lim Tower, 9 Đào Duy Anh, Đống Đa, Hà Nội",
    "Số 88 Đường 3/2, Phường 12, Quận 10, TP.HCM",
    "Tầng 7, Tòa nhà Gemek Tower, Lê Trọng Tấn, Hà Đông, Hà Nội",
]


TAX_RATES = ["0%", "5%", "8%", "10%", "KCT"]
TAX_RATE_VALUES = {"0%": 0.0, "5%": 0.05, "8%": 0.08, "10%": 0.10, "KCT": 0.0}


PAYMENT_METHODS = ["CK", "TM", "TM/CK"]


DATE_START = date(2025, 1, 1)
DATE_END = date(2026, 9, 30)
DATASET_SCHEMA_VERSION = "2.1"






def generate_tax_id() -> str:
    """Sinh định danh giả lập theo định dạng MST Việt Nam (10 số hoặc 10 số-XXX)."""

    province_code = random.choice(["01", "02", "03", "04", "05", "09", "10", "14",
                                    "20", "25", "27", "30", "31", "33", "36", "38",
                                    "40", "42", "44", "46", "48", "51", "52", "54",
                                    "56", "58", "60", "62", "64", "66", "68", "70",
                                    "72", "74", "75", "77", "79", "80", "82", "83",
                                    "86", "87", "89", "91", "92", "93", "94", "95",
                                    "96"])
    suffix = "".join([str(random.randint(0, 9)) for _ in range(8)])
    mst = province_code + suffix


    if random.random() < 0.3:
        branch = f"-{random.randint(1, 99):03d}"
        mst += branch

    return mst


def generate_bank_account_number() -> str:
    """Sinh số tài khoản ngân hàng giả lập (10-15 chữ số)."""
    length = random.randint(10, 15)
    return "".join([str(random.randint(0, 9)) for _ in range(length)])


def generate_invoice_series(year: int | str = 2026) -> str:
    """Sinh ký hiệu hóa đơn giả lập theo chuẩn (1 ký tự + K/C + 2 năm + 3 chữ)."""
    prefix = random.choice(["1", "2"])
    inv_type = random.choice(["C", "K"])
    year_suffix = str(year)[-2:].zfill(2)
    suffix = "".join([chr(random.randint(65, 90)) for _ in range(3)])
    return f"{prefix}{inv_type}{year_suffix}{suffix}"


def generate_invoice_number() -> str:
    """Sinh số hóa đơn giả lập."""
    return str(random.randint(1, 999999))


def build_invoice_key(seller_tax_id: str, invoice_series: str, invoice_number: str) -> str:
    """Tạo khóa ổn định vì số hóa đơn chỉ duy nhất trong phạm vi bên bán."""
    parts = (seller_tax_id.strip(), invoice_series.strip(), invoice_number.strip())
    if not all(parts):
        raise ValueError("seller_tax_id, invoice_series và invoice_number không được để trống")
    return "|".join(parts)


def random_date(start: date = DATE_START, end: date = DATE_END) -> date:
    """Sinh ngày ngẫu nhiên trong khoảng."""
    delta = (end - start).days
    return start + timedelta(days=random.randint(0, delta))


def person_uid(name: str, address: str) -> str:
    """Sinh UID cho Person từ tên + địa chỉ."""
    raw = f"{name}||{address}".lower().strip()
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]






class SyntheticGraphGenerator:
    """
    Bộ sinh dữ liệu giả lập mạng lưới giao dịch doanh nghiệp.
    Tạo Companies, Persons, Invoices và các Relationships kèm
        nhãn ground truth cho các kịch bản cài cắm của cột mốc 2A/2B.
    """

    def __init__(
        self,
        num_companies: int = 500,
        num_persons: int = 50,
        num_normal_invoices: int = 3000,
        seed: int = 42,
    ):
        self.num_companies = num_companies
        self.num_persons = num_persons
        self.num_normal_invoices = num_normal_invoices
        self.seed = seed

        if num_companies < 60:
            raise ValueError("num_companies phải >= 60 để cài đủ 4 kịch bản gian lận")
        if num_persons < 1:
            raise ValueError("num_persons phải >= 1")
        if num_normal_invoices < 0:
            raise ValueError("num_normal_invoices không được âm")


        self.companies: List[Dict[str, Any]] = []
        self.persons: List[Dict[str, Any]] = []
        self.bank_accounts: List[Dict[str, Any]] = []
        self.invoices: List[Dict[str, Any]] = []
        self.invoice_items: List[Dict[str, Any]] = []
        self.purchase_orders: List[Dict[str, Any]] = []
        self.goods_receipts: List[Dict[str, Any]] = []
        self.blacklist_entries: List[Dict[str, Any]] = []


        self.rel_issued: List[Dict[str, str]] = []
        self.rel_received: List[Dict[str, Any]] = []
        self.rel_uses_bank: List[Dict[str, str]] = []


        self.fraud_labels: List[Dict[str, Any]] = []


        self._used_tax_ids: Set[str] = set()
        self._used_account_numbers: Set[str] = set()
        self._used_invoice_keys: Set[str] = set()
        self._used_po_numbers: Set[str] = set()
        self._used_receipt_numbers: Set[str] = set()
        self._used_person_uids: Set[str] = set()
        self._company_bank_map: Dict[str, List[str]] = {}
        self._company_by_tax_id: Dict[str, Dict[str, Any]] = {}


        random.seed(seed)
        Faker.seed(seed)

        logger.info(f"SyntheticGenerator khởi tạo: {num_companies} DN, "
                     f"{num_persons} cá nhân, {num_normal_invoices} HĐ thường")




    def _generate_companies(self) -> None:
        """Sinh danh sách doanh nghiệp giả lập."""
        logger.info(f"🏢 Đang sinh {self.num_companies} doanh nghiệp...")

        for i in range(self.num_companies):
            tax_id = generate_tax_id()
            while tax_id in self._used_tax_ids:
                tax_id = generate_tax_id()
            self._used_tax_ids.add(tax_id)

            industry_code, industry_name = random.choice(INDUSTRIES)


            company_type = random.choice([
                "CÔNG TY TNHH", "CÔNG TY CỔ PHẦN",
                "CÔNG TY TNHH MTV", "DOANH NGHIỆP TƯ NHÂN"
            ])
            company_name = f"{company_type} {fake.company()}"


            charter_capital = random.choice([
                50_000_000, 100_000_000, 500_000_000,
                1_000_000_000, 2_000_000_000, 5_000_000_000,
                10_000_000_000, 50_000_000_000, 100_000_000_000,
            ])


            reg_date = random_date(date(2010, 1, 1), date(2025, 12, 31))

            company = {
                "tax_id": tax_id,
                "name": company_name.upper(),
                "address": fake.address(),
                "phone": fake.phone_number(),
                "email": fake.company_email(),
                "director_name": fake.name(),
                "charter_capital": charter_capital,
                "registration_date": reg_date.isoformat(),
                "industry_code": industry_code,
                "industry_name": industry_name,
                "is_active": True,
                "risk_label": "NORMAL",
            }
            self.companies.append(company)
            self._company_by_tax_id[tax_id] = company


            num_accounts = random.randint(1, 3)
            company_accounts = []
            for _ in range(num_accounts):
                acct_num = generate_bank_account_number()
                while acct_num in self._used_account_numbers:
                    acct_num = generate_bank_account_number()
                self._used_account_numbers.add(acct_num)

                bank_name = random.choice(VIETNAM_BANKS)
                self.bank_accounts.append({
                    "account_number": acct_num,
                    "bank_name": bank_name,
                })
                self.rel_uses_bank.append({
                    "tax_id": tax_id,
                    "account_number": acct_num,
                })
                company_accounts.append(acct_num)

            self._company_bank_map[tax_id] = company_accounts

        logger.info(f"  ✅ Đã sinh {len(self.companies)} doanh nghiệp, "
                     f"{len(self.bank_accounts)} tài khoản NH")




    def _generate_persons(self) -> None:
        """Sinh danh sách cá nhân mua hàng lẻ."""
        logger.info(f"👤 Đang sinh {self.num_persons} cá nhân...")

        for _ in range(self.num_persons):
            name = fake.name()
            address = fake.address()
            uid = person_uid(name, address)
            while uid in self._used_person_uids:
                address = fake.address()
                uid = person_uid(name, address)
            self._used_person_uids.add(uid)
            self.persons.append({
                "uid": uid,
                "name": name,
                "address": address,
                "phone": fake.phone_number(),
            })

        logger.info(f"  ✅ Đã sinh {len(self.persons)} cá nhân")




    def _create_invoice(
        self,
        seller_tax_id: str,
        buyer_tax_id: Optional[str],
        buyer_uid: Optional[str],
        issue_dt: date,
        risk_label: str = "NORMAL",
        fraud_scenario: Optional[str] = None,
        override_total: Optional[float] = None,
        industry_code: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Tạo 1 hóa đơn hoàn chỉnh kèm danh mục hàng hóa."""
        party_tax_ids = [seller_tax_id] + ([buyer_tax_id] if buyer_tax_id else [])
        registration_dates = [
            date.fromisoformat(self._company_by_tax_id[tax_id]["registration_date"])
            for tax_id in party_tax_ids
            if tax_id in self._company_by_tax_id
        ]
        if registration_dates:
            issue_dt = max(issue_dt, *registration_dates)

        inv_series = generate_invoice_series(issue_dt.year)
        inv_number = generate_invoice_number()
        invoice_key = build_invoice_key(seller_tax_id, inv_series, inv_number)
        while invoice_key in self._used_invoice_keys:
            inv_number = generate_invoice_number()
            invoice_key = build_invoice_key(seller_tax_id, inv_series, inv_number)
        self._used_invoice_keys.add(invoice_key)


        catalog = PRODUCT_CATALOG.get(industry_code or "", PRODUCT_CATALOG["default"])
        num_items = random.randint(1, min(5, len(catalog)))
        selected_products = random.sample(catalog, num_items)

        items = []
        total_before_tax = 0.0
        total_tax = 0.0
        tax_rate_str = random.choice(["8%", "10%"])
        tax_rate_val = TAX_RATE_VALUES[tax_rate_str]

        for idx, (prod_name, unit, price_min, price_max) in enumerate(selected_products, 1):
            quantity = round(random.uniform(1, 100), 1)
            unit_price = round(random.uniform(price_min, price_max), 0)
            line_total = round(quantity * unit_price, 0)
            line_tax = round(line_total * tax_rate_val, 0)

            item_key = f"{invoice_key}_L{idx}"
            items.append({
                "item_key": item_key,
                "invoice_key": invoice_key,
                "line_number": idx,
                "item_name": prod_name,
                "item_code": None,
                "unit": unit,
                "quantity": quantity,
                "unit_price": unit_price,
                "total_amount": line_total,
                "tax_rate": tax_rate_str,
            })
            total_before_tax += line_total
            total_tax += line_tax

        if override_total is not None:

            scale = override_total / max(total_before_tax, 1)
            total_before_tax = override_total
            total_tax = round(total_before_tax * tax_rate_val, 0)
            for it in items:
                it["total_amount"] = round(it["total_amount"] * scale, 0)
                it["unit_price"] = round(it["total_amount"] / max(it["quantity"], 1), 2)


            rounding_delta = total_before_tax - sum(it["total_amount"] for it in items)
            items[-1]["total_amount"] += rounding_delta
            items[-1]["unit_price"] = round(
                items[-1]["total_amount"] / max(items[-1]["quantity"], 1), 2
            )

        total_amount = total_before_tax + total_tax


        has_cqt = random.random() < 0.85
        cqt_code = f"{random.getrandbits(136):034X}" if has_cqt else None

        invoice = {
            "invoice_key": invoice_key,
            "seller_tax_id": seller_tax_id,
            "invoice_series": inv_series,
            "invoice_number": inv_number,
            "invoice_name": "Hóa đơn giá trị gia tăng",
            "issue_date": issue_dt.isoformat(),
            "total_before_tax": total_before_tax,
            "total_tax": total_tax,
            "total_amount": total_amount,
            "payment_method": random.choice(PAYMENT_METHODS),
            "currency": "VND",
            "tax_authority_code": cqt_code,
            "has_tax_authority_code": has_cqt,
            "seller_signed": True,
            "tax_signed": has_cqt,
            "is_fully_certified": has_cqt,
            "risk_label": risk_label,
        }

        self.invoices.append(invoice)
        self.invoice_items.extend(items)


        self.rel_issued.append({
            "seller_tax_id": seller_tax_id,
            "invoice_key": invoice_key,
        })


        if buyer_tax_id:
            self.rel_received.append({
                "invoice_key": invoice_key,
                "buyer_tax_id": buyer_tax_id,
                "buyer_uid": None,
                "buyer_type": "Company",
            })
        elif buyer_uid:
            self.rel_received.append({
                "invoice_key": invoice_key,
                "buyer_tax_id": None,
                "buyer_uid": buyer_uid,
                "buyer_type": "Person",
            })

        return invoice

    def _generate_normal_invoices(self) -> None:
        """Sinh hóa đơn giao dịch hợp lệ giữa các doanh nghiệp."""
        logger.info(f"📄 Đang sinh {self.num_normal_invoices} hóa đơn hợp lệ...")

        for _ in range(self.num_normal_invoices):
            seller = random.choice(self.companies)

            if random.random() < 0.85:
                buyer = random.choice(self.companies)
                while buyer["tax_id"] == seller["tax_id"]:
                    buyer = random.choice(self.companies)
                buyer_tax_id = buyer["tax_id"]
                buyer_uid = None
            else:
                person = random.choice(self.persons)
                buyer_tax_id = None
                buyer_uid = person["uid"]

            self._create_invoice(
                seller_tax_id=seller["tax_id"],
                buyer_tax_id=buyer_tax_id,
                buyer_uid=buyer_uid,
                issue_dt=random_date(),
                industry_code=seller.get("industry_code"),
            )

        logger.info(f"  ✅ Đã sinh {self.num_normal_invoices} hóa đơn hợp lệ")








    def _inject_circular_invoicing(self, num_rings: int = 4) -> None:
        """
        Cài cắm vòng tròn mua bán hóa đơn xoay vòng A→B→C→A.
        Mỗi vòng gồm 3-6 công ty lần lượt xuất hóa đơn cho nhau
        tạo thành chu trình khép kín nhằm hợp thức hóa chi phí ảo.
        """
        logger.info(f"🔄 Cài cắm {num_rings} vòng tròn hóa đơn xoay vòng (Circular Invoicing)...")

        for ring_id in range(1, num_rings + 1):
            ring_size = random.randint(3, 6)
            available = [c for c in self.companies if c["risk_label"] == "NORMAL"]
            if len(available) < ring_size:
                raise ValueError("Không đủ doanh nghiệp NORMAL để tạo vòng tròn độc lập")
            ring_companies = random.sample(available, ring_size)


            ring_tax_ids = []
            for c in ring_companies:
                c["risk_label"] = "CIRCULAR_INVOICING"
                ring_tax_ids.append(c["tax_id"])


            ring_invoices = []
            base_amount = random.uniform(500_000_000, 5_000_000_000)
            for i in range(ring_size):
                seller = ring_companies[i]
                buyer = ring_companies[(i + 1) % ring_size]


                num_invoices_per_edge = random.randint(2, 5)
                for _ in range(num_invoices_per_edge):
                    inv = self._create_invoice(
                        seller_tax_id=seller["tax_id"],
                        buyer_tax_id=buyer["tax_id"],
                        buyer_uid=None,
                        issue_dt=random_date(),
                        risk_label="CIRCULAR_INVOICING",
                        fraud_scenario=f"RING_{ring_id}",
                        override_total=round(base_amount * random.uniform(0.8, 1.2), 0),
                        industry_code=seller.get("industry_code"),
                    )
                    ring_invoices.append(inv["invoice_key"])

            self.fraud_labels.append({
                "fraud_type": "CIRCULAR_INVOICING",
                "ring_id": ring_id,
                "ring_size": ring_size,
                "companies": ring_tax_ids,
                "invoices": ring_invoices,
                "description": f"Chu trình xoay vòng {ring_size} công ty: "
                               + " → ".join(ring_tax_ids) + f" → {ring_tax_ids[0]}",
            })

        logger.info(f"  ✅ Đã cài cắm {num_rings} vòng tròn gian lận")




    def _inject_shared_bank_collusion(self, num_pairs: int = 7) -> None:
        """
        Cài cắm kịch bản thông đồng qua tài khoản ngân hàng:
        2 công ty KHÔNG liên quan nhưng dùng chung 1 số tài khoản ngân hàng.
        Đây là dấu hiệu mạnh của quan hệ sở hữu ẩn hoặc thông đồng.
        """
        logger.info(f"🏦 Cài cắm {num_pairs} cặp DN dùng chung STK (Shared Bank Collusion)...")

        available = [c for c in self.companies if c["risk_label"] == "NORMAL"]
        if len(available) < num_pairs * 2:
            logger.warning("Không đủ DN để cài cắm shared bank collusion")
            return

        selected = random.sample(available, num_pairs * 2)

        for i in range(0, len(selected), 2):
            company_a = selected[i]
            company_b = selected[i + 1]
            pair_id = i // 2 + 1


            if self._company_bank_map.get(company_a["tax_id"]):
                shared_account = self._company_bank_map[company_a["tax_id"]][0]
            else:
                shared_account = generate_bank_account_number()
                self.bank_accounts.append({
                    "account_number": shared_account,
                    "bank_name": random.choice(VIETNAM_BANKS),
                })


            self.rel_uses_bank.append({
                "tax_id": company_b["tax_id"],
                "account_number": shared_account,
            })

            company_a["risk_label"] = "SHARED_BANK_COLLUSION"
            company_b["risk_label"] = "SHARED_BANK_COLLUSION"


            pair_invoices = []
            for _ in range(random.randint(3, 8)):
                if random.random() < 0.5:
                    inv = self._create_invoice(
                        seller_tax_id=company_a["tax_id"],
                        buyer_tax_id=company_b["tax_id"],
                        buyer_uid=None,
                        issue_dt=random_date(),
                        risk_label="SHARED_BANK_COLLUSION",
                    )
                else:
                    inv = self._create_invoice(
                        seller_tax_id=company_b["tax_id"],
                        buyer_tax_id=company_a["tax_id"],
                        buyer_uid=None,
                        issue_dt=random_date(),
                        risk_label="SHARED_BANK_COLLUSION",
                    )
                pair_invoices.append(inv["invoice_key"])

            self.fraud_labels.append({
                "fraud_type": "SHARED_BANK_COLLUSION",
                "pair_id": pair_id,
                "companies": [company_a["tax_id"], company_b["tax_id"]],
                "shared_account": shared_account,
                "invoices": pair_invoices,
                "description": f"Cặp DN dùng chung STK {shared_account}: "
                               f"{company_a['tax_id']} & {company_b['tax_id']}",
            })

        logger.info(f"  ✅ Đã cài cắm {num_pairs} cặp thông đồng STK")




    def _inject_split_invoicing(self, num_cases: int = 12) -> None:
        """
        Cài cắm kịch bản chia nhỏ hóa đơn (Smurfing):
        1 công ty xuất nhiều hóa đơn cho cùng 1 đối tác trong cùng 1 ngày
        hoặc khoảng thời gian rất ngắn (2-3 ngày), mỗi hóa đơn dưới 20 triệu VNĐ.
        """
        logger.info(f"✂️  Cài cắm {num_cases} ca chia nhỏ hóa đơn (Split Invoicing / Smurfing)...")

        THRESHOLD = 20_000_000

        available = [c for c in self.companies if c["risk_label"] == "NORMAL"]
        if len(available) < num_cases * 2:
            logger.warning("Không đủ DN để cài cắm split invoicing")
            return

        selected = random.sample(available, num_cases * 2)

        for i in range(0, len(selected), 2):
            seller = selected[i]
            buyer = selected[i + 1]
            case_id = i // 2 + 1


            true_total = random.uniform(50_000_000, 200_000_000)


            num_splits = max(3, math.ceil(true_total / (THRESHOLD * 0.7)))
            weights = [random.uniform(0.85, 1.15) for _ in range(num_splits)]
            weight_sum = sum(weights)
            split_amounts = [round(true_total * weight / weight_sum, 0) for weight in weights]
            split_amounts[-1] += round(true_total - sum(split_amounts), 0)
            if max(split_amounts) >= THRESHOLD:
                raise ValueError("Không thể tạo các khoản chia nhỏ dưới ngưỡng")


            base_date = random_date()
            split_invoices = []

            for j, split_amount in enumerate(split_amounts):
                inv_date = base_date + timedelta(days=random.randint(0, 3))
                inv = self._create_invoice(
                    seller_tax_id=seller["tax_id"],
                    buyer_tax_id=buyer["tax_id"],
                    buyer_uid=None,
                    issue_dt=inv_date,
                    risk_label="SPLIT_INVOICING",
                    fraud_scenario=f"SPLIT_{case_id}",
                    override_total=split_amount,
                    industry_code=seller.get("industry_code"),
                )
                split_invoices.append(inv["invoice_key"])

            seller["risk_label"] = "SPLIT_INVOICING"
            buyer["risk_label"] = "SPLIT_INVOICING"

            self.fraud_labels.append({
                "fraud_type": "SPLIT_INVOICING",
                "case_id": case_id,
                "seller_tax_id": seller["tax_id"],
                "buyer_tax_id": buyer["tax_id"],
                "companies": [seller["tax_id"], buyer["tax_id"]],
                "true_total": true_total,
                "num_splits": num_splits,
                "threshold": THRESHOLD,
                "invoices": split_invoices,
                "date_range": f"{base_date.isoformat()} ~ {(base_date + timedelta(days=3)).isoformat()}",
                "description": f"Chia nhỏ {true_total:,.0f} VNĐ thành {num_splits} HĐ dưới 20 triệu: "
                               f"{seller['tax_id']} → {buyer['tax_id']}",
            })

        logger.info(f"  ✅ Đã cài cắm {num_cases} ca chia nhỏ hóa đơn")




    def _inject_shell_companies(self, num_clusters: int = 5) -> None:
        """
        Cài cắm cụm công ty ma (Shell Companies):
        Nhiều công ty đăng ký cùng 1 địa chỉ trụ sở + cùng 1 người đại diện pháp luật,
        vốn điều lệ rất thấp (≤ 100 triệu), mới thành lập < 1 năm.
        """
        logger.info(f"🏚️  Cài cắm {num_clusters} cụm công ty ma (Shell Companies)...")

        for cluster_id in range(1, num_clusters + 1):

            cluster_size = random.randint(4, 8)

            shared_address = SHELL_ADDRESSES[(cluster_id - 1) % len(SHELL_ADDRESSES)]
            shared_director = fake.name()

            cluster_tax_ids = []
            for _ in range(cluster_size):
                tax_id = generate_tax_id()
                while tax_id in self._used_tax_ids:
                    tax_id = generate_tax_id()
                self._used_tax_ids.add(tax_id)

                company_name = f"CÔNG TY TNHH {fake.company()}".upper()
                reg_date = random_date(date(2025, 6, 1), date(2026, 6, 30))
                industry_code, industry_name = random.choice(INDUSTRIES)

                shell_company = {
                    "tax_id": tax_id,
                    "name": company_name,
                    "address": shared_address,
                    "phone": fake.phone_number(),
                    "email": fake.company_email(),
                    "director_name": shared_director,
                    "charter_capital": random.choice([50_000_000, 100_000_000]),
                    "registration_date": reg_date.isoformat(),
                    "industry_code": industry_code,
                    "industry_name": industry_name,
                    "is_active": True,
                    "risk_label": "SHELL_COMPANY",
                }
                self.companies.append(shell_company)
                self._company_by_tax_id[tax_id] = shell_company
                cluster_tax_ids.append(tax_id)


                acct_num = generate_bank_account_number()
                while acct_num in self._used_account_numbers:
                    acct_num = generate_bank_account_number()
                self._used_account_numbers.add(acct_num)
                self.bank_accounts.append({
                    "account_number": acct_num,
                    "bank_name": random.choice(VIETNAM_BANKS),
                })
                self.rel_uses_bank.append({
                    "tax_id": tax_id,
                    "account_number": acct_num,
                })
                self._company_bank_map[tax_id] = [acct_num]


            shell_invoices = []
            for i in range(cluster_size):

                for j in range(cluster_size):
                    if i != j and random.random() < 0.4:
                        inv = self._create_invoice(
                            seller_tax_id=cluster_tax_ids[i],
                            buyer_tax_id=cluster_tax_ids[j],
                            buyer_uid=None,
                            issue_dt=random_date(date(2025, 7, 1), date(2026, 9, 30)),
                            risk_label="SHELL_COMPANY",
                            fraud_scenario=f"SHELL_CLUSTER_{cluster_id}",
                            override_total=round(random.uniform(100_000_000, 2_000_000_000), 0),
                        )
                        shell_invoices.append(inv["invoice_key"])


                legit_buyer = random.choice([c for c in self.companies if c["risk_label"] == "NORMAL"][:50])
                for _ in range(random.randint(1, 3)):
                    inv = self._create_invoice(
                        seller_tax_id=cluster_tax_ids[i],
                        buyer_tax_id=legit_buyer["tax_id"],
                        buyer_uid=None,
                        issue_dt=random_date(date(2025, 7, 1), date(2026, 9, 30)),
                        risk_label="SHELL_COMPANY",
                        fraud_scenario=f"SHELL_CLUSTER_{cluster_id}",
                        override_total=round(random.uniform(50_000_000, 500_000_000), 0),
                    )
                    shell_invoices.append(inv["invoice_key"])

            self.fraud_labels.append({
                "fraud_type": "SHELL_COMPANY",
                "cluster_id": cluster_id,
                "cluster_size": cluster_size,
                "shared_address": shared_address,
                "shared_director": shared_director,
                "companies": cluster_tax_ids,
                "invoices": shell_invoices,
                "description": f"Cụm {cluster_size} công ty ma chung địa chỉ '{shared_address[:40]}...' "
                               f"và giám đốc '{shared_director}'",
            })

        logger.info(f"  ✅ Đã cài cắm {num_clusters} cụm công ty ma")




    def _inject_duplicate_invoices(self, num_cases: int = 6) -> None:
        """Tạo các hóa đơn khác khóa kỹ thuật nhưng trùng nội dung nghiệp vụ."""
        logger.info(f"🧾 Cài cắm {num_cases} ca hóa đơn trùng nghiệp vụ...")
        buyer_by_invoice = {
            rel["invoice_key"]: rel.get("buyer_tax_id")
            for rel in self.rel_received
            if rel.get("buyer_type") == "Company"
        }
        candidates = [
            invoice for invoice in self.invoices
            if invoice.get("risk_label") == "NORMAL"
            and buyer_by_invoice.get(invoice["invoice_key"])
        ]
        if len(candidates) < num_cases:
            raise ValueError("Không đủ hóa đơn B2B bình thường để tạo duplicate")

        for case_id, original in enumerate(random.sample(candidates, num_cases), 1):
            original_key = original["invoice_key"]
            series = generate_invoice_series(date.fromisoformat(original["issue_date"]).year)
            number = generate_invoice_number()
            duplicate_key = build_invoice_key(original["seller_tax_id"], series, number)
            while duplicate_key in self._used_invoice_keys:
                number = generate_invoice_number()
                duplicate_key = build_invoice_key(original["seller_tax_id"], series, number)
            self._used_invoice_keys.add(duplicate_key)

            duplicate = dict(original)
            duplicate.update({
                "invoice_key": duplicate_key,
                "invoice_series": series,
                "invoice_number": number,
                "risk_label": "DUPLICATE_INVOICE",
            })
            self.invoices.append(duplicate)

            original_items = [
                item for item in self.invoice_items if item["invoice_key"] == original_key
            ]
            for index, original_item in enumerate(original_items, 1):
                item = dict(original_item)
                item.update({
                    "invoice_key": duplicate_key,
                    "item_key": f"{duplicate_key}_L{index}",
                    "line_number": index,
                })
                self.invoice_items.append(item)

            buyer_tax_id = buyer_by_invoice[original_key]
            self.rel_issued.append({
                "seller_tax_id": original["seller_tax_id"],
                "invoice_key": duplicate_key,
            })
            self.rel_received.append({
                "invoice_key": duplicate_key,
                "buyer_tax_id": buyer_tax_id,
                "buyer_uid": None,
                "buyer_type": "Company",
            })
            self.fraud_labels.append({
                "fraud_type": "DUPLICATE_INVOICE",
                "case_id": case_id,
                "companies": [original["seller_tax_id"], buyer_tax_id],
                "invoices": [original_key, duplicate_key],
                "description": "Hai hóa đơn khác số nhưng trùng bên bán, bên mua, ngày và nội dung",
            })
        logger.info(f"  ✅ Đã cài cắm {num_cases} ca hóa đơn trùng")




    def _inject_blacklisted_companies(self, num_companies: int = 6) -> None:
        """Tạo snapshot danh sách cảnh báo có nguồn/ngày hiệu lực để test offline."""
        logger.info(f"🚫 Cài cắm {num_companies} doanh nghiệp trong blacklist giả lập...")
        invoice_keys_by_company: Dict[str, List[str]] = {}
        for rel in self.rel_issued:
            invoice_keys_by_company.setdefault(rel["seller_tax_id"], []).append(rel["invoice_key"])
        for rel in self.rel_received:
            if rel.get("buyer_type") == "Company" and rel.get("buyer_tax_id"):
                invoice_keys_by_company.setdefault(rel["buyer_tax_id"], []).append(rel["invoice_key"])

        candidates = [
            company for company in self.companies
            if company.get("risk_label") == "NORMAL"
            and invoice_keys_by_company.get(company["tax_id"])
        ]
        if len(candidates) < num_companies:
            raise ValueError("Không đủ doanh nghiệp có giao dịch để tạo blacklist")

        reasons = [
            "Ngừng hoạt động nhưng chưa hoàn tất thủ tục đóng mã số thuế",
            "Không hoạt động tại địa chỉ đã đăng ký",
            "Có dấu hiệu rủi ro cao về hóa đơn",
        ]
        for case_id, company in enumerate(random.sample(candidates, num_companies), 1):
            tax_id = company["tax_id"]
            entry_key = f"SYNTHETIC-GDT-{tax_id}"
            self.blacklist_entries.append({
                "entry_key": entry_key,
                "tax_id": tax_id,
                "status": "HIGH_RISK",
                "source": "SYNTHETIC_GDT_SNAPSHOT",
                "effective_date": "2026-09-30",
                "reason": reasons[(case_id - 1) % len(reasons)],
            })
            self.fraud_labels.append({
                "fraud_type": "BLACKLISTED_COMPANY",
                "case_id": case_id,
                "companies": [tax_id],
                "invoices": sorted(set(invoice_keys_by_company[tax_id])),
                "entry_key": entry_key,
                "description": f"Doanh nghiệp {tax_id} xuất hiện trong snapshot cảnh báo giả lập",
            })
        logger.info(f"  ✅ Đã tạo {num_companies} blacklist entries có provenance")




    def _inject_three_way_matching(
        self,
        num_normal: int = 30,
        num_amount_mismatch: int = 6,
        num_missing_receipt: int = 4,
    ) -> None:
        """Tạo PO/GRN tham chiếu hóa đơn để kiểm tra đối soát ba bên."""
        logger.info("📦 Tạo dữ liệu Purchase Order / Goods Receipt cho 3-Way Matching...")
        buyer_by_invoice = {
            rel["invoice_key"]: rel.get("buyer_tax_id")
            for rel in self.rel_received
            if rel.get("buyer_type") == "Company"
        }
        candidates = [
            invoice for invoice in self.invoices
            if invoice.get("risk_label") == "NORMAL"
            and buyer_by_invoice.get(invoice["invoice_key"])
        ]
        required = num_normal + num_amount_mismatch + num_missing_receipt
        if len(candidates) < required:
            raise ValueError("Không đủ hóa đơn B2B để tạo dữ liệu 3-Way Matching")

        selected = random.sample(candidates, required)
        anomaly_number = 0
        for index, invoice in enumerate(selected, 1):
            po_number = f"PO-2B-{index:05d}"
            receipt_number = f"GRN-2B-{index:05d}"
            self._used_po_numbers.add(po_number)
            invoice_date = date.fromisoformat(invoice["issue_date"])
            buyer_tax_id = buyer_by_invoice[invoice["invoice_key"]]
            mismatch_type: Optional[str] = None
            po_amount = float(invoice["total_before_tax"])

            if index > num_normal and index <= num_normal + num_amount_mismatch:
                mismatch_type = "AMOUNT_MISMATCH"
                po_amount = round(po_amount * 0.70, 0)
            elif index > num_normal + num_amount_mismatch:
                mismatch_type = "MISSING_GOODS_RECEIPT"

            self.purchase_orders.append({
                "po_number": po_number,
                "seller_tax_id": invoice["seller_tax_id"],
                "buyer_tax_id": buyer_tax_id,
                "order_date": (invoice_date - timedelta(days=5)).isoformat(),
                "currency": invoice.get("currency", "VND"),
                "total_amount": po_amount,
                "invoice_key": invoice["invoice_key"],
            })

            if mismatch_type != "MISSING_GOODS_RECEIPT":
                self._used_receipt_numbers.add(receipt_number)
                self.goods_receipts.append({
                    "receipt_number": receipt_number,
                    "po_number": po_number,
                    "buyer_tax_id": buyer_tax_id,
                    "receipt_date": (invoice_date - timedelta(days=1)).isoformat(),
                    "accepted_amount": po_amount,
                })

            if mismatch_type:
                anomaly_number += 1
                self.fraud_labels.append({
                    "fraud_type": "THREE_WAY_MISMATCH",
                    "case_id": anomaly_number,
                    "mismatch_types": [mismatch_type],
                    "companies": [invoice["seller_tax_id"], buyer_tax_id],
                    "invoices": [invoice["invoice_key"]],
                    "po_number": po_number,
                    "receipt_number": (
                        None if mismatch_type == "MISSING_GOODS_RECEIPT" else receipt_number
                    ),
                    "description": f"Đối soát ba bên phát hiện {mismatch_type}",
                })
        logger.info(
            f"  ✅ Đã tạo {required} PO: {num_normal} hợp lệ, "
            f"{num_amount_mismatch + num_missing_receipt} bất thường"
        )





    def generate_all(self) -> Dict[str, int]:
        """
        Pipeline sinh toàn bộ dữ liệu: DN → Cá nhân → HĐ hợp lệ → Cài cắm gian lận.
        """
        if self.companies or self.invoices or self.fraud_labels:
            raise RuntimeError("generate_all() chỉ được gọi một lần trên mỗi generator")

        logger.info("=" * 70)
        logger.info("GRAPHAI SYNTHETIC GRAPH DATA GENERATOR")
        logger.info("=" * 70)


        self._generate_companies()
        self._generate_persons()
        self._generate_normal_invoices()


        self._inject_circular_invoicing(num_rings=4)
        self._inject_shared_bank_collusion(num_pairs=7)
        self._inject_split_invoicing(num_cases=12)
        self._inject_shell_companies(num_clusters=5)


        self._inject_duplicate_invoices(num_cases=6)
        self._inject_blacklisted_companies(num_companies=6)
        self._inject_three_way_matching(
            num_normal=30,
            num_amount_mismatch=6,
            num_missing_receipt=4,
        )

        stats = {
            "companies": len(self.companies),
            "persons": len(self.persons),
            "bank_accounts": len(self.bank_accounts),
            "invoices": len(self.invoices),
            "invoice_items": len(self.invoice_items),
            "purchase_orders": len(self.purchase_orders),
            "goods_receipts": len(self.goods_receipts),
            "blacklist_entries": len(self.blacklist_entries),
            "rel_issued": len(self.rel_issued),
            "rel_received": len(self.rel_received),
            "rel_uses_bank": len(self.rel_uses_bank),
            "fraud_scenarios": len(self.fraud_labels),
        }

        logger.info("=" * 70)
        logger.info("📊 THỐNG KÊ TỔNG HỢP DỮ LIỆU SYNTHETIC:")
        for key, val in stats.items():
            logger.info(f"  {key:>20s}: {val:>6,d}")
        logger.info("=" * 70)

        self.validate()
        return stats

    def validate(self) -> Dict[str, int]:
        """Kiểm tra toàn vẹn dataset và dừng ngay nếu phát hiện dữ liệu sai."""
        tax_ids = {c["tax_id"] for c in self.companies}
        person_uids = {p["uid"] for p in self.persons}
        account_numbers = {a["account_number"] for a in self.bank_accounts}
        invoice_keys = {inv["invoice_key"] for inv in self.invoices}
        item_keys = {item["item_key"] for item in self.invoice_items}
        po_numbers = {po["po_number"] for po in self.purchase_orders}
        receipt_numbers = {receipt["receipt_number"] for receipt in self.goods_receipts}
        blacklist_keys = {entry["entry_key"] for entry in self.blacklist_entries}

        uniqueness_checks = {
            "company tax_id": (len(tax_ids), len(self.companies)),
            "person uid": (len(person_uids), len(self.persons)),
            "bank account": (len(account_numbers), len(self.bank_accounts)),
            "invoice_key": (len(invoice_keys), len(self.invoices)),
            "item_key": (len(item_keys), len(self.invoice_items)),
            "po_number": (len(po_numbers), len(self.purchase_orders)),
            "receipt_number": (len(receipt_numbers), len(self.goods_receipts)),
            "blacklist entry": (len(blacklist_keys), len(self.blacklist_entries)),
        }
        for label, (unique_count, total_count) in uniqueness_checks.items():
            if unique_count != total_count:
                raise ValueError(f"Trùng {label}: {unique_count}/{total_count} duy nhất")

        issued_count: Dict[str, int] = {}
        received_count: Dict[str, int] = {}
        for rel in self.rel_issued:
            if rel["seller_tax_id"] not in tax_ids or rel["invoice_key"] not in invoice_keys:
                raise ValueError(f"Quan hệ ISSUED không hợp lệ: {rel}")
            issued_count[rel["invoice_key"]] = issued_count.get(rel["invoice_key"], 0) + 1
        for rel in self.rel_received:
            if rel["invoice_key"] not in invoice_keys:
                raise ValueError(f"RECEIVED_BY tham chiếu hóa đơn không tồn tại: {rel}")
            if rel["buyer_type"] == "Company" and rel["buyer_tax_id"] not in tax_ids:
                raise ValueError(f"RECEIVED_BY tham chiếu doanh nghiệp không tồn tại: {rel}")
            if rel["buyer_type"] == "Person" and rel["buyer_uid"] not in person_uids:
                raise ValueError(f"RECEIVED_BY tham chiếu cá nhân không tồn tại: {rel}")
            received_count[rel["invoice_key"]] = received_count.get(rel["invoice_key"], 0) + 1
        for rel in self.rel_uses_bank:
            if rel["tax_id"] not in tax_ids or rel["account_number"] not in account_numbers:
                raise ValueError(f"Quan hệ USES_BANK không hợp lệ: {rel}")

        if any(issued_count.get(key) != 1 for key in invoice_keys):
            raise ValueError("Mỗi hóa đơn phải có đúng một quan hệ ISSUED")
        if any(received_count.get(key) != 1 for key in invoice_keys):
            raise ValueError("Mỗi hóa đơn phải có đúng một quan hệ RECEIVED_BY")

        item_totals: Dict[str, float] = {}
        for item in self.invoice_items:
            if item["invoice_key"] not in invoice_keys:
                raise ValueError(f"InvoiceItem mồ côi: {item['item_key']}")
            item_totals[item["invoice_key"]] = (
                item_totals.get(item["invoice_key"], 0.0) + item["total_amount"]
            )
        for invoice in self.invoices:
            if invoice["seller_tax_id"] not in tax_ids:
                raise ValueError(f"Hóa đơn thiếu bên bán hợp lệ: {invoice['invoice_key']}")
            expected_key = build_invoice_key(
                invoice["seller_tax_id"], invoice["invoice_series"], invoice["invoice_number"]
            )
            if invoice["invoice_key"] != expected_key:
                raise ValueError(f"Khóa hóa đơn sai hợp đồng: {invoice['invoice_key']}")
            seller_registration = date.fromisoformat(
                self._company_by_tax_id[invoice["seller_tax_id"]]["registration_date"]
            )
            if date.fromisoformat(invoice["issue_date"]) < seller_registration:
                raise ValueError(f"Hóa đơn có trước ngày thành lập bên bán: {invoice['invoice_key']}")
            if abs(item_totals.get(invoice["invoice_key"], 0) - invoice["total_before_tax"]) > 0.01:
                raise ValueError(f"Sai tổng tiền chi tiết: {invoice['invoice_key']}")
            expected_total = invoice["total_before_tax"] + invoice["total_tax"]
            if abs(expected_total - invoice["total_amount"]) > 0.01:
                raise ValueError(f"Sai tổng thanh toán: {invoice['invoice_key']}")
            has_code = bool(invoice["tax_authority_code"])
            if invoice["has_tax_authority_code"] != has_code:
                raise ValueError(f"Cờ mã CQT không nhất quán: {invoice['invoice_key']}")

        for po in self.purchase_orders:
            if po["invoice_key"] not in invoice_keys:
                raise ValueError(f"PO tham chiếu hóa đơn không tồn tại: {po['po_number']}")
            if po["seller_tax_id"] not in tax_ids or po["buyer_tax_id"] not in tax_ids:
                raise ValueError(f"PO tham chiếu doanh nghiệp không tồn tại: {po['po_number']}")
        for receipt in self.goods_receipts:
            if receipt["po_number"] not in po_numbers:
                raise ValueError(
                    f"GoodsReceipt tham chiếu PO không tồn tại: {receipt['receipt_number']}"
                )
        for entry in self.blacklist_entries:
            if entry["tax_id"] not in tax_ids:
                raise ValueError(f"Blacklist tham chiếu doanh nghiệp không tồn tại: {entry}")

        invoice_map = {invoice["invoice_key"]: invoice for invoice in self.invoices}
        company_map = {company["tax_id"]: company for company in self.companies}
        bank_links = {(rel["tax_id"], rel["account_number"]) for rel in self.rel_uses_bank}
        invoice_sellers = {rel["invoice_key"]: rel["seller_tax_id"] for rel in self.rel_issued}
        invoice_buyers = {
            rel["invoice_key"]: rel.get("buyer_tax_id")
            for rel in self.rel_received
            if rel["buyer_type"] == "Company"
        }
        for scenario in self.fraud_labels:
            unknown_invoices = set(scenario.get("invoices", [])) - invoice_keys
            unknown_companies = set(scenario.get("companies", [])) - tax_ids
            if unknown_invoices or unknown_companies:
                raise ValueError(f"Ground truth tham chiếu dữ liệu không tồn tại: {scenario}")
            scenario_type = scenario["fraud_type"]
            if scenario_type == "SPLIT_INVOICING":
                values = [invoice_map[key]["total_before_tax"] for key in scenario["invoices"]]
                if any(value >= scenario["threshold"] for value in values):
                    raise ValueError(f"Split invoice vượt ngưỡng: {scenario['case_id']}")
                if abs(sum(values) - scenario["true_total"]) > 1:
                    raise ValueError(f"Tổng split invoice sai: {scenario['case_id']}")
            elif scenario_type == "SHARED_BANK_COLLUSION":
                if any(
                    (tax_id, scenario["shared_account"]) not in bank_links
                    for tax_id in scenario["companies"]
                ):
                    raise ValueError(f"Shared bank ground truth sai: {scenario['pair_id']}")
            elif scenario_type == "CIRCULAR_INVOICING":
                companies = scenario["companies"]
                scenario_edges = {
                    (invoice_sellers[key], invoice_buyers.get(key))
                    for key in scenario["invoices"]
                }
                expected_edges = {
                    (companies[index], companies[(index + 1) % len(companies)])
                    for index in range(len(companies))
                }
                if not expected_edges.issubset(scenario_edges):
                    raise ValueError(f"Chu trình ground truth không khép kín: {scenario['ring_id']}")
            elif scenario_type == "SHELL_COMPANY":
                companies = [company_map[tax_id] for tax_id in scenario["companies"]]
                if len({c["address"] for c in companies}) != 1:
                    raise ValueError(f"Shell cluster khác địa chỉ: {scenario['cluster_id']}")
                if len({c["director_name"] for c in companies}) != 1:
                    raise ValueError(f"Shell cluster khác giám đốc: {scenario['cluster_id']}")
            elif scenario_type == "DUPLICATE_INVOICE":
                if len(scenario["invoices"]) != 2:
                    raise ValueError(f"Duplicate ground truth phải có 2 hóa đơn: {scenario}")
                left, right = [invoice_map[key] for key in scenario["invoices"]]
                fields = ("seller_tax_id", "issue_date", "total_before_tax", "total_tax")
                if any(left[field] != right[field] for field in fields):
                    raise ValueError(f"Cặp duplicate không trùng nội dung: {scenario}")
            elif scenario_type == "BLACKLISTED_COMPANY":
                if scenario.get("entry_key") not in blacklist_keys:
                    raise ValueError(f"Blacklist ground truth thiếu entry: {scenario}")
            elif scenario_type == "THREE_WAY_MISMATCH":
                if scenario.get("po_number") not in po_numbers:
                    raise ValueError(f"Three-way ground truth thiếu PO: {scenario}")

        return {
            "companies": len(tax_ids),
            "persons": len(person_uids),
            "bank_accounts": len(account_numbers),
            "invoices": len(invoice_keys),
            "invoice_items": len(item_keys),
            "purchase_orders": len(po_numbers),
            "goods_receipts": len(receipt_numbers),
            "blacklist_entries": len(blacklist_keys),
            "fraud_scenarios": len(self.fraud_labels),
        }

    def export_to_json(self, output_dir: str | Path) -> None:
        """Xuất toàn bộ dữ liệu ra các file JSON trong thư mục chỉ định."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        validation = self.validate()

        datasets = {
            "companies.json": self.companies,
            "persons.json": self.persons,
            "bank_accounts.json": self.bank_accounts,
            "invoices.json": self.invoices,
            "invoice_items.json": self.invoice_items,
            "purchase_orders.json": self.purchase_orders,
            "goods_receipts.json": self.goods_receipts,
            "blacklist_entries.json": self.blacklist_entries,
            "rel_issued.json": self.rel_issued,
            "rel_received.json": self.rel_received,
            "rel_uses_bank.json": self.rel_uses_bank,
            "fraud_ground_truth.json": self.fraud_labels,
        }
        datasets.update(build_v3_datasets(self.companies, self.invoices, self.rel_received, self.rel_uses_bank, seed=self.seed))

        for filename, data in datasets.items():
            filepath = output_path / filename
            with open(filepath, "w", encoding="utf-8", newline="\n") as f:
                json.dump(data, f, ensure_ascii=False, indent=2, default=str)
            logger.info(f"  💾 Đã lưu {filepath.name} ({len(data):,d} bản ghi)")


        fraud_summary = {
            "total_fraud_scenarios": len(self.fraud_labels),
            "by_type": {},
        }
        for fl in self.fraud_labels:
            ft = fl["fraud_type"]
            if ft not in fraud_summary["by_type"]:
                fraud_summary["by_type"][ft] = {"count": 0, "companies": [], "invoices": 0}
            fraud_summary["by_type"][ft]["count"] += 1
            fraud_summary["by_type"][ft]["companies"].extend(fl.get("companies", []))
            fraud_summary["by_type"][ft]["invoices"] += len(fl.get("invoices", []))

        summary_path = output_path / "fraud_summary.json"
        with open(summary_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(fraud_summary, f, ensure_ascii=False, indent=2)
        logger.info(f"  📋 Đã lưu fraud_summary.json")

        manifest = {
            "schema_version": DATASET_SCHEMA_VERSION,
            "graph_schema_version": "3.0",
            "seed": self.seed,
            "generator_config": {
                "num_companies": self.num_companies,
                "num_persons": self.num_persons,
                "num_normal_invoices": self.num_normal_invoices,
                "date_start": DATE_START.isoformat(),
                "date_end": DATE_END.isoformat(),
            },
            "validated_counts": validation,
            "sha256": {},
        }
        for filepath in sorted(output_path.glob("*.json")):
            if filepath.name != "generation_manifest.json":
                manifest["sha256"][filepath.name] = hashlib.sha256(filepath.read_bytes()).hexdigest()
        manifest_path = output_path / "generation_manifest.json"
        with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        logger.info("  📋 Đã lưu generation_manifest.json")

        logger.info(f"\n✅ HOÀN TẤT: Toàn bộ dữ liệu đã xuất ra {output_path.resolve()}")






def main() -> None:
    parser = argparse.ArgumentParser(description="Sinh dataset đồ thị giả lập GraphAI")
    parser.add_argument("--companies", type=int, default=500, help="Số doanh nghiệp nền")
    parser.add_argument("--persons", type=int, default=50, help="Số người mua cá nhân")
    parser.add_argument("--invoices", type=int, default=3000, help="Số hóa đơn bình thường")
    parser.add_argument("--seed", type=int, default=42, help="Seed để tái lập dataset")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "synthetic_data",
        help="Thư mục đầu ra",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("GRAPHAI - SYNTHETIC GRAPH DATA GENERATOR")
    print("Sinh mạng lưới giao dịch giả lập cho hệ thống phát hiện gian lận")
    print("=" * 70)


    generator = SyntheticGraphGenerator(
        num_companies=args.companies,
        num_persons=args.persons,
        num_normal_invoices=args.invoices,
        seed=args.seed,
    )


    stats = generator.generate_all()


    generator.export_to_json(args.output)


    print("\n" + "=" * 70)
    print("📋 BẢNG THỐNG KÊ KỊCH BẢN GIAN LẬN CÀI CẮM (GROUND TRUTH)")
    print("=" * 70)
    for label in generator.fraud_labels:
        print(f"\n  [{label['fraud_type']}] {label['description']}")
        print(f"    → Số DN: {len(label.get('companies', []))}, "
              f"Số HĐ: {len(label.get('invoices', []))}")


if __name__ == "__main__":
    main()
