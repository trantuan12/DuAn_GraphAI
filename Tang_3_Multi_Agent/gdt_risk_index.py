"""Read-only, mtime-cached local index of GDT public high-tax-risk disclosures."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime
import os
from pathlib import Path
import re
import threading
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GDT_RISK_CSV = (
    REPO_ROOT / "DU LIEU KIEM TRA" / "15-12" / "gdt-rui-ro-thue" / "doanh_nghiep_gdt.csv"
)
DISCLAIMER_VI = (
    "Công bố lịch sử của Cục Thuế (32 địa phương, 2014–2026); có thể bao gồm "
    "thông báo điều chỉnh hoặc đưa ra khỏi danh sách, cần đối chiếu văn bản gốc."
)

_ISO_DATE_RE = re.compile(r"^\s*(\d{4})-(\d{2})-(\d{2})\s*$")
_DMY_DATE_RE = re.compile(r"^\s*(\d{1,2})/(\d{1,2})/(\d{4})\s*$")


@dataclass(frozen=True)
class GdtRiskNotice:
    province: str
    tax_id: str
    enterprise_name: str
    notice_id: str
    notice_date: str
    notice_title: str
    authority: str
    event_hint: str
    origin: str
    business_role: str
    document_format: str
    document_page_or_sheet: str
    source_url: str
    review: str

    def to_dict(self) -> dict[str, str]:
        return {
            "province": self.province,
            "tax_id": self.tax_id,
            "enterprise_name": self.enterprise_name,
            "notice_id": self.notice_id,
            "notice_date": self.notice_date,
            "notice_title": self.notice_title,
            "authority": self.authority,
            "event_hint": self.event_hint,
            "origin": self.origin,
            "business_role": self.business_role,
            "document_format": self.document_format,
            "document_page_or_sheet": self.document_page_or_sheet,
            "source_url": self.source_url,
            "review": self.review,
        }


def _safe_https_url(url: str | None) -> str:
    clean = str(url or "").strip()
    return clean if clean.lower().startswith("https://") else ""


def _parse_iso_date(raw_date: str | None) -> str:
    text = str(raw_date or "").strip()
    m_iso = _ISO_DATE_RE.match(text)
    if m_iso:
        try:
            return datetime(int(m_iso[1]), int(m_iso[2]), int(m_iso[3])).strftime("%Y-%m-%d")
        except ValueError:
            return ""
    m_dmy = _DMY_DATE_RE.match(text)
    if m_dmy:
        try:
            return datetime(int(m_dmy[3]), int(m_dmy[2]), int(m_dmy[1])).strftime("%Y-%m-%d")
        except ValueError:
            return ""
    return ""


def _notice_sort_key(notice: GdtRiskNotice) -> tuple[str, str, str]:
    return (_parse_iso_date(notice.notice_date), notice.notice_title, notice.notice_id)


def resolve_gdt_csv_path(csv_path: Path | str | None = None) -> Path:
    if csv_path is not None:
        return Path(csv_path)
    env_path = os.getenv("GRAPHAI_GDT_RISK_CSV", "").strip()
    return Path(env_path) if env_path else DEFAULT_GDT_RISK_CSV


class GdtTaxRiskIndex:
    """In-memory hash index over ``doanh_nghiep_gdt.csv`` with mtime invalidation."""

    def __init__(self, csv_path: Path | str | None = None) -> None:
        self._explicit_path = Path(csv_path) if csv_path is not None else None
        self._lock = threading.Lock()
        self._loaded_key: tuple[str, int] | None = None
        self._by_tax_id: dict[str, list[GdtRiskNotice]] = {}
        self._total_rows: int = 0
        self._provinces: set[str] = set()

    def _current_csv_path(self) -> Path:
        return resolve_gdt_csv_path(self._explicit_path)

    def _ensure_loaded(self) -> tuple[bool, Path]:
        path = self._current_csv_path()
        if not path.is_file():
            with self._lock:
                self._loaded_key = None
                self._by_tax_id = {}
                self._total_rows = 0
                self._provinces = set()
            return False, path

        resolved = str(path.resolve())
        mtime_ns = path.stat().st_mtime_ns
        cache_key = (resolved, mtime_ns)
        with self._lock:
            if self._loaded_key == cache_key:
                return True, path

            by_tax: dict[str, list[GdtRiskNotice]] = {}
            total_rows = 0
            provinces: set[str] = set()
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    tid = str(row.get("tax_id") or "").strip()
                    if not tid:
                        continue
                    total_rows += 1
                    prov = str(row.get("province") or "").strip()
                    if prov:
                        provinces.add(prov)
                    notice = GdtRiskNotice(
                        province=prov,
                        tax_id=tid,
                        enterprise_name=str(row.get("enterprise_name") or "").strip(),
                        notice_id=str(row.get("notice_id") or "").strip(),
                        notice_date=str(row.get("notice_date") or "").strip(),
                        notice_title=str(row.get("notice_title") or "").strip(),
                        authority=str(row.get("authority") or "").strip(),
                        event_hint=str(row.get("event_hint") or "").strip(),
                        origin=str(row.get("origin") or "").strip(),
                        business_role=str(row.get("business_role") or "").strip(),
                        document_format=str(row.get("document_format") or "").strip(),
                        document_page_or_sheet=str(row.get("document_page_or_sheet") or "").strip(),
                        source_url=_safe_https_url(row.get("source_url")),
                        review=str(row.get("review") or "").strip(),
                    )
                    by_tax.setdefault(tid, []).append(notice)

            for items in by_tax.values():
                items.sort(key=_notice_sort_key, reverse=True)

            self._by_tax_id = by_tax
            self._total_rows = total_rows
            self._provinces = provinces
            self._loaded_key = cache_key
            return True, path

    def stats(self) -> dict[str, Any]:
        available, path = self._ensure_loaded()
        return {
            "available": available,
            "csv_path": str(path),
            "total_rows": self._total_rows,
            "unique_tax_ids": len(self._by_tax_id),
            "provinces_count": len(self._provinces),
        }

    def lookup(self, tax_id: str, *, max_notices: int = 5, as_of_date: date | None = None) -> dict[str, Any]:
        clean_tax_id = str(tax_id or "").strip()
        cutoff_iso = (as_of_date or date.today()).isoformat()
        available, _ = self._ensure_loaded()
        if not available or not clean_tax_id:
            return {
                "available": available,
                "tax_id": clean_tax_id,
                "matched": False,
                "notice_count": 0,
                "structured_count": 0,
                "review_against_original_count": 0,
                "amendment_count": 0,
                "provinces": [],
                "latest_notice_date": "",
                "notices": [],
                "disclaimer_vi": DISCLAIMER_VI,
            }

        notices = [
            n for n in self._by_tax_id.get(clean_tax_id, [])
            if not (_parse_iso_date(n.notice_date) and _parse_iso_date(n.notice_date) > cutoff_iso)
        ]
        if not notices:
            return {
                "available": True,
                "tax_id": clean_tax_id,
                "matched": False,
                "notice_count": 0,
                "structured_count": 0,
                "review_against_original_count": 0,
                "amendment_count": 0,
                "provinces": [],
                "latest_notice_date": "",
                "notices": [],
                "disclaimer_vi": DISCLAIMER_VI,
            }

        review_count = sum(1 for n in notices if n.review == "review_against_original")
        amend_count = sum(1 for n in notices if n.event_hint == "amendment_mentioned")
        provinces = sorted({n.province for n in notices if n.province})
        limit = max(1, int(max_notices))
        return {
            "available": True,
            "tax_id": clean_tax_id,
            "matched": True,
            "notice_count": len(notices),
            "structured_count": len(notices) - review_count,
            "review_against_original_count": review_count,
            "amendment_count": amend_count,
            "provinces": provinces,
            "latest_notice_date": notices[0].notice_date,
            "notices": [n.to_dict() for n in notices[:limit]],
            "disclaimer_vi": DISCLAIMER_VI,
        }

    def iter_blacklist_candidates(
        self,
        *,
        include_review_rows: bool = False,
        include_amendments: bool = False,
        as_of_date: date | None = None,
    ) -> list[dict[str, Any]]:
        available, _ = self._ensure_loaded()
        if not available:
            return []

        cutoff_iso = (as_of_date or date.today()).isoformat()
        candidates: list[dict[str, Any]] = []
        for tid in sorted(self._by_tax_id):
            matching = [
                n for n in self._by_tax_id[tid]
                if (include_review_rows or n.review != "review_against_original")
                and (include_amendments or n.event_hint != "amendment_mentioned")
                and not (_parse_iso_date(n.notice_date) and _parse_iso_date(n.notice_date) > cutoff_iso)
            ]
            if not matching:
                continue
            latest = matching[0]
            eff_date = _parse_iso_date(latest.notice_date) or ""
            status = (
                "REVIEW_AGAINST_ORIGINAL"
                if latest.review == "review_against_original"
                else "HIGH_TAX_RISK"
            )
            title = latest.notice_title or latest.notice_id or "không rõ số QĐ"
            auth = latest.authority or (f"Cục Thuế {latest.province}" if latest.province else "Cục Thuế")
            note_suffix = (
                " [Cần đối chiếu bản gốc]" if latest.review == "review_against_original" else ""
            )
            date_label = latest.notice_date or eff_date or "không rõ ngày"
            candidates.append({
                "entry_key": f"GDT_DNRRVT:{tid}",
                "tax_id": tid,
                "status": status,
                "source": f"GDT_DNRRVT ({latest.province or 'VN'})",
                "effective_date": eff_date,
                "reason": (
                    f"Công bố lịch sử rủi ro thuế QĐ {title} ({auth}, "
                    f"ngày {date_label}, origin={latest.origin or 'gdt'}, "
                    f"{len(matching)} lượt công bố){note_suffix}."
                ),
            })
        return candidates


_DEFAULT_INDEX = GdtTaxRiskIndex()


def get_default_gdt_risk_index() -> GdtTaxRiskIndex:
    return _DEFAULT_INDEX


def lookup_gdt_tax_risk(tax_id: str, *, max_notices: int = 5) -> dict[str, Any]:
    return _DEFAULT_INDEX.lookup(tax_id, max_notices=max_notices)
