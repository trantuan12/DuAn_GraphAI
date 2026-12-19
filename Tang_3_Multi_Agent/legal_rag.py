"""Two-tier CPU-only Vietnamese Tax & Invoice Legal RAG + Post-Generation Citation Verifier.

Designed for zero GPU VRAM contention on local workstation GPUs (runs entirely on CPU
using SQLite FTS5 BM25, scikit-learn TF-IDF, exact legal citation boosting, and RRF).
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORE_KB_PATH = _REPO_ROOT / "Tang_3_Multi_Agent" / "data" / "vn_tax_legal_core.jsonl"
DEFAULT_EXTENDED_PARQUET_PATH = (
    _REPO_ROOT
    / "DU LIEU KIEM TRA"
    / "26-11"
    / "collected_real_corpora"
    / "vn_and_finqa"
    / "zalo_vn_tax_accounting_enterprise_laws.parquet"
)

# Verified statutory article counts (canonical lowercase without accents as key)
KNOWN_LAW_MAX_ARTICLE: dict[str, int] = {
    "78/2021/tt-btc": 12,
    "78/2021": 12,
    "123/2020/nd-cp": 60,
    "123/2020": 60,
    "38/2019/qh14": 152,
    "38/2019": 152,
    "125/2020/nd-cp": 45,
    "125/2020": 45,
    "59/2020/qh14": 218,
    "59/2020": 218,
    "blhs-2015": 426,
    "2015": 426,
}

# Canonical display names for known laws
CANONICAL_LAW_DISPLAY: dict[str, str] = {
    "78/2021/tt-btc": "Thông tư 78/2021/TT-BTC",
    "78/2021": "Thông tư 78/2021/TT-BTC",
    "123/2020/nd-cp": "Nghị định 123/2020/NĐ-CP",
    "123/2020": "Nghị định 123/2020/NĐ-CP",
    "38/2019/qh14": "Luật Quản lý thuế số 38/2019/QH14",
    "38/2019": "Luật Quản lý thuế số 38/2019/QH14",
    "125/2020/nd-cp": "Nghị định 125/2020/NĐ-CP",
    "125/2020": "Nghị định 125/2020/NĐ-CP",
    "59/2020/qh14": "Luật Doanh nghiệp số 59/2020/QH14",
    "59/2020": "Luật Doanh nghiệp số 59/2020/QH14",
    "blhs-2015": "Bộ luật Hình sự 2015 (sửa đổi 2017)",
    "2015": "Bộ luật Hình sự 2015 (sửa đổi 2017)",
}

_LEGAL_TRIGGER_KEYWORDS: tuple[str, ...] = (
    "phap ly",
    "nghi dinh",
    "thong tu",
    "luat ",
    "bo luat",
    "can cu",
    "quy dinh",
    "dieu ",
    "xu phat",
    "xu ly",
    "ngung su dung",
    "phong toa",
    "tron thue",
    "mua ban hoa don",
    "hoa don dien tu",
    "hoa don bat hop phap",
    "hoa don khong hop phap",
    "hoa don gia",
    "sai sot",
    "thoi diem lap",
    "uy nhiem",
    "nguoi dai dien",
    "bo dia chi",
    "vo boc",
    "doanh nghiep ma",
    "long vong",
    "xoay vong",
    "chu ky",
    "hinh su",
    "123/2020",
    "78/2021",
    "38/2019",
    "125/2020",
    "59/2020",
    "nd-cp",
    "tt-btc",
    "qh14",
    "dieu 200",
    "dieu 203",
)

_UI_OR_COUNT_ONLY_KEYWORDS: tuple[str, ...] = (
    "huong dan",
    "cach dung",
    "cach su dung",
    "cach nap",
    "tai len",
    "upload",
    "bao nhieu nut",
    "bao nhieu canh",
    "may nut",
    "gop canh",
    "phan tang",
    "5 tang",
    "5 cot",
)

_RULE_ID_RE = re.compile(r"\bR00[1-8]\b", re.IGNORECASE)
_LAW_CODE_RE = re.compile(
    r"(?:nghị\s*định|nghi\s*dinh|nđ-cp|nđ|thông\s*tư|thong\s*tu|tt-btc|tt|luật[^0-9\n]{0,35}?|luat[^0-9\n]{0,35}?)\s*"
    r"(?:số\s*|so\s*)?"
    r"(\d{1,3}/\d{4}(?:/[A-ZĐa-zđ0-9-]+)?)",
    re.IGNORECASE,
)
_ARTICLE_LAW_RE = re.compile(
    r"(?:điều|dieu)\s*(\d{1,3})\b[^.\n;]{0,70}?"
    r"(?:nghị\s*định|nghi\s*dinh|nđ|thông\s*tư|thong\s*tu|tt|luật[^0-9\n]{0,30}?|luat[^0-9\n]{0,30}?|bộ\s*luật\s*hình\s*sự|bo\s*luat\s*hinh\s*su|blhs)"
    r"(?:\s*(?:số|so))?\s*(\d{1,3}/\d{4}(?:/[A-ZĐa-zđ0-9-]+)?|\b2015\b)?",
    re.IGNORECASE,
)
_BARE_CODE_RE = re.compile(r"\b(\d{1,3}/\d{4}(?:/[A-ZĐa-zđ0-9-]+)?)\b")


def normalize_vi(text: str) -> str:
    """Lowercase and strip Vietnamese diacritics (including đ/Đ -> d) for robust lexical matching."""
    if not text:
        return ""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", replaced)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", stripped).strip().lower()


def _canonicalize_law_code(raw_code: str) -> str:
    norm = normalize_vi(raw_code).strip(".,;:()[]\"' ")
    norm = re.sub(r"\s+", "", norm)
    return norm


def _short_law_code(code_norm: str) -> str:
    m = re.match(r"^(\d{1,3}/\d{4})", code_norm)
    return m.group(1) if m else code_norm


def should_retrieve_legal(question: str, rule_id: str | None = None) -> bool:
    """Decide whether a question or audit context should invoke Vietnamese Legal RAG."""
    q_norm = normalize_vi(question or "")
    if not q_norm:
        return bool(rule_id)
    if _RULE_ID_RE.search(question or ""):
        return True
    if any(k in q_norm for k in _LEGAL_TRIGGER_KEYWORDS):
        return True
    # Avoid injecting noisy legal chunks on pure UI/upload/count questions unless explicitly asking for legal/risk context
    if any(k in q_norm for k in _UI_OR_COUNT_ONLY_KEYWORDS):
        return False
    # If a concrete risk rule_id is active and user asks why/explain/risk, attach core legal basis
    if rule_id and any(k in q_norm for k in ("tai sao", "vi sao", "giai thich", "rui ro", "dau hieu", "vi pham", "kiem tra")):
        return True
    return False


def detect_out_of_range_query_articles(query: str) -> list[dict[str, Any]]:
    """Detect if the user query explicitly asks about an article number exceeding a known law's article count."""
    warnings: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for match in _ARTICLE_LAW_RE.finditer(query or ""):
        art_num = int(match.group(1))
        raw_code = (match.group(2) or "").strip()
        full_span = normalize_vi(match.group(0))
        code_norm = _canonicalize_law_code(raw_code) if raw_code else ""
        if code_norm == "2015" and ("bo luat hinh su" in full_span or "blhs" in full_span):
            code_norm = "blhs-2015"
        if not code_norm:
            if "thong tu 78" in full_span or "tt 78" in full_span:
                code_norm = "78/2021"
            elif "nghi dinh 123" in full_span or "nd 123" in full_span:
                code_norm = "123/2020"
            elif "nghi dinh 125" in full_span or "nd 125" in full_span:
                code_norm = "125/2020"
            elif "luat quan ly thue" in full_span or "38/2019" in full_span:
                code_norm = "38/2019"
        if not code_norm:
            continue
        short = _short_law_code(code_norm)
        max_art = KNOWN_LAW_MAX_ARTICLE.get(code_norm) or KNOWN_LAW_MAX_ARTICLE.get(short)
        if max_art is not None and art_num > max_art:
            key = (art_num, short)
            if key in seen:
                continue
            seen.add(key)
            display = CANONICAL_LAW_DISPLAY.get(code_norm) or CANONICAL_LAW_DISPLAY.get(short) or raw_code or short
            warnings.append({
                "article_number": art_num,
                "law_code": short,
                "law_name": display,
                "max_article": max_art,
                "message_vi": (
                    f"{display} chỉ gồm {max_art} Điều (từ Điều 1 đến Điều {max_art}), "
                    f"KHÔNG tồn tại Điều {art_num}."
                ),
            })
    return warnings


@dataclass(slots=True)
class LegalChunk:
    doc_id: str
    law_code: str
    law_name: str
    article: str
    article_number: int | None
    max_article: int | None
    title: str
    text: str
    summary_vi: str
    tier: str  # "core" | "extended_zalo"
    rule_tags: list[str] = field(default_factory=list)
    effective_status: str = "effective"
    norm_search: str = ""

    def to_hit(self, score: float) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "law_code": self.law_code,
            "law_name": self.law_name,
            "article": self.article,
            "article_number": self.article_number,
            "max_article": self.max_article,
            "title": self.title,
            "summary_vi": self.summary_vi,
            "text": self.text,
            "tier": self.tier,
            "rule_tags": list(self.rule_tags),
            "effective_status": self.effective_status,
            "score": round(float(score), 6),
        }


class LegalRAGRetriever:
    """Hybrid Vietnamese Legal Retriever (SQLite FTS5 BM25 + TF-IDF cosine + Citation Booster + RRF)."""

    def __init__(
        self,
        *,
        core_path: Path | None = None,
        extended_parquet_path: Path | None = None,
        include_extended: bool = True,
    ) -> None:
        self.core_path = Path(core_path) if core_path is not None else DEFAULT_CORE_KB_PATH
        env_ext = os.getenv("GRAPHAI_LEGAL_EXTENDED_PARQUET", "").strip()
        if extended_parquet_path is not None:
            self.extended_parquet_path = Path(extended_parquet_path)
        elif env_ext:
            self.extended_parquet_path = Path(env_ext)
        else:
            self.extended_parquet_path = DEFAULT_EXTENDED_PARQUET_PATH

        self.include_extended = bool(include_extended)
        self.chunks: list[LegalChunk] = []
        self.core_count = 0
        self.extended_count = 0
        self.extended_loaded = False
        self.extended_error: str | None = None
        self.known_law_codes: set[str] = set(KNOWN_LAW_MAX_ARTICLE.keys())

        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._db_lock = threading.Lock()
        self._word_vec: Any = None
        self._char_vec: Any = None
        self._word_mat: Any = None
        self._char_mat: Any = None

        self._load_corpora()
        self._build_indexes()

    def _load_corpora(self) -> None:
        seen_ids: set[str] = set()
        if self.core_path.exists():
            for line_no, raw in enumerate(self.core_path.read_text(encoding="utf-8").splitlines(), 1):
                line = raw.strip()
                if not line:
                    continue
                row = json.loads(line)
                doc_id = str(row.get("doc_id") or f"CORE_{line_no}")
                if doc_id in seen_ids:
                    continue
                seen_ids.add(doc_id)
                law_code = str(row.get("law_code") or "").strip()
                law_name = str(row.get("law_name") or law_code).strip()
                article = str(row.get("article") or "").strip()
                title = str(row.get("title") or "").strip()
                summary_vi = str(row.get("summary_vi") or "").strip()
                text = str(row.get("text") or summary_vi).strip()
                rule_tags = [str(t).upper() for t in (row.get("rule_tags") or []) if str(t).strip()]
                norm_blob = normalize_vi(
                    f"{doc_id} {law_code} {law_name} {article} {title} {' '.join(rule_tags)} {summary_vi} {text}"
                )
                chunk = LegalChunk(
                    doc_id=doc_id,
                    law_code=law_code,
                    law_name=law_name,
                    article=article,
                    article_number=int(row["article_number"]) if row.get("article_number") is not None else None,
                    max_article=int(row["max_article"]) if row.get("max_article") is not None else None,
                    title=title,
                    text=text,
                    summary_vi=summary_vi or text[:240],
                    tier="core",
                    rule_tags=rule_tags,
                    effective_status=str(row.get("effective_status") or "effective"),
                    norm_search=norm_blob,
                )
                self.chunks.append(chunk)
                self.core_count += 1
                if law_code:
                    c_norm = _canonicalize_law_code(law_code)
                    self.known_law_codes.add(c_norm)
                    self.known_law_codes.add(_short_law_code(c_norm))

        if self.include_extended and self.extended_parquet_path.exists():
            try:
                import pandas as pd

                df = pd.read_parquet(
                    self.extended_parquet_path,
                    columns=["corpus_id", "law_title", "article_text"],
                )
                for row in df.itertuples(index=False):
                    cid = str(getattr(row, "corpus_id", "") or "").strip()
                    law_title = str(getattr(row, "law_title", "") or "").strip()
                    art_text = str(getattr(row, "article_text", "") or "").strip()
                    if not art_text:
                        continue
                    doc_id = f"ZALO_{cid}" if cid else f"ZALO_{self.extended_count}"
                    if doc_id in seen_ids:
                        continue
                    seen_ids.add(doc_id)

                    art_m = re.match(r"^\s*(Điều\s+\d+[^\n:]*)", art_text, re.IGNORECASE)
                    article_lbl = art_m.group(1).strip() if art_m else "Điều khoản"
                    art_num_m = re.search(r"\d+", article_lbl)
                    art_num = int(art_num_m.group(0)) if art_num_m else None

                    code_m = _BARE_CODE_RE.search(law_title)
                    law_code = code_m.group(1) if code_m else law_title[:48]
                    if code_m:
                        c_norm = _canonicalize_law_code(code_m.group(1))
                        self.known_law_codes.add(c_norm)
                        self.known_law_codes.add(_short_law_code(c_norm))

                    compact_text = re.sub(r"\s+", " ", art_text).strip()
                    summary_vi = compact_text[:280] + ("..." if len(compact_text) > 280 else "")
                    norm_blob = normalize_vi(f"{law_title} {article_lbl} {compact_text[:800]}")
                    self.chunks.append(
                        LegalChunk(
                            doc_id=doc_id,
                            law_code=law_code,
                            law_name=law_title or law_code,
                            article=article_lbl,
                            article_number=art_num,
                            max_article=KNOWN_LAW_MAX_ARTICLE.get(_short_law_code(_canonicalize_law_code(law_code))),
                            title=law_title[:160],
                            text=compact_text[:1600],
                            summary_vi=summary_vi,
                            tier="extended_zalo",
                            rule_tags=[],
                            effective_status="reference_corpus",
                            norm_search=norm_blob,
                        )
                    )
                    self.extended_count += 1
                self.extended_loaded = True
            except Exception as exc:
                self.extended_error = f"{type(exc).__name__}: {exc}"
                logger.info("Tier B legal parquet skipped (%s); using Tier A core KB", self.extended_error)
        elif self.include_extended:
            self.extended_error = f"Parquet not found at {self.extended_parquet_path}"

    def _build_indexes(self) -> None:
        with self._db_lock:
            self._conn.execute("DROP TABLE IF EXISTS legal_fts")
            self._conn.execute(
                "CREATE VIRTUAL TABLE legal_fts USING fts5(idx UNINDEXED, doc_id UNINDEXED, orig_text, norm_text, tokenize='unicode61')"
            )
            rows = [
                (
                    str(idx),
                    ch.doc_id,
                    f"{ch.law_name} {ch.article} {ch.title} {' '.join(ch.rule_tags)} {ch.summary_vi} {ch.text}",
                    ch.norm_search,
                )
                for idx, ch in enumerate(self.chunks)
            ]
            if rows:
                self._conn.executemany(
                    "INSERT INTO legal_fts (idx, doc_id, orig_text, norm_text) VALUES (?, ?, ?, ?)",
                    rows,
                )
                self._conn.commit()

        if self.chunks:
            corpus = [ch.norm_search for ch in self.chunks]
            self._word_vec = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1,
                max_features=20000,
                sublinear_tf=True,
            )
            self._word_mat = self._word_vec.fit_transform(corpus)
            if len(corpus) <= 300:
                self._char_vec = TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 4),
                    min_df=1,
                    max_features=12000,
                    sublinear_tf=True,
                )
                self._char_mat = self._char_vec.fit_transform(corpus)
            else:
                self._char_vec = None
                self._char_mat = None

    @property
    def corpus_status(self) -> dict[str, Any]:
        return {
            "core_loaded": self.core_count > 0,
            "core_count": self.core_count,
            "extended_requested": self.include_extended,
            "extended_loaded": self.extended_loaded,
            "extended_count": self.extended_count,
            "total_chunks": len(self.chunks),
            "extended_path": str(self.extended_parquet_path),
            "extended_note": self.extended_error,
        }

    def _fts_search(self, query_norm: str, limit: int = 25) -> list[int]:
        tokens = [tok for tok in re.findall(r"[0-9a-z]+", query_norm) if len(tok) >= 2 or tok.isdigit()]
        if not tokens:
            return []
        fts_expr = " OR ".join(f'"{tok}"' for tok in tokens[:18])
        with self._db_lock:
            try:
                cur = self._conn.execute(
                    "SELECT idx FROM legal_fts WHERE norm_text MATCH ? ORDER BY bm25(legal_fts) LIMIT ?",
                    (fts_expr, int(limit)),
                )
                return [int(row[0]) for row in cur.fetchall()]
            except sqlite3.OperationalError:
                return []

    def retrieve(
        self,
        query: str,
        *,
        rule_id: str | None = None,
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        if not self.chunks or top_k <= 0:
            return []

        q_raw = (query or "").strip()
        q_norm = normalize_vi(q_raw)
        if rule_id and rule_id.upper() not in q_raw.upper():
            q_effective_norm = f"{q_norm} {rule_id.lower()}".strip()
        else:
            q_effective_norm = q_norm

        if not q_effective_norm:
            return []

        rrf_scores: dict[int, float] = {}
        k_rrf = 45.0

        # 1. SQLite FTS5 BM25 ranking
        fts_hits = self._fts_search(q_effective_norm, limit=max(24, top_k * 6))
        for rank, idx in enumerate(fts_hits):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k_rrf + rank + 1)

        # 2. Word + Char TF-IDF Cosine ranking
        if self._word_vec is not None and self._word_mat is not None:
            q_w = self._word_vec.transform([q_effective_norm])
            w_sims = linear_kernel(q_w, self._word_mat).ravel()
            w_top = np.argsort(-w_sims)[: max(24, top_k * 6)]
            for rank, idx in enumerate(w_top):
                sim_val = float(w_sims[idx])
                if sim_val > 0.0:
                    rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + (1.0 + sim_val) / (k_rrf + rank + 1)

        if self._char_vec is not None and self._char_mat is not None:
            q_c = self._char_vec.transform([q_effective_norm])
            c_sims = linear_kernel(q_c, self._char_mat).ravel()
            c_top = np.argsort(-c_sims)[: max(24, top_k * 6)]
            for rank, idx in enumerate(c_top):
                sim_val = float(c_sims[idx])
                if sim_val > 0.0:
                    rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 0.85 * (1.0 + sim_val) / (k_rrf + rank + 1)

        # 3. Exact citation, article number, rule tag & verified Tier A booster
        cited_codes = {_short_law_code(_canonicalize_law_code(m.group(1))) for m in _BARE_CODE_RE.finditer(q_raw)}
        asked_articles = {int(m.group(1)) for m in re.finditer(r"\b(?:điều|dieu)\s+(\d{1,3})\b", q_raw, re.IGNORECASE)}
        asked_rules = {m.group(0).upper() for m in _RULE_ID_RE.finditer(q_raw)}
        if rule_id:
            asked_rules.add(rule_id.upper())

        candidate_indices = set(rrf_scores.keys())
        # Ensure rule-tagged or citation-matched Tier A core chunks are always scored
        for idx, ch in enumerate(self.chunks):
            if ch.tier == "core" and (
                (asked_rules and asked_rules.intersection(ch.rule_tags))
                or (cited_codes and _short_law_code(_canonicalize_law_code(ch.law_code)) in cited_codes)
                or (asked_articles and ch.article_number in asked_articles)
            ):
                candidate_indices.add(idx)

        scored: list[tuple[float, int]] = []
        for idx in candidate_indices:
            ch = self.chunks[idx]
            score = rrf_scores.get(idx, 0.0)
            ch_short = _short_law_code(_canonicalize_law_code(ch.law_code))
            title_norm = normalize_vi(ch.title)
            if ch.tier == "core" and title_norm and len(title_norm) >= 8:
                if title_norm in q_norm:
                    score += 0.11
                else:
                    q_words = set(re.findall(r"[0-9a-z]{2,}", q_norm))
                    t_words = set(re.findall(r"[0-9a-z]{2,}", title_norm))
                    if t_words and len(q_words & t_words) / len(t_words) >= 0.65:
                        score += 0.065
            if cited_codes and ch_short in cited_codes:
                score += 0.08
            if asked_articles and ch.article_number in asked_articles:
                score += 0.07
                if cited_codes and ch_short in cited_codes:
                    score += 0.08
            if asked_rules and asked_rules.intersection(ch.rule_tags):
                score += 0.055
            if ch.tier == "core" and score > 0.0:
                score += 0.018  # Gentle tie-break in favor of verified core KB
            if score > 0.0:
                scored.append((score, idx))

        scored.sort(key=lambda item: (-item[0], 0 if self.chunks[item[1]].tier == "core" else 1, item[1]))
        return [self.chunks[idx].to_hit(score) for score, idx in scored[:top_k]]


def format_legal_rag_context(
    hits: list[dict[str, Any]],
    *,
    query: str = "",
    max_chars: int = 1800,
) -> str:
    """Format retrieved legal chunks + out-of-range warnings into a bounded prompt context."""
    parts: list[str] = []
    warnings = detect_out_of_range_query_articles(query) if query else []
    for warn in warnings:
        parts.append(f"[CẢNH BÁO HIỆU LỰC VĂN BẢN] {warn['message_vi']}")

    used_chars = sum(len(p) for p in parts)
    for h in hits:
        excerpt = str(h.get("summary_vi") or h.get("text") or "").strip()
        if len(excerpt) > 360:
            excerpt = excerpt[:357] + "..."
        line = (
            f"- [{h['doc_id']}] {h['article']} {h['law_name']} — {h.get('title', '')}: {excerpt}"
        ).strip()
        if used_chars + len(line) + 2 > max_chars:
            break
        parts.append(line)
        used_chars += len(line) + 1

    return "\n".join(parts)


def verify_legal_citations(
    answer_text: str,
    retrieved_hits: list[dict[str, Any]] | None = None,
    *,
    known_law_codes: set[str] | None = None,
) -> dict[str, Any]:
    """Verify legal article/decree citations in an LLM response against retrieved context & known statutory bounds."""
    text = answer_text or ""
    hits = list(retrieved_hits or [])

    retrieved_law_codes: set[str] = set()
    retrieved_articles_by_law: dict[str, set[int]] = {}
    for h in hits:
        c_norm = _canonicalize_law_code(str(h.get("law_code") or ""))
        short = _short_law_code(c_norm)
        for key in (c_norm, short):
            if key:
                retrieved_law_codes.add(key)
                if h.get("article_number") is not None:
                    retrieved_articles_by_law.setdefault(key, set()).add(int(h["article_number"]))

    all_known = set(KNOWN_LAW_MAX_ARTICLE.keys()) | set(known_law_codes or ()) | retrieved_law_codes

    verified: list[str] = []
    unverified: list[str] = []
    invalid_articles: list[dict[str, Any]] = []
    seen_labels: set[str] = set()

    # 1. Check "Điều N ... <Law>" patterns
    for m in _ARTICLE_LAW_RE.finditer(text):
        art_num = int(m.group(1))
        raw_code = (m.group(2) or "").strip()
        full_span = normalize_vi(m.group(0))
        code_norm = _canonicalize_law_code(raw_code) if raw_code else ""
        if code_norm == "2015" and ("bo luat hinh su" in full_span or "blhs" in full_span):
            code_norm = "blhs-2015"
        if not code_norm:
            if "thong tu 78" in full_span or "tt 78" in full_span:
                code_norm = "78/2021"
            elif "nghi dinh 123" in full_span or "nd 123" in full_span:
                code_norm = "123/2020"
            elif "nghi dinh 125" in full_span or "nd 125" in full_span:
                code_norm = "125/2020"
            elif "quan ly thue" in full_span or "38/2019" in full_span:
                code_norm = "38/2019"
            elif "bo luat hinh su" in full_span or "blhs" in full_span:
                code_norm = "blhs-2015"
            elif "doanh nghiep" in full_span or "59/2020" in full_span:
                code_norm = "59/2020"
        short = _short_law_code(code_norm) if code_norm else ""
        label = m.group(0).strip()
        if label in seen_labels:
            continue
        seen_labels.add(label)

        # Ignore negation statements like "không có Điều 17 Thông tư 78/2021" or "chỉ có 12 Điều"
        prefix_ctx = normalize_vi(text[max(0, m.start() - 40) : m.start()])
        if any(neg in prefix_ctx for neg in ("khong co", "khong ton tai", "chi co 12", "chi gom 12", "chua co")):
            verified.append(label)
            continue

        max_art = KNOWN_LAW_MAX_ARTICLE.get(code_norm) or KNOWN_LAW_MAX_ARTICLE.get(short)
        if max_art is not None and art_num > max_art:
            display = CANONICAL_LAW_DISPLAY.get(code_norm) or CANONICAL_LAW_DISPLAY.get(short) or raw_code or short
            invalid_articles.append({
                "citation": label,
                "article_number": art_num,
                "law_code": short,
                "law_name": display,
                "max_article": max_art,
            })
        elif short and (short in retrieved_law_codes or code_norm in retrieved_law_codes or short in all_known or code_norm in all_known):
            verified.append(label)
        elif short:
            unverified.append(label)

    # 2. Check standalone law codes (e.g., "Nghị định 130/2023/NĐ-CP")
    for m in _LAW_CODE_RE.finditer(text):
        raw_code = m.group(1)
        code_norm = _canonicalize_law_code(raw_code)
        short = _short_law_code(code_norm)
        full_label = m.group(0).strip()
        prefix_ctx = normalize_vi(text[max(0, m.start() - 40) : m.start()])
        if any(neg in prefix_ctx for neg in ("khong co", "khong ton tai", "chua co", "chua xac minh")):
            continue
        if code_norm in all_known or short in all_known:
            already_flagged = any(
                item.get("law_code") == short and short in full_label.lower()
                for item in invalid_articles
            )
            if not already_flagged and full_label not in seen_labels and not any(short in v for v in verified):
                verified.append(full_label)
        else:
            if full_label not in unverified:
                unverified.append(full_label)

    if invalid_articles:
        first = invalid_articles[0]
        status = "warning_invalid_article"
        note = (
            f"Cảnh báo hậu kiểm: Trích dẫn '{first['citation']}' vượt quá số điều thực tế "
            f"({first['law_name']} chỉ có {first['max_article']} Điều). Chỉ tham chiếu các điều đã đối chiếu trong LEGAL_RAG_CONTEXT."
        )
    elif unverified:
        status = "warning_unverified"
        note = (
            f"Lưu ý hậu kiểm: Văn bản/trích dẫn chưa được xác minh trong kho pháp lý nội bộ GraphAI: "
            f"{', '.join(unverified[:3])}. Cần kiểm tra văn bản quy phạm pháp luật gốc trước khi áp dụng."
        )
    elif verified:
        status = "verified"
        note = ""
    else:
        status = "no_citations"
        note = ""

    return {
        "status": status,
        "verified_citations": verified[:10],
        "unverified_citations": unverified[:10],
        "invalid_article_citations": invalid_articles[:10],
        "warning_note_vi": note,
    }


_RETRIEVER_CACHE: dict[bool, LegalRAGRetriever] = {}
_CACHE_LOCK = threading.Lock()


def get_legal_rag_retriever(*, include_extended: bool = True) -> LegalRAGRetriever:
    """Return cached singleton LegalRAGRetriever (CPU-only, safe across threads)."""
    key = bool(include_extended)
    with _CACHE_LOCK:
        cached = _RETRIEVER_CACHE.get(key)
        if cached is None:
            cached = LegalRAGRetriever(include_extended=key)
            _RETRIEVER_CACHE[key] = cached
        return cached
