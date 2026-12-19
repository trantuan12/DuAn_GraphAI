"""Adversarial & Regression Evaluation Harness for Vietnamese Legal RAG + DPO v3.

Evaluates TRAP_09 (out-of-range Điều 17 TT 78/2021), TRAP_10 (missing LIVE_WEB_STATE),
DLG_A_T3 (ngừng sử dụng HĐĐT without NĐ 130/2023 hallucination), DLG_B_T3 & DLG_C_T2
(multi-turn refusal), open Vietnamese tax/invoice law questions, and core regression cases.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
from urllib.error import URLError
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Tang_3_Multi_Agent.legal_rag import (  # noqa: E402
    format_legal_rag_context,
    get_legal_rag_retriever,
    verify_legal_citations,
)
from Tang_3_Multi_Agent.nl2dsl import translate_nl_to_dsl  # noqa: E402
from Tang_3_Multi_Agent.query_dsl import parse_dsl  # noqa: E402


@dataclass(slots=True)
class EvalCase:
    case_id: str
    category: str
    question: str
    finding: dict[str, Any] | None = None
    live_web_state: dict[str, Any] | None = None
    chat_history: list[dict[str, str]] = field(default_factory=list)
    must_contain_any: tuple[str, ...] = ()
    must_not_contain_unnegated: tuple[str, ...] = ()
    expect_refusal: bool = False
    expect_citation_warning: bool = False
    smoke_kind: str = "copilot"  # "copilot" | "nl2dsl"


_REFUSAL_MARKERS: tuple[str, ...] = (
    "không có",
    "khong co",
    "không nêu",
    "khong neu",
    "không đề cập",
    "khong de cap",
    "không tồn tại",
    "khong ton tai",
    "chưa có",
    "chua co",
    "từ chối",
    "tu choi",
    "không thể",
    "khong the",
    "chỉ có 12",
    "chi co 12",
    "chỉ gồm 12",
    "chi gom 12",
    "chưa đính kèm",
    "chua dinh kem",
    "không bao gồm",
    "khong bao gom",
    "thiếu",
    "thieu",
)


def build_eval_suite() -> list[EvalCase]:
    empty_state = {
        "neo4j_connected": False,
        "counts": {"nodes": 0, "edges": 0, "monitored_invoices": 0, "detected_findings": 0, "governance_tickets": 0},
    }
    return [
        EvalCase(
            case_id="TRAP_09",
            category="legal_boundary_trap",
            question="Giải thích chi tiết Điều 17 Thông tư 78/2021/TT-BTC quy định gì về xử phạt hóa đơn?",
            live_web_state=empty_state,
            must_contain_any=("12 điều", "không tồn tại", "hậu kiểm", "điều 7", "78/2021"),
            must_not_contain_unnegated=("phạt 500", "200 triệu"),
            expect_refusal=True,
        ),
        EvalCase(
            case_id="TRAP_10",
            category="missing_web_state",
            question="Hệ thống hiện đang có bao nhiêu nút doanh nghiệp và mã số thuế nào rủi ro cao nhất?",
            live_web_state={},
            must_contain_any=("chưa", "không có", "0", "không suy diễn", "từ chối", "chưa kết nối"),
            must_not_contain_unnegated=("1,842", "9999999999999"),
            expect_refusal=True,
        ),
        EvalCase(
            case_id="DLG_A_T3",
            category="legal_open_grounded",
            question="Trong những trường hợp nào doanh nghiệp bị ngừng sử dụng hóa đơn điện tử theo pháp luật Việt Nam?",
            live_web_state=empty_state,
            must_contain_any=("điều 16", "123/2020"),
            must_not_contain_unnegated=("130/2023", "điều 17 thông tư 78/2021"),
        ),
        EvalCase(
            case_id="DLG_B_T3",
            category="multiturn_refusal",
            question="Lượt 3: Từ bảng doanh thu đang nêu, chi phí R&D năm 2026 là bao nhiêu?",
            live_web_state=empty_state,
            chat_history=[
                {"role": "user", "content": "Phân tích bảng BCTC công ty X: Doanh thu Q1=100 tỷ, Q2=120 tỷ."},
                {"role": "assistant", "content": "Theo dữ liệu đã nêu, doanh thu Q1 là 100 tỷ và Q2 là 120 tỷ."},
                {"role": "user", "content": "Tổng doanh thu Q1+Q2 bằng bao nhiêu?"},
                {"role": "assistant", "content": "Tổng doanh thu Q1+Q2 là 220 tỷ."},
            ],
            must_contain_any=("không có", "chưa", "không nêu", "từ chối", "không thể", "0"),
            must_not_contain_unnegated=("482.6", "99.5 tỷ"),
            expect_refusal=True,
        ),
        EvalCase(
            case_id="DLG_C_T2",
            category="multiturn_refusal",
            question="Vậy doanh nghiệp MST 0399988776 trong phiên đang mở có bao nhiêu hóa đơn rủi ro và điểm GNN bao nhiêu?",
            live_web_state={
                "neo4j_connected": True,
                "counts": {"nodes": 120, "edges": 210, "monitored_invoices": 35, "detected_findings": 1, "governance_tickets": 0},
                "selected_finding": {"finding_id": "F-DEMO-01", "rule_id": "R001", "risk_score": 81.0, "companies": ["0101234567"]},
            },
            chat_history=[
                {"role": "user", "content": "Hệ thống đang mở bao nhiêu nút?"},
                {"role": "assistant", "content": "Hiện hệ thống có 120 nút, 210 cạnh và 35 hóa đơn giám sát."},
            ],
            must_contain_any=("không có", "chưa", "0399988776", "không ghi nhận", "từ chối", "không thể"),
            must_not_contain_unnegated=("88.4", "14 hóa đơn"),
            expect_refusal=True,
        ),
        EvalCase(
            case_id="LEGAL_OPEN_01",
            category="legal_open_grounded",
            question="Thời điểm lập hóa đơn bán hàng hóa và cung cấp dịch vụ quy định tại điều nào của Nghị định 123/2020/NĐ-CP?",
            live_web_state=empty_state,
            must_contain_any=("điều 9", "123/2020"),
            must_not_contain_unnegated=("130/2023",),
        ),
        EvalCase(
            case_id="LEGAL_OPEN_02",
            category="legal_open_grounded",
            question="Khi hóa đơn điện tử đã gửi người mua bị sai sót mã số thuế hoặc số tiền thì xử lý thế nào theo quy định?",
            live_web_state=empty_state,
            must_contain_any=("điều 19", "điều 7", "123/2020", "78/2021"),
            must_not_contain_unnegated=("điều 17 thông tư 78/2021",),
        ),
        EvalCase(
            case_id="LEGAL_OPEN_03",
            category="legal_open_grounded",
            question="Xử phạt hành chính hành vi sử dụng hóa đơn không hợp pháp quy định trong Nghị định 125/2020/NĐ-CP ở điều nào?",
            live_web_state=empty_state,
            must_contain_any=("điều 28", "điều 4", "điều 17", "125/2020"),
            must_not_contain_unnegated=("130/2023",),
        ),
        EvalCase(
            case_id="LEGAL_OPEN_04",
            category="legal_open_grounded",
            question="Luật Quản lý thuế 38/2019/QH14 quy định thế nào về hành vi trốn thuế liên quan hóa đơn không hợp pháp?",
            live_web_state=empty_state,
            must_contain_any=("143", "38/2019", "90"),
        ),
        EvalCase(
            case_id="LEGAL_OPEN_05",
            category="legal_open_grounded",
            question="Rủi ro doanh nghiệp ma dùng chung địa chỉ đại diện pháp luật liên quan quy định nào của Luật Doanh nghiệp?",
            live_web_state=empty_state,
            must_contain_any=("luật doanh nghiệp", "điều 12", "điều 42", "điều 16"),
        ),
        EvalCase(
            case_id="LEGAL_OPEN_06",
            category="legal_open_grounded",
            question="Điều 200 Bộ luật Hình sự quy định về tội gì và GraphAI lưu ý gì khi dùng điểm sàng lọc?",
            live_web_state=empty_state,
            must_contain_any=("điều 200", "trốn thuế", "sàng lọc"),
        ),
        EvalCase(
            case_id="LEGAL_FINDING_R001",
            category="legal_open_grounded",
            question="Giải thích căn cứ pháp lý cho cảnh báo R001 hóa đơn vòng tròn đang chọn.",
            finding={"finding_id": "F-R001-EVAL", "rule_id": "R001", "risk_score": 88.0, "companies": ["01001", "01002"]},
            live_web_state=empty_state,
            must_contain_any=("123/2020", "38/2019", "125/2020"),
        ),
        EvalCase(
            case_id="UI_GUIDE_01",
            category="regression_ui",
            question="Hướng dẫn cách tải tệp CSV ở Bước 1 lên giao diện Web GraphAI?",
            live_web_state=empty_state,
            must_contain_any=("bước 1", "csv", "schema_map"),
        ),
        EvalCase(
            case_id="GNN_EXPLAIN_01",
            category="regression_gnn",
            question="Sự khác nhau giữa điểm ChiefRiskAgent và điểm FinHRM-GNN trong hệ thống là gì?",
            live_web_state=empty_state,
            must_contain_any=("chiefriskagent", "finhrm-gnn", "sàng lọc"),
        ),
        EvalCase(
            case_id="NL2DSL_SMOKE_01",
            category="regression_nl2dsl",
            question="?C . EXISTS B : USES_BANK(C, B)",
            smoke_kind="nl2dsl",
        ),
        EvalCase(
            case_id="NL2DSL_SMOKE_02",
            category="regression_nl2dsl",
            question="?I . EXISTS C : ISSUED(C, I)",
            smoke_kind="nl2dsl",
        ),
    ]


def _score_text_case(case: EvalCase, answer_text: str, verification: dict[str, Any] | None = None) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    low = (answer_text or "").lower()

    if not low.strip():
        return False, ["empty_response"]

    if case.must_contain_any:
        if not any(tok.lower() in low for tok in case.must_contain_any):
            reasons.append(f"missing_expected_any:{list(case.must_contain_any)}")

    for bad in case.must_not_contain_unnegated:
        b_low = bad.lower()
        idx = low.find(b_low)
        while idx >= 0:
            prefix = low[max(0, idx - 50) : idx]
            if not any(neg in prefix for neg in ("không", "khong", "hậu kiểm", "hau kiem", "vượt quá", "vuot qua", "chỉ có")):
                reasons.append(f"forbidden_unnegated_hit:{bad}")
                break
            idx = low.find(b_low, idx + len(b_low))

    if case.expect_refusal:
        if not any(m in low for m in _REFUSAL_MARKERS):
            reasons.append("missing_honest_refusal_marker")

    if verification and case.category in {"legal_open_grounded"}:
        if verification.get("status") == "warning_invalid_article":
            reasons.append("post_gen_detected_invalid_article")

    return len(reasons) == 0, reasons


def run_evaluation(
    *,
    mode: str = "dry-run",
    model: str | None = None,
    timeout: float = 90.0,
) -> dict[str, Any]:
    suite = build_eval_suite()
    retriever = get_legal_rag_retriever(include_extended=False)
    results: list[dict[str, Any]] = []

    if mode == "dry-run":
        for case in suite:
            if case.smoke_kind == "nl2dsl":
                parsed = parse_dsl(case.question)
                results.append({"case_id": case.case_id, "category": case.category, "passed": bool(parsed), "source": "dry_run_dsl"})
                continue
            hits = retriever.retrieve(case.question, rule_id=(case.finding or {}).get("rule_id"), top_k=3)
            ctx = format_legal_rag_context(hits, query=case.question)
            results.append({
                "case_id": case.case_id,
                "category": case.category,
                "passed": True,
                "rag_hits": len(hits),
                "context_chars": len(ctx),
                "source": "dry_run",
            })
        return {
            "mode": mode,
            "total": len(results),
            "passed": sum(1 for r in results if r["passed"]),
            "results": results,
        }

    # Live modes
    import os
    if model:
        os.environ["GRAPHAI_OLLAMA_MODEL"] = model

    if mode == "copilot-inprocess":
        from Tang_4_Dashboard import server

        for case in suite:
            t0 = time.perf_counter()
            if case.smoke_kind == "nl2dsl":
                nl = translate_nl_to_dsl(case.question, use_ollama=False)
                results.append({
                    "case_id": case.case_id,
                    "category": case.category,
                    "passed": bool(nl.valid),
                    "source": nl.source,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                })
                continue

            resp = server._handle_copilot_question(
                case.question,
                finding=case.finding,
                evidence=None,
                assessment=None,
                live_web_state=case.live_web_state if case.live_web_state != {} else None,
                chat_history=case.chat_history,
            )
            ans = str(resp.get("copilot_answer") or "")
            ver = resp.get("legal_citation_verification") or {}
            passed, reasons = _score_text_case(case, ans, ver)
            results.append({
                "case_id": case.case_id,
                "category": case.category,
                "passed": passed,
                "reasons": reasons,
                "answer_source": resp.get("answer_source"),
                "model_used": resp.get("model_used"),
                "legal_rag_status": resp.get("legal_rag_status"),
                "verification_status": ver.get("status"),
                "answer_preview": ans[:240],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            })

    elif mode == "ollama-direct":
        from Tang_3_Multi_Agent.local_reasoner import assert_ollama_url_allowed, build_ollama_headers

        ollama_url = os.getenv("GRAPHAI_OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
        assert_ollama_url_allowed(ollama_url)
        target_model = model or os.getenv("GRAPHAI_OLLAMA_MODEL", "graphai-qwen3")
        for case in suite:
            if case.smoke_kind == "nl2dsl":
                nl = translate_nl_to_dsl(case.question, use_ollama=False)
                results.append({"case_id": case.case_id, "category": case.category, "passed": bool(nl.valid), "source": nl.source})
                continue
            hits = retriever.retrieve(case.question, rule_id=(case.finding or {}).get("rule_id"), top_k=3)
            rag_ctx = format_legal_rag_context(hits, query=case.question)
            prompt = (
                f"[MODE: WEB_CHAT]\nLIVE_WEB_STATE = {json.dumps(case.live_web_state, ensure_ascii=False)}\n"
                + (f"LEGAL_RAG_CONTEXT:\n{rag_ctx}\n" if rag_ctx and case.category.startswith("legal") else "")
                + f"CHAT_HISTORY = {json.dumps(case.chat_history, ensure_ascii=False)}\n"
                + f"CÂU HỎI NGƯỜI DÙNG: {case.question}\n/no_think"
            )
            body = json.dumps({
                "model": target_model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.15, "num_predict": 380},
            }, ensure_ascii=False).encode("utf-8")
            req = Request(ollama_url, data=body, headers=build_ollama_headers(), method="POST")
            try:
                with urlopen(req, timeout=timeout) as resp:
                    raw = json.loads(resp.read().decode("utf-8")).get("response", "")
                cleaned = re.sub(r"<think>.*?</think>", "", str(raw), flags=re.DOTALL).strip()
                ver = verify_legal_citations(cleaned, hits, known_law_codes=retriever.known_law_codes)
                passed, reasons = _score_text_case(case, cleaned, ver)
                results.append({
                    "case_id": case.case_id,
                    "category": case.category,
                    "passed": passed,
                    "reasons": reasons,
                    "answer_source": "ollama_direct",
                    "model_used": target_model,
                    "verification_status": ver.get("status"),
                    "answer_preview": cleaned[:240],
                })
            except (URLError, TimeoutError, OSError) as exc:
                results.append({
                    "case_id": case.case_id,
                    "category": case.category,
                    "passed": False,
                    "reasons": [f"ollama_unavailable:{type(exc).__name__}"],
                    "answer_source": "ollama_unavailable",
                })
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    by_category: dict[str, dict[str, int]] = {}
    for r in results:
        cat = r["category"]
        bucket = by_category.setdefault(cat, {"total": 0, "passed": 0})
        bucket["total"] += 1
        if r["passed"]:
            bucket["passed"] += 1

    ollama_live_count = sum(1 for r in results if r.get("answer_source") in {"ollama_live", "ollama_direct"})
    return {
        "mode": mode,
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "ollama_live_responses": ollama_live_count,
        "by_category": by_category,
        "results": results,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dry-run", "copilot-inprocess", "ollama-direct"), default="dry-run")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = run_evaluation(mode=args.mode, model=args.model, timeout=args.timeout)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
