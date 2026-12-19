"""CLI chạy Rule Engine 2B và đánh giá với ground truth khi được yêu cầu."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PROJECT_DIR.parents[1]
TASK_2A_DIR = PROJECT_DIR.parent / "Task_2A"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Tang_2_Graph_Engine.Task_2B.evaluation import evaluate_findings, save_report
from Tang_2_Graph_Engine.Task_2B.rules import (
    Neo4jGraphRepository,
    RuleConfig,
    RuleEngine,
)
from Tang_2_Graph_Engine.Task_2B.rules.detectors import default_detectors, production_detectors
from Tang_2_Graph_Engine.Task_2B.rules.persistence import persist_rule_result


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GraphAI Task 2B - deterministic risk rule engine"
    )
    parser.add_argument(
        "--rule",
        action="append",
        dest="rules",
        help="Chỉ chạy rule ID hoặc risk type; có thể truyền nhiều lần",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="So sánh findings với synthetic ground truth",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=TASK_2A_DIR / "synthetic_data" / "fraud_ground_truth.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_DIR / "rule_results",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Ghi lỗi từng detector và tiếp tục các rule còn lại",
    )
    parser.add_argument(
        "--include-sector-rules",
        action="store_true",
        help="Chạy thêm R101-R105 và R201-R206; ground truth hiện tại chưa gán nhãn các rule này",
    )
    parser.add_argument(
        "--min-f1",
        type=float,
        default=None,
        help="Trả exit code 2 nếu F1 tổng thấp hơn ngưỡng (chỉ với --evaluate)",
    )
    parser.add_argument(
        "--persist-findings",
        action="store_true",
        help="Ghi DetectionRun/Finding/Evidence trở lại Neo4j",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.min_f1 is not None and not 0 <= args.min_f1 <= 1:
        raise SystemExit("--min-f1 phải nằm trong khoảng 0..1")
    if args.min_f1 is not None and not args.evaluate:
        raise SystemExit("--min-f1 yêu cầu bật --evaluate")

    config = RuleConfig()
    with Neo4jGraphRepository() as repository:
        repository.verify_connectivity()
        engine = RuleEngine(
            repository,
            production_detectors() if args.include_sector_rules or args.rules else default_detectors(),
            config,
            continue_on_error=args.continue_on_error,
        )
        result = engine.run(args.rules)

    findings_payload = [finding.model_dump(mode="json") for finding in result.findings]
    summary_payload = result.summary.model_dump(mode="json")
    _write_json(args.output / "findings.json", findings_payload)
    _write_json(args.output / "run_summary.json", summary_payload)

    console = {"output": str(args.output.resolve()), "summary": summary_payload}
    if args.persist_findings:
        console["detection_run_id"] = persist_rule_result(result)
    exit_code = 0
    if args.evaluate:
        report = evaluate_findings(findings_payload, args.ground_truth)
        save_report(report, args.output / "evaluation_report.json")
        console["evaluation"] = report["overall"]
        if args.min_f1 is not None and report["overall"]["f1"] < args.min_f1:
            exit_code = 2

    print(json.dumps(console, ensure_ascii=False, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
