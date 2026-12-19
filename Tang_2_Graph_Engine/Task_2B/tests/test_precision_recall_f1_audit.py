"""Independent, audit-grade tests for Precision / Recall / F1.

The suite deliberately separates three concerns:

1. ``calculate_metrics`` arithmetic and validation;
2. ``evaluate_findings`` accounting and determinism invariants;
3. end-to-end detector scenarios with explicitly constructed fraud and benign
   examples.

No production code is modified.  The tests do not reuse the synthetic
ground-truth artefacts' claimed 100 % score as an axiom; they derive the
expected confusion matrix from independently stated scenario facts.
"""

from __future__ import annotations

import json
import math
import random
import sys
import tempfile
import unittest
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from Tang_2_Graph_Engine.Task_2B.evaluation.evaluator import (
    evaluate_findings,
    load_ground_truth,
    save_report,
)
from Tang_2_Graph_Engine.Task_2B.evaluation.metrics import calculate_metrics, safe_divide
from Tang_2_Graph_Engine.Task_2B.rules.config import RuleConfig
from Tang_2_Graph_Engine.Task_2B.rules.detectors import (
    BlacklistDetector,
    CircularInvoicingDetector,
    DuplicateInvoiceDetector,
    SharedBankDetector,
    ShellCompanyDetector,
    SplitInvoicingDetector,
    ThreeWayMatchingDetector,
)
from Tang_2_Graph_Engine.Task_2B.rules.models import RiskFinding
from Tang_2_Graph_Engine.Task_2B.rules.repository import (
    B2BInvoice,
    BlacklistMatch,
    CompanyProfile,
    DuplicateInvoiceCandidate,
    InvoiceItemFingerprint,
    InvoiceRef,
    SharedBankGroup,
    ThreeWayRecord,
    TradeEdge,
)


BASE_DATE = date(2037, 5, 17)


@dataclass
class AuditRepository:
    trade_edges_data: list[TradeEdge] = field(default_factory=list)
    shared_bank_groups_data: list[SharedBankGroup] = field(default_factory=list)
    b2b_invoices_data: list[B2BInvoice] = field(default_factory=list)
    company_profiles_data: list[CompanyProfile] = field(default_factory=list)
    duplicate_candidates_data: list[DuplicateInvoiceCandidate] = field(default_factory=list)
    blacklist_matches_data: list[BlacklistMatch] = field(default_factory=list)
    three_way_records_data: list[ThreeWayRecord] = field(default_factory=list)

    def trade_edges(self) -> list[TradeEdge]:
        return list(self.trade_edges_data)

    def shared_bank_groups(self) -> list[SharedBankGroup]:
        return list(self.shared_bank_groups_data)

    def b2b_invoices(self) -> list[B2BInvoice]:
        return list(self.b2b_invoices_data)

    def company_profiles(self) -> list[CompanyProfile]:
        return list(self.company_profiles_data)

    def duplicate_invoice_candidates(self) -> list[DuplicateInvoiceCandidate]:
        return list(self.duplicate_candidates_data)

    def blacklist_matches(self) -> list[BlacklistMatch]:
        return list(self.blacklist_matches_data)

    def three_way_records(self) -> list[ThreeWayRecord]:
        return list(self.three_way_records_data)


def independent_f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


class TestMetricArithmetic(unittest.TestCase):
    def test_zero_denominators(self) -> None:
        self.assertEqual(safe_divide(0, 0), 0.0)
        self.assertEqual(safe_divide(123, 0), 0.0)
        self.assertEqual(
            calculate_metrics(0, 0, 0),
            {"tp": 0, "fp": 0, "fn": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0},
        )

    def test_exact_small_confusion_matrices(self) -> None:
        cases = (
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
            (5, 5, 5),
            (7, 0, 3),
            (3, 7, 0),
            (0, 7, 9),
            (10, 1, 4),
            (2, 9, 1),
        )
        for tp, fp, fn in cases:
            with self.subTest(tp=tp, fp=fp, fn=fn):
                metrics = calculate_metrics(tp, fp, fn)
                expected_precision = tp / (tp + fp) if tp + fp else 0.0
                expected_recall = tp / (tp + fn) if tp + fn else 0.0
                expected_f1 = independent_f1(expected_precision, expected_recall)
                self.assertEqual(metrics["tp"], tp)
                self.assertEqual(metrics["fp"], fp)
                self.assertEqual(metrics["fn"], fn)
                self.assertAlmostEqual(metrics["precision"], expected_precision, places=12)
                self.assertAlmostEqual(metrics["recall"], expected_recall, places=12)
                self.assertAlmostEqual(metrics["f1"], expected_f1, places=12)
                self.assertTrue(0.0 <= metrics["precision"] <= 1.0)
                self.assertTrue(0.0 <= metrics["recall"] <= 1.0)
                self.assertTrue(0.0 <= metrics["f1"] <= 1.0)

    def test_randomized_counts_against_independent_formula(self) -> None:
        rng = random.Random(20261013)
        for _ in range(3000):
            tp = rng.randrange(0, 80)
            fp = rng.randrange(0, 80)
            fn = rng.randrange(0, 80)
            metrics = calculate_metrics(tp, fp, fn)
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = independent_f1(precision, recall)
            self.assertAlmostEqual(metrics["precision"], precision, places=12)
            self.assertAlmostEqual(metrics["recall"], recall, places=12)
            self.assertAlmostEqual(metrics["f1"], f1, places=12)

    def test_f1_is_symmetric_in_precision_and_recall(self) -> None:
        rng = random.Random(7)
        for _ in range(300):
            a = rng.random()
            b = rng.random()

            tp = int(round(100 * min(a, b)))
            fp = max(1, int(round(100 * (1 - a)))) if a < 1 else 0
            fn = max(1, int(round(100 * (1 - b)))) if b < 1 else 0
            m = calculate_metrics(tp, fp, fn)
            m_swapped = calculate_metrics(tp, fn, fp)
            self.assertAlmostEqual(m["precision"], m_swapped["recall"], places=12)
            self.assertAlmostEqual(m["recall"], m_swapped["precision"], places=12)
            self.assertAlmostEqual(m["f1"], m_swapped["f1"], places=12)

    def test_confusion_matrix_extremes(self) -> None:
        self.assertEqual(calculate_metrics(7, 0, 0)["f1"], 1.0)
        self.assertEqual(calculate_metrics(0, 7, 0)["f1"], 0.0)
        self.assertEqual(calculate_metrics(0, 0, 9)["f1"], 0.0)
        self.assertEqual(calculate_metrics(0, 7, 9)["f1"], 0.0)

    def test_invalid_inputs_are_rejected(self) -> None:
        invalid_values = (True, False, 1.0, "1", Decimal("1"), None, b"1", [1])
        for field_name in ("tp", "fp", "fn"):
            for value in invalid_values:
                with self.subTest(field=field_name, value=repr(value)):
                    kwargs = {"tp": 0, "fp": 0, "fn": 0}
                    kwargs[field_name] = value
                    with self.assertRaises(TypeError):
                        calculate_metrics(**kwargs)  # type: ignore[arg-type]

        for field_name in ("tp", "fp", "fn"):
            kwargs = {"tp": 0, "fp": 0, "fn": 0}
            kwargs[field_name] = -1
            with self.subTest(field=field_name), self.assertRaisesRegex(ValueError, field_name):
                calculate_metrics(**kwargs)

    def test_counts_are_returned_as_integers(self) -> None:
        for value in (0, 1, 10):
            metrics = calculate_metrics(value, value, value)
            self.assertIs(type(metrics["tp"]), int)
            self.assertIs(type(metrics["fp"]), int)
            self.assertIs(type(metrics["fn"]), int)


class TestEvaluatorAccounting(unittest.TestCase):
    def _record(self, risk_type: str, key: str, company: str = "A") -> dict[str, Any]:
        return {"risk_type": risk_type, "companies": [company], "finding_id": key}

    def test_empty_inputs(self) -> None:
        report = evaluate_findings([], [])
        self.assertEqual(report["overall"]["finding_count"], 0)
        self.assertEqual(report["overall"]["ground_truth_count"], 0)
        self.assertEqual((report["overall"]["tp"], report["overall"]["fp"], report["overall"]["fn"]), (0, 0, 0))
        self.assertEqual(report["overall"]["precision"], 0.0)
        self.assertEqual(report["overall"]["recall"], 0.0)
        self.assertEqual(report["overall"]["f1"], 0.0)
        self.assertEqual(report["per_rule"], {})

    def test_one_sided_inputs(self) -> None:
        finding = {"risk_type": "CIRCULAR_INVOICING", "companies": ["A", "B", "C"], "finding_id": "F1"}
        truth = {"risk_type": "CIRCULAR_INVOICING", "companies": ["A", "B", "C"], "ring_id": 1}
        only_findings = evaluate_findings([finding], [])
        only_truth = evaluate_findings([], [truth])
        self.assertEqual((only_findings["overall"]["tp"], only_findings["overall"]["fp"], only_findings["overall"]["fn"]), (0, 1, 0))
        self.assertEqual((only_truth["overall"]["tp"], only_truth["overall"]["fp"], only_truth["overall"]["fn"]), (0, 0, 1))
        for report in (only_findings, only_truth):
            self.assertEqual(report["overall"]["precision"], 0.0)
            self.assertEqual(report["overall"]["recall"], 0.0)
            self.assertEqual(report["overall"]["f1"], 0.0)

    def test_accounting_invariants_under_random_inputs(self) -> None:
        rng = random.Random(9001)
        risk_pool = ("CIRCULAR_INVOICING", "SHELL_COMPANY", "UNKNOWN_RISK")
        for case_index in range(250):
            finding_count = rng.randrange(0, 12)
            truth_count = rng.randrange(0, 12)
            findings = []
            truths = []
            for i in range(finding_count):
                risk = rng.choice(risk_pool)
                company = rng.choice(("A", "B", "C", "X", "Y"))
                findings.append({"risk_type": risk, "companies": [company], "finding_id": f"F-{case_index}-{i}"})
            for i in range(truth_count):
                risk = rng.choice(risk_pool)
                company = rng.choice(("A", "B", "C", "X", "Y"))
                truths.append({"risk_type": risk, "companies": [company], "ring_id": i + 1})

            report = evaluate_findings(findings, truths)
            overall = report["overall"]
            self.assertEqual(overall["finding_count"], finding_count)
            self.assertEqual(overall["ground_truth_count"], truth_count)
            tp = overall["tp"]
            fp = overall["fp"]
            fn = overall["fn"]
            self.assertGreaterEqual(tp, 0)
            self.assertLessEqual(tp, min(finding_count, truth_count))
            self.assertEqual(tp + fp, finding_count)
            self.assertEqual(tp + fn, truth_count)
            self.assertAlmostEqual(overall["precision"], tp / finding_count if finding_count else 0.0, places=12)
            self.assertAlmostEqual(overall["recall"], tp / truth_count if truth_count else 0.0, places=12)
            self.assertAlmostEqual(overall["f1"], calculate_metrics(tp, fp, fn)["f1"], places=12)

            rule_tp = sum(item["tp"] for item in report["per_rule"].values())
            rule_fp = sum(item["fp"] for item in report["per_rule"].values())
            rule_fn = sum(item["fn"] for item in report["per_rule"].values())
            self.assertEqual((rule_tp, rule_fp, rule_fn), (tp, fp, fn))
            self.assertEqual(rule_tp, len(report["matched"]))
            self.assertEqual(rule_fp, len(report["false_positives"]))
            self.assertEqual(rule_fn, len(report["false_negatives"]))
            for item in report["per_rule"].values():
                self.assertGreaterEqual(item["f1"], 0.0)
                self.assertLessEqual(item["f1"], 1.0)

    def test_per_rule_metrics_are_internally_consistent(self) -> None:
        findings = [
            {"risk_type": "CIRCULAR_INVOICING", "companies": ["A", "B", "C"], "finding_id": "F1"},
            {"risk_type": "SHELL_COMPANY", "companies": ["X"], "finding_id": "F2"},
        ]
        truths = [
            {"risk_type": "CIRCULAR_INVOICING", "companies": ["A", "B", "C"], "ring_id": 1},
        ]
        report = evaluate_findings(findings, truths)
        circular = report["per_rule"]["CIRCULAR_INVOICING"]
        shell = report["per_rule"]["SHELL_COMPANY"]
        self.assertEqual((circular["tp"], circular["fp"], circular["fn"]), (1, 0, 0))
        self.assertEqual((shell["tp"], shell["fp"], shell["fn"]), (0, 1, 0))
        self.assertEqual(calculate_metrics(1, 0, 0), {k: circular[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")})

    def test_cross_risk_type_never_matches(self) -> None:
        finding = {"risk_type": "CIRCULAR_INVOICING", "companies": ["A", "B", "C"], "finding_id": "F"}
        truth = {"risk_type": "SHELL_COMPANY", "companies": ["A", "B", "C"], "cluster_id": 1}
        report = evaluate_findings([finding], [truth])
        self.assertEqual((report["overall"]["tp"], report["overall"]["fp"], report["overall"]["fn"]), (0, 1, 1))

    def test_duplicate_findings_cannot_claim_one_truth_twice(self) -> None:
        findings = [
            {"risk_type": "CIRCULAR_INVOICING", "companies": ["A", "B", "C"], "finding_id": "F1"},
            {"risk_type": "CIRCULAR_INVOICING", "companies": ["A", "B", "C"], "finding_id": "F2"},
        ]
        truths = [
            {"risk_type": "CIRCULAR_INVOICING", "companies": ["A", "B", "C"], "ring_id": 1}
        ]
        report = evaluate_findings(findings, truths)
        self.assertEqual((report["overall"]["tp"], report["overall"]["fp"], report["overall"]["fn"]), (1, 1, 0))
        self.assertAlmostEqual(report["overall"]["precision"], 0.5, places=12)
        self.assertAlmostEqual(report["overall"]["f1"], 2.0 / 3.0, places=12)

    def test_one_finding_cannot_claim_two_identical_truths(self) -> None:
        findings = [
            {"risk_type": "SHELL_COMPANY", "companies": ["A", "B", "C"], "finding_id": "F1"}
        ]
        truths = [
            {"risk_type": "SHELL_COMPANY", "companies": ["A", "B", "C"], "cluster_id": 1},
            {"risk_type": "SHELL_COMPANY", "companies": ["A", "B", "C"], "cluster_id": 2},
        ]
        report = evaluate_findings(findings, truths)
        self.assertEqual((report["overall"]["tp"], report["overall"]["fp"], report["overall"]["fn"]), (1, 0, 1))
        self.assertAlmostEqual(report["overall"]["recall"], 0.5, places=12)
        self.assertAlmostEqual(report["overall"]["f1"], 2.0 / 3.0, places=12)

    def test_input_order_does_not_change_report(self) -> None:
        findings = [
            {"risk_type": "CIRCULAR_INVOICING", "companies": ["D", "E", "F"], "finding_id": "F2"},
            {"risk_type": "CIRCULAR_INVOICING", "companies": ["A", "B", "C"], "finding_id": "F1"},
        ]
        truths = [
            {"risk_type": "CIRCULAR_INVOICING", "companies": ["D", "E", "F"], "ring_id": 2},
            {"risk_type": "CIRCULAR_INVOICING", "companies": ["A", "B", "C"], "ring_id": 1},
        ]
        baseline = evaluate_findings(findings, truths)
        rng = random.Random(1234)
        for _ in range(20):
            shuffled_findings = list(findings)
            shuffled_truths = list(truths)
            rng.shuffle(shuffled_findings)
            rng.shuffle(shuffled_truths)
            self.assertEqual(evaluate_findings(shuffled_findings, shuffled_truths), baseline)

    def test_container_wrappers_single_records_and_generators(self) -> None:
        finding = {"risk_type": "CIRCULAR_INVOICING", "companies": ["A", "B", "C"], "finding_id": "FW"}
        truth = {"risk_type": "CIRCULAR_INVOICING", "companies": ["A", "B", "C"], "ring_id": 1}
        wrapper = evaluate_findings({"findings": [finding]}, {"scenarios": [truth]})
        generator = evaluate_findings((record for record in [finding]), (record for record in [truth]))
        single = evaluate_findings(finding, truth)
        self.assertEqual(wrapper, generator)
        self.assertEqual(wrapper, single)

    def test_json_serializability(self) -> None:
        finding_record = {
            "risk_type": "CIRCULAR_INVOICING",
            "companies": {"A", "B", "C"},
            "invoices": (),
            "finding_id": "FS",
            "when": BASE_DATE,
            "amount": Decimal("12.34"),
        }
        truth = {"risk_type": "CIRCULAR_INVOICING", "companies": ["A", "B", "C"], "ring_id": 1}
        report = evaluate_findings([finding_record], [truth])
        self.assertEqual(report["overall"]["tp"], 1)
        serialized = json.dumps(report, ensure_ascii=False, allow_nan=False)
        self.assertIn("FS", serialized)

    def test_malformed_inputs_raise_clear_errors(self) -> None:
        with self.assertRaisesRegex(TypeError, r"findings\[1\]"):
            evaluate_findings([{"risk_type": "X"}, 123], [])
        with self.assertRaisesRegex(TypeError, r"ground_truth\[0\]"):
            evaluate_findings([], ["not-an-object"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.json"
            path.write_text('{"broken": ', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid ground-truth JSON"):
                load_ground_truth(path)

    def test_save_report_determinism(self) -> None:
        report = {"message": "Dữ liệu thử độc lập", "when": BASE_DATE, "amount": Decimal("7.25"), "tokens": {"z", "a"}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = save_report(report, root / "deep" / "first.json")
            second = save_report(report, root / "second.json")
            first_bytes = first.read_bytes()
            second_bytes = second.read_bytes()
            self.assertEqual(first_bytes, second_bytes)
            self.assertTrue(first_bytes.endswith(b"\n"))
            self.assertIn("Dữ liệu thử độc lập", first.read_text(encoding="utf-8"))


class TestDetectorMetricScenarios(unittest.TestCase):
    """Each scenario defines its own fraud facts independently of any detector output."""

    def _evaluate_detector(
        self,
        detector: Any,
        repository: AuditRepository,
        config: RuleConfig,
        ground_truth: list[dict[str, Any]],
    ) -> dict[str, Any]:
        findings = [item.model_dump(mode="json") for item in detector.detect(repository, config)]
        return evaluate_findings(findings, ground_truth)

    def test_circular_true_positive(self) -> None:
        nodes = ["C1", "C2", "C3"]
        edges = []
        for i in range(3):
            seller, buyer = nodes[i], nodes[(i + 1) % 3]
            edges.append(
                TradeEdge(
                    seller,
                    buyer,
                    tuple(InvoiceRef(f"CIRC-{i}-{j}", BASE_DATE + timedelta(days=j), 1_000_000) for j in range(2)),
                )
            )
        repository = AuditRepository(trade_edges_data=edges)
        report = self._evaluate_detector(
            CircularInvoicingDetector(),
            repository,
            RuleConfig(),
            [{"risk_type": "CIRCULAR_INVOICING", "companies": nodes}],
        )
        self.assertEqual(len(report["matched"]), 1)
        self.assertEqual((report["overall"]["tp"], report["overall"]["fp"], report["overall"]["fn"]), (1, 0, 0))
        self.assertEqual(report["overall"]["precision"], 1.0)
        self.assertEqual(report["overall"]["recall"], 1.0)
        self.assertEqual(report["overall"]["f1"], 1.0)

    def test_circular_adversarial_large_ring_is_detected(self) -> None:
        """The production configuration supports a seven-node temporal cycle."""
        nodes = [f"R{i}" for i in range(7)]
        edges = []
        for i in range(7):
            edges.append(
                TradeEdge(
                    nodes[i],
                    nodes[(i + 1) % 7],
                    (InvoiceRef(f"NODE-{i}", BASE_DATE, 1_000_000), InvoiceRef(f"NODE-{i}-2", BASE_DATE, 1_000_000)),
                )
            )
        repository = AuditRepository(trade_edges_data=edges)
        detector = CircularInvoicingDetector()
        findings = detector.detect(repository, RuleConfig())
        self.assertEqual(len(findings), 1)
        metrics = calculate_metrics(tp=1, fp=0, fn=0)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["f1"], 1.0)

    def test_shared_bank_true_positive(self) -> None:
        repository = AuditRepository(
            shared_bank_groups_data=[SharedBankGroup("ACC-1", "Bank", ("A", "B", "C"))]
        )
        report = self._evaluate_detector(
            SharedBankDetector(),
            repository,
            RuleConfig(),
            [{"risk_type": "SHARED_BANK_COLLUSION", "companies": ["A", "B", "C"], "shared_account": "ACC-1"}],
        )
        self.assertEqual((report["overall"]["tp"], report["overall"]["fp"], report["overall"]["fn"]), (1, 0, 0))

    def test_split_true_positive(self) -> None:
        invoices = [
            B2BInvoice(f"S{i}", "SELLER", "BUYER", BASE_DATE + timedelta(days=i), total_amount=500, total_before_tax=400)
            for i in range(3)
        ]
        repository = AuditRepository(b2b_invoices_data=invoices)
        config = RuleConfig(split_invoice_threshold=1000.0, split_window_days=7, split_min_invoice_count=3)
        report = self._evaluate_detector(
            SplitInvoicingDetector(),
            repository,
            config,
            [{"risk_type": "SPLIT_INVOICING", "companies": ["SELLER", "BUYER"], "invoices": ["S0", "S1", "S2"], "seller_tax_id": "SELLER", "buyer_tax_id": "BUYER"}],
        )
        self.assertEqual((report["overall"]["tp"], report["overall"]["fp"], report["overall"]["fn"]), (1, 0, 0))

    def test_shell_true_positive(self) -> None:
        profiles = [CompanyProfile(f"SH{i}", "name", "Addr", "Dir", 100.0, BASE_DATE, True, (), 10, 1000, 0, 0) for i in range(3)]
        repository = AuditRepository(company_profiles_data=profiles)
        report = self._evaluate_detector(
            ShellCompanyDetector(),
            repository,
            RuleConfig(),
            [{"risk_type": "SHELL_COMPANY", "companies": [f"SH{i}" for i in range(3)]}],
        )
        self.assertEqual((report["overall"]["tp"], report["overall"]["fp"], report["overall"]["fn"]), (1, 0, 0))

    def test_duplicate_true_positive(self) -> None:
        item = InvoiceItemFingerprint(1, "SKU", "Name", "piece", 1, 100, 100, "10%")
        candidates = [
            DuplicateInvoiceCandidate("K1", "SELLER", "BUYER", BASE_DATE, 100, 10, 110, (item,)),
            DuplicateInvoiceCandidate("K2", "SELLER", "BUYER", BASE_DATE, 100, 10, 110, (item,)),
        ]
        repository = AuditRepository(duplicate_candidates_data=candidates)
        report = self._evaluate_detector(
            DuplicateInvoiceDetector(),
            repository,
            RuleConfig(),
            [{"risk_type": "DUPLICATE_INVOICE", "invoices": ["K1", "K2"]}],
        )
        self.assertEqual((report["overall"]["tp"], report["overall"]["fp"], report["overall"]["fn"]), (1, 0, 0))

    def test_blacklist_true_positive(self) -> None:
        repository = AuditRepository(
            blacklist_matches_data=[BlacklistMatch("E1", "T1", "Co", "ACTIVE", "SRC", BASE_DATE, "reason", ("INV",))]
        )
        report = self._evaluate_detector(
            BlacklistDetector(),
            repository,
            RuleConfig(),
            [{"risk_type": "BLACKLISTED_COMPANY", "companies": ["T1"], "entry_key": "E1"}],
        )
        self.assertEqual((report["overall"]["tp"], report["overall"]["fp"], report["overall"]["fn"]), (1, 0, 0))

    def test_three_way_true_positive(self) -> None:
        repository = AuditRepository(
            three_way_records_data=[ThreeWayRecord("I1", 100, "SELLER", "BUYER", "PO1", 200, None, None)]
        )
        report = self._evaluate_detector(
            ThreeWayMatchingDetector(),
            repository,
            RuleConfig(),
            [{"risk_type": "THREE_WAY_MISMATCH", "invoices": ["I1"], "po_number": "PO1"}],
        )
        self.assertEqual((report["overall"]["tp"], report["overall"]["fp"], report["overall"]["fn"]), (1, 0, 0))

    def test_benign_inputs_produce_zero_findings(self) -> None:
        perfect = AuditRepository(
            three_way_records_data=[ThreeWayRecord("OK", 100, "S", "B", "PO", 100, "GR", 100)]
        )
        findings = ThreeWayMatchingDetector().detect(perfect, RuleConfig())
        self.assertEqual(findings, [])
        metrics = calculate_metrics(tp=0, fp=0, fn=0)
        self.assertEqual(metrics["precision"], 0.0)
        self.assertEqual(metrics["recall"], 0.0)
        self.assertEqual(metrics["f1"], 0.0)


class TestBaselineArtifacts(unittest.TestCase):
    def test_synthetic_baseline_if_available(self) -> None:
        gt_path = (
            PROJECT_ROOT
            / "Tang_2_Graph_Engine"
            / "Task_2A"
            / "synthetic_data"
            / "fraud_ground_truth.json"
        )
        findings_path = (
            PROJECT_ROOT
            / "Tang_2_Graph_Engine"
            / "Task_2B"
            / "rule_results"
            / "findings.json"
        )
        if not (gt_path.exists() and findings_path.exists()):
            self.skipTest("Synthetic baseline artefacts are not present.")

        findings_data = json.loads(findings_path.read_text(encoding="utf-8"))
        ground_truth = load_ground_truth(gt_path)
        report = evaluate_findings(findings_data, ground_truth)
        overall = report["overall"]
        print("\n[BASELINE] records=%d findings=%d TP=%d FP=%d FN=%d P=%.4f R=%.4f F1=%.4f"
              % (overall["ground_truth_count"], overall["finding_count"], overall["tp"], overall["fp"], overall["fn"],
                 overall["precision"], overall["recall"], overall["f1"]))
        self.assertEqual(overall["tp"], 50)
        self.assertEqual(overall["fp"], 0)
        self.assertEqual(overall["fn"], 0)
        self.assertEqual(overall["precision"], 1.0)
        self.assertEqual(overall["recall"], 1.0)
        self.assertEqual(overall["f1"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
