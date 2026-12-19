"""Independent adversarial tests for Task 2B."""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from Tang_2_Graph_Engine.Task_2B.evaluation import (  # noqa: E402
    calculate_metrics,
    evaluate_findings,
    load_ground_truth,
    safe_divide,
    save_report,
)
from Tang_2_Graph_Engine.Task_2B.rules import (  # noqa: E402
    B2BInvoice,
    BlacklistMatch,
    CompanyProfile,
    DuplicateInvoiceCandidate,
    GraphRepository,
    InvoiceItemFingerprint,
    InvoiceRef,
    RiskFinding,
    RuleConfig,
    RuleDetector,
    RuleEngine,
    Severity,
    SharedBankGroup,
    ThreeWayRecord,
    TradeEdge,
)
from Tang_2_Graph_Engine.Task_2B.rules.detectors import (  # noqa: E402
    BlacklistDetector,
    CircularInvoicingDetector,
    DuplicateInvoiceDetector,
    SharedBankDetector,
    ShellCompanyDetector,
    SplitInvoicingDetector,
    ThreeWayMatchingDetector,
    default_detectors,
)


BASE_DATE = date(2037, 5, 17)


@dataclass(slots=True)
class MemoryRepository:
    """Pure in-memory repository with an optional access guard.

    ``allowed_method`` makes a test fail immediately if a detector reads a
    graph view outside its contract.  Returning a copy prevents detectors from
    mutating the fixture and hiding order-dependent bugs between runs.
    """

    trade_edges_data: list[TradeEdge] = field(default_factory=list)
    shared_bank_groups_data: list[SharedBankGroup] = field(default_factory=list)
    b2b_invoices_data: list[B2BInvoice] = field(default_factory=list)
    company_profiles_data: list[CompanyProfile] = field(default_factory=list)
    duplicate_candidates_data: list[DuplicateInvoiceCandidate] = field(
        default_factory=list
    )
    blacklist_matches_data: list[BlacklistMatch] = field(default_factory=list)
    three_way_records_data: list[ThreeWayRecord] = field(default_factory=list)
    allowed_method: str | None = None
    calls: list[str] = field(default_factory=list)

    def _fetch(self, method: str, values: Sequence[Any]) -> list[Any]:
        self.calls.append(method)
        if self.allowed_method is not None and method != self.allowed_method:
            raise AssertionError(
                f"Detector accessed {method!r}; only {self.allowed_method!r} is allowed"
            )
        return list(values)

    def trade_edges(self) -> list[TradeEdge]:
        return self._fetch("trade_edges", self.trade_edges_data)

    def shared_bank_groups(self) -> list[SharedBankGroup]:
        return self._fetch("shared_bank_groups", self.shared_bank_groups_data)

    def b2b_invoices(self) -> list[B2BInvoice]:
        return self._fetch("b2b_invoices", self.b2b_invoices_data)

    def company_profiles(self) -> list[CompanyProfile]:
        return self._fetch("company_profiles", self.company_profiles_data)

    def duplicate_invoice_candidates(self) -> list[DuplicateInvoiceCandidate]:
        return self._fetch(
            "duplicate_invoice_candidates", self.duplicate_candidates_data
        )

    def blacklist_matches(self) -> list[BlacklistMatch]:
        return self._fetch("blacklist_matches", self.blacklist_matches_data)

    def three_way_records(self) -> list[ThreeWayRecord]:
        return self._fetch("three_way_records", self.three_way_records_data)


def _invoice_ref(
    key: str,
    *,
    amount: float = 125_000.0,
    issue_date: date | None = BASE_DATE,
) -> InvoiceRef:
    return InvoiceRef(invoice_key=key, issue_date=issue_date, total_amount=amount)


def _edge(
    seller: str,
    buyer: str,
    *,
    count: int = 2,
    amount: float = 125_000.0,
    prefix: str | None = None,
) -> TradeEdge:
    stem = prefix or f"{seller}-{buyer}"
    invoices = tuple(
        _invoice_ref(
            f"{stem}-{index:02d}",
            amount=amount,
            issue_date=BASE_DATE + timedelta(days=index),
        )
        for index in range(1, count + 1)
    )
    return TradeEdge(seller_tax_id=seller, buyer_tax_id=buyer, invoices=invoices)


def _cycle_edges(nodes: Sequence[str], *, count: int = 2) -> list[TradeEdge]:
    return [
        _edge(nodes[index], nodes[(index + 1) % len(nodes)], count=count)
        for index in range(len(nodes))
    ]


def _b2b(
    key: str,
    day: int,
    before_tax: float | None,
    *,
    seller: str = "SELLER-X7",
    buyer: str = "BUYER-Q9",
    total_amount: float | None = None,
    issue_date: date | None | object = ...,
) -> B2BInvoice:
    resolved_date = BASE_DATE + timedelta(days=day) if issue_date is ... else issue_date
    resolved_total = (
        float(before_tax or 0) * 1.1 if total_amount is None else total_amount
    )
    return B2BInvoice(
        invoice_key=key,
        seller_tax_id=seller,
        buyer_tax_id=buyer,
        issue_date=resolved_date,  # type: ignore[arg-type]
        total_amount=resolved_total,
        total_before_tax=before_tax,
        invoice_number=f"NO-{key}",
        invoice_series="ZX/37E",
    )


def _profile(
    tax_id: str,
    *,
    address: str | None = "42 Orbit Road",
    director: str | None = "Alex Nova",
    capital: float | None = 100.0,
    outgoing: float = 700.0,
    incoming: float = 300.0,
    registered_day: int = 0,
) -> CompanyProfile:
    return CompanyProfile(
        tax_id=tax_id,
        name=f"Independent company {tax_id}",
        address=address,
        director_name=director,
        charter_capital=capital,
        registration_date=BASE_DATE + timedelta(days=registered_day),
        is_active=True,
        bank_accounts=(f"ACC-{tax_id}",),
        outgoing_invoice_count=7,
        outgoing_total_amount=outgoing,
        incoming_invoice_count=3,
        incoming_total_amount=incoming,
    )


def _item(
    *,
    line: int = 1,
    code: str | None = "SKU-X",
    name: str | None = "Quantum Widget",
    unit: str | None = "piece",
    quantity: float | None = 1.0,
    unit_price: float | None = 100.0,
    total: float | None = 100.0,
    tax_rate: str | None = "10%",
) -> InvoiceItemFingerprint:
    return InvoiceItemFingerprint(
        line_number=line,
        item_code=code,
        item_name=name,
        unit=unit,
        quantity=quantity,
        unit_price=unit_price,
        total_amount=total,
        tax_rate=tax_rate,
    )


def _duplicate(
    key: str,
    *,
    seller: str = "SELL-DUP-X",
    buyer: str = "BUY-DUP-Y",
    issue_date: date | None = BASE_DATE,
    amount: float | None = 100.0,
    tax: float | None = None,
    total: float | None = None,
    items: tuple[InvoiceItemFingerprint, ...] | None = None,
) -> DuplicateInvoiceCandidate:
    resolved_tax = None if amount is None else amount * 0.1
    resolved_total = 0.0 if amount is None else amount * 1.1
    resolved_items = (
        (_item(unit_price=amount, total=amount),)
        if items is None
        else items
    )
    return DuplicateInvoiceCandidate(
        invoice_key=key,
        seller_tax_id=seller,
        buyer_tax_id=buyer,
        issue_date=issue_date,
        total_before_tax=amount,
        total_tax=resolved_tax if tax is None else tax,
        total_amount=resolved_total if total is None else total,
        items=resolved_items,
    )


def _blacklist(
    entry: str = "ENTRY-Z9",
    tax_id: str = "TAX-BL-77",
    *,
    invoices: tuple[str, ...] = ("BL-I-2", "BL-I-1"),
    source: str | None = "INDEPENDENT_TEST_SNAPSHOT",
) -> BlacklistMatch:
    return BlacklistMatch(
        entry_key=entry,
        tax_id=tax_id,
        company_name=f"Company {tax_id}",
        status="HIGH_RISK",
        source=source,
        effective_date=BASE_DATE,
        reason="Test-only risk marker",
        related_invoice_keys=invoices,
    )


def _three_way(
    key: str,
    *,
    invoice: float = 100.0,
    po: float = 100.0,
    receipt: str | None = "GR-Z9",
    accepted: float | None = 100.0,
) -> ThreeWayRecord:
    return ThreeWayRecord(
        invoice_key=key,
        invoice_amount=invoice,
        seller_tax_id="VENDOR-Z",
        buyer_tax_id="CUSTOMER-K",
        po_number=f"PO-{key}",
        po_amount=po,
        receipt_number=receipt,
        accepted_amount=accepted,
    )


def _finding(
    tag: str,
    *,
    rule_id: str = "R900",
    risk_type: str = "TEST_RISK",
    severity: Severity = Severity.HIGH,
    score: float = 50.0,
    companies: Iterable[str] = ("C-Z",),
    invoices: Iterable[str] = ("I-Z",),
    evidence: dict[str, Any] | None = None,
    explanation: str | None = None,
    parameters_version: str = "test-v1",
) -> RiskFinding:
    return RiskFinding(
        rule_id=rule_id,
        risk_type=risk_type,
        severity=severity,
        risk_score=score,
        companies=list(companies),
        invoices=list(invoices),
        evidence={"tag": tag} if evidence is None else evidence,
        explanation=(
            f"Independent finding {tag}" if explanation is None else explanation
        ),
        parameters_version=parameters_version,
    )


class StubDetector:
    """Small controllable detector for RuleEngine contract tests."""

    def __init__(
        self,
        rule_id: str,
        risk_type: str,
        produced: Sequence[RiskFinding | dict[str, Any]] = (),
        *,
        error: Exception | None = None,
        trace: list[str] | None = None,
    ) -> None:
        self.rule_id = rule_id
        self.risk_type = risk_type
        self.produced = list(produced)
        self.error = error
        self.trace = trace
        self.calls = 0

    def detect(
        self, repository: GraphRepository, config: RuleConfig
    ) -> Sequence[RiskFinding | dict[str, Any]]:
        del repository, config
        self.calls += 1
        if self.trace is not None:
            self.trace.append(self.rule_id)
        if self.error is not None:
            raise self.error
        return list(self.produced)


def _finding_record(
    finding_id: str,
    risk_type: str,
    *,
    companies: Sequence[str] | None = None,
    invoices: Sequence[str] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "finding_id": finding_id,
        "risk_type": risk_type,
    }
    if companies is not None:
        record["companies"] = list(companies)
    if invoices is not None:
        record["invoices"] = list(invoices)
    record.update(extra)
    return record


def _truth_record(
    truth_id: int,
    risk_type: str,
    *,
    companies: Sequence[str] | None = None,
    invoices: Sequence[str] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    id_field = {
        "CIRCULAR_INVOICING": "ring_id",
        "SHARED_BANK_COLLUSION": "pair_id",
        "SHELL_COMPANY": "cluster_id",
    }.get(risk_type, "case_id")
    record: dict[str, Any] = {"fraud_type": risk_type, id_field: truth_id}
    if companies is not None:
        record["companies"] = list(companies)
    if invoices is not None:
        record["invoices"] = list(invoices)
    record.update(extra)
    return record


def _full_risk_repository() -> MemoryRepository:
    """Create seven unrelated risks without using project-generated data."""

    return MemoryRepository(
        trade_edges_data=_cycle_edges(("CY-A", "CY-B", "CY-C")),
        shared_bank_groups_data=[
            SharedBankGroup("ACC-SHARED-Z", "Test Bank", ("BK-A", "BK-B"))
        ],
        b2b_invoices_data=[
            _b2b("SP-1", 0, 8_000_000.0),
            _b2b("SP-2", 2, 8_000_000.0),
            _b2b("SP-3", 4, 8_000_000.0),
        ],
        company_profiles_data=[
            _profile("SH-A"),
            _profile("SH-B"),
            _profile("SH-C"),
        ],
        duplicate_candidates_data=[_duplicate("DP-A"), _duplicate("DP-B")],
        blacklist_matches_data=[_blacklist()],
        three_way_records_data=[_three_way("TW-BAD", invoice=130.0)],
    )


def _engine_signature(repository: MemoryRepository) -> list[dict[str, Any]]:
    result = RuleEngine(repository, default_detectors(), RuleConfig()).run()
    return [finding.model_dump(mode="json") for finding in result.findings]


class TestIndependentRepositoryContract(unittest.TestCase):
    def test_memory_repository_satisfies_runtime_protocol(self) -> None:
        self.assertIsInstance(MemoryRepository(), GraphRepository)

    def test_stub_detector_satisfies_runtime_protocol(self) -> None:
        self.assertIsInstance(StubDetector("R901", "X"), RuleDetector)

    def test_repository_returns_defensive_list_copies(self) -> None:
        original = _edge("A", "B")
        repository = MemoryRepository(trade_edges_data=[original])
        first_read = repository.trade_edges()
        first_read.clear()
        self.assertEqual(repository.trade_edges(), [original])

    def test_each_detector_reads_exactly_one_authorized_view(self) -> None:
        cases = (
            (CircularInvoicingDetector(), "trade_edges"),
            (SharedBankDetector(), "shared_bank_groups"),
            (SplitInvoicingDetector(), "b2b_invoices"),
            (ShellCompanyDetector(), "company_profiles"),
            (DuplicateInvoiceDetector(), "duplicate_invoice_candidates"),
            (BlacklistDetector(), "blacklist_matches"),
            (ThreeWayMatchingDetector(), "three_way_records"),
        )
        for detector, method in cases:
            with self.subTest(rule_id=detector.rule_id):
                repository = MemoryRepository(allowed_method=method)
                self.assertEqual(detector.detect(repository, RuleConfig()), [])
                self.assertEqual(repository.calls, [method])


class TestRuleConfigAndFindingModel(unittest.TestCase):
    def test_default_configuration_is_explicit_and_frozen(self) -> None:
        config = RuleConfig()
        self.assertEqual(config.parameters_version, "2B-v2-2026-10")
        self.assertEqual((config.cycle_min_length, config.cycle_max_length), (3, 15))
        self.assertEqual(config.split_invoice_threshold, 5_000_000)
        self.assertEqual(config.three_way_relative_tolerance, 0.01)
        with self.assertRaises((TypeError, ValueError)):
            config.split_window_days = 999  # type: ignore[misc]

    def test_all_numeric_configuration_boundaries_are_validated(self) -> None:
        invalid_cases = (
            {"cycle_min_length": 2},
            {"cycle_max_length": 31},
            {"cycle_min_invoices_per_edge": 0},
            {"split_invoice_threshold": 0},
            {"split_window_days": 0},
            {"split_min_invoice_count": 1},
            {"shell_min_cluster_size": 1},
            {"shell_max_charter_capital": -0.01},
            {"shell_registration_window_days": -1},
            {"shell_min_shared_signals": 0},
            {"shell_min_shared_signals": 4},
            {"shell_high_transaction_amount": -1},
            {"duplicate_amount_tolerance": -1},
            {"three_way_relative_tolerance": -0.01},
            {"three_way_relative_tolerance": 1.01},
            {"three_way_absolute_tolerance": -1},
            {"parameters_version": ""},
        )
        for kwargs in invalid_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RuleConfig(**kwargs)

    def test_cross_field_cycle_range_is_validated(self) -> None:
        with self.assertRaisesRegex(ValueError, "cycle_min_length"):
            RuleConfig(cycle_min_length=6, cycle_max_length=3)

    def test_unknown_configuration_field_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RuleConfig(nonexistent_threshold=12)  # type: ignore[call-arg]

    def test_finding_normalizes_entity_lists_and_overwrites_external_id(self) -> None:
        finding = RiskFinding(
            finding_id="attacker-controlled-id",
            rule_id="R901",
            risk_type="NORMALIZATION_TEST",
            severity=Severity.MEDIUM,
            risk_score=40,
            companies=[" Z ", "A", "Z", "  "],
            invoices=["I-2", " I-1 ", "I-2", ""],
            evidence={"source": "inline"},
            explanation="Normalization test",
        )
        self.assertEqual(finding.companies, ["A", "Z"])
        self.assertEqual(finding.invoices, ["I-1", "I-2"])
        self.assertNotEqual(finding.finding_id, "attacker-controlled-id")
        self.assertRegex(finding.finding_id, r"^NORMALIZATION_TEST:[0-9a-f]{20}$")

    def test_finding_id_is_invariant_to_non_identity_fields(self) -> None:
        first = _finding(
            "stable",
            score=10,
            severity=Severity.LOW,
            explanation="First wording",
            parameters_version="v-one",
        )
        second = _finding(
            "stable",
            score=99,
            severity=Severity.CRITICAL,
            explanation="Completely different wording",
            parameters_version="v-two",
        )
        self.assertEqual(first.finding_id, second.finding_id)

    def test_finding_id_changes_for_each_identity_dimension(self) -> None:
        baseline = _finding("identity")
        variants = (
            _finding("identity", rule_id="R999"),
            _finding("identity", risk_type="OTHER_RISK"),
            _finding("identity", companies=("OTHER-C",)),
            _finding("identity", invoices=("OTHER-I",)),
            _finding("identity", evidence={"tag": "changed"}),
        )
        for variant in variants:
            with self.subTest(variant=variant.model_dump(mode="json")):
                self.assertNotEqual(baseline.finding_id, variant.finding_id)

    def test_finding_id_is_stable_for_dict_order_and_nested_sets(self) -> None:
        first = _finding(
            "ignored",
            evidence={"z": {3, 1, 2}, "a": {"right": 2, "left": 1}},
        )
        second = _finding(
            "ignored",
            evidence={"a": {"left": 1, "right": 2}, "z": {2, 3, 1}},
        )
        self.assertEqual(first.finding_id, second.finding_id)

    def test_finding_rejects_invalid_score_empty_required_text_and_extra(self) -> None:
        invalid_kwargs = (
            {"score": -0.001},
            {"score": 100.001},
            {"rule_id": ""},
            {"risk_type": ""},
            {"explanation": ""},
        )
        for overrides in invalid_kwargs:
            kwargs: dict[str, Any] = {
                "tag": "invalid",
                "score": 50,
                "rule_id": "R900",
                "risk_type": "TEST_RISK",
                "explanation": "valid",
            }
            kwargs.update(overrides)
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                _finding(**kwargs)

        valid = _finding("extra").model_dump()
        valid["unknown"] = True
        with self.assertRaises(ValueError):
            RiskFinding.model_validate(valid)

    def test_trade_edge_derived_properties_are_exact(self) -> None:
        edge = TradeEdge(
            "S",
            "B",
            (
                _invoice_ref("I-1", amount=1.25),
                _invoice_ref("I-2", amount=2.75),
            ),
        )
        self.assertEqual(edge.invoice_count, 2)
        self.assertEqual(edge.total_amount, 4.0)


class TestCircularInvoicingDetector(unittest.TestCase):
    detector = CircularInvoicingDetector()

    def test_triangle_is_found_once_despite_three_possible_start_nodes(self) -> None:
        repository = MemoryRepository(
            trade_edges_data=_cycle_edges(("RING-A", "RING-B", "RING-C")),
            allowed_method="trade_edges",
        )
        findings = self.detector.detect(repository, RuleConfig())
        self.assertEqual(len(findings), 1)
        finding = findings[0]
        self.assertEqual(finding.companies, ["RING-A", "RING-B", "RING-C"])
        self.assertEqual(
            finding.evidence["cycle_order"],
            ["RING-A", "RING-B", "RING-C", "RING-A"],
        )
        self.assertEqual(finding.evidence["edge_invoice_counts"], [2, 2, 2])
        self.assertEqual(finding.evidence["total_value"], 750_000.0)
        self.assertEqual(finding.risk_score, 98.0)
        self.assertEqual(finding.severity, Severity.CRITICAL)

    def test_each_supported_cycle_length_hits_exact_score_and_severity(self) -> None:
        expected = {
            3: (98.0, Severity.CRITICAL),
            4: (94.0, Severity.CRITICAL),
            5: (90.0, Severity.CRITICAL),
            6: (86.0, Severity.HIGH),
        }
        for length, (score, severity) in expected.items():
            with self.subTest(length=length):
                nodes = tuple(f"L{length}-{index}" for index in range(length))
                config = RuleConfig(
                    cycle_min_length=length,
                    cycle_max_length=length,
                )
                findings = self.detector.detect(
                    MemoryRepository(trade_edges_data=_cycle_edges(nodes)), config
                )
                self.assertEqual(len(findings), 1)
                self.assertEqual(findings[0].evidence["cycle_length"], length)
                self.assertEqual(findings[0].risk_score, score)
                self.assertEqual(findings[0].severity, severity)

    def test_underqualified_edge_breaks_the_entire_cycle(self) -> None:
        edges = _cycle_edges(("A", "B", "C"))
        edges[1] = _edge("B", "C", count=1)
        findings = self.detector.detect(
            MemoryRepository(trade_edges_data=edges),
            RuleConfig(cycle_min_invoices_per_edge=2),
        )
        self.assertEqual(findings, [])

    def test_self_loop_and_two_node_cycle_are_rejected(self) -> None:
        edges = [
            _edge("SELF", "SELF"),
            _edge("PAIR-A", "PAIR-B"),
            _edge("PAIR-B", "PAIR-A"),
        ]
        self.assertEqual(
            self.detector.detect(MemoryRepository(trade_edges_data=edges), RuleConfig()),
            [],
        )

    def test_reverse_directed_cycles_remain_distinct(self) -> None:
        forward = _cycle_edges(("A", "B", "C"))
        reverse = _cycle_edges(("A", "C", "B"))
        findings = self.detector.detect(
            MemoryRepository(trade_edges_data=forward + reverse), RuleConfig()
        )
        orders = {tuple(item.evidence["cycle_order"]) for item in findings}
        self.assertEqual(
            orders,
            {("A", "B", "C", "A"), ("A", "C", "B", "A")},
        )

    def test_input_permutation_does_not_change_cycles_or_ids(self) -> None:
        original = _cycle_edges(("P-A", "P-B", "P-C", "P-D"))
        baseline = self.detector.detect(
            MemoryRepository(trade_edges_data=original), RuleConfig()
        )
        baseline_dump = [item.model_dump(mode="json") for item in baseline]
        randomizer = random.Random(881_337)
        for attempt in range(25):
            shuffled = list(original)
            randomizer.shuffle(shuffled)
            with self.subTest(attempt=attempt):
                actual = self.detector.detect(
                    MemoryRepository(trade_edges_data=shuffled), RuleConfig()
                )
                self.assertEqual(
                    [item.model_dump(mode="json") for item in actual], baseline_dump
                )

    def test_large_directed_acyclic_graph_has_no_false_cycle(self) -> None:
        randomizer = random.Random(44_901)
        nodes = [f"DAG-{index:02d}" for index in range(40)]
        edges = [
            _edge(nodes[left], nodes[right])
            for left in range(len(nodes))
            for right in range(left + 1, len(nodes))
            if randomizer.random() < 0.075
        ]
        self.assertEqual(
            self.detector.detect(MemoryRepository(trade_edges_data=edges), RuleConfig()),
            [],
        )


class TestSharedBankDetector(unittest.TestCase):
    detector = SharedBankDetector()

    def test_company_ids_are_deduplicated_before_scoring(self) -> None:
        group = SharedBankGroup(
            "ACC-X", "Bank X", ("COMP-B", "COMP-A", "COMP-A", "COMP-B")
        )
        finding = self.detector.detect(
            MemoryRepository(shared_bank_groups_data=[group]), RuleConfig()
        )[0]
        self.assertEqual(finding.companies, ["COMP-A", "COMP-B"])
        self.assertEqual(finding.evidence["company_count"], 2)
        self.assertEqual(finding.risk_score, 90.0)
        self.assertEqual(finding.severity, Severity.HIGH)

    def test_single_unique_company_is_not_a_shared_account(self) -> None:
        group = SharedBankGroup("ACC-X", None, ("ONLY", "ONLY", "ONLY"))
        self.assertEqual(
            self.detector.detect(
                MemoryRepository(shared_bank_groups_data=[group]), RuleConfig()
            ),
            [],
        )

    def test_three_companies_are_critical_and_score_caps_at_ninety_eight(self) -> None:
        three = SharedBankGroup("ACC-3", "B", ("A", "B", "C"))
        many = SharedBankGroup("ACC-9", "B", tuple(f"M-{i}" for i in range(9)))
        findings = self.detector.detect(
            MemoryRepository(shared_bank_groups_data=[three, many]), RuleConfig()
        )
        by_account = {item.evidence["shared_account"]: item for item in findings}
        self.assertEqual(by_account["ACC-3"].severity, Severity.CRITICAL)
        self.assertEqual(by_account["ACC-3"].risk_score, 94.0)
        self.assertEqual(by_account["ACC-9"].risk_score, 98.0)


class TestSplitInvoicingDetector(unittest.TestCase):
    detector = SplitInvoicingDetector()

    def test_sum_and_window_boundaries_are_inclusive(self) -> None:
        config = RuleConfig(
            split_invoice_threshold=100,
            split_window_days=7,
            split_min_invoice_count=3,
        )
        invoices = [_b2b("A", 0, 40), _b2b("B", 3, 30), _b2b("C", 7, 30)]
        findings = self.detector.detect(
            MemoryRepository(b2b_invoices_data=invoices), config
        )
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].invoices, ["A", "B", "C"])
        self.assertEqual(findings[0].evidence["total_before_tax"], 100)
        self.assertEqual(findings[0].evidence["window_days"], 7)

    def test_one_day_outside_window_prevents_detection(self) -> None:
        config = RuleConfig(
            split_invoice_threshold=100,
            split_window_days=7,
            split_min_invoice_count=3,
        )
        invoices = [_b2b("A", 0, 40), _b2b("B", 3, 30), _b2b("C", 8, 30)]
        self.assertEqual(
            self.detector.detect(MemoryRepository(b2b_invoices_data=invoices), config),
            [],
        )

    def test_individual_invoice_at_threshold_is_excluded(self) -> None:
        config = RuleConfig(
            split_invoice_threshold=100,
            split_min_invoice_count=3,
        )
        invoices = [_b2b("AT-LIMIT", 0, 100), _b2b("B", 1, 50), _b2b("C", 2, 50)]
        findings = self.detector.detect(
            MemoryRepository(b2b_invoices_data=invoices), config
        )
        self.assertEqual(len(findings), 1)
        self.assertEqual(set(findings[0].invoices), {"AT-LIMIT", "B", "C"})

    def test_invalid_amounts_dates_and_total_amount_do_not_leak_into_rule(self) -> None:
        config = RuleConfig(
            split_invoice_threshold=100,
            split_min_invoice_count=3,
        )
        invoices = [
            _b2b("ZERO", 0, 0),
            _b2b("NEGATIVE", 1, -10),
            _b2b("NONE-AMOUNT", 2, None),
            _b2b("NONE-DATE", 3, 40, issue_date=None),
            _b2b("TOTAL-ONLY-1", 4, 10, total_amount=10_000),
            _b2b("TOTAL-ONLY-2", 5, 10, total_amount=10_000),
            _b2b("TOTAL-ONLY-3", 6, 10, total_amount=10_000),
        ]
        findings = self.detector.detect(
            MemoryRepository(b2b_invoices_data=invoices), config
        )
        self.assertEqual(len(findings), 1)
        self.assertEqual(
            set(findings[0].invoices),
            {"TOTAL-ONLY-1", "TOTAL-ONLY-2", "TOTAL-ONLY-3"},
        )

    def test_only_maximal_nested_window_is_kept(self) -> None:
        config = RuleConfig(
            split_invoice_threshold=100,
            split_window_days=7,
            split_min_invoice_count=3,
        )
        invoices = [_b2b(f"M-{index}", index, 40) for index in range(4)]
        findings = self.detector.detect(
            MemoryRepository(b2b_invoices_data=invoices), config
        )
        self.assertEqual(len(findings), 1)
        self.assertEqual(set(findings[0].invoices), {"M-0", "M-1", "M-2", "M-3"})

    def test_incomparable_overlapping_windows_are_both_reported(self) -> None:
        config = RuleConfig(
            split_invoice_threshold=100,
            split_window_days=2,
            split_min_invoice_count=3,
        )
        invoices = [_b2b(f"W-{index}", index, 35) for index in range(4)]
        findings = self.detector.detect(
            MemoryRepository(b2b_invoices_data=invoices), config
        )
        invoice_sets = {frozenset(item.invoices) for item in findings}
        self.assertEqual(
            invoice_sets,
            {
                frozenset(("W-0", "W-1", "W-2")),
                frozenset(("W-1", "W-2", "W-3")),
            },
        )

    def test_seller_buyer_pairs_never_share_a_window(self) -> None:
        config = RuleConfig(
            split_invoice_threshold=100,
            split_min_invoice_count=3,
        )
        invoices = [
            _b2b("P1-A", 0, 40, seller="S1", buyer="B1"),
            _b2b("P1-B", 1, 40, seller="S1", buyer="B1"),
            _b2b("P2-A", 2, 40, seller="S2", buyer="B2"),
        ]
        self.assertEqual(
            self.detector.detect(MemoryRepository(b2b_invoices_data=invoices), config),
            [],
        )

    def test_input_order_does_not_change_maximal_windows(self) -> None:
        config = RuleConfig(
            split_invoice_threshold=100,
            split_window_days=2,
            split_min_invoice_count=3,
        )
        invoices = [_b2b(f"O-{index}", index, 35) for index in range(4)]
        baseline = self.detector.detect(
            MemoryRepository(b2b_invoices_data=invoices), config
        )
        expected = sorted(item.finding_id for item in baseline)
        randomizer = random.Random(92_771)
        for attempt in range(20):
            shuffled = list(invoices)
            randomizer.shuffle(shuffled)
            with self.subTest(attempt=attempt):
                actual = self.detector.detect(
                    MemoryRepository(b2b_invoices_data=shuffled), config
                )
                self.assertEqual(sorted(item.finding_id for item in actual), expected)


class TestShellCompanyDetector(unittest.TestCase):
    detector = ShellCompanyDetector()

    def test_nfkc_case_and_whitespace_normalization_form_one_cluster(self) -> None:
        profiles = [
            _profile("N-A", address="42 Orbit Road", director="Alex Nova"),
            _profile("N-B", address=" ４２　ＯＲＢＩＴ   ROAD ", director="ＡＬＥＸ NOVA"),
            _profile("N-C", address="42 orbit   road", director="alex nova"),
        ]
        findings = self.detector.detect(
            MemoryRepository(company_profiles_data=profiles),
            RuleConfig(shell_max_charter_capital=100),
        )
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].companies, ["N-A", "N-B", "N-C"])

    def test_exact_seventy_five_percent_low_capital_ratio_passes(self) -> None:
        profiles = [
            _profile("Q-A", capital=100),
            _profile("Q-B", capital=100),
            _profile("Q-C", capital=100),
            _profile("Q-D", capital=101),
        ]
        finding = self.detector.detect(
            MemoryRepository(company_profiles_data=profiles),
            RuleConfig(shell_max_charter_capital=100),
        )[0]
        self.assertEqual(finding.evidence["low_capital_count"], 3)
        self.assertEqual(finding.risk_score, 89.0)
        self.assertEqual(finding.severity, Severity.HIGH)

    def test_below_seventy_five_percent_including_missing_capital_fails(self) -> None:
        profiles = [
            _profile("Q-A", capital=100),
            _profile("Q-B", capital=100),
            _profile("Q-C", capital=101),
            _profile("Q-D", capital=None),
        ]
        self.assertEqual(
            self.detector.detect(
                MemoryRepository(company_profiles_data=profiles),
                RuleConfig(shell_max_charter_capital=100),
            ),
            [],
        )

    def test_capital_threshold_is_inclusive(self) -> None:
        profiles = [_profile(f"EQ-{index}", capital=500) for index in range(3)]
        findings = self.detector.detect(
            MemoryRepository(company_profiles_data=profiles),
            RuleConfig(shell_max_charter_capital=500),
        )
        self.assertEqual(len(findings), 1)

    def test_missing_address_or_director_cannot_join_cluster(self) -> None:
        profiles = [
            _profile("A", address=None),
            _profile("B", director=None),
            _profile("C", address="   "),
            _profile("D", director="   "),
        ]
        self.assertEqual(
            self.detector.detect(
                MemoryRepository(company_profiles_data=profiles), RuleConfig()
            ),
            [],
        )

    def test_transaction_flow_sums_incoming_and_outgoing_for_entire_cluster(self) -> None:
        profiles = [
            _profile("F-A", outgoing=10, incoming=1),
            _profile("F-B", outgoing=20, incoming=2),
            _profile("F-C", outgoing=30, incoming=3),
        ]
        finding = self.detector.detect(
            MemoryRepository(company_profiles_data=profiles), RuleConfig()
        )[0]
        self.assertEqual(finding.evidence["total_transaction_flow"], 66)

    def test_similar_but_nonidentical_unicode_text_does_not_merge(self) -> None:
        profiles = [
            _profile("ASCII-A", director="Jose"),
            _profile("ASCII-B", director="Jose"),
            _profile("ASCII-C", director="Jose"),
            _profile("ACCENT-A", director="José"),
            _profile("ACCENT-B", director="José"),
            _profile("ACCENT-C", director="José"),
        ]
        findings = self.detector.detect(
            MemoryRepository(company_profiles_data=profiles), RuleConfig()
        )
        self.assertEqual(len(findings), 2)
        self.assertEqual(
            {frozenset(item.companies) for item in findings},
            {
                frozenset(("ASCII-A", "ASCII-B", "ASCII-C")),
                frozenset(("ACCENT-A", "ACCENT-B", "ACCENT-C")),
            },
        )

    def test_large_nominee_director_buckets_resolve_fast_without_losing_clusters(self) -> None:
        import time

        profiles = [
            _profile(f"OFF-{i}", address="Orion House Services Hong Kong", director="Mossfon Subscribers Ltd", capital=None)
            for i in range(400)
        ] + [
            _profile(f"SH-{i}", address="42 Orbit Road Floor 2", director="Nominee X", capital=100)
            for i in range(400)
        ] + [
            _profile("SH-FUZZY", address="42 Orbit Rd Tang 2", director="Nominee X", capital=100)
        ]
        started = time.perf_counter()
        findings = self.detector.detect(
            MemoryRepository(company_profiles_data=profiles),
            RuleConfig(shell_max_charter_capital=500),
        )
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 2.0)
        self.assertEqual(len(findings), 1)
        self.assertEqual(len(findings[0].companies), 401)


class TestDuplicateInvoiceDetector(unittest.TestCase):
    detector = DuplicateInvoiceDetector()

    def test_business_duplicate_ignores_key_and_item_name_case(self) -> None:
        left = _duplicate(
            "KEY-Z",
            items=(_item(name="  QUANTUM widget  "),),
        )
        right = _duplicate(
            "KEY-A",
            items=(_item(name="quantum WIDGET"),),
        )
        finding = self.detector.detect(
            MemoryRepository(duplicate_candidates_data=[left, right]), RuleConfig()
        )[0]
        self.assertEqual(finding.invoices, ["KEY-A", "KEY-Z"])
        self.assertEqual(finding.evidence["duplicate_count"], 2)
        self.assertEqual(finding.risk_score, 92.0)

    def test_every_material_fingerprint_dimension_separates_candidates(self) -> None:
        baseline = _duplicate("BASE")
        original_item = baseline.items[0]
        variants = {
            "seller": replace(_duplicate("V"), seller_tax_id="OTHER-SELLER"),
            "buyer": replace(_duplicate("V"), buyer_tax_id="OTHER-BUYER"),
            "date": replace(_duplicate("V"), issue_date=BASE_DATE + timedelta(days=1)),
            "before_tax": replace(_duplicate("V"), total_before_tax=999.0),
            "tax": replace(_duplicate("V"), total_tax=999.0),
            "total": replace(_duplicate("V"), total_amount=999.0),
            "item_count": replace(
                _duplicate("V"),
                items=(original_item, replace(original_item, line_number=2)),
            ),
            "empty_items": replace(_duplicate("V"), items=()),
            "line": replace(
                _duplicate("V"), items=(replace(original_item, line_number=2),)
            ),
            "code": replace(
                _duplicate("V"), items=(replace(original_item, item_code="OTHER"),)
            ),
            "name": replace(
                _duplicate("V"), items=(replace(original_item, item_name="Different"),)
            ),
            "unit": replace(
                _duplicate("V"), items=(replace(original_item, unit="box"),)
            ),
            "quantity": replace(
                _duplicate("V"), items=(replace(original_item, quantity=2),)
            ),
            "unit_price": replace(
                _duplicate("V"), items=(replace(original_item, unit_price=999),)
            ),
            "line_total": replace(
                _duplicate("V"), items=(replace(original_item, total_amount=999),)
            ),
            "tax_rate": replace(
                _duplicate("V"), items=(replace(original_item, tax_rate="5%"),)
            ),
        }
        config = RuleConfig(duplicate_amount_tolerance=0)
        for dimension, variant in variants.items():
            with self.subTest(dimension=dimension):
                findings = self.detector.detect(
                    MemoryRepository(
                        duplicate_candidates_data=[baseline, variant]
                    ),
                    config,
                )
                if dimension in {"date", "line"}:
                    self.assertEqual(len(findings), 1)
                else:
                    self.assertEqual(findings, [])

    def test_tolerance_quantization_groups_close_numeric_content(self) -> None:
        left = _duplicate("Q-1", amount=100.1)
        right = _duplicate("Q-2", amount=100.4)
        tolerant = self.detector.detect(
            MemoryRepository(duplicate_candidates_data=[left, right]),
            RuleConfig(duplicate_amount_tolerance=1.0),
        )
        exact = self.detector.detect(
            MemoryRepository(duplicate_candidates_data=[left, right]),
            RuleConfig(duplicate_amount_tolerance=0),
        )
        self.assertEqual(len(tolerant), 1)
        self.assertEqual(exact, [])

    def test_bankers_rounding_half_bins_are_characterized(self) -> None:
        fixed_item = (_item(),)
        left = _duplicate(
            "HALF-A", amount=99.5, tax=10, total=110, items=fixed_item
        )
        right = _duplicate(
            "HALF-B", amount=100.5, tax=10, total=110, items=fixed_item
        )
        findings = self.detector.detect(
            MemoryRepository(duplicate_candidates_data=[left, right]),
            RuleConfig(duplicate_amount_tolerance=1.0),
        )
        self.assertEqual(len(findings), 1)

    def test_item_order_is_part_of_fingerprint(self) -> None:
        first_item = _item(line=1, code="ONE")
        second_item = _item(line=2, code="TWO")
        left = _duplicate("ORDER-A", items=(first_item, second_item))
        right = _duplicate("ORDER-B", items=(second_item, first_item))
        findings = self.detector.detect(
            MemoryRepository(duplicate_candidates_data=[left, right]), RuleConfig()
        )
        self.assertEqual(len(findings), 1)
        self.assertEqual(set(findings[0].invoices), {"ORDER-A", "ORDER-B"})

    def test_three_duplicates_are_one_group_with_sorted_keys(self) -> None:
        candidates = [_duplicate("K-3"), _duplicate("K-1"), _duplicate("K-2")]
        finding = self.detector.detect(
            MemoryRepository(duplicate_candidates_data=candidates), RuleConfig()
        )[0]
        self.assertEqual(finding.invoices, ["K-1", "K-2", "K-3"])
        self.assertEqual(finding.evidence["duplicate_count"], 3)
        self.assertEqual(finding.risk_score, 94.0)

    def test_none_values_match_none_values_without_crashing(self) -> None:
        candidates = [
            _duplicate("NONE-A", issue_date=None, amount=None, items=()),
            _duplicate("NONE-B", issue_date=None, amount=None, items=()),
        ]
        findings = self.detector.detect(
            MemoryRepository(duplicate_candidates_data=candidates), RuleConfig()
        )
        self.assertEqual(len(findings), 1)


class TestBlacklistDetector(unittest.TestCase):
    detector = BlacklistDetector()

    def test_blacklist_evidence_and_severity_are_preserved(self) -> None:
        match = _blacklist(invoices=("Z", "A", "Z"))
        finding = self.detector.detect(
            MemoryRepository(blacklist_matches_data=[match]), RuleConfig()
        )[0]
        self.assertEqual(finding.severity, Severity.CRITICAL)
        self.assertEqual(finding.risk_score, 96)
        self.assertEqual(finding.companies, ["TAX-BL-77"])
        self.assertEqual(finding.invoices, ["A", "Z"])
        self.assertEqual(finding.evidence["effective_date"], BASE_DATE.isoformat())
        self.assertEqual(finding.evidence["source"], "INDEPENDENT_TEST_SNAPSHOT")

    def test_optional_blacklist_metadata_can_be_none(self) -> None:
        match = BlacklistMatch(
            entry_key="E-NONE",
            tax_id="T-NONE",
            company_name=None,
            status=None,
            source=None,
            effective_date=None,
            reason=None,
            related_invoice_keys=(),
        )
        finding = self.detector.detect(
            MemoryRepository(blacklist_matches_data=[match]), RuleConfig()
        )[0]
        self.assertIsNone(finding.evidence["source"])
        self.assertIsNone(finding.evidence["effective_date"])
        self.assertEqual(finding.invoices, [])

    def test_distinct_entries_for_same_company_remain_distinct_findings(self) -> None:
        matches = [_blacklist("ENTRY-A"), _blacklist("ENTRY-B")]
        findings = self.detector.detect(
            MemoryRepository(blacklist_matches_data=matches), RuleConfig()
        )
        self.assertEqual(len(findings), 2)
        self.assertEqual(len({item.finding_id for item in findings}), 2)


class TestThreeWayMatchingDetector(unittest.TestCase):
    detector = ThreeWayMatchingDetector()

    def test_perfect_three_way_match_emits_nothing(self) -> None:
        records = [_three_way("OK", invoice=100, po=100, accepted=100)]
        self.assertEqual(
            self.detector.detect(
                MemoryRepository(three_way_records_data=records), RuleConfig()
            ),
            [],
        )

    def test_relative_tolerance_boundary_is_inclusive(self) -> None:
        config = RuleConfig(
            three_way_relative_tolerance=0.10,
            three_way_absolute_tolerance=0,
        )
        inside = _three_way("BOUNDARY", invoice=90, po=100, accepted=100)
        outside = _three_way("OUTSIDE", invoice=89.999, po=100, accepted=100)
        self.assertEqual(
            self.detector.detect(
                MemoryRepository(three_way_records_data=[inside]), config
            ),
            [],
        )
        finding = self.detector.detect(
            MemoryRepository(three_way_records_data=[outside]), config
        )[0]
        self.assertEqual(finding.evidence["mismatch_types"], ["DELIVERY_VALUE_MISMATCH"])

    def test_absolute_tolerance_dominates_near_zero(self) -> None:
        config = RuleConfig(
            three_way_relative_tolerance=0,
            three_way_absolute_tolerance=1,
        )
        at_limit = _three_way("ABS-IN", invoice=101, po=100, accepted=100)
        over_limit = _three_way("ABS-OUT", invoice=101.0001, po=100, accepted=100)
        self.assertEqual(
            self.detector.detect(
                MemoryRepository(three_way_records_data=[at_limit]), config
            ),
            [],
        )
        self.assertEqual(
            len(
                self.detector.detect(
                    MemoryRepository(three_way_records_data=[over_limit]), config
                )
            ),
            1,
        )

    def test_missing_receipt_is_critical_even_when_amounts_match(self) -> None:
        for receipt, accepted in ((None, 100), ("GR", None), (None, None)):
            with self.subTest(receipt=receipt, accepted=accepted):
                finding = self.detector.detect(
                    MemoryRepository(
                        three_way_records_data=[
                            _three_way(
                                "MISS", receipt=receipt, accepted=accepted
                            )
                        ]
                    ),
                    RuleConfig(),
                )[0]
                self.assertEqual(finding.severity, Severity.CRITICAL)
                self.assertEqual(finding.risk_score, 94)
                self.assertIn(
                    "MISSING_GOODS_RECEIPT", finding.evidence["mismatch_types"]
                )

    def test_amount_and_receipt_mismatches_are_reported_in_stable_order(self) -> None:
        record = _three_way("DOUBLE", invoice=130, po=100, accepted=70)
        finding = self.detector.detect(
            MemoryRepository(three_way_records_data=[record]), RuleConfig()
        )[0]
        self.assertEqual(
            finding.evidence["mismatch_types"],
            ["DELIVERY_VALUE_MISMATCH", "PO_OVERBILLING"],
        )
        self.assertEqual(finding.severity, Severity.HIGH)

    def test_scale_aware_relative_tolerance_has_no_false_positive_inside_band(self) -> None:
        config = RuleConfig(
            three_way_relative_tolerance=0.01,
            three_way_absolute_tolerance=0,
        )
        for scale in (100.0, 10_000.0, 1_000_000.0):
            with self.subTest(scale=scale):
                inside = _three_way(
                    f"SCALE-{scale}",
                    invoice=scale * 0.991,
                    po=scale,
                    accepted=scale,
                )
                outside = _three_way(
                    f"SCALE-OUT-{scale}",
                    invoice=scale * 0.98,
                    po=scale,
                    accepted=scale,
                )
                self.assertEqual(
                    self.detector.detect(
                        MemoryRepository(three_way_records_data=[inside]), config
                    ),
                    [],
                )
                self.assertEqual(
                    len(
                        self.detector.detect(
                            MemoryRepository(three_way_records_data=[outside]), config
                        )
                    ),
                    1,
                )


class TestRuleEngineOrchestration(unittest.TestCase):
    def setUp(self) -> None:
        self.repository = MemoryRepository()

    def test_detectors_execute_in_rule_id_order_not_constructor_order(self) -> None:
        trace: list[str] = []
        detectors = [
            StubDetector("R903", "THREE", trace=trace),
            StubDetector("R901", "ONE", trace=trace),
            StubDetector("R902", "TWO", trace=trace),
        ]
        result = RuleEngine(self.repository, detectors).run()
        self.assertEqual(trace, ["R901", "R902", "R903"])
        self.assertEqual(result.summary.detectors_run, trace)

    def test_duplicate_rule_ids_are_rejected_before_execution(self) -> None:
        detectors = [StubDetector("R901", "A"), StubDetector("R901", "B")]
        with self.assertRaisesRegex(ValueError, "Duplicate detector rule_id"):
            RuleEngine(self.repository, detectors)

    def test_selection_accepts_rule_id_risk_type_and_set_semantics(self) -> None:
        first = StubDetector("R901", "TYPE_ONE", [_finding("one", rule_id="R901")])
        second = StubDetector("R902", "TYPE_TWO", [_finding("two", rule_id="R902")])
        third = StubDetector("R903", "TYPE_THREE", [_finding("three", rule_id="R903")])
        result = RuleEngine(self.repository, [first, second, third]).run(
            ["TYPE_ONE", "R902", "TYPE_ONE"]
        )
        self.assertEqual(result.summary.detectors_run, ["R901", "R902"])
        self.assertEqual((first.calls, second.calls, third.calls), (1, 1, 0))

    def test_unknown_selection_is_rejected_without_running_any_detector(self) -> None:
        detector = StubDetector("R901", "TYPE_ONE")
        with self.assertRaisesRegex(ValueError, "UNKNOWN"):
            RuleEngine(self.repository, [detector]).run(["UNKNOWN"])
        self.assertEqual(detector.calls, 0)

    def test_empty_selection_runs_nothing(self) -> None:
        detector = StubDetector("R901", "TYPE_ONE", [_finding("unused")])
        result = RuleEngine(self.repository, [detector]).run([])
        self.assertEqual(result.findings, [])
        self.assertEqual(result.summary.total_findings, 0)
        self.assertEqual(result.summary.detectors_run, [])
        self.assertEqual(detector.calls, 0)

    def test_fail_fast_propagates_original_exception(self) -> None:
        failure = RuntimeError("detector exploded")
        detector = StubDetector("R901", "BROKEN", error=failure)
        with self.assertRaisesRegex(RuntimeError, "detector exploded"):
            RuleEngine(self.repository, [detector]).run()

    def test_continue_on_error_records_failure_and_continues(self) -> None:
        broken = StubDetector("R901", "BROKEN", error=LookupError("missing view"))
        healthy = StubDetector(
            "R902",
            "HEALTHY",
            [_finding("healthy", rule_id="R902", risk_type="HEALTHY")],
        )
        result = RuleEngine(
            self.repository,
            [healthy, broken],
            continue_on_error=True,
        ).run()
        self.assertEqual(len(result.findings), 1)
        self.assertEqual(
            result.summary.detector_errors,
            {"R901": "LookupError: missing view"},
        )
        self.assertEqual(result.summary.detectors_run, ["R901", "R902"])

    def test_detector_dict_output_is_validated_and_coerced(self) -> None:
        payload = _finding("dict", rule_id="R901", risk_type="DICT").model_dump(
            mode="json"
        )
        result = RuleEngine(
            self.repository, [StubDetector("R901", "DICT", [payload])]
        ).run()
        self.assertIsInstance(result.findings[0], RiskFinding)

    def test_invalid_dict_output_is_isolated_when_configured(self) -> None:
        detector = StubDetector("R901", "INVALID", [{"not": "a finding"}])
        result = RuleEngine(
            self.repository,
            [detector],
            continue_on_error=True,
        ).run()
        self.assertEqual(result.findings, [])
        self.assertIn("ValidationError", result.summary.detector_errors["R901"])

    def test_content_deduplication_keeps_strongest_score(self) -> None:
        weak = _finding("same", rule_id="R901", score=10)
        strong = _finding("same", rule_id="R901", score=90)
        self.assertEqual(weak.finding_id, strong.finding_id)
        result = RuleEngine(
            self.repository,
            [StubDetector("R901", "TEST_RISK", [weak, strong])],
        ).run()
        self.assertEqual(len(result.findings), 1)
        self.assertEqual(result.findings[0].risk_score, 90)

    def test_global_order_is_severity_then_score_then_rule_then_id(self) -> None:
        produced = [
            _finding("low", rule_id="R901", severity=Severity.LOW, score=100),
            _finding("high", rule_id="R901", severity=Severity.HIGH, score=99),
            _finding("critical-low", rule_id="R901", severity=Severity.CRITICAL, score=20),
            _finding("critical-high", rule_id="R901", severity=Severity.CRITICAL, score=90),
            _finding("medium", rule_id="R901", severity=Severity.MEDIUM, score=100),
        ]
        result = RuleEngine(
            self.repository,
            [StubDetector("R901", "TEST_RISK", produced)],
        ).run()
        self.assertEqual(
            [item.evidence["tag"] for item in result.findings],
            ["critical-high", "critical-low", "high", "medium", "low"],
        )

    def test_summary_counters_are_complete_and_sorted(self) -> None:
        first = StubDetector(
            "R902",
            "TYPE_B",
            [
                _finding(
                    "b1", rule_id="R902", risk_type="TYPE_B", severity=Severity.HIGH
                ),
                _finding(
                    "b2", rule_id="R902", risk_type="TYPE_B", severity=Severity.LOW
                ),
            ],
        )
        second = StubDetector(
            "R901",
            "TYPE_A",
            [
                _finding(
                    "a1",
                    rule_id="R901",
                    risk_type="TYPE_A",
                    severity=Severity.HIGH,
                )
            ],
        )
        summary = RuleEngine(self.repository, [first, second]).run().summary
        self.assertEqual(summary.total_findings, 3)
        self.assertEqual(summary.detectors_run, ["R901", "R902"])
        self.assertEqual(summary.by_rule, {"R901": 1, "R902": 2})
        self.assertEqual(summary.by_risk_type, {"TYPE_A": 1, "TYPE_B": 2})
        self.assertEqual(summary.by_severity, {"HIGH": 2, "LOW": 1})


class TestMetrics(unittest.TestCase):
    def test_zero_denominators_return_zero(self) -> None:
        self.assertEqual(safe_divide(0, 0), 0.0)
        self.assertEqual(safe_divide(99, 0), 0.0)
        self.assertEqual(
            calculate_metrics(0, 0, 0),
            {"tp": 0, "fp": 0, "fn": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0},
        )

    def test_nontrivial_confusion_matrix_is_calculated_exactly(self) -> None:
        metrics = calculate_metrics(tp=2, fp=1, fn=3)
        self.assertAlmostEqual(metrics["precision"], 2 / 3)
        self.assertAlmostEqual(metrics["recall"], 2 / 5)
        self.assertAlmostEqual(metrics["f1"], 0.5)

    def test_perfect_and_all_wrong_extremes(self) -> None:
        self.assertEqual(calculate_metrics(7, 0, 0)["f1"], 1.0)
        self.assertEqual(calculate_metrics(0, 7, 0)["f1"], 0.0)
        self.assertEqual(calculate_metrics(0, 0, 9)["f1"], 0.0)
        self.assertEqual(calculate_metrics(0, 7, 9)["f1"], 0.0)

    def test_counts_reject_bool_float_string_decimal_and_none(self) -> None:
        invalid_values = (True, False, 1.0, "1", Decimal("1"), None)
        for field_name in ("tp", "fp", "fn"):
            for value in invalid_values:
                kwargs = {"tp": 0, "fp": 0, "fn": 0, field_name: value}
                with self.subTest(field=field_name, value=value), self.assertRaises(
                    TypeError
                ):
                    calculate_metrics(**kwargs)  # type: ignore[arg-type]

    def test_negative_count_error_names_the_offending_field(self) -> None:
        for field_name in ("tp", "fp", "fn"):
            kwargs = {"tp": 0, "fp": 0, "fn": 0, field_name: -1}
            with self.subTest(field=field_name), self.assertRaisesRegex(
                ValueError, field_name
            ):
                calculate_metrics(**kwargs)


class TestEvaluatorMatching(unittest.TestCase):
    def test_empty_findings_and_truth_have_zero_metrics(self) -> None:
        report = evaluate_findings([], [])
        self.assertEqual(report["overall"]["finding_count"], 0)
        self.assertEqual(report["overall"]["ground_truth_count"], 0)
        self.assertEqual(report["overall"]["f1"], 0.0)
        self.assertEqual(report["per_rule"], {})

    def test_findings_only_are_false_positives_and_truth_only_are_false_negatives(self) -> None:
        finding = _finding_record(
            "F-ONLY", "CIRCULAR_INVOICING", companies=("A", "B", "C")
        )
        truth = _truth_record(
            1, "CIRCULAR_INVOICING", companies=("A", "B", "C")
        )
        findings_only = evaluate_findings([finding], [])
        truth_only = evaluate_findings([], [truth])
        self.assertEqual(
            (findings_only["overall"]["tp"], findings_only["overall"]["fp"], findings_only["overall"]["fn"]),
            (0, 1, 0),
        )
        self.assertEqual(
            (truth_only["overall"]["tp"], truth_only["overall"]["fp"], truth_only["overall"]["fn"]),
            (0, 0, 1),
        )
        for report in (findings_only, truth_only):
            self.assertEqual(report["overall"]["precision"], 0.0)
            self.assertEqual(report["overall"]["recall"], 0.0)
            self.assertEqual(report["overall"]["f1"], 0.0)

    def test_all_seven_risk_types_match_without_generated_dataset(self) -> None:
        findings = [
            _finding_record("F-CYCLE", "R001", companies=("C", "A", "B")),
            _finding_record(
                "F-BANK",
                "SHARED_BANK_ACCOUNT",
                companies=("D", "E"),
                shared_account="ACC-INLINE",
            ),
            _finding_record(
                "F-SPLIT",
                "SPLIT",
                companies=("F", "G"),
                invoices=("S-1", "S-2", "S-3"),
                seller_tax_id="F",
                buyer_tax_id="G",
            ),
            _finding_record("F-SHELL", "R004", companies=("H", "I", "J")),
            _finding_record(
                "F-DUP", "DUPLICATE", invoices=("D-1", "D-2")
            ),
            _finding_record(
                "F-BL",
                "BLACKLIST",
                companies=("K",),
                entry_key="ENTRY-INLINE",
            ),
            _finding_record(
                "F-3W",
                "THREE_WAY",
                invoices=("T-1",),
                po_number="PO-INLINE",
            ),
        ]
        truths = [
            _truth_record(1, "CIRCULAR_INVOICING", companies=("A", "B", "C")),
            _truth_record(
                2,
                "SHARED_BANK_COLLUSION",
                companies=("E", "D"),
                shared_account="ACC-INLINE",
            ),
            _truth_record(
                3,
                "SPLIT_INVOICING",
                companies=("F", "G"),
                invoices=("S-3", "S-2", "S-1"),
                seller_tax_id="F",
                buyer_tax_id="G",
            ),
            _truth_record(4, "SHELL_COMPANY", companies=("J", "H", "I")),
            _truth_record(
                5, "DUPLICATE_INVOICE", invoices=("D-2", "D-1")
            ),
            _truth_record(
                6,
                "BLACKLISTED_COMPANY",
                companies=("K",),
                entry_key="ENTRY-INLINE",
            ),
            _truth_record(
                7,
                "THREE_WAY_MISMATCH",
                invoices=("T-1",),
                po_number="PO-INLINE",
            ),
        ]
        report = evaluate_findings(findings, truths)
        self.assertEqual(
            {key: report["overall"][key] for key in ("tp", "fp", "fn", "f1")},
            {"tp": 7, "fp": 0, "fn": 0, "f1": 1.0},
        )
        self.assertEqual(len(report["per_rule"]), 7)

    def test_two_duplicate_findings_cannot_claim_one_truth_twice(self) -> None:
        findings = [
            _finding_record("F-1", "CIRCULAR", companies=("A", "B", "C")),
            _finding_record("F-2", "CIRCULAR", companies=("A", "B", "C")),
        ]
        truths = [
            _truth_record(1, "CIRCULAR_INVOICING", companies=("A", "B", "C"))
        ]
        report = evaluate_findings(findings, truths)
        self.assertEqual(
            (report["overall"]["tp"], report["overall"]["fp"], report["overall"]["fn"]),
            (1, 1, 0),
        )
        self.assertAlmostEqual(report["overall"]["precision"], 0.5)
        self.assertAlmostEqual(report["overall"]["f1"], 2 / 3)

    def test_one_finding_cannot_claim_two_identical_truths(self) -> None:
        findings = [
            _finding_record("F-1", "SHELL", companies=("A", "B", "C"))
        ]
        truths = [
            _truth_record(1, "SHELL_COMPANY", companies=("A", "B", "C")),
            _truth_record(2, "SHELL_COMPANY", companies=("A", "B", "C")),
        ]
        report = evaluate_findings(findings, truths)
        self.assertEqual(
            (report["overall"]["tp"], report["overall"]["fp"], report["overall"]["fn"]),
            (1, 0, 1),
        )
        self.assertAlmostEqual(report["overall"]["recall"], 0.5)
        self.assertAlmostEqual(report["overall"]["f1"], 2 / 3)

    def test_same_entities_with_different_risk_types_never_cross_match(self) -> None:
        finding = _finding_record(
            "F-X", "CIRCULAR_INVOICING", companies=("A", "B", "C")
        )
        truth = _truth_record(1, "SHELL_COMPANY", companies=("A", "B", "C"))
        report = evaluate_findings([finding], [truth])
        self.assertEqual(
            (report["overall"]["tp"], report["overall"]["fp"], report["overall"]["fn"]),
            (0, 1, 1),
        )

    def test_circular_and_shell_require_exact_nonempty_company_set(self) -> None:
        for risk_type in ("CIRCULAR_INVOICING", "SHELL_COMPANY"):
            with self.subTest(risk_type=risk_type):
                truth = _truth_record(1, risk_type, companies=("A", "B", "C"))
                reordered = _finding_record(
                    "F-MATCH", risk_type, companies=("C", "A", "B", "A")
                )
                subset = _finding_record(
                    "F-NO", risk_type, companies=("A", "B")
                )
                self.assertEqual(
                    evaluate_findings([reordered], [truth])["overall"]["tp"], 1
                )
                rejected = evaluate_findings([subset], [truth])
                self.assertEqual(
                    (rejected["overall"]["fp"], rejected["overall"]["fn"]),
                    (1, 1),
                )

    def test_shared_bank_rejects_conflicting_account_when_both_are_present(self) -> None:
        finding = _finding_record(
            "F-BANK",
            "SHARED_BANK_COLLUSION",
            companies=("A", "B"),
            shared_account="ACC-A",
        )
        conflict = _truth_record(
            1,
            "SHARED_BANK_COLLUSION",
            companies=("A", "B"),
            shared_account="ACC-B",
        )
        missing_optional = _truth_record(
            2, "SHARED_BANK_COLLUSION", companies=("A", "B")
        )
        rejected = evaluate_findings([finding], [conflict])
        accepted = evaluate_findings([finding], [missing_optional])
        self.assertEqual(rejected["overall"]["tp"], 0)
        self.assertEqual(accepted["overall"]["tp"], 1)
        self.assertFalse(accepted["matched"][0]["match"]["shared_account_checked"])

    def test_duplicate_requires_exact_invoice_set(self) -> None:
        truth = _truth_record(
            1, "DUPLICATE_INVOICE", invoices=("I-1", "I-2", "I-3")
        )
        exact = _finding_record(
            "F-YES", "DUPLICATE_INVOICE", invoices=("I-3", "I-1", "I-2")
        )
        subset = _finding_record(
            "F-NO", "DUPLICATE_INVOICE", invoices=("I-1", "I-2")
        )
        self.assertEqual(evaluate_findings([exact], [truth])["overall"]["tp"], 1)
        self.assertEqual(evaluate_findings([subset], [truth])["overall"]["tp"], 0)

    def test_blacklist_and_three_way_reject_conflicting_optional_identifiers(self) -> None:
        cases = (
            (
                _finding_record(
                    "F-BL",
                    "BLACKLISTED_COMPANY",
                    companies=("A",),
                    entry_key="ENTRY-A",
                ),
                _truth_record(
                    1,
                    "BLACKLISTED_COMPANY",
                    companies=("A",),
                    entry_key="ENTRY-B",
                ),
            ),
            (
                _finding_record(
                    "F-TW",
                    "THREE_WAY_MISMATCH",
                    invoices=("I-1",),
                    po_number="PO-A",
                ),
                _truth_record(
                    1,
                    "THREE_WAY_MISMATCH",
                    invoices=("I-1",),
                    po_number="PO-B",
                ),
            ),
        )
        for finding, truth in cases:
            with self.subTest(risk_type=finding["risk_type"]):
                report = evaluate_findings([finding], [truth])
                self.assertEqual(
                    (report["overall"]["tp"], report["overall"]["fp"], report["overall"]["fn"]),
                    (0, 1, 1),
                )

    def test_split_matching_tiers_are_reported_precisely(self) -> None:
        cases = (
            (
                _finding_record(
                    "EXACT-PAIR",
                    "SPLIT_INVOICING",
                    companies=("A", "B"),
                    invoices=("F-X",),
                    seller_tax_id="A",
                    buyer_tax_id="B",
                ),
                _truth_record(
                    1,
                    "SPLIT_INVOICING",
                    companies=("A", "B"),
                    invoices=("T-Y",),
                    seller_tax_id="A",
                    buyer_tax_id="B",
                ),
                "exact_seller_buyer_pair",
                0,
                2,
                0.0,
            ),
            (
                _finding_record(
                    "EXACT-COMPANIES",
                    "SPLIT_INVOICING",
                    companies=("A", "B"),
                    invoices=("I-1", "I-X"),
                ),
                _truth_record(
                    2,
                    "SPLIT_INVOICING",
                    companies=("B", "A"),
                    invoices=("I-1", "I-Y"),
                ),
                "exact_company_set_and_invoice_overlap",
                1,
                2,
                1 / 3,
            ),
            (
                _finding_record(
                    "PARTIAL",
                    "SPLIT_INVOICING",
                    companies=("A", "B"),
                    invoices=("I-1", "I-X"),
                ),
                _truth_record(
                    3,
                    "SPLIT_INVOICING",
                    companies=("A", "C"),
                    invoices=("I-1", "I-Y"),
                ),
                "company_and_invoice_overlap",
                1,
                1,
                1 / 3,
            ),
        )
        for (
            finding,
            truth,
            expected_basis,
            expected_invoice_overlap,
            expected_company_overlap,
            expected_ratio,
        ) in cases:
            with self.subTest(expected_basis=expected_basis):
                report = evaluate_findings([finding], [truth])
                self.assertEqual(report["overall"]["tp"], 1)
                detail = report["matched"][0]["match"]
                self.assertEqual(detail["basis"], expected_basis)
                self.assertEqual(detail["invoice_overlap"], expected_invoice_overlap)
                self.assertEqual(detail["company_overlap"], expected_company_overlap)
                self.assertAlmostEqual(detail["invoice_overlap_ratio"], expected_ratio)

    def test_split_requires_both_company_and_invoice_signal_without_exact_pair(self) -> None:
        truth = _truth_record(
            1,
            "SPLIT_INVOICING",
            companies=("A", "B"),
            invoices=("I-1", "I-2"),
        )
        candidates = (
            _finding_record(
                "COMPANY-ONLY",
                "SPLIT_INVOICING",
                companies=("A", "B"),
                invoices=("OTHER",),
            ),
            _finding_record(
                "INVOICE-ONLY",
                "SPLIT_INVOICING",
                companies=("X", "Y"),
                invoices=("I-1",),
            ),
        )
        for finding in candidates:
            with self.subTest(finding=finding["finding_id"]):
                report = evaluate_findings([finding], [truth])
                self.assertEqual(report["overall"]["tp"], 0)

    def test_matching_maximizes_cardinality_before_local_match_quality(self) -> None:
        """A globally optimal matcher must produce two TPs, not one.

        F-STRONG can match T1 at tier 4 or T2 at tier 2.  F-FLEX can match
        only T1 at tier 3.  A greedy quality-first algorithm consumes T1 with
        F-STRONG and strands both F-FLEX and T2.  Maximum-cardinality matching
        instead chooses F-FLEX->T1 and F-STRONG->T2.
        """

        findings = [
            _finding_record(
                "F-STRONG",
                "SPLIT_INVOICING",
                companies=("A", "B"),
                invoices=("Y",),
                seller_tax_id="A",
                buyer_tax_id="B",
            ),
            _finding_record(
                "F-FLEX",
                "SPLIT_INVOICING",
                companies=("A", "B"),
                invoices=("X",),
            ),
        ]
        truths = [
            _truth_record(
                1,
                "SPLIT_INVOICING",
                companies=("A", "B"),
                invoices=("X",),
                seller_tax_id="A",
                buyer_tax_id="B",
            ),
            _truth_record(
                2,
                "SPLIT_INVOICING",
                companies=("A", "C"),
                invoices=("Y",),
                seller_tax_id="A",
                buyer_tax_id="C",
            ),
        ]
        report = evaluate_findings(findings, truths)
        self.assertEqual(
            (report["overall"]["tp"], report["overall"]["fp"], report["overall"]["fn"]),
            (2, 0, 0),
            "Evaluator used a locally greedy match instead of maximum-cardinality matching",
        )

    def test_report_is_identical_under_input_permutations(self) -> None:
        findings = [
            _finding_record("F-2", "CIRCULAR", companies=("D", "E", "F")),
            _finding_record("F-1", "CIRCULAR", companies=("A", "B", "C")),
            _finding_record("F-X", "SHELL", companies=("X", "Y", "Z")),
        ]
        truths = [
            _truth_record(2, "CIRCULAR_INVOICING", companies=("D", "E", "F")),
            _truth_record(1, "CIRCULAR_INVOICING", companies=("A", "B", "C")),
            _truth_record(3, "SHELL_COMPANY", companies=("X", "Y", "Z")),
        ]
        baseline = evaluate_findings(findings, truths)
        randomizer = random.Random(18_661)
        for attempt in range(30):
            shuffled_findings = list(findings)
            shuffled_truths = list(truths)
            randomizer.shuffle(shuffled_findings)
            randomizer.shuffle(shuffled_truths)
            with self.subTest(attempt=attempt):
                self.assertEqual(
                    evaluate_findings(shuffled_findings, shuffled_truths), baseline
                )

    def test_unknown_risk_type_is_visible_but_never_accidentally_matched(self) -> None:
        finding = _finding_record("F-U", "ALIEN_RISK", companies=("A",))
        truth = _truth_record(1, "ALIEN_RISK", companies=("A",))
        report = evaluate_findings([finding], [truth])
        self.assertEqual(
            (report["overall"]["tp"], report["overall"]["fp"], report["overall"]["fn"]),
            (0, 1, 1),
        )
        self.assertIn("ALIEN_RISK", report["per_rule"])


class TestEvaluatorInputAndPersistence(unittest.TestCase):
    def test_mapping_wrappers_single_records_and_generators_are_supported(self) -> None:
        finding = _finding_record(
            "F-WRAP", "CIRCULAR_INVOICING", companies=("A", "B", "C")
        )
        truth = _truth_record(
            1, "CIRCULAR_INVOICING", companies=("A", "B", "C")
        )
        wrapper_report = evaluate_findings(
            {"findings": [finding]}, {"scenarios": [truth]}
        )
        generator_report = evaluate_findings(
            (record for record in [finding]), (record for record in [truth])
        )
        single_report = evaluate_findings(finding, truth)
        self.assertEqual(wrapper_report, generator_report)
        self.assertEqual(wrapper_report, single_report)

    def test_pydantic_models_dates_decimals_and_sets_become_json_ready(self) -> None:
        finding = _finding(
            "rich",
            rule_id="R001",
            risk_type="CIRCULAR_INVOICING",
            companies={"A", "B", "C"},
            invoices=(),
            evidence={"when": BASE_DATE, "amount": Decimal("12.50")},
        )
        truth = _truth_record(
            1, "CIRCULAR_INVOICING", companies=("A", "B", "C")
        )
        report = evaluate_findings([finding], [truth])
        self.assertEqual(report["overall"]["tp"], 1)
        json.dumps(report, ensure_ascii=False, allow_nan=False)

    def test_non_mapping_record_reports_its_index(self) -> None:
        with self.assertRaisesRegex(TypeError, r"findings\[1\]"):
            evaluate_findings([{"risk_type": "X"}, 123], [])
        with self.assertRaisesRegex(TypeError, r"ground_truth\[0\]"):
            evaluate_findings([], ["not-an-object"])

    def test_utf8_bom_ground_truth_is_loaded_from_self_created_temp_file(self) -> None:
        truth = {
            "ground_truth": [
                _truth_record(
                    1, "CIRCULAR_INVOICING", companies=("A", "B", "C")
                )
            ]
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "independent_truth.json"
            path.write_text(
                "\ufeff" + json.dumps(truth, ensure_ascii=False), encoding="utf-8"
            )
            self.assertEqual(load_ground_truth(path), truth["ground_truth"])

    def test_malformed_json_raises_clear_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "broken.json"
            path.write_text('{"broken": ', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid ground-truth JSON"):
                load_ground_truth(path)

    def test_saved_report_is_deterministic_unicode_json_with_final_newline(self) -> None:
        report = {
            "message": "Dữ liệu thử độc lập",
            "when": BASE_DATE,
            "amount": Decimal("7.25"),
            "tokens": {"z", "a"},
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            first = save_report(report, root / "deep" / "first.json")
            second = save_report(report, root / "second.json")
            first_bytes = first.read_bytes()
            second_bytes = second.read_bytes()
            self.assertEqual(first_bytes, second_bytes)
            self.assertTrue(first_bytes.endswith(b"\n"))
            self.assertIn("Dữ liệu thử độc lập", first.read_text(encoding="utf-8"))

    def test_nan_is_rejected_when_saving_json(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "nan.json"
            with self.assertRaises(ValueError):
                save_report({"unsafe": float("nan")}, path)


class TestMetamorphicEndToEndProperties(unittest.TestCase):
    def test_all_seven_rules_run_from_completely_inline_data(self) -> None:
        result = RuleEngine(
            _full_risk_repository(), default_detectors(), RuleConfig()
        ).run()
        self.assertEqual(result.summary.detectors_run, [f"R00{i}" for i in range(1, 8)])
        self.assertEqual(result.summary.total_findings, 7)
        self.assertEqual(
            set(result.summary.by_risk_type),
            {
                "CIRCULAR_INVOICING",
                "SHARED_BANK_COLLUSION",
                "SPLIT_INVOICING",
                "SHELL_COMPANY",
                "DUPLICATE_INVOICE",
                "BLACKLISTED_COMPANY",
                "THREE_WAY_MISMATCH",
            },
        )

    def test_full_engine_output_is_stable_under_every_repository_list_shuffle(self) -> None:
        baseline_repository = _full_risk_repository()
        baseline = _engine_signature(baseline_repository)
        randomizer = random.Random(7_331_991)

        for attempt in range(25):
            source = _full_risk_repository()
            lists = [
                source.trade_edges_data,
                source.shared_bank_groups_data,
                source.b2b_invoices_data,
                source.company_profiles_data,
                source.duplicate_candidates_data,
                source.blacklist_matches_data,
                source.three_way_records_data,
            ]
            for values in lists:
                randomizer.shuffle(values)
            with self.subTest(attempt=attempt):
                self.assertEqual(_engine_signature(source), baseline)

    def test_adding_nonqualifying_noise_does_not_change_existing_findings(self) -> None:
        baseline = _full_risk_repository()
        expected_ids = {
            item["finding_id"] for item in _engine_signature(baseline)
        }
        noisy = _full_risk_repository()
        noisy.trade_edges_data.append(_edge("NOISE-A", "NOISE-B", count=1))
        noisy.shared_bank_groups_data.append(
            SharedBankGroup("NOISE-ACCOUNT", None, ("ONLY-ONE",))
        )
        noisy.b2b_invoices_data.append(
            _b2b("NOISE-SPLIT", 0, 20_000_000, seller="NOISE-S", buyer="NOISE-B")
        )
        noisy.company_profiles_data.append(
            _profile("NOISE-SHELL", address=None, director=None)
        )
        noisy.duplicate_candidates_data.append(
            _duplicate("NOISE-DUP", issue_date=BASE_DATE + timedelta(days=99))
        )
        noisy.three_way_records_data.append(_three_way("NOISE-3W"))

        actual_ids = {item["finding_id"] for item in _engine_signature(noisy)}
        self.assertEqual(actual_ids, expected_ids)

    def test_parameter_version_changes_provenance_but_not_content_identity(self) -> None:
        repository_a = _full_risk_repository()
        repository_b = _full_risk_repository()
        first = RuleEngine(
            repository_a,
            default_detectors(),
            RuleConfig(parameters_version="version-A"),
        ).run()
        second = RuleEngine(
            repository_b,
            default_detectors(),
            RuleConfig(parameters_version="version-B"),
        ).run()
        self.assertEqual(
            [item.finding_id for item in first.findings],
            [item.finding_id for item in second.findings],
        )
        self.assertEqual({item.parameters_version for item in first.findings}, {"version-A"})
        self.assertEqual({item.parameters_version for item in second.findings}, {"version-B"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
