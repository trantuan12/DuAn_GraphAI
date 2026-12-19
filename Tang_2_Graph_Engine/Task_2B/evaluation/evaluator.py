"""Evaluate Task 2B risk findings against labelled synthetic scenarios.

The detector layer must never import the ground-truth file.  This module is the
single comparison boundary: it normalises detector results, performs one-to-one
matching, and produces deterministic JSON-ready reports.
"""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .metrics import calculate_metrics


_RISK_TYPE_ALIASES = {
    "CIRCULAR": "CIRCULAR_INVOICING",
    "CIRCULAR_INVOICE": "CIRCULAR_INVOICING",
    "CIRCULAR_INVOICING": "CIRCULAR_INVOICING",
    "SHARED_BANK": "SHARED_BANK_COLLUSION",
    "SHARED_BANK_ACCOUNT": "SHARED_BANK_COLLUSION",
    "SHARED_BANK_COLLUSION": "SHARED_BANK_COLLUSION",
    "SPLIT": "SPLIT_INVOICING",
    "SPLIT_INVOICE": "SPLIT_INVOICING",
    "SPLIT_INVOICING": "SPLIT_INVOICING",
    "SHELL": "SHELL_COMPANY",
    "SHELL_COMPANY": "SHELL_COMPANY",
    "SHELL_COMPANY_CLUSTER": "SHELL_COMPANY",
    "DUPLICATE": "DUPLICATE_INVOICE",
    "DUPLICATE_INVOICE": "DUPLICATE_INVOICE",
    "BLACKLIST": "BLACKLISTED_COMPANY",
    "BLACKLISTED_COMPANY": "BLACKLISTED_COMPANY",
    "THREE_WAY": "THREE_WAY_MISMATCH",
    "THREE_WAY_MISMATCH": "THREE_WAY_MISMATCH",
    "R001": "CIRCULAR_INVOICING",
    "R002": "SHARED_BANK_COLLUSION",
    "R003": "SPLIT_INVOICING",
    "R004": "SHELL_COMPANY",
    "R005": "DUPLICATE_INVOICE",
    "R006": "BLACKLISTED_COMPANY",
    "R007": "THREE_WAY_MISMATCH",
}

_GROUND_TRUTH_ID_FIELDS = {
    "CIRCULAR_INVOICING": "ring_id",
    "SHARED_BANK_COLLUSION": "pair_id",
    "SPLIT_INVOICING": "case_id",
    "SHELL_COMPANY": "cluster_id",
    "DUPLICATE_INVOICE": "case_id",
    "BLACKLISTED_COMPANY": "case_id",
    "THREE_WAY_MISMATCH": "case_id",
}


def _to_plain(value: Any) -> Any:
    """Convert common model/value types into deterministic JSON-compatible data."""

    if isinstance(value, Enum):
        return _to_plain(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if is_dataclass(value) and not isinstance(value, type):
        return _to_plain(asdict(value))
    if hasattr(value, "model_dump") and callable(value.model_dump):
        try:
            return _to_plain(value.model_dump(mode="json"))
        except TypeError:
            return _to_plain(value.model_dump())
    if hasattr(value, "dict") and callable(value.dict):
        return _to_plain(value.dict())
    if isinstance(value, Mapping):
        return {str(key): _to_plain(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        converted = [_to_plain(item) for item in value]
        return sorted(converted, key=_canonical_json)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_to_plain(item) for item in value]
    if hasattr(value, "__dict__"):
        return {
            str(key): _to_plain(item)
            for key, item in vars(value).items()
            if not str(key).startswith("_")
        }
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _records_from_container(value: Any, *, name: str) -> list[dict[str, Any]]:
    value = _to_plain(value)

    if isinstance(value, Mapping):
        for wrapper_key in ("findings", "ground_truth", "cases", "scenarios"):
            wrapped = value.get(wrapper_key)
            if isinstance(wrapped, list):
                value = wrapped
                break
        else:
            value = [value]

    if not isinstance(value, list):
        if isinstance(value, Iterable) and not isinstance(value, (str, bytes, bytearray)):
            value = list(value)
        else:
            raise TypeError(f"{name} must be a record or an iterable of records")

    records: list[dict[str, Any]] = []
    for index, record in enumerate(value):
        record = _to_plain(record)
        if not isinstance(record, Mapping):
            raise TypeError(f"{name}[{index}] must be an object or mapping")
        records.append(dict(record))
    return records


def load_ground_truth(path: str | Path) -> list[dict[str, Any]]:
    """Load a UTF-8 ground-truth JSON file and return validated records."""

    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid ground-truth JSON in {source}: {exc}") from exc
    return _records_from_container(payload, name="ground_truth")


def _normalise_token(value: Any) -> str:
    if isinstance(value, Enum):
        value = value.value
    return str(value).strip() if value is not None else ""


def _risk_type(record: Mapping[str, Any]) -> str:
    value = record.get("risk_type") or record.get("fraud_type") or record.get("rule_id")
    value = _normalise_token(value).upper().replace("-", "_").replace(" ", "_")
    return _RISK_TYPE_ALIASES.get(value, value or "UNKNOWN")


def _nested_mapping(record: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = record.get(key, {})
    return value if isinstance(value, Mapping) else {}


def _first_value(record: Mapping[str, Any], *keys: str) -> Any:
    containers = (
        record,
        _nested_mapping(record, "entities"),
        _nested_mapping(record, "evidence"),
        _nested_mapping(record, "metadata"),
    )
    for container in containers:
        for key in keys:
            value = container.get(key)
            if value is not None and value != "":
                return value
    return None


def _token_set(record: Mapping[str, Any], *keys: str) -> frozenset[str]:
    value = _first_value(record, *keys)
    if value is None:
        return frozenset()
    if isinstance(value, Mapping):
        value = value.values()
    elif isinstance(value, (str, int, float, Decimal)):
        value = [value]
    try:
        return frozenset(
            token
            for token in (_normalise_token(item) for item in value)
            if token
        )
    except TypeError:
        token = _normalise_token(value)
        return frozenset([token]) if token else frozenset()


def _companies(record: Mapping[str, Any]) -> frozenset[str]:
    return _token_set(
        record,
        "companies",
        "company_tax_ids",
        "company_ids",
        "entity_ids",
    )


def _invoices(record: Mapping[str, Any]) -> frozenset[str]:
    return _token_set(record, "invoices", "invoice_ids", "invoice_keys")


def _shared_account(record: Mapping[str, Any]) -> str:
    return _normalise_token(
        _first_value(
            record,
            "shared_account",
            "shared_bank_account",
            "account_number",
            "bank_account",
        )
    )


def _seller_buyer(record: Mapping[str, Any]) -> tuple[str, str]:
    seller = _normalise_token(
        _first_value(record, "seller_tax_id", "seller_id", "seller")
    )
    buyer = _normalise_token(
        _first_value(record, "buyer_tax_id", "buyer_id", "buyer")
    )
    return seller, buyer


def _overlap_ratio(left: frozenset[str], right: frozenset[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _match_candidate(
    risk_type: str,
    finding: Mapping[str, Any],
    truth: Mapping[str, Any],
) -> tuple[tuple[float, ...], dict[str, Any]] | None:
    finding_companies = _companies(finding)
    truth_companies = _companies(truth)

    if risk_type in {"CIRCULAR_INVOICING", "SHELL_COMPANY"}:
        if not finding_companies or finding_companies != truth_companies:
            return None
        return (
            (4.0, float(len(finding_companies))),
            {"basis": "exact_company_set", "company_overlap": len(finding_companies)},
        )

    if risk_type == "SHARED_BANK_COLLUSION":
        if not finding_companies or finding_companies != truth_companies:
            return None
        finding_account = _shared_account(finding)
        truth_account = _shared_account(truth)
        if finding_account and truth_account and finding_account != truth_account:
            return None
        account_matched = bool(finding_account and truth_account)
        return (
            (4.0, 1.0 if account_matched else 0.0),
            {
                "basis": "exact_company_set_and_account"
                if account_matched
                else "exact_company_set",
                "company_overlap": len(finding_companies),
                "shared_account_checked": account_matched,
            },
        )

    if risk_type == "SPLIT_INVOICING":
        finding_seller, finding_buyer = _seller_buyer(finding)
        truth_seller, truth_buyer = _seller_buyer(truth)
        exact_pair = bool(
            finding_seller
            and finding_buyer
            and truth_seller
            and truth_buyer
            and finding_seller == truth_seller
            and finding_buyer == truth_buyer
        )
        exact_companies = bool(
            finding_companies and finding_companies == truth_companies
        )
        finding_invoices = _invoices(finding)
        truth_invoices = _invoices(truth)
        invoice_overlap = len(finding_invoices & truth_invoices)
        company_overlap = len(finding_companies & truth_companies)
        invoice_ratio = _overlap_ratio(finding_invoices, truth_invoices)

        if exact_pair:
            tier = 4.0
            basis = "exact_seller_buyer_pair"
        elif exact_companies and invoice_overlap:
            tier = 3.0
            basis = "exact_company_set_and_invoice_overlap"
        elif company_overlap and invoice_overlap:
            tier = 2.0
            basis = "company_and_invoice_overlap"
        else:
            return None

        return (
            (
                tier,
                invoice_ratio,
                float(invoice_overlap),
                float(company_overlap),
            ),
            {
                "basis": basis,
                "exact_seller_buyer": exact_pair,
                "company_overlap": company_overlap,
                "invoice_overlap": invoice_overlap,
                "invoice_overlap_ratio": invoice_ratio,
            },
        )

    if risk_type == "DUPLICATE_INVOICE":
        finding_invoices = _invoices(finding)
        truth_invoices = _invoices(truth)
        if not finding_invoices or finding_invoices != truth_invoices:
            return None
        return (
            (5.0, float(len(finding_invoices))),
            {"basis": "exact_invoice_set", "invoice_overlap": len(finding_invoices)},
        )

    if risk_type == "BLACKLISTED_COMPANY":
        if not finding_companies or finding_companies != truth_companies:
            return None
        finding_entry = _normalise_token(_first_value(finding, "entry_key"))
        truth_entry = _normalise_token(_first_value(truth, "entry_key"))
        if finding_entry and truth_entry and finding_entry != truth_entry:
            return None
        return (
            (5.0, 1.0 if finding_entry and truth_entry else 0.0),
            {"basis": "exact_company_and_entry"},
        )

    if risk_type == "THREE_WAY_MISMATCH":
        finding_invoices = _invoices(finding)
        truth_invoices = _invoices(truth)
        finding_po = _normalise_token(_first_value(finding, "po_number"))
        truth_po = _normalise_token(_first_value(truth, "po_number"))
        if not finding_invoices or finding_invoices != truth_invoices:
            return None
        if finding_po and truth_po and finding_po != truth_po:
            return None
        return (
            (5.0, 1.0 if finding_po and truth_po else 0.0),
            {"basis": "exact_invoice_and_po"},
        )

    return None


def _finding_id(record: Mapping[str, Any], risk_type: str) -> str:
    identifier = (
        record.get("finding_id")
        or record.get("id")
        or record.get("alert_id")
    )
    if identifier is not None and str(identifier).strip():
        return str(identifier)



    return f"{risk_type}:anonymous"


def _truth_id(record: Mapping[str, Any], risk_type: str) -> str:
    field = _GROUND_TRUTH_ID_FIELDS.get(risk_type)
    identifier = record.get(field) if field else None
    if identifier is None:
        identifier = record.get("ground_truth_id") or record.get("id")
    suffix = str(identifier) if identifier is not None else "anonymous"
    return f"{risk_type}:{suffix}"


def _record_sort_key(record: Mapping[str, Any], *, truth: bool) -> tuple[str, str, str]:
    risk_type = _risk_type(record)
    identifier = _truth_id(record, risk_type) if truth else _finding_id(record, risk_type)
    return risk_type, identifier, _canonical_json(record)


def _evaluate_rule(
    risk_type: str,
    findings: list[dict[str, Any]],
    truths: list[dict[str, Any]],
) -> dict[str, Any]:
    candidates: list[
        tuple[tuple[float, ...], int, int, dict[str, Any]]
    ] = []
    for finding_index, finding in enumerate(findings):
        for truth_index, truth in enumerate(truths):
            candidate = _match_candidate(risk_type, finding, truth)
            if candidate is not None:
                score, detail = candidate
                candidates.append((score, finding_index, truth_index, detail))



    # Maximum-cardinality bipartite matching is required here.  A global
    # greedy score sort can consume the only valid truth for another finding
    # and incorrectly lower recall even though a complete matching exists.
    adjacency: dict[int, list[tuple[int, tuple[float, ...], dict[str, Any]]]] = {}
    for score, finding_index, truth_index, detail in candidates:
        adjacency.setdefault(finding_index, []).append((truth_index, score, detail))
    for edges in adjacency.values():
        edges.sort(key=lambda edge: (tuple(-value for value in edge[1]), edge[0]))

    truth_to_finding: dict[int, int] = {}
    selected_edge: dict[tuple[int, int], dict[str, Any]] = {}

    def augment(finding_index: int, visited_truths: set[int]) -> bool:
        for truth_index, _score, detail in adjacency.get(finding_index, []):
            if truth_index in visited_truths:
                continue
            visited_truths.add(truth_index)
            displaced = truth_to_finding.get(truth_index)
            if displaced is None or augment(displaced, visited_truths):
                truth_to_finding[truth_index] = finding_index
                selected_edge[(finding_index, truth_index)] = detail
                return True
        return False

    finding_order = sorted(
        range(len(findings)),
        key=lambda index: (len(adjacency.get(index, [])), index),
    )
    for finding_index in finding_order:
        augment(finding_index, set())

    matched_finding_indices = set(truth_to_finding.values())
    matched_truth_indices = set(truth_to_finding)
    matched: list[dict[str, Any]] = []
    for truth_index, finding_index in truth_to_finding.items():
        finding = findings[finding_index]
        truth = truths[truth_index]
        detail = selected_edge[(finding_index, truth_index)]
        matched.append(
            {
                "risk_type": risk_type,
                "finding_id": _finding_id(finding, risk_type),
                "ground_truth_id": _truth_id(truth, risk_type),
                "match": detail,
                "finding": finding,
                "ground_truth": truth,
            }
        )

    false_positives = [
        {
            "risk_type": risk_type,
            "finding_id": _finding_id(finding, risk_type),
            "finding": finding,
        }
        for index, finding in enumerate(findings)
        if index not in matched_finding_indices
    ]
    false_negatives = [
        {
            "risk_type": risk_type,
            "ground_truth_id": _truth_id(truth, risk_type),
            "ground_truth": truth,
        }
        for index, truth in enumerate(truths)
        if index not in matched_truth_indices
    ]

    matched.sort(key=lambda item: (item["ground_truth_id"], item["finding_id"]))
    false_positives.sort(
        key=lambda item: (item["finding_id"], _canonical_json(item["finding"]))
    )
    false_negatives.sort(key=lambda item: item["ground_truth_id"])

    metrics = calculate_metrics(
        tp=len(matched),
        fp=len(false_positives),
        fn=len(false_negatives),
    )
    return {
        "risk_type": risk_type,
        "finding_count": len(findings),
        "ground_truth_count": len(truths),
        **metrics,
        "matched": matched,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def evaluate_findings(findings: Any, ground_truth: Any) -> dict[str, Any]:
    """Evaluate findings against ground truth and return a JSON-ready report.

    ``findings`` accepts dictionaries, dataclasses, Pydantic models, or an
    iterable/mixed collection of these.  ``ground_truth`` accepts the same
    record containers or a filesystem path to ``fraud_ground_truth.json``.

    Matching is one-to-one.  Duplicate detector alerts therefore count as one
    true positive plus additional false positives, instead of inflating recall.
    """

    finding_records = _records_from_container(findings, name="findings")
    if isinstance(ground_truth, (str, Path)):
        truth_records = load_ground_truth(ground_truth)
    else:
        truth_records = _records_from_container(ground_truth, name="ground_truth")

    finding_records.sort(key=lambda record: _record_sort_key(record, truth=False))
    truth_records.sort(key=lambda record: _record_sort_key(record, truth=True))

    risk_types = sorted(
        {_risk_type(record) for record in finding_records}
        | {_risk_type(record) for record in truth_records}
    )

    per_rule: dict[str, dict[str, Any]] = {}
    all_matched: list[dict[str, Any]] = []
    all_false_positives: list[dict[str, Any]] = []
    all_false_negatives: list[dict[str, Any]] = []

    for risk_type in risk_types:
        rule_findings = [
            record for record in finding_records if _risk_type(record) == risk_type
        ]
        rule_truths = [
            record for record in truth_records if _risk_type(record) == risk_type
        ]
        rule_report = _evaluate_rule(risk_type, rule_findings, rule_truths)
        per_rule[risk_type] = rule_report
        all_matched.extend(rule_report["matched"])
        all_false_positives.extend(rule_report["false_positives"])
        all_false_negatives.extend(rule_report["false_negatives"])

    overall_metrics = calculate_metrics(
        tp=len(all_matched),
        fp=len(all_false_positives),
        fn=len(all_false_negatives),
    )

    return {
        "schema_version": "2B-evaluation-v1",
        "overall": {
            "finding_count": len(finding_records),
            "ground_truth_count": len(truth_records),
            **overall_metrics,
        },
        "per_rule": per_rule,
        "matched": all_matched,
        "false_positives": all_false_positives,
        "false_negatives": all_false_negatives,
    }


def save_report(report: Mapping[str, Any], path: str | Path) -> Path:
    """Save a report as deterministic, UTF-8 JSON and return its path."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    plain_report = _to_plain(report)
    destination.write_text(
        json.dumps(
            plain_report,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return destination
