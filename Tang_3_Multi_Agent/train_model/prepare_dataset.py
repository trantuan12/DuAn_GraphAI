"""Validate adjudicated cases and create leakage-safe chronological JSONL splits."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from Tang_3_Multi_Agent.models import EvidenceContext


FORBIDDEN_KEYS = {"risk_label", "ground_truth", "fraud_label", "cheat_type"}


class TrainingTarget(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    decision: str
    confidence: float | None = Field(default=None, ge=0, le=1)
    explanation_vi: str = Field(min_length=1, max_length=4000)
    cited_node_ids: list[str] = Field(default_factory=list, max_length=80)
    cited_edge_ids: list[str] = Field(default_factory=list, max_length=120)
    missing_evidence: list[str] = Field(default_factory=list, max_length=50)

    @field_validator("decision")
    @classmethod
    def _decision(cls, value: str) -> str:
        if value not in {"REVIEW", "HOLD", "ESCALATE"}:
            raise ValueError("decision must be REVIEW, HOLD or ESCALATE")
        return value


class Adjudication(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    reviewer_id: str = Field(min_length=1, max_length=256)
    reviewed_at: datetime


class TrainingInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    finding: dict[str, Any]
    evidence_context: EvidenceContext


class AdjudicatedCase(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    case_id: str = Field(min_length=1, max_length=256)
    split_group: str = Field(min_length=1, max_length=256)
    event_date: date
    input: TrainingInput
    target: TrainingTarget
    adjudication: Adjudication

    @field_validator("case_id", "split_group")
    @classmethod
    def _real_identifier(cls, value: str) -> str:
        if "<" in value or ">" in value or value.upper().startswith(("TODO", "EXAMPLE")):
            raise ValueError("Placeholder identifiers are not training data")
        return value

    @model_validator(mode="after")
    def _citations_exist(self) -> "AdjudicatedCase":
        finding_id = str(self.input.finding.get("finding_id") or "")
        if not finding_id or finding_id != self.input.evidence_context.finding_id:
            raise ValueError("finding.finding_id must match evidence_context.finding_id")
        nodes = {node.id for node in self.input.evidence_context.nodes}
        edges = {edge.id for edge in self.input.evidence_context.edges}
        if set(self.target.cited_node_ids) - nodes or set(self.target.cited_edge_ids) - edges:
            raise ValueError("Target cites IDs absent from evidence_context")
        return self


def _find_forbidden(value: Any, path: str = "input") -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            child = f"{path}.{key}"
            if key.lower() in FORBIDDEN_KEYS:
                found.append(child)
            found.extend(_find_forbidden(item, child))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(_find_forbidden(item, f"{path}[{index}]"))
    return found


def load_cases(path: Path) -> list[AdjudicatedCase]:
    cases: list[AdjudicatedCase] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        raw = json.loads(line)
        leaked = _find_forbidden(raw.get("input", {}))
        if leaked:
            raise ValueError(f"Line {line_number} contains label leakage: {', '.join(leaked)}")
        case = AdjudicatedCase.model_validate(raw)
        if case.case_id in seen:
            raise ValueError(f"Duplicate case_id at line {line_number}: {case.case_id}")
        seen.add(case.case_id)
        cases.append(case)
    if not cases:
        raise ValueError("Dataset contains no adjudicated cases")
    return cases


def split_cases(cases: list[AdjudicatedCase], *, seed: int = 42,
                train_ratio: float = 0.8, validation_ratio: float = 0.1) -> dict[str, list[AdjudicatedCase]]:
    groups: dict[str, list[AdjudicatedCase]] = defaultdict(list)
    for case in cases:
        groups[case.split_group].append(case)
    if len(groups) < 3:
        raise ValueError("At least three split_group values are required")
    ordered = sorted(groups, key=lambda group: (
        max(case.event_date for case in groups[group]),
        hashlib.sha256(f"{seed}:{group}".encode()).hexdigest(),
    ))
    train_end = max(1, min(len(ordered) - 2, int(len(ordered) * train_ratio)))
    validation_count = max(1, int(len(ordered) * validation_ratio))
    validation_end = min(len(ordered) - 1, train_end + validation_count)
    names = {
        group: "train" if index < train_end else "validation" if index < validation_end else "test"
        for index, group in enumerate(ordered)
    }
    splits = {name: [] for name in ("train", "validation", "test")}
    for case in sorted(cases, key=lambda item: (item.event_date, item.case_id)):
        splits[names[case.split_group]].append(case)
    return splits


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(input_path: Path, output_dir: Path, *, seed: int = 42) -> dict[str, Any]:
    cases = load_cases(input_path)
    splits = split_cases(cases, seed=seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, Any]] = {}
    for name, records in splits.items():
        path = output_dir / f"{name}.jsonl"
        content = "".join(json.dumps(record.model_dump(mode="json", exclude_none=True), ensure_ascii=False,
                                     sort_keys=True, separators=(",", ":")) + "\n" for record in records)
        path.write_text(content, encoding="utf-8", newline="\n")
        files[name] = {"file": path.name, "count": len(records), "sha256": _sha256(path)}
    manifest = {
        "schema_version": "graphai-adjudicated-v1",
        "source_sha256": _sha256(input_path),
        "seed": seed,
        "split_strategy": "grouped_chronological_80_10_10",
        "files": files,
        "total_cases": len(cases),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Adjudicated JSONL input")
    parser.add_argument("output_dir", type=Path, help="Directory for split files")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args.input, args.output_dir, seed=args.seed), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
