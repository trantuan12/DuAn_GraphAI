"""Deterministically oversample minority decisions in an existing train split."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def balance(source_dir: Path, output_dir: Path, *, seed: int = 42) -> dict:
    source_train = source_dir / "train.jsonl"
    records = [json.loads(line) for line in source_train.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_decision: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_decision[record["target"]["decision"]].append(record)
    if len(by_decision) < 2:
        raise ValueError("At least two decision classes are required for balancing")

    target_count = max(map(len, by_decision.values()))
    balanced = []
    for decision in sorted(by_decision):
        group = sorted(by_decision[decision], key=lambda item: item["case_id"])
        for index in range(target_count):
            record = copy.deepcopy(group[index % len(group)])
            if index >= len(group):
                record["case_id"] = f"{record['case_id']}-OVERSAMPLE-{index:03d}"
            balanced.append(record)
    random.Random(seed).shuffle(balanced)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in balanced),
        encoding="utf-8", newline="\n",
    )
    for name in ("validation.jsonl", "test.jsonl"):
        shutil.copyfile(source_dir / name, output_dir / name)
    manifest = {
        "strategy": "deterministic_minority_oversampling",
        "seed": seed,
        "source_train_sha256": _hash(source_train),
        "source_counts": dict(sorted(Counter(item["target"]["decision"] for item in records).items())),
        "balanced_counts": dict(sorted(Counter(item["target"]["decision"] for item in balanced).items())),
        "absent_classes": sorted({"REVIEW", "HOLD", "ESCALATE"} - set(by_decision)),
        "train_count": len(balanced),
    }
    (output_dir / "balance_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(balance(args.source_dir, args.output_dir, seed=args.seed), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
