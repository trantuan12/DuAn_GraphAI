"""Small, dependency-free metric helpers used by the 2B evaluator."""

from __future__ import annotations

from numbers import Integral
from typing import Dict


def safe_divide(numerator: float, denominator: float) -> float:
    """Return ``numerator / denominator`` and use ``0.0`` for zero division."""

    if denominator == 0:
        return 0.0
    return numerator / denominator


def _validate_count(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    value = int(value)
    if value < 0:
        raise ValueError(f"{name} must be greater than or equal to zero")
    return value


def calculate_metrics(tp: int, fp: int, fn: int) -> Dict[str, int | float]:
    """Calculate precision, recall and F1 from TP/FP/FN counts.

    Empty inputs deliberately produce zero-valued metrics instead of raising a
    division-by-zero error.  Counts are validated because a negative confusion
    matrix would make the resulting report misleading.
    """

    tp = _validate_count("tp", tp)
    fp = _validate_count("fp", fp)
    fn = _validate_count("fn", fn)

    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    f1 = safe_divide(2.0 * precision * recall, precision + recall)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
