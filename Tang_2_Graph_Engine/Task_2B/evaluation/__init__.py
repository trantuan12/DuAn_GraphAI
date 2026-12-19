"""Ground-truth evaluation utilities for Task 2B.

Only this package is allowed to read the labelled synthetic ground truth.  Rule
detectors receive graph data only, which prevents evaluation labels from
leaking into detection logic.
"""

from .evaluator import evaluate_findings, load_ground_truth, save_report
from .metrics import calculate_metrics, safe_divide

__all__ = [
    "calculate_metrics",
    "evaluate_findings",
    "load_ground_truth",
    "safe_divide",
    "save_report",
]
