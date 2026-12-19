"""Built-in deterministic detectors for GraphAI milestone 2B."""

from .blacklist import BlacklistDetector
from .circular_invoicing import CircularInvoicingDetector
from .duplicate_invoice import DuplicateInvoiceDetector
from .payment_cycle import PaymentCycleDetector
from .shared_bank import SharedBankDetector
from .shell_company import ShellCompanyDetector
from .split_invoicing import SplitInvoicingDetector
from .three_way_matching import ThreeWayMatchingDetector
from .sector_rules import sector_detectors


def default_detectors():
    """Return all production detectors in stable rule order."""

    return (
        CircularInvoicingDetector(),
        SharedBankDetector(),
        SplitInvoicingDetector(),
        ShellCompanyDetector(),
        DuplicateInvoiceDetector(),
        BlacklistDetector(),
        ThreeWayMatchingDetector(),
    )


def production_detectors():
    """Return legacy rules, sector-aware rules, and the payment cycle detector."""

    return default_detectors() + sector_detectors() + (PaymentCycleDetector(),)


__all__ = [
    "BlacklistDetector",
    "CircularInvoicingDetector",
    "DuplicateInvoiceDetector",
    "PaymentCycleDetector",
    "SharedBankDetector",
    "ShellCompanyDetector",
    "SplitInvoicingDetector",
    "ThreeWayMatchingDetector",
    "default_detectors",
    "production_detectors",
    "sector_detectors",
]
