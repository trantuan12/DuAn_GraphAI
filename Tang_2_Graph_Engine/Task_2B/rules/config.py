"""Validated parameters for deterministic risk rules."""

from __future__ import annotations

import os
from datetime import date

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RuleConfig(BaseModel):
    """
    Central rule configuration.

    Keeping thresholds here makes evaluations reproducible and prevents
    detector implementations from scattering unexplained magic numbers.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    parameters_version: str = Field(default="2B-v2-2026-10", min_length=1)

    cycle_min_length: int = Field(default=3, ge=3, le=30)
    cycle_max_length: int = Field(default=15, ge=3, le=30)
    cycle_min_invoices_per_edge: int = Field(default=2, ge=1)
    cycle_single_invoice_min_amount: float = Field(default=50_000_000_000, gt=0)
    cycle_temporal_window_days: int = Field(default=180, ge=1, le=3660)

    # The current tax-document threshold is VND 5m including VAT from
    # 2025-07-01.  The legacy VND 20m value remains explicit for old records.
    split_invoice_threshold: float = Field(default=5_000_000, gt=0)
    split_legacy_threshold: float = Field(default=20_000_000, gt=0)
    split_threshold_effective_date: date = Field(default=date(2025, 7, 1))
    split_candidate_max_amount: float = Field(default=25_000_000, gt=0)
    split_window_days: int = Field(default=14, ge=1)
    split_min_invoice_count: int = Field(default=3, ge=2)

    shared_bank_whitelist_accounts: tuple[str, ...] = ()
    shared_bank_whitelist_prefixes: tuple[str, ...] = ("7111",)
    shared_bank_whitelist_markers: tuple[str, ...] = (
        "KHO BAC", "STATE TREASURY", "VNPAY", "MOMO", "VIETTELPAY",
        "SHOPEEPAY", "PAYOO", "CONG THANH TOAN", "CONG THU HO",
    )

    shell_min_cluster_size: int = Field(default=3, ge=2)
    shell_max_charter_capital: float = Field(default=500_000_000, ge=0)
    shell_registration_window_days: int = Field(default=90, ge=0)
    shell_min_shared_signals: int = Field(default=2, ge=1, le=3)
    shell_high_transaction_amount: float = Field(default=1_000_000_000, ge=0)
    shell_address_similarity: float = Field(default=0.82, ge=0, le=1)
    shell_capital_soft_limit_multiplier: float = Field(default=1.005, ge=1)

    duplicate_amount_tolerance: float = Field(default=1.0, ge=0)
    duplicate_date_window_days: int = Field(default=3, ge=0, le=365)
    three_way_relative_tolerance: float = Field(default=0.01, ge=0, le=1)
    three_way_absolute_tolerance: float = Field(default=1.0, ge=0)

    retail_amount_tolerance: float = Field(default=1.0, ge=0)
    retail_burst_receipt_count: int = Field(default=20, ge=2)
    construction_amount_tolerance: float = Field(default=1.0, ge=0)
    blacklist_as_of_date: date | None = None

    @model_validator(mode="after")
    def _validate_ranges(self) -> "RuleConfig":
        if self.cycle_min_length > self.cycle_max_length:
            raise ValueError("cycle_min_length must be <= cycle_max_length")
        return self

    @classmethod
    def from_env(cls) -> "RuleConfig":
        """Build a validated RuleConfig with optional GRAPHAI_RULE_* environment overrides."""
        overrides: dict[str, object] = {}
        int_fields = (
            ("GRAPHAI_RULE_CYCLE_MIN_LENGTH", "cycle_min_length"),
            ("GRAPHAI_RULE_CYCLE_MAX_LENGTH", "cycle_max_length"),
            ("GRAPHAI_RULE_CYCLE_MIN_INVOICES", "cycle_min_invoices_per_edge"),
            ("GRAPHAI_RULE_CYCLE_WINDOW_DAYS", "cycle_temporal_window_days"),
            ("GRAPHAI_RULE_SPLIT_WINDOW_DAYS", "split_window_days"),
            ("GRAPHAI_RULE_SPLIT_MIN_COUNT", "split_min_invoice_count"),
            ("GRAPHAI_RULE_SHELL_MIN_CLUSTER", "shell_min_cluster_size"),
            ("GRAPHAI_RULE_SHELL_MIN_SIGNALS", "shell_min_shared_signals"),
            ("GRAPHAI_RULE_DUPLICATE_WINDOW_DAYS", "duplicate_date_window_days"),
            ("GRAPHAI_RULE_RETAIL_BURST_COUNT", "retail_burst_receipt_count"),
        )
        float_fields = (
            ("GRAPHAI_RULE_SPLIT_THRESHOLD", "split_invoice_threshold"),
            ("GRAPHAI_RULE_SHELL_MAX_CAPITAL", "shell_max_charter_capital"),
            ("GRAPHAI_RULE_THREE_WAY_REL_TOL", "three_way_relative_tolerance"),
        )
        for env_name, field_name in int_fields:
            raw = os.getenv(env_name, "").strip()
            if raw:
                overrides[field_name] = int(raw)
        for env_name, field_name in float_fields:
            raw = os.getenv(env_name, "").strip()
            if raw:
                overrides[field_name] = float(raw)
        raw_whitelist = os.getenv("GRAPHAI_RULE_SHARED_BANK_WHITELIST", "").strip()
        if raw_whitelist:
            overrides["shared_bank_whitelist_accounts"] = tuple(
                item.strip() for item in raw_whitelist.split(",") if item.strip()
            )
        raw_as_of = os.getenv("GRAPHAI_RULE_AS_OF_DATE", "").strip()
        overrides["blacklist_as_of_date"] = date.fromisoformat(raw_as_of) if raw_as_of else date.today()
        return cls(**overrides)
