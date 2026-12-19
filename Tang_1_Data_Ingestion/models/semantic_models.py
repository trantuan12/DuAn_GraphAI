"""Semantic metadata added to normalized invoice records in schema v3."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class DocumentLineage(BaseModel):
    """Business lineage between an invoice and an earlier invoice."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    status: str = Field(default="ORIGINAL")
    reference_template: Optional[str] = None
    reference_series: Optional[str] = None
    reference_number: Optional[str] = None
    reference_date: Optional[str] = None
    reason: Optional[str] = None

    @property
    def reference_key(self) -> Optional[str]:
        parts = (
            self.reference_template,
            self.reference_series,
            self.reference_number,
        )
        return "|".join(parts) if all(parts) else None


class DocumentProvenance(BaseModel):
    """Technical origin used to reproduce and audit a parsed record."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    source_file: Optional[str] = None
    source_format: str = "XML"
    content_sha256: Optional[str] = None
    parser_name: str = "GraphAI Vietnamese e-invoice parser"
    parser_version: str = "3.1"
    normalization_actions: list[str] = Field(default_factory=list)
    parsed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
