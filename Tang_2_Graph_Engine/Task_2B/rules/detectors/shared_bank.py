"""Detect companies that share the same beneficiary bank account."""

from __future__ import annotations

import re
import unicodedata

from ..config import RuleConfig
from ..models import RiskFinding, Severity
from ..repository import GraphRepository


class SharedBankDetector:
    rule_id = "R002"
    risk_type = "SHARED_BANK_COLLUSION"

    @staticmethod
    def _search_key(value: str | None) -> str:
        text = unicodedata.normalize("NFKD", value or "")
        text = "".join(char for char in text if not unicodedata.combining(char))
        return re.sub(r"[^A-Z0-9]+", " ", text.upper()).strip()

    def _is_whitelisted(self, account: str, bank_name: str | None, config: RuleConfig) -> bool:
        account_key = self._search_key(account).replace(" ", "")
        exact = {self._search_key(value).replace(" ", "") for value in config.shared_bank_whitelist_accounts}
        if account_key in exact:
            return True
        if any(account_key.startswith(prefix) for prefix in config.shared_bank_whitelist_prefixes):
            return True
        haystack = f"{self._search_key(account)} {self._search_key(bank_name)}"
        return any(self._search_key(marker) in haystack for marker in config.shared_bank_whitelist_markers)

    def detect(self, repository: GraphRepository, config: RuleConfig) -> list[RiskFinding]:
        findings: list[RiskFinding] = []
        for group in repository.shared_bank_groups():
            if self._is_whitelisted(group.account_number, group.bank_name, config):
                continue
            companies = sorted(set(group.company_tax_ids))
            if len(companies) < 2:
                continue
            score = min(98.0, 82.0 + 4.0 * len(companies))
            findings.append(
                RiskFinding(
                    rule_id=self.rule_id,
                    risk_type=self.risk_type,
                    severity=Severity.CRITICAL if len(companies) >= 3 else Severity.HIGH,
                    risk_score=score,
                    companies=companies,
                    evidence={
                        "shared_account": group.account_number,
                        "bank_name": group.bank_name,
                        "company_count": len(companies),
                    },
                    explanation=(
                        f"Phát hiện {len(companies)} doanh nghiệp cùng sử dụng tài khoản "
                        f"{group.account_number}."
                    ),
                    parameters_version=config.parameters_version,
                )
            )
        return findings
