"""Detect clusters sharing strong corporate identity signals."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher

from ..config import RuleConfig
from ..models import RiskFinding, Severity
from ..repository import CompanyProfile, GraphRepository


def _normalize(value: str | None) -> str:
    if not value:
        return ""
    text = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"\s+", " ", text).strip()


def _normalize_address(value: str | None) -> str:
    if not value:
        return ""
    text = unicodedata.normalize("NFKD", value).casefold()
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.replace("đ", "d")
    text = re.sub(r"\b(?:floor|tang)\s*\d+[a-z]?\b", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    tokens = text.split()
    aliases = {
        "q": "quan", "district": "quan", "tp": "thanhpho",
        "city": "thanhpho", "p": "phuong", "ward": "phuong",
        "st": "so", "no": "so", "building": "toanha",
    }
    normalized = [aliases.get(token, token) for token in tokens]
    # Join common two-token administrative/building terms.
    return " ".join(normalized).replace("thanh pho", "thanhpho").replace("toa nha", "toanha")


def _address_similarity(left: str, right: str) -> float:
    if left == right:
        return 1.0
    left_tokens, right_tokens = set(left.split()), set(right.split())
    union = left_tokens | right_tokens
    jaccard = len(left_tokens & right_tokens) / len(union) if union else 0.0
    sequence = SequenceMatcher(None, left, right, autojunk=False).ratio()
    return max(jaccard, sequence)


def _addresses_match(
    left: str,
    left_tokens: set[str],
    right: str,
    right_tokens: set[str],
    threshold: float,
) -> bool:
    if left == right:
        return True
    union = left_tokens | right_tokens
    if union and (len(left_tokens & right_tokens) / len(union)) >= threshold:
        return True
    total_len = len(left) + len(right)
    if total_len == 0 or (2.0 * min(len(left), len(right)) / total_len) < threshold:
        return False
    matcher = SequenceMatcher(None, left, right, autojunk=False)
    return matcher.quick_ratio() >= threshold and matcher.ratio() >= threshold


class ShellCompanyDetector:
    rule_id = "R004"
    risk_type = "SHELL_COMPANY"

    def detect(self, repository: GraphRepository, config: RuleConfig) -> list[RiskFinding]:
        capital_limit = (
            config.shell_max_charter_capital
            * config.shell_capital_soft_limit_multiplier
        )
        director_buckets: dict[str, dict[str, list[CompanyProfile]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for profile in repository.company_profiles():
            director = _normalize(profile.director_name)
            norm_addr = _normalize_address(profile.address)
            if norm_addr and director:
                director_buckets[director][norm_addr].append(profile)

        groups: list[list[CompanyProfile]] = []
        for addr_map in director_buckets.values():
            total_profiles = sum(len(items) for items in addr_map.values())
            if total_profiles < config.shell_min_cluster_size:
                continue
            total_low = sum(
                1
                for items in addr_map.values()
                for profile in items
                if profile.charter_capital is not None
                and profile.charter_capital <= capital_limit
            )
            if total_low / config.shell_min_cluster_size < 0.75:
                continue

            tokens_map = {addr: set(addr.split()) for addr in addr_map}
            remaining_addrs = set(addr_map)
            while remaining_addrs:
                seed_addr = remaining_addrs.pop()
                component_addrs = [seed_addr]
                queue = [seed_addr]
                while queue:
                    current_addr = queue.pop()
                    current_tokens = tokens_map[current_addr]
                    neighbours = [
                        cand_addr
                        for cand_addr in remaining_addrs
                        if _addresses_match(
                            current_addr,
                            current_tokens,
                            cand_addr,
                            tokens_map[cand_addr],
                            config.shell_address_similarity,
                        )
                    ]
                    for cand_addr in neighbours:
                        remaining_addrs.remove(cand_addr)
                        component_addrs.append(cand_addr)
                        queue.append(cand_addr)
                component: list[CompanyProfile] = []
                for addr in component_addrs:
                    component.extend(addr_map[addr])
                groups.append(component)

        findings: list[RiskFinding] = []
        for profiles in sorted(groups, key=lambda items: sorted(item.tax_id for item in items)):
            if len(profiles) < config.shell_min_cluster_size:
                continue
            low_capital = [
                profile for profile in profiles
                if profile.charter_capital is not None
                and profile.charter_capital <= capital_limit
            ]
            if len(low_capital) / len(profiles) < 0.75:
                continue
            companies = sorted(profile.tax_id for profile in profiles)
            total_flow = sum(
                profile.outgoing_total_amount + profile.incoming_total_amount
                for profile in profiles
            )
            score = min(99.0, 78.0 + len(profiles) * 2.0 + len(low_capital))
            findings.append(
                RiskFinding(
                    rule_id=self.rule_id,
                    risk_type=self.risk_type,
                    severity=Severity.CRITICAL if score >= 90 else Severity.HIGH,
                    risk_score=score,
                    companies=companies,
                    evidence={
                        "shared_address": profiles[0].address,
                        "normalized_address": _normalize_address(profiles[0].address),
                        "address_similarity_threshold": config.shell_address_similarity,
                        "shared_director": profiles[0].director_name,
                        "cluster_size": len(profiles),
                        "low_capital_count": len(low_capital),
                        "total_transaction_flow": total_flow,
                    },
                    explanation=(
                        f"Cụm {len(profiles)} doanh nghiệp có cùng địa chỉ và người đại diện; "
                        "đây là dấu hiệu rủi ro cần xác minh, không phải kết luận pháp lý."
                    ),
                    parameters_version=config.parameters_version,
                )
            )
        return findings
