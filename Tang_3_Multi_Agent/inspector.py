"""External-registry inspector with an injectable, auditable provider."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Protocol
from urllib.parse import quote
from urllib.request import Request, urlopen

from .models import RegistryEvidence


class RegistryProvider(Protocol):
    def lookup(self, tax_id: str) -> RegistryEvidence: ...


class UnavailableRegistryProvider:
    """Safe default: never scrape a portal or fabricate registry data."""

    def lookup(self, tax_id: str) -> RegistryEvidence:
        return RegistryEvidence(
            tax_id=tax_id,
            status="UNAVAILABLE",
            source="NO_REGISTRY_PROVIDER_CONFIGURED",
        )


class HttpRegistryProvider:
    """Adapter for an authorized JSON API configured by the operator.

    ``endpoint_template`` must be HTTPS and contain ``{tax_id}``.  No public
    Vietnamese registry API is assumed by the project; organizations should
    provide an API they are legally entitled to use.
    """

    def __init__(self, endpoint_template: str, token: str | None = None, timeout: float = 8):
        if not endpoint_template.startswith("https://") or "{tax_id}" not in endpoint_template:
            raise ValueError("Registry endpoint must be HTTPS and contain {tax_id}")
        self.endpoint_template = endpoint_template
        self.token = token
        self.timeout = timeout

    @classmethod
    def from_environment(cls) -> "HttpRegistryProvider | None":
        endpoint = os.getenv("GRAPHAI_REGISTRY_API_URL")
        if not endpoint:
            return None
        return cls(endpoint, os.getenv("GRAPHAI_REGISTRY_API_TOKEN"))

    def lookup(self, tax_id: str) -> RegistryEvidence:
        url = self.endpoint_template.format(tax_id=quote(tax_id, safe=""))
        headers = {"Accept": "application/json", "User-Agent": "GraphAI/1.0"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = Request(url, headers=headers)
        try:
            with urlopen(request, timeout=self.timeout) as response:  # noqa: S310 - HTTPS checked above
                payload = json.loads(response.read().decode("utf-8"))
            return self._parse_response(tax_id, payload)
        except Exception as exc:
            return RegistryEvidence(
                tax_id=tax_id,
                status="UNAVAILABLE",
                source=self.source,
                raw_reference=type(exc).__name__,
            )

    source = "AUTHORIZED_REGISTRY_API"

    def _parse_response(self, tax_id: str, payload: object) -> RegistryEvidence:
        if not isinstance(payload, dict) or any(
            payload.get(key) is not None and not isinstance(payload[key], str)
            for key in ("status", "legal_name", "name", "registered_address", "address", "source", "reference")
        ):
            raise ValueError("Invalid registry response")
        status = str(payload.get("status", "UNKNOWN")).upper()
        if status not in {"ACTIVE", "INACTIVE", "NOT_FOUND", "UNAVAILABLE", "UNKNOWN"}:
            status = "UNKNOWN"
        return RegistryEvidence(
            tax_id=tax_id,
            status=status,
            legal_name=payload.get("legal_name") or payload.get("name"),
            registered_address=payload.get("registered_address") or payload.get("address"),
            source=str(payload.get("source") or self.source),
            raw_reference=payload.get("reference"),
        )


class VietQrRegistryProvider(HttpRegistryProvider):
    source = "VietQR (Casso)"

    def __init__(self):
        super().__init__("https://api.vietqr.io/v2/business/{tax_id}")

    def _parse_response(self, tax_id: str, payload: object) -> RegistryEvidence:
        if not isinstance(payload, dict):
            raise ValueError("Invalid VietQR response")
        code = payload.get("code")
        if code in ("51", "52"):
            return RegistryEvidence(tax_id=tax_id, status="NOT_FOUND", source=self.source)
        business = payload.get("data")
        if code != "00" or not isinstance(business, dict) or business.get("id") != tax_id:
            raise ValueError("Missing or mismatched VietQR business record")
        status = str(business.get("status", "")).strip().casefold()
        status = {
            "nnt đang hoạt động": "ACTIVE",
            "đang hoạt động": "ACTIVE",
            "nnt ngừng hoạt động và đã hoàn thành thủ tục chấm dứt hiệu lực mst": "INACTIVE",
        }.get(status, "UNKNOWN")
        return super()._parse_response(tax_id, {
            "status": status,
            "legal_name": business.get("name"),
            "registered_address": business.get("address"),
        })


_STANDARD_TAX_ID_RE = re.compile(r"^[0-9]{10}(?:-[0-9]{3})?$")


class CachedRealTaxIdRegistryProvider:
    """Cache registry lookups in memory and skip non-standard/synthetic tax IDs."""

    def __init__(
        self,
        inner: RegistryProvider,
        *,
        ttl_seconds: float = 3600.0,
        unavailable_ttl_seconds: float = 60.0,
        max_entries: int = 2048,
    ) -> None:
        self.inner = inner
        self.ttl_seconds = float(ttl_seconds)
        self.unavailable_ttl_seconds = float(unavailable_ttl_seconds)
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, RegistryEvidence]] = {}

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def lookup(self, tax_id: str) -> RegistryEvidence:
        clean = str(tax_id or "").strip()
        if not _STANDARD_TAX_ID_RE.fullmatch(clean):
            return RegistryEvidence(
                tax_id=clean or str(tax_id),
                status="UNAVAILABLE",
                source="NON_STANDARD_TAX_ID",
            )

        now = time.monotonic()
        with self._lock:
            cached = self._cache.get(clean)
            if cached is not None and cached[0] > now:
                return cached[1]

        result = self.inner.lookup(clean)
        ttl = self.unavailable_ttl_seconds if result.status == "UNAVAILABLE" else self.ttl_seconds
        with self._lock:
            if len(self._cache) >= self.max_entries:
                oldest_key = min(self._cache, key=lambda k: self._cache[k][0])
                self._cache.pop(oldest_key, None)
            self._cache[clean] = (time.monotonic() + ttl, result)
        return result


_WORKFLOW_PROVIDER_LOCK = threading.Lock()
_WORKFLOW_PROVIDER_KEY: tuple[str, str, bool] | None = None
_WORKFLOW_PROVIDER_INSTANCE: RegistryProvider | None = None


def clear_workflow_registry_cache() -> None:
    global _WORKFLOW_PROVIDER_KEY, _WORKFLOW_PROVIDER_INSTANCE
    with _WORKFLOW_PROVIDER_LOCK:
        if isinstance(_WORKFLOW_PROVIDER_INSTANCE, CachedRealTaxIdRegistryProvider):
            _WORKFLOW_PROVIDER_INSTANCE.clear_cache()
        _WORKFLOW_PROVIDER_KEY = None
        _WORKFLOW_PROVIDER_INSTANCE = None


def build_workflow_registry_provider() -> RegistryProvider:
    """Return cached registry provider (configured API or VietQR) for Tab 4 workflow."""
    global _WORKFLOW_PROVIDER_KEY, _WORKFLOW_PROVIDER_INSTANCE

    endpoint = os.getenv("GRAPHAI_REGISTRY_API_URL", "").strip()
    token = os.getenv("GRAPHAI_REGISTRY_API_TOKEN", "").strip()
    vietqr_enabled = (
        os.getenv("GRAPHAI_WORKFLOW_VIETQR_ENABLED", "true").strip().lower()
        not in {"0", "false", "no", "off"}
    )
    key = (endpoint, token, vietqr_enabled)

    with _WORKFLOW_PROVIDER_LOCK:
        if _WORKFLOW_PROVIDER_INSTANCE is not None and _WORKFLOW_PROVIDER_KEY == key:
            return _WORKFLOW_PROVIDER_INSTANCE
        provider: RegistryProvider
        if endpoint:
            try:
                provider = CachedRealTaxIdRegistryProvider(HttpRegistryProvider(endpoint, token or None))
            except ValueError:
                provider = UnavailableRegistryProvider()
        elif vietqr_enabled:
            provider = CachedRealTaxIdRegistryProvider(VietQrRegistryProvider())
        else:
            provider = UnavailableRegistryProvider()
        _WORKFLOW_PROVIDER_KEY = key
        _WORKFLOW_PROVIDER_INSTANCE = provider
        return provider


class InspectorAgent:
    def __init__(self, provider: RegistryProvider | None = None):
        self.provider = provider or HttpRegistryProvider.from_environment() or UnavailableRegistryProvider()

    def inspect(self, tax_ids: list[str]) -> list[RegistryEvidence]:
        return [self.provider.lookup(tax_id) for tax_id in sorted(set(tax_ids)) if tax_id]
