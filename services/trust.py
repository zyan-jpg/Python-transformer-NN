"""
app/services/trust.py

Domain age, SSL, and Safe Browsing reputation evaluator.
Feeds the Domain Reputation Vector consumed by the neural ranker.
"""
import asyncio
import logging
import socket
import ssl
from datetime import datetime, timezone
from urllib.parse import urlparse

import httpx
import whois  # python-whois

from app.core.config import get_settings
from app.models.schemas import DomainReputationSignal

logger = logging.getLogger(__name__)
settings = get_settings()


class TrustEvaluator:
    """Computes domain reputation signals for a single candidate URL."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def evaluate(self, url: str) -> DomainReputationSignal:
        domain = urlparse(url).hostname or url

        domain_age_days, ssl_valid, ssl_issuer, safe_browsing_flagged = await asyncio.gather(
            self._safe(self._get_domain_age_days, domain),
            self._safe(self._get_ssl_valid, domain),
            self._safe(self._get_ssl_issuer, domain),
            self._safe(self._check_safe_browsing, url),
        )

        reputation_score_raw = self._compute_reputation_score(
            domain_age_days=domain_age_days,
            ssl_valid=bool(ssl_valid),
            safe_browsing_flagged=bool(safe_browsing_flagged),
        )

        return DomainReputationSignal(
            domain=domain,
            domain_age_days=domain_age_days,
            ssl_valid=bool(ssl_valid),
            ssl_issuer=ssl_issuer,
            safe_browsing_flagged=bool(safe_browsing_flagged),
            reputation_score_raw=reputation_score_raw,
        )

    @staticmethod
    async def _safe(fn, *args):
        """Run a sub-check, swallowing failures so one bad signal doesn't
        sink the whole trust evaluation (graceful fallback rule)."""
        try:
            return await asyncio.wait_for(asyncio.to_thread(fn, *args), timeout=settings.WHOIS_TIMEOUT_S)
        except Exception as exc:
            logger.debug("Trust sub-check failed for %r: %s", args, exc)
            return None

    @staticmethod
    def _get_domain_age_days(domain: str) -> int | None:
        record = whois.whois(domain)
        creation_date = record.creation_date
        if isinstance(creation_date, list):
            creation_date = creation_date[0]
        if not creation_date:
            return None
        if creation_date.tzinfo is None:
            creation_date = creation_date.replace(tzinfo=timezone.utc)
        return max((datetime.now(timezone.utc) - creation_date).days, 0)

    @staticmethod
    def _get_ssl_valid(domain: str) -> bool:
        ctx = ssl.create_default_context()
        with socket.create_connection((domain, 443), timeout=settings.WHOIS_TIMEOUT_S) as sock:
            with ctx.wrap_socket(sock, server_hostname=domain) as ssock:
                return ssock.getpeercert() is not None

    @staticmethod
    def _get_ssl_issuer(domain: str) -> str | None:
        ctx = ssl.create_default_context()
        with socket.create_connection((domain, 443), timeout=settings.WHOIS_TIMEOUT_S) as sock:
            with ctx.wrap_socket(sock, server_hostname=domain) as ssock:
                cert = ssock.getpeercert()
        if not cert:
            return None
        issuer_fields = dict(x[0] for x in cert.get("issuer", []))
        return issuer_fields.get("organizationName") or issuer_fields.get("commonName")

    async def _check_safe_browsing(self, url: str) -> bool:
        """Returns True if Google Safe Browsing flags the URL as unsafe."""
        if not settings.SAFE_BROWSING_API_KEY:
            return False
        endpoint = (
            "https://safebrowsing.googleapis.com/v4/threatMatches:find"
            f"?key={settings.SAFE_BROWSING_API_KEY}"
        )
        body = {
            "client": {"clientId": "trust-pricing-engine", "clientVersion": "1.0.0"},
            "threatInfo": {
                "threatTypes": [
                    "MALWARE",
                    "SOCIAL_ENGINEERING",
                    "UNWANTED_SOFTWARE",
                ],
                "platformTypes": ["ANY_PLATFORM"],
                "threatEntryTypes": ["URL"],
                "threatEntries": [{"url": url}],
            },
        }
        response = await self._client.post(endpoint, json=body, timeout=settings.WHOIS_TIMEOUT_S)
        response.raise_for_status()
        payload = response.json()
        return bool(payload.get("matches"))

    @staticmethod
    def _compute_reputation_score(
        domain_age_days: int | None, ssl_valid: bool, safe_browsing_flagged: bool
    ) -> float:
        if safe_browsing_flagged:
            return 0.0

        age_component = 0.0
        if domain_age_days is not None:
            # Saturates at 1.0 around 5 years old; brand-new domains score near 0.
            age_component = min(domain_age_days / (365 * 5), 1.0)

        ssl_component = 1.0 if ssl_valid else 0.0
        score = 0.6 * age_component + 0.4 * ssl_component
        return round(max(0.0, min(score, 1.0)), 4)
