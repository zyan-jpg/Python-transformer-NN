"""
app/services/serp.py

Async SERP/Shopping aggregator (Step 2: High-Speed Concurrent Fetching).
Queries a search-results-page provider for candidate vendor URLs.
"""
import logging
from typing import Optional

import httpx
from pydantic import BaseModel, HttpUrl

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class SerpCandidateUrl(BaseModel):
    """A single candidate vendor result surfaced by the SERP provider."""

    url: HttpUrl
    title: str
    merchant_hint: Optional[str] = None


class SerpFetchError(Exception):
    """Raised when the SERP provider is unreachable or returns malformed data."""


class SerpAggregator:
    """
    Thin async wrapper around the SERP/Shopping API. Owns its own
    httpx.AsyncClient with strict timeouts (per the resilience rule).
    """

    def __init__(self, client: Optional[httpx.AsyncClient] = None) -> None:
        self._external_client = client is not None
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=settings.HTTP_CONNECT_TIMEOUT_S,
                read=settings.HTTP_READ_TIMEOUT_S,
                write=settings.HTTP_CONNECT_TIMEOUT_S,
                pool=settings.HTTP_CONNECT_TIMEOUT_S,
            ),
            headers={"User-Agent": settings.HTTP_USER_AGENT},
        )

    async def __aenter__(self) -> "SerpAggregator":
        return self

    async def __aexit__(self, *exc_info) -> None:
        if not self._external_client:
            await self._client.aclose()

    async def fetch_candidate_urls(
        self, query: str, limit: int, country: str = "US"
    ) -> list[SerpCandidateUrl]:
        """
        Hit the configured SERP/Shopping endpoint and return up to `limit`
        candidate product URLs. Never raises on partial/empty results —
        only raises SerpFetchError on a hard transport/provider failure.
        """
        params = {
            "q": query,
            "api_key": settings.SERP_API_KEY,
            "gl": country.lower(),
            "num": limit,
            "tbm": "shop",
        }
        try:
            response = await self._client.get(settings.SERP_ENDPOINT, params=params)
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            logger.warning("SERP provider timed out for query=%r: %s", query, exc)
            raise SerpFetchError(f"SERP provider timeout: {exc}") from exc
        except httpx.HTTPStatusError as exc:
            logger.warning(
                "SERP provider returned %s for query=%r", exc.response.status_code, query
            )
            raise SerpFetchError(
                f"SERP provider HTTP error: {exc.response.status_code}"
            ) from exc
        except httpx.HTTPError as exc:
            logger.warning("SERP provider transport error for query=%r: %s", query, exc)
            raise SerpFetchError(f"SERP provider transport error: {exc}") from exc

        payload = response.json()
        raw_results = payload.get("shopping_results", []) or payload.get("results", [])

        candidates: list[SerpCandidateUrl] = []
        for item in raw_results[:limit]:
            link = item.get("link") or item.get("product_link")
            if not link:
                continue
            try:
                candidates.append(
                    SerpCandidateUrl(
                        url=link,
                        title=item.get("title", query),
                        merchant_hint=item.get("source") or item.get("merchant"),
                    )
                )
            except Exception as exc:  # malformed single entry — skip, don't fail the batch
                logger.debug("Skipping malformed SERP entry %r: %s", item, exc)
                continue

        return candidates
