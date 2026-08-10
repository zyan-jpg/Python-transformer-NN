"""
app/services/scraper.py

Async fetcher (httpx) + DOM parser (selectolax) — Step 2/3 of the pipeline.

Enforces:
  - strict 2-3s per-store timeouts
  - bounded concurrency via asyncio.Semaphore
  - graceful per-store fallback (one failing vendor never sinks the batch)
  - zero persistence: parsed HTMLParser objects and raw bytes are dropped
    (`del`) the moment features are extracted (Zero E-Commerce Caching rule)
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Optional

import httpx
from selectolax.parser import HTMLParser

from app.core.config import get_settings
from app.models.schemas import Currency, ScrapedCandidate, StockStatus

logger = logging.getLogger(__name__)
settings = get_settings()

_PRICE_RE = re.compile(r"[\d]+(?:[.,]\d{2})?")
_CURRENCY_SYMBOL_MAP = {
    "$": Currency.USD,
    "US$": Currency.USD,
    "€": Currency.EUR,
    "£": Currency.GBP,
    "₹": Currency.INR,
}

# Common price-bearing selectors, checked in priority order. Real deployments
# should extend this per-merchant (or prefer structured data — see below).
_PRICE_SELECTORS = [
    '[itemprop="price"]',
    'meta[property="product:price:amount"]',
    ".price",
    ".product-price",
    "#priceblock_ourprice",
    "#priceblock_dealprice",
    'span[class*="price"]',
]

_TITLE_SELECTORS = [
    'meta[property="og:title"]',
    'h1[itemprop="name"]',
    "h1",
]

_STOCK_KEYWORDS = {
    StockStatus.OUT_OF_STOCK: ("out of stock", "sold out", "unavailable", "currently unavailable"),
    StockStatus.LIMITED: ("only", "few left", "low stock", "limited stock"),
    StockStatus.PREORDER: ("preorder", "pre-order", "ships in", "coming soon"),
    StockStatus.IN_STOCK: ("in stock", "add to cart", "add to bag", "buy now"),
}


class ScrapeError(Exception):
    """Raised when a single store fetch/parse fails irrecoverably."""


class MerchantScraper:
    """
    Fetches and parses one or many vendor product pages concurrently,
    with strict timeouts and bounded concurrency.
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
            follow_redirects=True,
        )
        self._semaphore = asyncio.Semaphore(settings.HTTP_MAX_CONCURRENCY)

    async def __aenter__(self) -> "MerchantScraper":
        return self

    async def __aexit__(self, *exc_info) -> None:
        if not self._external_client:
            await self._client.aclose()

    async def fetch_and_extract(
        self, url: str, merchant_hint: Optional[str] = None
    ) -> Optional[ScrapedCandidate]:
        """
        Fetch one product page and extract clean features. Returns None
        (never raises) on any failure so the caller's asyncio.gather can
        use return_exceptions=False safely while still tolerating
        individual store failures.
        """
        started = time.perf_counter()
        async with self._semaphore:
            try:
                response = await self._client.get(url)
                response.raise_for_status()
            except httpx.TimeoutException:
                logger.info("Timed out fetching %s", url)
                return None
            except httpx.HTTPStatusError as exc:
                logger.info("HTTP %s fetching %s", exc.response.status_code, url)
                return None
            except httpx.HTTPError as exc:
                logger.info("Transport error fetching %s: %s", url, exc)
                return None

        raw_html = response.text
        try:
            candidate = self._parse_html(
                raw_html=raw_html,
                source_url=url,
                merchant_hint=merchant_hint,
                scrape_latency_ms=int((time.perf_counter() - started) * 1000),
            )
        except ScrapeError as exc:
            logger.info("Parse failure for %s: %s", url, exc)
            candidate = None
        finally:
            # Zero E-Commerce Caching rule: drop raw payload/DOM refs immediately.
            del raw_html
            if "response" in locals():
                del response

        return candidate

    async def fetch_many(
        self, targets: list[tuple[str, Optional[str]]]
    ) -> list[ScrapedCandidate]:
        """
        Concurrently fetch+parse a batch of (url, merchant_hint) pairs.
        Failed individual stores are silently dropped from the result.
        """
        tasks = [self.fetch_and_extract(url, hint) for url, hint in targets]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        candidates: list[ScrapedCandidate] = []
        for target, result in zip(targets, results):
            if isinstance(result, Exception):
                logger.warning("Unhandled scrape exception for %s: %s", target[0], result)
                continue
            if result is not None:
                candidates.append(result)
        return candidates

    # ------------------------------------------------------------------ #
    # Parsing internals
    # ------------------------------------------------------------------ #
    def _parse_html(
        self,
        raw_html: str,
        source_url: str,
        merchant_hint: Optional[str],
        scrape_latency_ms: int,
    ) -> ScrapedCandidate:
        tree = HTMLParser(raw_html)

        # Strip noise so we never carry JS/CSS/nav markup downstream.
        for tag in tree.css("script, style, nav, footer, header, noscript, svg"):
            tag.decompose()

        title = self._extract_title(tree)
        price, currency = self._extract_price(tree)
        stock_status = self._extract_stock_status(tree)
        merchant_name = merchant_hint or self._infer_merchant_name(source_url)

        if price is None:
            raise ScrapeError(f"No parsable price found on {source_url}")

        from urllib.parse import urlparse

        from app.models.schemas import DomainReputationSignal

        domain = urlparse(source_url).hostname or source_url
        # Trust signal is filled in later by TrustEvaluator; placeholder here
        # keeps ScrapedCandidate self-contained immediately post-parse.
        placeholder_signal = DomainReputationSignal(domain=domain)

        candidate = ScrapedCandidate(
            source_url=source_url,
            merchant_name=merchant_name,
            title=title or merchant_name,
            raw_price=price,
            currency=currency,
            stock_status=stock_status,
            domain_signal=placeholder_signal,
            scrape_latency_ms=scrape_latency_ms,
        )

        del tree
        return candidate

    @staticmethod
    def _extract_title(tree: HTMLParser) -> Optional[str]:
        for selector in _TITLE_SELECTORS:
            node = tree.css_first(selector)
            if node is None:
                continue
            content = node.attributes.get("content") if node.tag == "meta" else node.text(strip=True)
            if content:
                return content.strip()
        return None

    @classmethod
    def _extract_price(cls, tree: HTMLParser) -> tuple[Optional[float], Currency]:
        for selector in _PRICE_SELECTORS:
            node = tree.css_first(selector)
            if node is None:
                continue
            raw_text = node.attributes.get("content") if node.tag == "meta" else node.text(strip=True)
            if not raw_text:
                continue
            price = cls._coerce_price(raw_text)
            if price is not None:
                currency = cls._infer_currency(raw_text)
                return price, currency
        return None, Currency.USD

    @staticmethod
    def _coerce_price(raw_text: str) -> Optional[float]:
        cleaned = raw_text.replace(",", "")
        match = _PRICE_RE.search(cleaned)
        if not match:
            return None
        try:
            return float(match.group())
        except ValueError:
            return None

    @staticmethod
    def _infer_currency(raw_text: str) -> Currency:
        for symbol, currency in _CURRENCY_SYMBOL_MAP.items():
            if symbol in raw_text:
                return currency
        return Currency.USD

    @staticmethod
    def _extract_stock_status(tree: HTMLParser) -> StockStatus:
        body_text = (tree.body.text(strip=True) if tree.body else "").lower()
        for status, keywords in _STOCK_KEYWORDS.items():
            if any(keyword in body_text for keyword in keywords):
                return status
        return StockStatus.UNKNOWN

    @staticmethod
    def _infer_merchant_name(source_url: str) -> str:
        from urllib.parse import urlparse

        host = urlparse(source_url).hostname or "unknown-merchant"
        if host.startswith("www."):
            host = host[len("www."):]
        # First label is almost always the brand (amazon.co.uk -> amazon,
        # bestbuy.com -> bestbuy) — far more reliable than counting from the
        # end, which breaks on multi-part TLDs like .co.uk / .com.au.
        core = host.split(".")[0] if host else "unknown-merchant"
        return core.capitalize()