"""
app/api/v1/endpoints/search.py

Master pipeline endpoint: POST /api/v1/search
Executes Steps 1-5 end to end with full error handling.
"""
from __future__ import annotations

import logging
import time
from urllib.parse import urlencode, urlparse, urlunparse

import httpx
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.database import get_db
from app.core.security import AuthenticatedUser, get_current_user
from app.models.db import User, UserSearchLog
from app.models.schemas import (
    BestDeal,
    ErrorResponse,
    RankedCandidate,
    ScrapedCandidate,
    SearchQueryRequest,
    SearchQueryResponse,
)
from app.services.ranker import NeuralRanker, get_ranker
from app.services.scraper import MerchantScraper
from app.services.serp import SerpAggregator, SerpFetchError
from app.services.trust import TrustEvaluator

logger = logging.getLogger(__name__)
settings = get_settings()

router = APIRouter(prefix="/search", tags=["search"])


async def _get_or_create_user(db: AsyncSession, auth_user: AuthenticatedUser) -> User:
    from sqlalchemy import select

    result = await db.execute(select(User).where(User.google_sub == auth_user.sub))
    user = result.scalar_one_or_none()
    if user is None:
        user = User(google_sub=auth_user.sub, email=auth_user.email or f"{auth_user.sub}@unknown")
        db.add(user)
        await db.flush()
    return user


def _apply_affiliate_tag(url: str) -> str:
    """Wraps a merchant URL with the configured affiliate tracking parameter."""
    parsed = urlparse(url)
    existing_query = parsed.query
    tag = urlencode({settings.AFFILIATE_TAG_PARAM: settings.AFFILIATE_TAG_VALUE})
    new_query = f"{existing_query}&{tag}" if existing_query else tag
    return urlunparse(parsed._replace(query=new_query))


@router.post(
    "",
    response_model=SearchQueryResponse,
    responses={
        502: {"model": ErrorResponse, "description": "Upstream SERP provider failure"},
        503: {"model": ErrorResponse, "description": "No candidates could be scraped"},
    },
)
async def execute_search_pipeline(
    request: SearchQueryRequest,
    auth_user: AuthenticatedUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    ranker: NeuralRanker = Depends(get_ranker),
) -> SearchQueryResponse:
    """
    Full pipeline: auth (already resolved via dependency) -> log query ->
    concurrent SERP fetch -> concurrent scrape+parse -> trust eval ->
    neural ranking -> monetized response. Scraped payloads never touch disk.
    """
    pipeline_started = time.perf_counter()

    # --- Step 1: persist the query log (user already authenticated) ---
    user = await _get_or_create_user(db, auth_user)

    # --- Step 2: concurrent SERP fetch ---
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(
            connect=settings.HTTP_CONNECT_TIMEOUT_S,
            read=settings.HTTP_READ_TIMEOUT_S,
            write=settings.HTTP_CONNECT_TIMEOUT_S,
            pool=settings.HTTP_CONNECT_TIMEOUT_S,
        ),
        headers={"User-Agent": settings.HTTP_USER_AGENT},
    ) as shared_client:
        try:
            async with SerpAggregator(client=shared_client) as serp:
                serp_candidates = await serp.fetch_candidate_urls(
                    query=request.query,
                    limit=min(request.max_candidates, settings.SERP_RESULT_LIMIT),
                    country=request.country,
                )
        except SerpFetchError as exc:
            logger.error("SERP fetch failed for query=%r: %s", request.query, exc)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Search provider unavailable: {exc}",
            ) from exc

        if not serp_candidates:
            await _log_search(db, user, request.query, result_count=0, best=None, latency_ms=0)
            return SearchQueryResponse(
                query=request.query,
                best_deal=None,
                alternatives=[],
                candidates_considered=0,
                total_latency_ms=int((time.perf_counter() - pipeline_started) * 1000),
            )

        # --- Step 3: concurrent scrape + DOM parse ---
        async with MerchantScraper(client=shared_client) as scraper:
            targets = [(str(c.url), c.merchant_hint) for c in serp_candidates]
            scraped: list[ScrapedCandidate] = await scraper.fetch_many(targets)

        if not scraped:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="All candidate stores failed to respond or blocked scraping.",
            )

        # --- Step 3b: enrich each candidate with real trust signals ---
        trust_evaluator = TrustEvaluator(client=shared_client)
        for candidate in scraped:
            candidate.domain_signal = await trust_evaluator.evaluate(str(candidate.source_url))

    # --- Step 4: neural ranking (VRAM inference, off the event loop) ---
    ranker_output = await ranker.score_candidates(request.query, scraped)

    # Purge scraped payload references now that scoring is complete.
    del scraped

    if not ranker_output.ranked_candidates:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ranking model produced no scored candidates.",
        )

    # --- Step 5: monetization + response assembly ---
    winner: RankedCandidate = ranker_output.ranked_candidates[0]
    best_deal = BestDeal(
        merchant_name=winner.merchant_name,
        price=winner.price,
        currency=winner.currency,
        stock_status=winner.stock_status,
        trust_score=winner.score,
        monetized_link=_apply_affiliate_tag(str(winner.source_url)),
    )

    total_latency_ms = int((time.perf_counter() - pipeline_started) * 1000)

    await _log_search(
        db,
        user,
        request.query,
        result_count=len(ranker_output.ranked_candidates),
        best=best_deal,
        latency_ms=total_latency_ms,
    )

    return SearchQueryResponse(
        query=request.query,
        best_deal=best_deal,
        alternatives=ranker_output.ranked_candidates[1:6],
        candidates_considered=len(ranker_output.ranked_candidates),
        total_latency_ms=total_latency_ms,
    )


async def _log_search(
    db: AsyncSession,
    user: User,
    query_text: str,
    result_count: int,
    best: BestDeal | None,
    latency_ms: int,
) -> None:
    log_entry = UserSearchLog(
        user_id=user.id,
        query_text=query_text,
        result_count=result_count,
        top_merchant=best.merchant_name if best else None,
        top_price_cents=int(best.price * 100) if best else None,
        latency_ms=latency_ms,
    )
    db.add(log_entry)
    await db.commit()