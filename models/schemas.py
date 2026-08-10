"""
app/models/schemas.py

Pydantic v2 models covering the full pipeline contract:
  Query Input -> Scraped Candidate -> Model Output -> Final Frontend Response
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator


# --------------------------------------------------------------------------- #
# Shared enums
# --------------------------------------------------------------------------- #
class StockStatus(str, Enum):
    IN_STOCK = "in_stock"
    OUT_OF_STOCK = "out_of_stock"
    LIMITED = "limited"
    PREORDER = "preorder"
    UNKNOWN = "unknown"


class Currency(str, Enum):
    USD = "USD"
    EUR = "EUR"
    GBP = "GBP"
    INR = "INR"
    OTHER = "OTHER"


# --------------------------------------------------------------------------- #
# 1. Query Input
# --------------------------------------------------------------------------- #
class SearchQueryRequest(BaseModel):
    """Incoming user search request (Step 1 ingest payload)."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(..., min_length=2, max_length=300, examples=["M4 Mac Mini 16GB"])
    max_candidates: int = Field(default=10, ge=1, le=25)
    country: str = Field(default="US", min_length=2, max_length=2, description="ISO 3166-1 alpha-2")
    currency_preference: Currency = Field(default=Currency.USD)

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be blank")
        return v


# --------------------------------------------------------------------------- #
# 2. Scraped Candidate (ephemeral, in-memory only — never persisted)
# --------------------------------------------------------------------------- #
class DomainReputationSignal(BaseModel):
    """Raw trust signals gathered for a candidate's domain."""

    domain: str
    domain_age_days: Optional[int] = Field(default=None, ge=0)
    ssl_valid: bool = False
    ssl_issuer: Optional[str] = None
    safe_browsing_flagged: bool = False
    reputation_score_raw: float = Field(default=0.0, ge=0.0, le=1.0)


class ScrapedCandidate(BaseModel):
    """
    Output of Step 3 (DOM parsing / feature extraction).
    Lives strictly in-process RAM for the duration of one request.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    source_url: HttpUrl
    merchant_name: str
    title: str
    raw_price: float = Field(..., gt=0)
    currency: Currency = Currency.USD
    stock_status: StockStatus = StockStatus.UNKNOWN
    domain_signal: DomainReputationSignal
    fetched_at: datetime = Field(default_factory=datetime.utcnow)
    scrape_latency_ms: Optional[int] = None


# --------------------------------------------------------------------------- #
# 3. Model Output (neural ranker result)
# --------------------------------------------------------------------------- #
class TrustScoreBreakdown(BaseModel):
    """Explains how the unified Deal Quality Score was composed."""

    price_signal: float = Field(..., ge=0.0, le=1.0)
    domain_reputation: float = Field(..., ge=0.0, le=1.0)
    semantic_relevance: float = Field(..., ge=0.0, le=1.0)
    deal_quality_score: float = Field(..., ge=0.0, le=1.0)


class RankedCandidate(BaseModel):
    """A ScrapedCandidate enriched with its inference-time score."""

    merchant_name: str
    source_url: HttpUrl
    price: float
    currency: Currency
    stock_status: StockStatus
    score: TrustScoreBreakdown


class RankerModelOutput(BaseModel):
    """Raw output of ranker.score_candidates() before response assembly."""

    ranked_candidates: list[RankedCandidate]
    inference_latency_ms: int
    model_version: str


# --------------------------------------------------------------------------- #
# 4. Final Frontend Response
# --------------------------------------------------------------------------- #
class BestDeal(BaseModel):
    merchant_name: str
    price: float
    currency: Currency
    stock_status: StockStatus
    trust_score: TrustScoreBreakdown
    monetized_link: HttpUrl


class SearchQueryResponse(BaseModel):
    """Final payload returned to the frontend for a search request."""

    query: str
    best_deal: Optional[BestDeal]
    alternatives: list[RankedCandidate] = Field(default_factory=list)
    candidates_considered: int
    total_latency_ms: int
    generated_at: datetime = Field(default_factory=datetime.utcnow)


class ErrorResponse(BaseModel):
    error_code: str
    message: str
    detail: Optional[str] = None


# --------------------------------------------------------------------------- #
# Auth schemas
# --------------------------------------------------------------------------- #
class GoogleLoginRequest(BaseModel):
    id_token: str = Field(..., min_length=20)


class SessionTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int


class UserSearchLogEntry(BaseModel):
    id: UUID
    query_text: str
    result_count: int
    top_merchant: Optional[str]
    top_price_cents: Optional[int]
    latency_ms: Optional[int]
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)