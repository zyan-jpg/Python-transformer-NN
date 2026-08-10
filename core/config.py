"""
app/core/config.py

Centralized application configuration using pydantic-settings.
All secrets/URLs are pulled from environment variables (.env in dev,
real env vars in prod). Nothing here is hardcoded.
"""
from functools import lru_cache
from typing import List

from pydantic import Field, PostgresDsn
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- App ---
    APP_NAME: str = "Real-Time Trust & Pricing Intelligence Engine"
    ENVIRONMENT: str = Field(default="development")
    DEBUG: bool = Field(default=False)

    # --- Database (used ONLY for auth/user/query-log tables, never for
    # e-commerce/scraped data — see Zero E-Commerce Caching rule) ---
    DATABASE_URL: PostgresDsn = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/trust_engine"
    )
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20

    # --- Google OAuth2 ---
    GOOGLE_CLIENT_ID: str = Field(default="")
    GOOGLE_ISSUERS: List[str] = Field(
        default=["accounts.google.com", "https://accounts.google.com"]
    )

    # --- SERP / Search provider ---
    SERP_API_KEY: str = Field(default="")
    SERP_ENDPOINT: str = Field(default="https://serpapi.com/search")
    SERP_RESULT_LIMIT: int = 10

    # --- Scraper / HTTP tuning ---
    HTTP_CONNECT_TIMEOUT_S: float = 2.0
    HTTP_READ_TIMEOUT_S: float = 3.0
    HTTP_MAX_CONCURRENCY: int = 10
    HTTP_USER_AGENT: str = (
        "Mozilla/5.0 (compatible; TrustPricingBot/1.0; +https://example.com/bot)"
    )

    # --- Trust / reputation ---
    SAFE_BROWSING_API_KEY: str = Field(default="")
    WHOIS_TIMEOUT_S: float = 2.0

    # --- Ranking model ---
    RANKER_MODEL_PATH: str = Field(default="./models/ranker_100m.pt")
    RANKER_DEVICE: str = Field(default="cuda")  # falls back to cpu if unavailable
    RANKER_MAX_BATCH: int = 16
    RANKER_EMBED_DIM: int = 384

    # --- Monetization ---
    AFFILIATE_TAG_PARAM: str = "aff_id"
    AFFILIATE_TAG_VALUE: str = Field(default="trustengine-20")

    # --- JWT / session (issued by our own backend after Google verify) ---
    JWT_SECRET_KEY: str = Field(default="change-me-in-prod")
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 60 * 24


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton — avoids re-parsing env on every call."""
    return Settings()
