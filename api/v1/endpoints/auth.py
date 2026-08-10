"""
app/api/v1/endpoints/auth.py

Exchanges a Google-issued ID token for our own short-lived session JWT.
"""
import asyncio
import logging

from fastapi import APIRouter, HTTPException, status

from app.core.config import get_settings
from app.core.security import AuthError, issue_session_jwt, verify_google_id_token
from app.models.schemas import GoogleLoginRequest, SessionTokenResponse

logger = logging.getLogger(__name__)
settings = get_settings()

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/google", response_model=SessionTokenResponse)
async def login_with_google(payload: GoogleLoginRequest) -> SessionTokenResponse:
    """Verify the Google ID token (crypto-bound, run off-loop) and mint a session JWT."""
    try:
        user = await asyncio.to_thread(verify_google_id_token, payload.id_token)
    except AuthError as exc:
        logger.info("Google login rejected: %s", exc.detail)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=exc.detail) from exc

    access_token = issue_session_jwt(user)
    return SessionTokenResponse(
        access_token=access_token,
        expires_in_minutes=settings.JWT_EXPIRE_MINUTES,
    )
