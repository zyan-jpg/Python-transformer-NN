"""
app/core/security.py

Google OAuth2 ID-token verification + our own short-lived JWT session
tokens issued after successful Google verification.
"""
from datetime import datetime, timedelta, timezone
from typing import Optional

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token
from pydantic import BaseModel

from app.core.config import get_settings

settings = get_settings()
bearer_scheme = HTTPBearer(auto_error=True)

_google_request = google_requests.Request()


class AuthenticatedUser(BaseModel):
    """Represents the identity extracted from a verified token."""
    sub: str  # Google subject / stable user id
    email: Optional[str] = None
    email_verified: bool = False


class AuthError(HTTPException):
    def __init__(self, detail: str) -> None:
        super().__init__(status_code=status.HTTP_401_UNAUTHORIZED, detail=detail)


def verify_google_id_token(token: str) -> AuthenticatedUser:
    """
    Verify a raw Google-issued ID token (signature, audience, issuer, exp).
    Raises AuthError on any failure. Synchronous by nature (crypto verify);
    callers from async code should wrap in asyncio.to_thread.
    """
    try:
        payload = id_token.verify_oauth2_token(
            token, _google_request, audience=settings.GOOGLE_CLIENT_ID
        )
    except ValueError as exc:
        raise AuthError(f"Invalid Google ID token: {exc}") from exc

    issuer = payload.get("iss")
    if issuer not in settings.GOOGLE_ISSUERS:
        raise AuthError(f"Unexpected token issuer: {issuer}")

    return AuthenticatedUser(
        sub=payload["sub"],
        email=payload.get("email"),
        email_verified=bool(payload.get("email_verified", False)),
    )


def issue_session_jwt(user: AuthenticatedUser) -> str:
    """Mint our own short-lived session JWT after Google verification succeeds."""
    now = datetime.now(timezone.utc)
    claims = {
        "sub": user.sub,
        "email": user.email,
        "iat": now,
        "exp": now + timedelta(minutes=settings.JWT_EXPIRE_MINUTES),
        "iss": "trust-pricing-engine",
    }
    return jwt.encode(claims, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)


def decode_session_jwt(token: str) -> AuthenticatedUser:
    try:
        payload = jwt.decode(
            token,
            settings.JWT_SECRET_KEY,
            algorithms=[settings.JWT_ALGORITHM],
            issuer="trust-pricing-engine",
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthError("Session token expired") from exc
    except jwt.InvalidTokenError as exc:
        raise AuthError(f"Invalid session token: {exc}") from exc

    return AuthenticatedUser(sub=payload["sub"], email=payload.get("email"))


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
) -> AuthenticatedUser:
    """
    FastAPI dependency: extracts + validates our internal session JWT
    (issued post-Google-verification via /auth/google) from the
    Authorization: Bearer <token> header.
    """
    return decode_session_jwt(credentials.credentials)
