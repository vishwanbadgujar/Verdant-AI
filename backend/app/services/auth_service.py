"""Google Identity Services ID-token verification and opaque SQLite sessions.

Security properties:
  - Verifies Google ID tokens server-side using ``google-auth`` (signature,
    audience == ``GOOGLE_CLIENT_ID``, issuer, expiry, and ``email_verified``).
  - Never stores raw OAuth ID tokens or raw session tokens in SQLite; stores
    only SHA-256 digests of CSPRNG opaque session tokens.
  - Issues ``HttpOnly`` cookies (``Secure=True; SameSite=None`` on HTTPS
    production origins such as Render, ``Secure=False; SameSite=Lax`` on local
    HTTP development).
  - Enforces server-side session expiry and immediate revocation on logout.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import logging
import os
import secrets
from typing import Any, Final

from fastapi import HTTPException, Request, Response
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token

logger = logging.getLogger(__name__)

SESSION_COOKIE_NAME: Final[str] = "verdant_session"
DEFAULT_SESSION_TTL_DAYS: Final[int] = 7
VALID_GOOGLE_ISSUERS: Final[frozenset[str]] = frozenset(
    {"accounts.google.com", "https://accounts.google.com"}
)


class AuthConfigurationError(RuntimeError):
    """Raised when ``GOOGLE_CLIENT_ID`` is missing or invalid."""


class AuthTokenError(ValueError):
    """Raised when a Google ID token fails signature or claim validation."""


@dataclass(frozen=True, slots=True)
class AuthenticatedUser:
    """Verified user identity attached to authenticated API requests."""

    id: str
    email: str
    name: str
    picture: str | None = None

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "email": self.email,
            "name": self.name,
            "picture": self.picture,
        }


def get_google_client_id() -> str:
    return os.getenv("GOOGLE_CLIENT_ID", "").strip()


def get_session_ttl_days() -> int:
    raw = os.getenv("SESSION_TTL_DAYS", "").strip()
    if not raw:
        return DEFAULT_SESSION_TTL_DAYS
    try:
        parsed = int(raw)
        return max(1, min(30, parsed))
    except ValueError:
        return DEFAULT_SESSION_TTL_DAYS


def generate_session_token() -> str:
    """Generate a high-entropy opaque session token."""
    return secrets.token_urlsafe(32)


def hash_session_token(raw_token: str) -> str:
    """Return the SHA-256 hex digest stored in SQLite (never persist raw token)."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def compute_session_expiry_iso(ttl_days: int | None = None) -> str:
    days = ttl_days if ttl_days is not None else get_session_ttl_days()
    expires = datetime.now(timezone.utc) + timedelta(days=days)
    return expires.strftime("%Y-%m-%dT%H:%M:%SZ")


def is_https_request(request: Request) -> bool:
    """Detect HTTPS behind Render's TLS proxy or explicit ``COOKIE_SECURE`` env."""
    env_secure = os.getenv("COOKIE_SECURE", "").strip().lower()
    if env_secure in ("1", "true", "yes"):
        return True
    if env_secure in ("0", "false", "no"):
        return False
    forwarded = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    if forwarded == "https":
        return True
    return request.url.scheme == "https"


def set_session_cookie(response: Response, request: Request, raw_token: str) -> None:
    secure = is_https_request(request)
    ttl_seconds = get_session_ttl_days() * 86400
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        max_age=ttl_seconds,
        httponly=True,
        secure=secure,
        samesite="none" if secure else "lax",
        path="/",
    )


def clear_session_cookie(response: Response, request: Request) -> None:
    secure = is_https_request(request)
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        httponly=True,
        secure=secure,
        samesite="none" if secure else "lax",
        path="/",
    )


def verify_google_id_token(
    credential: str,
    *,
    expected_client_id: str | None = None,
) -> dict[str, Any]:
    """Verify a Google Identity Services ID token and return normalized profile claims."""
    client_id = (expected_client_id if expected_client_id is not None else get_google_client_id()).strip()
    if not client_id:
        raise AuthConfigurationError("GOOGLE_CLIENT_ID is not configured on the backend.")

    if not isinstance(credential, str) or not credential.strip():
        raise AuthTokenError("Missing Google credential token.")

    try:
        claims = google_id_token.verify_oauth2_token(
            credential.strip(),
            google_requests.Request(),
            client_id,
        )
    except Exception as exc:
        logger.warning("Google ID token verification failed: %s", type(exc).__name__)
        raise AuthTokenError("Invalid or expired Google sign-in token.") from exc

    if not isinstance(claims, dict):
        raise AuthTokenError("Invalid Google token payload.")

    issuer = str(claims.get("iss") or "").strip()
    if issuer not in VALID_GOOGLE_ISSUERS:
        raise AuthTokenError("Untrusted Google token issuer.")

    aud = str(claims.get("aud") or "").strip()
    if aud != client_id:
        raise AuthTokenError("Google token audience does not match configured client ID.")

    sub = str(claims.get("sub") or "").strip()
    email = str(claims.get("email") or "").strip().lower()
    email_verified = claims.get("email_verified")

    if not sub or not email:
        raise AuthTokenError("Google token is missing required identity claims.")
    if email_verified is not True:
        raise AuthTokenError("Google account email address is not verified.")

    name = str(claims.get("name") or email.split("@")[0]).strip() or email.split("@")[0]
    raw_pic = claims.get("picture")
    picture = (
        raw_pic.strip()
        if isinstance(raw_pic, str) and raw_pic.strip().startswith("https://")
        else None
    )

    return {
        "id": f"google:{sub}",
        "email": email,
        "name": name,
        "picture": picture,
    }


def _check_csrf_origin(request: Request) -> None:
    """Reject state-changing requests carrying a disallowed Origin header."""
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return
    origin = (request.headers.get("origin") or "").strip().rstrip("/")
    if not origin:
        return
    allowed = getattr(request.app.state, "allowed_cors_origins", None)
    if allowed and origin not in allowed:
        raise HTTPException(status_code=403, detail="Cross-origin request rejected.")


def get_optional_authenticated_user(request: Request) -> AuthenticatedUser | None:
    """Resolve the current user from the ``verdant_session`` cookie, or return ``None``."""
    raw_token = request.cookies.get(SESSION_COOKIE_NAME)
    if not raw_token or not raw_token.strip():
        return None
    rec_service = getattr(request.app.state, "recovery_service", None)
    if rec_service is None or not rec_service.repository.is_initialized:
        return None
    token_hash = hash_session_token(raw_token.strip())
    row = rec_service.repository.get_user_by_session_hash(token_hash)
    if row is None:
        return None
    return AuthenticatedUser(
        id=str(row["id"]),
        email=str(row["email"]),
        name=str(row["name"]),
        picture=row.get("picture"),
    )


def require_authenticated_user(request: Request) -> AuthenticatedUser:
    """FastAPI dependency enforcing an active, valid server-side session."""
    _check_csrf_origin(request)
    rec_service = getattr(request.app.state, "recovery_service", None)
    if rec_service is None or not rec_service.repository.is_initialized:
        raise HTTPException(
            status_code=503,
            detail="Authentication session store is unavailable.",
        )
    user = get_optional_authenticated_user(request)
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Please sign in with Google.",
        )
    return user
