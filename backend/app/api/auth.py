"""Authentication endpoints for VERDANT AI (Google Sign-In + server sessions)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from app.services.auth_service import (
    SESSION_COOKIE_NAME,
    AuthConfigurationError,
    AuthTokenError,
    clear_session_cookie,
    compute_session_expiry_iso,
    generate_session_token,
    get_google_client_id,
    get_optional_authenticated_user,
    hash_session_token,
    set_session_cookie,
    verify_google_id_token,
)

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


class GoogleSignInBody(BaseModel):
    credential: str = Field(..., min_length=10, max_length=8192)


def _get_repo(request: Request):
    rec_service = getattr(request.app.state, "recovery_service", None)
    if rec_service is None or not rec_service.repository.is_initialized:
        raise HTTPException(
            status_code=503,
            detail="Authentication database is unavailable.",
        )
    return rec_service.repository


@router.get("/config")
def get_auth_config():
    """Return non-secret auth availability flags for the frontend login UI."""
    client_id = get_google_client_id()
    return {
        "google_enabled": bool(client_id),
        "google_client_id": client_id or None,
    }


@router.post("/google")
def sign_in_with_google(
    request: Request,
    response: Response,
    body: GoogleSignInBody,
):
    """Verify a Google ID token, upsert the user, and issue an HttpOnly session cookie."""
    repo = _get_repo(request)
    try:
        profile = verify_google_id_token(body.credential)
    except AuthConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except AuthTokenError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc

    user_row = repo.upsert_google_user(
        user_id=profile["id"],
        email=profile["email"],
        name=profile["name"],
        picture=profile["picture"],
    )
    repo.prune_expired_sessions()

    raw_token = generate_session_token()
    token_hash = hash_session_token(raw_token)
    expires_at = compute_session_expiry_iso()
    repo.create_session(
        token_hash=token_hash,
        user_id=user_row["id"],
        expires_at=expires_at,
    )
    set_session_cookie(response, request, raw_token)

    return {
        "authenticated": True,
        "user": user_row,
        "expires_at": expires_at,
    }


@router.get("/me")
def get_current_user(request: Request):
    """Return the currently authenticated user, or HTTP 401 if unauthenticated."""
    _get_repo(request)
    user = get_optional_authenticated_user(request)
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Not authenticated.",
        )
    return {
        "authenticated": True,
        "user": user.to_public_dict(),
    }


@router.post("/logout")
def logout(request: Request, response: Response):
    """Revoke the active server-side session and clear the session cookie."""
    rec_service = getattr(request.app.state, "recovery_service", None)
    raw_token = request.cookies.get(SESSION_COOKIE_NAME)
    if raw_token and rec_service is not None and rec_service.repository.is_initialized:
        rec_service.repository.delete_session(hash_session_token(raw_token.strip()))
    clear_session_cookie(response, request)
    return {"authenticated": False, "logged_out": True}
