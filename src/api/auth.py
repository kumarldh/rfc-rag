"""Session-based authentication for the RFC RAG API."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from typing import Any

from fastapi import Cookie, HTTPException, Response

from src.config import get_settings

_sessions: dict[str, float] = {}

SESSION_COOKIE = "rfc_rag_session"
SESSION_MAX_IDLE = 3600 * 4  # 4 hours max idle time


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def verify_password(password: str, password_hash: str) -> bool:
    candidate = hash_password(password)
    return hmac.compare_digest(candidate, password_hash)


def create_session(response: Response) -> str:
    token = secrets.token_urlsafe(32)
    _sessions[token] = time.monotonic()
    response.set_cookie(
        key=SESSION_COOKIE,
        value=token,
        httponly=True,
        samesite="lax",
        # No max_age or expires — cookie dies when browser closes
    )
    return token


def validate_session(rfc_rag_session: str | None = Cookie(None)) -> str:
    if not rfc_rag_session or rfc_rag_session not in _sessions:
        raise HTTPException(status_code=401, detail="Not authenticated")
    created = _sessions[rfc_rag_session]
    if time.monotonic() - created > SESSION_MAX_IDLE:
        _sessions.pop(rfc_rag_session, None)
        raise HTTPException(status_code=401, detail="Session expired")
    _sessions[rfc_rag_session] = time.monotonic()
    return rfc_rag_session


def end_session(response: Response, rfc_rag_session: str | None = Cookie(None)) -> None:
    if rfc_rag_session:
        _sessions.pop(rfc_rag_session, None)
    response.delete_cookie(SESSION_COOKIE)
