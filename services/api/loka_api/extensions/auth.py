"""Email verification auth flow and 1:1 twin naming persistence."""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import smtplib
from datetime import UTC, datetime
from email.message import EmailMessage
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field, field_validator

from .storage import ExtensionStore, utc_now_iso

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _normalize_email(raw: str) -> str:
    email = raw.strip().lower()
    if not _EMAIL_RE.match(email):
        raise ValueError("Invalid email address")
    return email


def _derive_display_name(email: str) -> str:
    local = email.split("@", 1)[0]
    parts = [p for p in re.split(r"[._\-+]+", local) if p]
    if not parts:
        return "Loka Member"
    return " ".join(part.capitalize() for part in parts[:3])


def _stable_user_id(email: str) -> str:
    digest = hashlib.sha256(email.encode("utf-8")).hexdigest()[:12]
    return f"usr_{digest}"


def _get_store(request: Request) -> ExtensionStore:
    store: ExtensionStore = request.app.state.ext_store
    return store


def _send_code_via_smtp(email: str, code: str) -> tuple[bool, str | None]:
    """Attempt to deliver the 6-digit auth code over SMTP when configured."""
    host = os.environ.get("LOKA_SMTP_HOST", "").strip()
    if not host:
        return False, None

    port = int(os.environ.get("LOKA_SMTP_PORT", "587").strip() or "587")
    user = os.environ.get("LOKA_SMTP_USER", "").strip()
    password = os.environ.get("LOKA_SMTP_PASS", "").strip()
    sender = os.environ.get("LOKA_SMTP_FROM", "").strip() or user or f"no-reply@{host}"
    use_tls = os.environ.get("LOKA_SMTP_USE_TLS", "true").strip().lower() not in {
        "0",
        "false",
        "no",
    }

    msg = EmailMessage()
    msg["Subject"] = f"[Loka] Your verification code: {code}"
    msg["From"] = sender
    msg["To"] = email
    msg.set_content(
        f"Your Loka sign-in verification code is: {code}\n\n"
        "This code expires in 10 minutes. If you did not request it, you can ignore this email.\n"
    )

    try:
        if port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=8) as client:
                if user and password:
                    client.login(user, password)
                client.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=8) as client:
                if use_tls:
                    client.starttls()
                if user and password:
                    client.login(user, password)
                client.send_message(msg)
        return True, None
    except Exception as exc:  # pragma: no cover - defensive SMTP fallback
        return False, str(exc)


class SendCodeRequest(BaseModel):
    email: str = Field(..., min_length=3)

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        return _normalize_email(value)


class VerifyCodeRequest(BaseModel):
    email: str = Field(..., min_length=3)
    code: str = Field(..., min_length=1)

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        return _normalize_email(value)


class TwinUpdateRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    twin_name: str = Field(..., min_length=1)
    email: str | None = None

    @field_validator("user_id")
    @classmethod
    def validate_user_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("user_id must not be empty")
        return cleaned

    @field_validator("twin_name")
    @classmethod
    def validate_twin_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not (1 <= len(cleaned) <= 24):
            raise ValueError("twin_name must be between 1 and 24 characters")
        return cleaned

    @field_validator("email")
    @classmethod
    def validate_optional_email(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return _normalize_email(value)


@router.post("/send-code")
def send_auth_code(payload: SendCodeRequest, request: Request) -> dict[str, Any]:
    """Generate a 6-digit verification code and deliver via SMTP or local dev preview."""
    code = f"{secrets.randbelow(1_000_000):06d}"
    store = _get_store(request)
    store.set_auth_code(payload.email, code, ttl_seconds=600)

    smtp_host = os.environ.get("LOKA_SMTP_HOST", "").strip()
    if smtp_host:
        delivered, error = _send_code_via_smtp(payload.email, code)
        if delivered:
            return {
                "ok": True,
                "email": payload.email,
                "delivery_mode": "smtp",
            }
        return {
            "ok": True,
            "email": payload.email,
            "delivery_mode": "dev_preview",
            "dev_code": code,
            "fallback_reason": error or "smtp_delivery_failed",
        }

    return {
        "ok": True,
        "email": payload.email,
        "delivery_mode": "dev_preview",
        "dev_code": code,
    }


@router.post("/verify")
def verify_auth_code(payload: VerifyCodeRequest, request: Request) -> dict[str, Any]:
    """Verify a 6-digit email code and create or load the user's profile."""
    code = payload.code.strip()
    if len(code) != 6 or not code.isdigit():
        raise HTTPException(status_code=400, detail="Verification code must be 6 digits")

    store = _get_store(request)
    pending = store.get_auth_code(payload.email)
    smtp_configured = bool(os.environ.get("LOKA_SMTP_HOST", "").strip())

    if pending is not None:
        expires_raw = str(pending.get("expires_at", ""))
        expired = False
        if expires_raw:
            try:
                expired = datetime.fromisoformat(expires_raw) <= datetime.now(UTC)
            except ValueError:
                expired = False
        if expired:
            store.clear_auth_code(payload.email)
            raise HTTPException(status_code=400, detail="Verification code expired")
        if str(pending.get("code", "")) != code:
            raise HTTPException(status_code=400, detail="Invalid verification code")
        store.clear_auth_code(payload.email)
    elif smtp_configured:
        raise HTTPException(status_code=400, detail="No active verification code for this email")

    existing = store.get_auth_user_by_email(payload.email)
    if existing is not None:
        return {"ok": True, "user": existing}

    user: dict[str, Any] = {
        "user_id": _stable_user_id(payload.email),
        "email": payload.email,
        "name": _derive_display_name(payload.email),
        "twin_name": "",
        "onboarded": False,
        "created_at": utc_now_iso(),
    }
    stored_user = store.upsert_auth_user(user)
    return {"ok": True, "user": stored_user}


@router.put("/twin")
def update_twin_name(payload: TwinUpdateRequest, request: Request) -> dict[str, Any]:
    """Persist the user's chosen 1:1 twin name and mark onboarding complete."""
    store = _get_store(request)
    user = store.get_auth_user(payload.user_id)
    if user is None and payload.email is not None:
        user = store.get_auth_user_by_email(payload.email)

    if user is None:
        email = payload.email or ""
        user = {
            "user_id": payload.user_id,
            "email": email,
            "name": _derive_display_name(email) if email else payload.user_id,
            "twin_name": payload.twin_name,
            "onboarded": True,
            "created_at": utc_now_iso(),
        }
    else:
        user["twin_name"] = payload.twin_name
        user["onboarded"] = True
        if payload.email and not user.get("email"):
            user["email"] = payload.email

    stored_user = store.upsert_auth_user(user)
    return {"ok": True, "user": stored_user}


@router.get("/me")
def get_current_user(
    request: Request,
    user_id: str | None = Query(default=None),
    email: str | None = Query(default=None),
) -> dict[str, Any]:
    """Fetch a persisted user profile and its 1:1 twin name."""
    store = _get_store(request)
    uid = user_id.strip() if isinstance(user_id, str) and user_id.strip() else None
    email_clean = email.strip().lower() if isinstance(email, str) and email.strip() else None

    if uid is None and email_clean is None:
        raise HTTPException(status_code=400, detail="user_id or email is required")

    user = store.get_auth_user(uid) if uid is not None else None
    if user is None and email_clean is not None:
        user = store.get_auth_user_by_email(email_clean)

    if user is None:
        raise HTTPException(status_code=404, detail="User not found")

    return {"ok": True, "user": user}
