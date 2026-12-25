"""Real HMAC-SHA256 OTP auth, Bearer sessions, 1:1 twin naming, and persisted permissions."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import smtplib
from datetime import UTC, datetime
from email.message import EmailMessage
from typing import Any

import httpx
from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from .storage import ExtensionStore, utc_now_iso

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])
permissions_router = APIRouter(prefix="/api/v1/twin", tags=["auth"])

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

DEFAULT_READONLY_SCOPES: dict[str, bool] = {
    "calendar_readonly": False,
    "email_readonly": False,
    "notes_readonly": False,
    "github_readonly": False,
    "social_readonly": False,
}

DEFAULT_ACTION_GRANTS: dict[str, bool] = {
    "auto_find_peers": False,
    "auto_send_invites": False,
    "auto_join_rooms": False,
    "auto_sign_commitments": False,
}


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


def _stable_account_id(email: str) -> str:
    digest = hashlib.sha256(email.encode("utf-8")).hexdigest()[:12]
    return f"usr_{digest}"


def _auth_hmac_secret() -> bytes:
    secret = os.environ.get("LOKA_AUTH_SECRET", "").strip() or "loka-studio-auth-hmac-v1"
    return secret.encode("utf-8")


def hash_otp(email: str, code: str) -> str:
    """Compute HMAC-SHA256 digest of ``email:code`` so plaintext OTP is never stored."""
    msg = f"{email.strip().lower()}:{code.strip()}".encode()
    return hmac.new(_auth_hmac_secret(), msg, hashlib.sha256).hexdigest()


def hash_session_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _get_store(request: Request) -> ExtensionStore:
    store: ExtensionStore = request.app.state.ext_store
    return store


def _resolve_bearer_account_id(
    store: ExtensionStore,
    authorization: str | None,
) -> str | None:
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    token = authorization[7:].strip()
    if not token:
        return None
    session = store.get_session(hash_session_token(token))
    return str(session["account_id"]) if session is not None else None


def _smtp_host_env() -> str:
    return (
        os.environ.get("SMTP_HOST", "").strip()
        or os.environ.get("LOKA_SMTP_HOST", "").strip()
    )


def _send_code_via_resend(email: str, code: str) -> tuple[bool, str | None]:
    api_key = os.environ.get("RESEND_API_KEY", "").strip()
    if not api_key:
        return False, None
    sender = os.environ.get("EMAIL_FROM", "").strip() or "Loka <no-reply@loka.chat>"
    try:
        resp = httpx.post(
            "https://api.resend.com/emails",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "from": sender,
                "to": [email],
                "subject": f"[Loka] Your verification code: {code}",
                "text": (
                    f"Your Loka sign-in verification code is: {code}\n\n"
                    "This code expires in 10 minutes."
                ),
            },
            timeout=10.0,
        )
        resp.raise_for_status()
        return True, None
    except Exception as exc:
        safe = str(exc).replace(api_key, "[REDACTED]")
        return False, safe


def _send_code_via_smtp(email: str, code: str) -> tuple[bool, str | None]:
    host = _smtp_host_env()
    if not host:
        return False, None
    port = int(
        (os.environ.get("SMTP_PORT") or os.environ.get("LOKA_SMTP_PORT") or "587").strip() or "587"
    )
    user = (os.environ.get("SMTP_USER") or os.environ.get("LOKA_SMTP_USER") or "").strip()
    password = (os.environ.get("SMTP_PASS") or os.environ.get("LOKA_SMTP_PASS") or "").strip()
    sender = (
        os.environ.get("EMAIL_FROM")
        or os.environ.get("LOKA_SMTP_FROM")
        or user
        or f"no-reply@{host}"
    ).strip()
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
    except Exception as exc:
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
    nostr_pubkey: str = ""

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        return _normalize_email(value)


class TwinUpdateRequest(BaseModel):
    user_id: str | None = None
    account_id: str | None = None
    twin_name: str = Field(..., min_length=1)
    email: str | None = None
    nostr_pubkey: str | None = None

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


class TwinPermissionsUpdateRequest(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    scopes: dict[str, bool] = Field(default_factory=dict)
    actions: dict[str, bool] = Field(default_factory=dict)


@router.post("/send-code", response_model=None)
def send_auth_code(
    payload: SendCodeRequest,
    request: Request,
) -> dict[str, Any] | JSONResponse:
    """Generate a 6-digit OTP, persist its HMAC-SHA256 hash, and deliver via live email."""
    code = f"{secrets.randbelow(1_000_000):06d}"
    store = _get_store(request)
    store.set_auth_code_hash(payload.email, hash_otp(payload.email, code), ttl_seconds=600)

    is_prod = os.environ.get("LOKA_ENV", "development").strip().lower() == "production"

    if os.environ.get("RESEND_API_KEY", "").strip():
        delivered, err = _send_code_via_resend(payload.email, code)
        if delivered:
            return {
                "ok": True,
                "email": payload.email,
                "delivery_status": "sent_via_resend",
                "delivery_mode": "resend",
            }
        if is_prod:
            return JSONResponse(
                status_code=502,
                content={
                    "ok": False,
                    "code": "EMAIL_DELIVERY_FAILED",
                    "detail": f"Resend delivery failed: {err}",
                },
            )
        return {
            "ok": True,
            "email": payload.email,
            "delivery_status": "dev_mode_no_email_provider",
            "delivery_mode": "dev_preview",
            "dev_code": code,
            "fallback_reason": err or "resend_delivery_failed",
        }

    if _smtp_host_env():
        delivered, err = _send_code_via_smtp(payload.email, code)
        if delivered:
            return {
                "ok": True,
                "email": payload.email,
                "delivery_status": "sent_via_smtp",
                "delivery_mode": "smtp",
            }
        if is_prod:
            return JSONResponse(
                status_code=502,
                content={
                    "ok": False,
                    "code": "EMAIL_DELIVERY_FAILED",
                    "detail": f"SMTP delivery failed: {err}",
                },
            )
        return {
            "ok": True,
            "email": payload.email,
            "delivery_status": "dev_mode_no_email_provider",
            "delivery_mode": "dev_preview",
            "dev_code": code,
            "fallback_reason": err or "smtp_delivery_failed",
        }

    if is_prod:
        return JSONResponse(
            status_code=503,
            content={
                "ok": False,
                "code": "EMAIL_PROVIDER_NOT_CONFIGURED",
                "detail": "No live email provider (RESEND_API_KEY or SMTP_HOST) configured.",
            },
        )

    return {
        "ok": True,
        "email": payload.email,
        "delivery_status": "dev_mode_no_email_provider",
        "delivery_mode": "dev_preview",
        "dev_code": code,
    }


@router.post("/verify")
def verify_auth_code(payload: VerifyCodeRequest, request: Request) -> dict[str, Any]:
    """Verify HMAC-SHA256 OTP hash, upsert account in SQLite, and issue a real Bearer session."""
    code = payload.code.strip()
    if len(code) != 6 or not code.isdigit():
        raise HTTPException(status_code=400, detail="Verification code must be 6 digits")

    store = _get_store(request)
    pending = store.get_auth_code(payload.email)
    email_provider_configured = bool(
        os.environ.get("RESEND_API_KEY", "").strip() or _smtp_host_env()
    )
    is_prod = os.environ.get("LOKA_ENV", "development").strip().lower() == "production"

    if pending is not None:
        if pending.get("used"):
            raise HTTPException(status_code=400, detail="Verification code already used")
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

        expected_hash = str(pending.get("code_hash", ""))
        supplied_hash = hash_otp(payload.email, code)
        if not hmac.compare_digest(expected_hash, supplied_hash):
            raise HTTPException(status_code=400, detail="Invalid verification code")
        store.mark_auth_code_used(payload.email)
    elif email_provider_configured or is_prod:
        raise HTTPException(status_code=400, detail="No active verification code for this email")

    existing = store.get_auth_user_by_email(payload.email)
    if existing is not None:
        if payload.nostr_pubkey.strip() and not existing.get("nostr_pubkey"):
            existing["nostr_pubkey"] = payload.nostr_pubkey.strip()
            existing = store.upsert_auth_user(existing)
        user = existing
    else:
        account_id = _stable_account_id(payload.email)
        user = store.upsert_auth_user(
            {
                "account_id": account_id,
                "email": payload.email,
                "name": _derive_display_name(payload.email),
                "twin_name": "",
                "onboarded": False,
                "nostr_pubkey": payload.nostr_pubkey.strip(),
                "created_at": utc_now_iso(),
            }
        )

    token = secrets.token_urlsafe(32)
    session = store.create_session(
        token_hash=hash_session_token(token),
        account_id=str(user["account_id"]),
    )
    return {
        "ok": True,
        "token": token,
        "access_token": token,
        "token_type": "bearer",
        "session_expires_at": session["expires_at"],
        "user": user,
    }


@router.put("/twin")
def update_twin_name(
    payload: TwinUpdateRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Persist the user's chosen 1:1 twin name and mark onboarding complete in SQLite."""
    store = _get_store(request)
    bearer_uid = _resolve_bearer_account_id(store, authorization)
    target_uid = (
        bearer_uid
        or (payload.account_id.strip() if payload.account_id and payload.account_id.strip() else "")
        or (payload.user_id.strip() if payload.user_id and payload.user_id.strip() else "")
    )
    if not target_uid:
        raise HTTPException(status_code=422, detail="account_id, user_id, or Bearer token required")

    user = store.get_auth_user(target_uid)
    if user is None and payload.email is not None:
        user = store.get_auth_user_by_email(payload.email)

    if user is None:
        email = payload.email or ""
        user = {
            "account_id": target_uid,
            "email": email,
            "name": _derive_display_name(email) if email else target_uid,
            "twin_name": payload.twin_name,
            "onboarded": True,
            "nostr_pubkey": (payload.nostr_pubkey or "").strip(),
            "created_at": utc_now_iso(),
        }
    else:
        user["twin_name"] = payload.twin_name
        user["onboarded"] = True
        if payload.email and not user.get("email"):
            user["email"] = payload.email
        if payload.nostr_pubkey is not None and payload.nostr_pubkey.strip():
            user["nostr_pubkey"] = payload.nostr_pubkey.strip()

    stored_user = store.upsert_auth_user(user)
    return {"ok": True, "user": stored_user}


@router.get("/me")
def get_current_user(
    request: Request,
    user_id: str | None = Query(default=None),
    account_id: str | None = Query(default=None),
    email: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Fetch a persisted user profile via Bearer session token, account_id/user_id, or email."""
    store = _get_store(request)
    bearer_uid = _resolve_bearer_account_id(store, authorization)
    uid = (
        bearer_uid
        or (account_id.strip() if isinstance(account_id, str) and account_id.strip() else None)
        or (user_id.strip() if isinstance(user_id, str) and user_id.strip() else None)
    )
    email_clean = email.strip().lower() if isinstance(email, str) and email.strip() else None

    if uid is None and email_clean is None:
        raise HTTPException(status_code=400, detail="Bearer token, user_id, or email is required")

    user = store.get_auth_user(uid) if uid is not None else None
    if user is None and email_clean is not None:
        user = store.get_auth_user_by_email(email_clean)

    if user is None:
        raise HTTPException(status_code=404, detail="User not found")

    return {"ok": True, "user": user}


def _merge_permissions(
    scopes: dict[str, bool] | None,
    actions: dict[str, bool] | None,
) -> tuple[dict[str, bool], dict[str, bool]]:
    merged_scopes = dict(DEFAULT_READONLY_SCOPES)
    if scopes:
        for k, v in scopes.items():
            merged_scopes[str(k)] = bool(v)
    merged_actions = dict(DEFAULT_ACTION_GRANTS)
    if actions:
        for k, v in actions.items():
            merged_actions[str(k)] = bool(v)
    return merged_scopes, merged_actions


@permissions_router.get("/permissions")
def get_twin_permissions(
    request: Request,
    account_id: str | None = Query(default=None),
    user_id: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Return persisted 5 read-only data scopes and 4 action grants for an account."""
    store = _get_store(request)
    resolved = (
        _resolve_bearer_account_id(store, authorization)
        or (account_id.strip() if account_id and account_id.strip() else None)
        or (user_id.strip() if user_id and user_id.strip() else None)
        or "me"
    )
    stored = store.get_twin_permissions(resolved)
    if stored is None:
        scopes, actions = _merge_permissions(None, None)
        return {
            "ok": True,
            "account_id": resolved,
            "scopes": scopes,
            "actions": actions,
            "updated_at": None,
        }
    scopes, actions = _merge_permissions(stored["scopes"], stored["actions"])
    return {
        "ok": True,
        "account_id": resolved,
        "scopes": scopes,
        "actions": actions,
        "updated_at": stored["updated_at"],
    }


@permissions_router.put("/permissions")
def update_twin_permissions(
    payload: TwinPermissionsUpdateRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Persist 5 read-only data scopes and 4 action grants to SQLite."""
    store = _get_store(request)
    resolved = (
        _resolve_bearer_account_id(store, authorization)
        or (payload.account_id.strip() if payload.account_id and payload.account_id.strip() else "")
        or (payload.user_id.strip() if payload.user_id and payload.user_id.strip() else "")
        or "me"
    )
    existing = store.get_twin_permissions(resolved)
    base_scopes = existing["scopes"] if existing else {}
    base_actions = existing["actions"] if existing else {}
    merged_scopes, merged_actions = _merge_permissions(
        {**base_scopes, **payload.scopes},
        {**base_actions, **payload.actions},
    )
    saved = store.upsert_twin_permissions(resolved, merged_scopes, merged_actions)
    return {
        "ok": True,
        "account_id": saved["account_id"],
        "scopes": saved["scopes"],
        "actions": saved["actions"],
        "updated_at": saved["updated_at"],
    }
