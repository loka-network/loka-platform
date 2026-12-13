"""Automated Social Outreach Channels: LinkedIn (Unipile) & X (Official OAuth 2.0 DM API).

Provides full production integration for:
1. LinkedIn via Unipile Hosted Auth + Messaging API + Inbound Webhook reply matching
2. X (Twitter) via Official OAuth 2.0 PKCE + DM API v2 (`dm.write`, `dm.read`) + Reply Sync

When API keys are not yet configured in the environment, every endpoint returns a
clear `env_configured: false` status so the UI gracefully falls back to safe
"Copy draft & open profile" manual sending until billing/keys are activated.
"""
from __future__ import annotations

import base64
import hashlib
import os
import re
import secrets
import threading
import time
import urllib.parse
import uuid
from datetime import datetime, timezone
from typing import Any

import httpx

TIMEOUT = 15.0

# Short-lived PKCE OAuth state map: state -> {twin_id, code_verifier, redirect_uri, return_to, created_at}
_X_OAUTH_STATES: dict[str, dict[str, Any]] = {}
_STATE_LOCK = threading.Lock()


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def unipile_configured() -> bool:
    return bool(_env("LOKA_UNIPILE_DSN") and _env("LOKA_UNIPILE_API_KEY"))


def x_oauth_configured() -> bool:
    return bool(_env("LOKA_X_CLIENT_ID"))


def social_channel_status(twin_id: str, connectors_mod: Any) -> dict[str, Any]:
    li_held = connectors_mod.held(twin_id, "linkedin")
    x_held = connectors_mod.held(twin_id, "x")
    li_cfg = (li_held or {}).get("config") or {}
    x_cfg = (x_held or {}).get("config") or {}
    return {
        "linkedin": {
            "provider": "unipile",
            "env_configured": unipile_configured(),
            "connected": bool(li_held and li_cfg.get("account_id")),
            "account_id": li_cfg.get("account_id"),
            "display_name": (li_held or {}).get("account"),
        },
        "x": {
            "provider": "x_oauth",
            "env_configured": x_oauth_configured(),
            "connected": bool(x_held and x_cfg.get("access_token")),
            "username": x_cfg.get("username"),
            "user_id": x_cfg.get("user_id"),
            "display_name": (x_held or {}).get("account"),
        },
    }


# ── Helpers for extracting handles / slugs from profile URLs ──

def extract_linkedin_slug(url_or_slug: str | None) -> str | None:
    raw = (url_or_slug or "").strip()
    if not raw:
        return None
    m = re.search(r"linkedin\.com/in/([^/?#]+)", raw, re.I)
    if m:
        return urllib.parse.unquote(m.group(1)).strip("/")
    if "/" not in raw and " " not in raw:
        return raw
    return None


def extract_x_username(url_or_handle: str | None) -> str | None:
    raw = (url_or_handle or "").strip()
    if not raw:
        return None
    m = re.search(r"(?:x\.com|twitter\.com)/@?([A-Za-z0-9_]{1,15})(?:[/?#]|$)", raw, re.I)
    if m:
        handle = m.group(1)
        if handle.lower() not in ("home", "explore", "search", "i", "intent", "messages"):
            return handle
    if raw.startswith("@") and re.match(r"^@[A-Za-z0-9_]{1,15}$", raw):
        return raw[1:]
    if re.match(r"^[A-Za-z0-9_]{1,15}$", raw):
        return raw
    return None


# ── 1. Unipile (LinkedIn) Hosted Auth & Direct Messaging ──

def create_unipile_auth_link(
    twin_id: str,
    *,
    success_url: str,
    failure_url: str,
    notify_url: str,
) -> dict[str, Any]:
    """Request a Hosted Auth link from Unipile so the user can connect LinkedIn safely."""
    dsn = _env("LOKA_UNIPILE_DSN").rstrip("/")
    api_key = _env("LOKA_UNIPILE_API_KEY")
    if not dsn or not api_key:
        return {
            "env_configured": False,
            "url": None,
            "error": "unipile_not_configured",
        }
    expires_on = datetime.fromtimestamp(time.time() + 1800, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    payload = {
        "type": "create",
        "providers": ["LINKEDIN"],
        "api_url": dsn,
        "expiresOn": expires_on,
        "success_redirect_url": success_url,
        "failure_redirect_url": failure_url,
        "notify_url": notify_url,
        "name": twin_id,
    }
    try:
        with httpx.Client(timeout=TIMEOUT) as client:
            resp = client.post(
                f"{dsn}/api/v1/hosted/accounts/link",
                headers={"X-API-KEY": api_key, "Content-Type": "application/json", "Accept": "application/json"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        return {
            "env_configured": True,
            "url": data.get("url"),
            "expires_on": expires_on,
            "error": None,
        }
    except Exception as exc:
        return {
            "env_configured": True,
            "url": None,
            "error": str(exc)[:240],
        }


def send_linkedin_dm_via_unipile(
    account_id: str,
    recipient_url_or_id: str,
    text: str,
) -> dict[str, Any]:
    """Send a real LinkedIn DM using Unipile's Messaging API."""
    dsn = _env("LOKA_UNIPILE_DSN").rstrip("/")
    api_key = _env("LOKA_UNIPILE_API_KEY")
    if not dsn or not api_key:
        return {
            "delivered": False,
            "channel": "linkedin_unipile",
            "external_id": None,
            "error": "unipile_not_configured",
        }
    if not account_id:
        return {
            "delivered": False,
            "channel": "linkedin_unipile",
            "external_id": None,
            "error": "linkedin_not_connected",
        }

    slug = extract_linkedin_slug(recipient_url_or_id)
    if not slug:
        return {
            "delivered": False,
            "channel": "linkedin_unipile",
            "external_id": None,
            "error": "missing_linkedin_profile_url",
        }

    headers = {"X-API-KEY": api_key, "Accept": "application/json"}
    try:
        with httpx.Client(timeout=TIMEOUT) as client:
            # Step 1: Resolve public slug -> LinkedIn provider_id
            profile_resp = client.get(
                f"{dsn}/api/v1/users/{urllib.parse.quote(slug)}",
                params={"account_id": account_id},
                headers=headers,
            )
            profile_resp.raise_for_status()
            profile = profile_resp.json()
            provider_id = profile.get("provider_id") or profile.get("id") or slug

            # Step 2: Start or append to LinkedIn chat with this attendee
            chat_resp = client.post(
                f"{dsn}/api/v1/chats",
                headers={**headers, "Content-Type": "application/json"},
                json={
                    "account_id": account_id,
                    "attendees_ids": [provider_id],
                    "text": text,
                },
            )
            chat_resp.raise_for_status()
            chat_data = chat_resp.json()
        return {
            "delivered": True,
            "channel": "linkedin_unipile",
            "external_id": str(chat_data.get("chat_id") or chat_data.get("message_id") or chat_data.get("id") or ""),
            "error": None,
        }
    except Exception as exc:
        return {
            "delivered": False,
            "channel": "linkedin_unipile",
            "external_id": None,
            "error": str(exc)[:240],
        }


# ── 2. X (Twitter) Official OAuth 2.0 PKCE & DM API v2 ──

def _pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def build_x_oauth_url(
    twin_id: str,
    *,
    redirect_uri: str,
    return_to: str = "/twin?section=contacts",
) -> dict[str, Any]:
    client_id = _env("LOKA_X_CLIENT_ID")
    if not client_id:
        return {
            "env_configured": False,
            "url": None,
            "error": "x_oauth_not_configured",
        }
    verifier, challenge = _pkce_pair()
    state = secrets.token_urlsafe(24)
    now = time.time()
    with _STATE_LOCK:
        # Clean up expired states (> 15 min)
        for k in [k for k, v in _X_OAUTH_STATES.items() if now - v["created_at"] > 900]:
            _X_OAUTH_STATES.pop(k, None)
        _X_OAUTH_STATES[state] = {
            "twin_id": twin_id,
            "code_verifier": verifier,
            "redirect_uri": redirect_uri,
            "return_to": return_to,
            "created_at": now,
        }

    params = urllib.parse.urlencode({
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "scope": "dm.read dm.write users.read tweet.read offline.access",
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    })
    return {
        "env_configured": True,
        "url": f"https://x.com/i/oauth2/authorize?{params}",
        "state": state,
        "error": None,
    }


def exchange_x_oauth_code(code: str, state: str) -> dict[str, Any]:
    """Exchange X OAuth 2.0 authorization code for access & refresh tokens."""
    with _STATE_LOCK:
        st = _X_OAUTH_STATES.pop(state, None)
    if st is None:
        raise ValueError("invalid_or_expired_oauth_state")

    client_id = _env("LOKA_X_CLIENT_ID")
    client_secret = _env("LOKA_X_CLIENT_SECRET")
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    data = {
        "code": code,
        "grant_type": "authorization_code",
        "client_id": client_id,
        "redirect_uri": st["redirect_uri"],
        "code_verifier": st["code_verifier"],
    }
    auth = (client_id, client_secret) if client_secret else None

    with httpx.Client(timeout=TIMEOUT) as client:
        tok_resp = client.post("https://api.x.com/2/oauth2/token", data=data, headers=headers, auth=auth)
        tok_resp.raise_for_status()
        tok = tok_resp.json()
        access_token = tok["access_token"]
        me_resp = client.get(
            "https://api.x.com/2/users/me",
            headers={"Authorization": f"Bearer {access_token}"},
        )
        me_resp.raise_for_status()
        me = (me_resp.json() or {}).get("data") or {}

    return {
        "twin_id": st["twin_id"],
        "return_to": st["return_to"],
        "access_token": access_token,
        "refresh_token": tok.get("refresh_token"),
        "expires_at": time.time() + float(tok.get("expires_in") or 7200),
        "user_id": me.get("id"),
        "username": me.get("username"),
        "name": me.get("name"),
    }


def send_x_dm(
    access_token: str,
    recipient_handle_or_url: str,
    text: str,
) -> dict[str, Any]:
    """Send a real X DM via Official X API v2 (`POST /2/dm_conversations/with/:participant_id/messages`)."""
    if not access_token:
        return {
            "delivered": False,
            "channel": "x_oauth",
            "external_id": None,
            "error": "x_not_connected",
        }
    username = extract_x_username(recipient_handle_or_url)
    if not username:
        return {
            "delivered": False,
            "channel": "x_oauth",
            "external_id": None,
            "error": "missing_x_handle",
        }

    headers = {"Authorization": f"Bearer {access_token}", "Content-Type": "application/json"}
    try:
        with httpx.Client(timeout=TIMEOUT) as client:
            u_resp = client.get(
                f"https://api.x.com/2/users/by/username/{urllib.parse.quote(username)}",
                headers={"Authorization": f"Bearer {access_token}"},
            )
            u_resp.raise_for_status()
            participant_id = ((u_resp.json() or {}).get("data") or {}).get("id")
            if not participant_id:
                return {
                    "delivered": False,
                    "channel": "x_oauth",
                    "external_id": None,
                    "error": f"x_user_not_found:{username}",
                }

            dm_resp = client.post(
                f"https://api.x.com/2/dm_conversations/with/{participant_id}/messages",
                headers=headers,
                json={"text": text},
            )
            dm_resp.raise_for_status()
            dm_data = (dm_resp.json() or {}).get("data") or {}
        return {
            "delivered": True,
            "channel": "x_oauth",
            "external_id": str(dm_data.get("dm_event_id") or dm_data.get("dm_conversation_id") or ""),
            "error": None,
        }
    except Exception as exc:
        return {
            "delivered": False,
            "channel": "x_oauth",
            "external_id": None,
            "error": str(exc)[:240],
        }


def fetch_x_dm_replies(access_token: str, self_user_id: str | None = None) -> list[dict[str, Any]]:
    """Fetch recent inbound X DMs using Official X API v2 (`GET /2/dm_events`)."""
    if not access_token:
        return []
    try:
        with httpx.Client(timeout=TIMEOUT) as client:
            resp = client.get(
                "https://api.x.com/2/dm_events",
                params={
                    "event_types": "MessageCreate",
                    "max_results": 25,
                    "dm_event.fields": "id,text,sender_id,created_at",
                    "expansions": "sender_id",
                    "user.fields": "username,name",
                },
                headers={"Authorization": f"Bearer {access_token}"},
            )
            resp.raise_for_status()
            payload = resp.json()
    except Exception:
        return []

    users_by_id = {
        str(u.get("id")): u
        for u in ((payload.get("includes") or {}).get("users") or [])
        if u.get("id")
    }
    out: list[dict[str, Any]] = []
    for ev in payload.get("data") or []:
        sid = str(ev.get("sender_id") or "")
        if self_user_id and sid == str(self_user_id):
            continue
        user = users_by_id.get(sid) or {}
        out.append({
            "external_id": str(ev.get("id") or ""),
            "sender_handle": str(user.get("username") or ""),
            "sender_name": str(user.get("name") or user.get("username") or ""),
            "text": str(ev.get("text") or "").strip(),
        })
    return out


# ── 3. Unified Inbound Social Reply Ingestion (LinkedIn & X) ──

def ingest_social_reply(
    people_store: Any,
    twin_id: str,
    *,
    platform: str,
    sender_identifier: str,
    sender_name: str,
    text: str,
    external_id: str = "",
) -> dict[str, Any] | None:
    """Match an inbound LinkedIn or X DM to a tracked contact, append it, and draft a follow-up."""
    ident_low = (sender_identifier or "").strip().lower()
    name_low = (sender_name or "").strip().lower()
    if not (ident_low or name_low) or not (text or "").strip():
        return None

    contacts = people_store.list_contacts(twin_id)
    matched: dict[str, Any] | None = None
    for c in contacts:
        p = c.get("person") or {}
        url_low = str(p.get("source_url") or "").strip().lower()
        p_name_low = str(p.get("name") or "").strip().lower()
        if ident_low and url_low and ident_low in url_low:
            matched = c
            break
        if name_low and p_name_low and (name_low == p_name_low or name_low in p_name_low):
            matched = c
            break

    if matched is None:
        return None

    messages = list(matched.get("messages") or [])
    if external_id and any(m.get("external_message_id") == external_id for m in messages):
        return None

    channel = "linkedin_unipile" if platform.lower() == "linkedin" else "x_oauth"
    inbound_msg = {
        "id": f"m_{uuid.uuid4().hex[:10]}",
        "sender": "contact",
        "text": text.strip(),
        "at": _utc_iso(),
        "status": "received",
        "delivery_channel": channel,
        "delivery_status": "received_social",
        "external_message_id": external_id or None,
    }
    messages.append(inbound_msg)

    if not matched.get("take_over"):
        person_name = (matched.get("person") or {}).get("name") or sender_name or "there"
        messages.append({
            "id": f"m_{uuid.uuid4().hex[:10]}",
            "sender": "twin",
            "text": (
                f"Thanks for the reply, {person_name}! "
                f"Happy to share a quick overview or jump on a brief 15-min chat — what time works best?"
            ),
            "at": _utc_iso(),
            "status": "draft",
        })

    return people_store.update_contact(
        twin_id,
        matched["id"],
        messages=messages,
        status="needs_reply",
        unread=True,
    )
