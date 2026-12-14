"""One-Click OAuth Gateway for Loka Twin (Composio + Direct Google/GitHub OAuth).

Eliminates manual App Passwords and Personal Access Tokens:
- Priority 1: Composio (`LOKA_COMPOSIO_API_KEY`) — single gateway for 200+ apps
  (Gmail, GitHub, Google Calendar, Slack, Notion, LinkedIn, X)
- Priority 2: Direct official OAuth 2.0 (`LOKA_GOOGLE_CLIENT_ID` / `LOKA_GITHUB_CLIENT_ID`)
"""
from __future__ import annotations

import os
import secrets
import threading
import time
import urllib.parse
from typing import Any

import httpx

TIMEOUT = 15.0
_OAUTH_STATES: dict[str, dict[str, Any]] = {}
_LOCK = threading.Lock()


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def oauth_providers_status() -> dict[str, Any]:
    composio = bool(_env("LOKA_COMPOSIO_API_KEY"))
    google = bool(_env("LOKA_GOOGLE_CLIENT_ID") and _env("LOKA_GOOGLE_CLIENT_SECRET"))
    github = bool(_env("LOKA_GITHUB_CLIENT_ID") and _env("LOKA_GITHUB_CLIENT_SECRET"))
    return {
        "composio_configured": composio,
        "google_oauth_configured": google,
        "github_oauth_configured": github,
        "one_click_apps": {
            "mail": composio or google,
            "git": composio or github,
            "calendar": composio or google,
            "slack": composio,
            "notion": composio,
        },
    }


def _save_state(twin_id: str, scope: str, redirect_uri: str, return_to: str) -> str:
    state = secrets.token_urlsafe(24)
    now = time.time()
    with _LOCK:
        for k in [k for k, v in _OAUTH_STATES.items() if now - v["created_at"] > 900]:
            _OAUTH_STATES.pop(k, None)
        _OAUTH_STATES[state] = {
            "twin_id": twin_id,
            "scope": scope,
            "redirect_uri": redirect_uri,
            "return_to": return_to,
            "created_at": now,
        }
    return state


def initiate_one_click_oauth(
    twin_id: str,
    scope: str,
    *,
    public_origin: str,
) -> dict[str, Any]:
    """Start a 1-click OAuth flow via Composio or direct Google/GitHub OAuth."""
    origin = public_origin.rstrip("/")
    return_to = f"{origin}/twin?section=settings&connected={scope}"

    # 1. Composio unified OAuth (handles Gmail, GitHub, Calendar, Slack, Notion)
    composio_key = _env("LOKA_COMPOSIO_API_KEY")
    if composio_key:
        app_map = {
            "mail": "gmail",
            "git": "github",
            "calendar": "googlecalendar",
            "slack": "slack",
            "notion": "notion",
        }
        comp_app = app_map.get(scope, scope)
        try:
            with httpx.Client(timeout=TIMEOUT) as client:
                resp = client.post(
                    "https://backend.composio.dev/api/v1/connectedAccounts",
                    headers={"x-api-key": composio_key, "Content-Type": "application/json"},
                    json={
                        "integrationId": comp_app,
                        "entityId": twin_id,
                        "redirectUri": return_to,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
            return {
                "configured": True,
                "provider": "composio",
                "url": data.get("redirectUrl") or data.get("connectionStatusUrl"),
                "error": None,
            }
        except Exception as exc:
            return {"configured": True, "provider": "composio", "url": None, "error": str(exc)[:220]}

    # 2. Direct GitHub OAuth 2.0
    if scope == "git" and _env("LOKA_GITHUB_CLIENT_ID") and _env("LOKA_GITHUB_CLIENT_SECRET"):
        redirect_uri = f"{origin}/api/twin/v1/oauth/github/callback"
        state = _save_state(twin_id, "git", redirect_uri, return_to)
        params = urllib.parse.urlencode({
            "client_id": _env("LOKA_GITHUB_CLIENT_ID"),
            "redirect_uri": redirect_uri,
            "scope": "repo read:user",
            "state": state,
        })
        return {
            "configured": True,
            "provider": "github_oauth",
            "url": f"https://github.com/login/oauth/authorize?{params}",
            "error": None,
        }

    # 3. Direct Google OAuth 2.0 (Gmail read + send)
    if scope == "mail" and _env("LOKA_GOOGLE_CLIENT_ID") and _env("LOKA_GOOGLE_CLIENT_SECRET"):
        redirect_uri = f"{origin}/api/twin/v1/oauth/google/callback"
        state = _save_state(twin_id, "mail", redirect_uri, return_to)
        params = urllib.parse.urlencode({
            "client_id": _env("LOKA_GOOGLE_CLIENT_ID"),
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "access_type": "offline",
            "prompt": "consent",
            "scope": "https://www.googleapis.com/auth/gmail.readonly https://www.googleapis.com/auth/gmail.send email profile",
            "state": state,
        })
        return {
            "configured": True,
            "provider": "google_oauth",
            "url": f"https://accounts.google.com/o/oauth2/v2/auth?{params}",
            "error": None,
        }

    return {"configured": False, "provider": "none", "url": None, "error": "oauth_not_configured"}


def exchange_github_code(code: str, state: str) -> dict[str, Any]:
    with _LOCK:
        st = _OAUTH_STATES.pop(state, None)
    if st is None:
        raise ValueError("invalid_oauth_state")
    with httpx.Client(timeout=TIMEOUT) as client:
        resp = client.post(
            "https://github.com/login/oauth/access_token",
            headers={"Accept": "application/json"},
            data={
                "client_id": _env("LOKA_GITHUB_CLIENT_ID"),
                "client_secret": _env("LOKA_GITHUB_CLIENT_SECRET"),
                "code": code,
                "redirect_uri": st["redirect_uri"],
            },
        )
        resp.raise_for_status()
        tok = resp.json()
        access_token = tok["access_token"]
        me = client.get(
            "https://api.github.com/user",
            headers={"Authorization": f"Bearer {access_token}", "Accept": "application/vnd.github+json"},
        ).json()
    return {
        "twin_id": st["twin_id"],
        "return_to": st["return_to"],
        "access_token": access_token,
        "login": me.get("login") or "GitHub",
    }


def exchange_google_code(code: str, state: str) -> dict[str, Any]:
    with _LOCK:
        st = _OAUTH_STATES.pop(state, None)
    if st is None:
        raise ValueError("invalid_oauth_state")
    with httpx.Client(timeout=TIMEOUT) as client:
        resp = client.post(
            "https://oauth2.googleapis.com/token",
            data={
                "client_id": _env("LOKA_GOOGLE_CLIENT_ID"),
                "client_secret": _env("LOKA_GOOGLE_CLIENT_SECRET"),
                "code": code,
                "grant_type": "authorization_code",
                "redirect_uri": st["redirect_uri"],
            },
        )
        resp.raise_for_status()
        tok = resp.json()
        access_token = tok["access_token"]
        me = client.get(
            "https://www.googleapis.com/oauth2/v2/userinfo",
            headers={"Authorization": f"Bearer {access_token}"},
        ).json()
    return {
        "twin_id": st["twin_id"],
        "return_to": st["return_to"],
        "access_token": access_token,
        "refresh_token": tok.get("refresh_token"),
        "email": me.get("email") or "Gmail",
    }
