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
    slack = bool(_env("LOKA_SLACK_CLIENT_ID") and _env("LOKA_SLACK_CLIENT_SECRET"))
    notion = bool(_env("LOKA_NOTION_CLIENT_ID") and _env("LOKA_NOTION_CLIENT_SECRET"))
    return {
        "composio_configured": composio,
        "google_oauth_configured": google,
        "github_oauth_configured": github,
        "slack_oauth_configured": slack,
        "notion_oauth_configured": notion,
        "one_click_apps": {
            "mail": composio or google,
            "calendar": composio or google,
            "gdrive": composio or google,
            "git": composio or github,
            "slack": composio or slack,
            "notion": composio or notion,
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
    return_to = f"{origin}/twin?connected={scope}"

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

    # 3. Direct Google OAuth 2.0 (Gmail / Google Calendar / Google Drive — shares one Google OAuth app)
    if scope in ("mail", "calendar", "gdrive") and _env("LOKA_GOOGLE_CLIENT_ID") and _env("LOKA_GOOGLE_CLIENT_SECRET"):
        google_scopes = {
            "mail": "https://www.googleapis.com/auth/gmail.readonly https://www.googleapis.com/auth/gmail.send email profile",
            "calendar": "https://www.googleapis.com/auth/calendar.readonly email profile",
            "gdrive": "https://www.googleapis.com/auth/drive.readonly email profile",
        }[scope]
        redirect_uri = f"{origin}/api/twin/v1/oauth/google/callback"
        state = _save_state(twin_id, scope, redirect_uri, return_to)
        params = urllib.parse.urlencode({
            "client_id": _env("LOKA_GOOGLE_CLIENT_ID"),
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "access_type": "offline",
            "include_granted_scopes": "true",
            "prompt": "consent",
            "scope": google_scopes,
            "state": state,
        })
        return {
            "configured": True,
            "provider": "google_oauth",
            "url": f"https://accounts.google.com/o/oauth2/v2/auth?{params}",
            "error": None,
        }

    # 4. Direct Slack OAuth 2.0 (User Token for channels, DMs, history)
    if scope == "slack" and _env("LOKA_SLACK_CLIENT_ID") and _env("LOKA_SLACK_CLIENT_SECRET"):
        redirect_uri = f"{origin}/api/twin/v1/oauth/slack/callback"
        state = _save_state(twin_id, "slack", redirect_uri, return_to)
        params = urllib.parse.urlencode({
            "client_id": _env("LOKA_SLACK_CLIENT_ID"),
            "redirect_uri": redirect_uri,
            "user_scope": "channels:read,channels:history,groups:read,groups:history,im:read,im:history,users:read",
            "state": state,
        })
        return {
            "configured": True,
            "provider": "slack_oauth",
            "url": f"https://slack.com/oauth/v2/authorize?{params}",
            "error": None,
        }

    # 5. Direct Notion Public OAuth 2.0
    if scope == "notion" and _env("LOKA_NOTION_CLIENT_ID") and _env("LOKA_NOTION_CLIENT_SECRET"):
        redirect_uri = f"{origin}/api/twin/v1/oauth/notion/callback"
        state = _save_state(twin_id, "notion", redirect_uri, return_to)
        params = urllib.parse.urlencode({
            "client_id": _env("LOKA_NOTION_CLIENT_ID"),
            "response_type": "code",
            "owner": "user",
            "redirect_uri": redirect_uri,
            "state": state,
        })
        return {
            "configured": True,
            "provider": "notion_oauth",
            "url": f"https://api.notion.com/v1/oauth/authorize?{params}",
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
        "refresh_token": tok.get("refresh_token"),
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
        "scope": st.get("scope") or "mail",
        "granted_scopes": str(tok.get("scope") or ""),
        "return_to": st["return_to"],
        "access_token": access_token,
        "refresh_token": tok.get("refresh_token"),
        "email": me.get("email") or "Google",
    }


def exchange_slack_code(code: str, state: str) -> dict[str, Any]:
    with _LOCK:
        st = _OAUTH_STATES.pop(state, None)
    if st is None:
        raise ValueError("invalid_oauth_state")
    with httpx.Client(timeout=TIMEOUT) as client:
        resp = client.post(
            "https://slack.com/api/oauth.v2.access",
            data={
                "client_id": _env("LOKA_SLACK_CLIENT_ID"),
                "client_secret": _env("LOKA_SLACK_CLIENT_SECRET"),
                "code": code,
                "redirect_uri": st["redirect_uri"],
            },
        )
        resp.raise_for_status()
        data = resp.json()
        if not data.get("ok"):
            raise ValueError(f"slack_oauth_error:{data.get('error', 'unknown')}")
        authed = data.get("authed_user") or {}
        access_token = str(authed.get("access_token") or data.get("access_token") or "")
        if not access_token:
            raise ValueError("slack_missing_access_token")
        team_name = str((data.get("team") or {}).get("name") or "Slack")
    return {
        "twin_id": st["twin_id"],
        "return_to": st["return_to"],
        "access_token": access_token,
        "team": team_name,
    }


def exchange_notion_code(code: str, state: str) -> dict[str, Any]:
    with _LOCK:
        st = _OAUTH_STATES.pop(state, None)
    if st is None:
        raise ValueError("invalid_oauth_state")
    with httpx.Client(timeout=TIMEOUT) as client:
        resp = client.post(
            "https://api.notion.com/v1/oauth/token",
            auth=(_env("LOKA_NOTION_CLIENT_ID"), _env("LOKA_NOTION_CLIENT_SECRET")),
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            json={
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": st["redirect_uri"],
            },
        )
        resp.raise_for_status()
        data = resp.json()
        access_token = str(data.get("access_token") or "")
        if not access_token:
            raise ValueError("notion_missing_access_token")
        workspace = str(data.get("workspace_name") or "Notion")
    return {
        "twin_id": st["twin_id"],
        "return_to": st["return_to"],
        "access_token": access_token,
        "workspace": workspace,
    }
