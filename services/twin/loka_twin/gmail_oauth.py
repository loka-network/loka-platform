"""Gmail REST API client using Google OAuth 2.0 tokens (read, search, send, auto-refresh).

Enables Codex/Antigravity-style 1-click Gmail authorization:
- No IMAP host or 16-char App Password required
- Searches & reads recent/unread messages via `gmail.googleapis.com`
- Sends RFC 5322 emails via `messages/send`
- Automatically refreshes expired access tokens using `refresh_token`
"""
from __future__ import annotations

import base64
import os
from email.message import EmailMessage
from typing import Any

import httpx

TIMEOUT = 15.0
GMAIL_API = "https://gmail.googleapis.com/gmail/v1/users/me"


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def refresh_access_token(refresh_token: str) -> str | None:
    cid = _env("LOKA_GOOGLE_CLIENT_ID")
    csec = _env("LOKA_GOOGLE_CLIENT_SECRET")
    if not (cid and csec and refresh_token):
        return None
    try:
        with httpx.Client(timeout=TIMEOUT) as client:
            resp = client.post(
                "https://oauth2.googleapis.com/token",
                data={
                    "client_id": cid,
                    "client_secret": csec,
                    "refresh_token": refresh_token,
                    "grant_type": "refresh_token",
                },
            )
            resp.raise_for_status()
            return str(resp.json().get("access_token") or "") or None
    except Exception:
        return None


def _auth_request(
    method: str,
    url: str,
    config: dict[str, Any],
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    twin_id: str | None = None,
    connectors_mod: Any = None,
) -> httpx.Response:
    token = str(config.get("access_token") or "")
    with httpx.Client(timeout=TIMEOUT) as client:
        resp = client.request(
            method,
            url,
            headers={"Authorization": f"Bearer {token}"},
            params=params,
            json=json_body,
        )
        if resp.status_code == 401 and config.get("refresh_token"):
            new_tok = refresh_access_token(str(config["refresh_token"]))
            if new_tok:
                config["access_token"] = new_tok
                if twin_id and connectors_mod is not None:
                    connectors_mod.hold(twin_id, "mail", config, str(config.get("user") or "Gmail"))
                resp = client.request(
                    method,
                    url,
                    headers={"Authorization": f"Bearer {new_tok}"},
                    params=params,
                    json=json_body,
                )
        return resp


def list_and_read_gmail(
    config: dict[str, Any],
    *,
    query: str = "newer_than:7d",
    unread_only: bool = False,
    max_results: int = 12,
    twin_id: str | None = None,
    connectors_mod: Any = None,
) -> list[dict[str, Any]]:
    """Fetch recent/unread Gmail messages (sender, subject, date, snippet)."""
    q = f"is:unread {query}".strip() if unread_only and "is:unread" not in query else query
    resp = _auth_request(
        "GET",
        f"{GMAIL_API}/messages",
        config,
        params={"q": q, "maxResults": max(1, min(20, max_results))},
        twin_id=twin_id,
        connectors_mod=connectors_mod,
    )
    if resp.status_code >= 400:
        detail = ""
        try:
            err = (resp.json() or {}).get("error") or {}
            detail = str(err.get("message") or err.get("status") or "").strip()
        except Exception:
            detail = resp.text[:200].strip()
        raise RuntimeError(f"Gmail HTTP {resp.status_code}: {detail or resp.reason_phrase}")
    ids = [m["id"] for m in (resp.json().get("messages") or []) if m.get("id")]
    out: list[dict[str, Any]] = []
    for mid in ids[:max_results]:
        m_resp = _auth_request(
            "GET",
            f"{GMAIL_API}/messages/{mid}",
            config,
            params={"format": "metadata", "metadataHeaders": ["From", "Subject", "Date"]},
            twin_id=twin_id,
            connectors_mod=connectors_mod,
        )
        if m_resp.status_code >= 400:
            continue
        data = m_resp.json()
        headers = {
            str(h.get("name", "")).lower(): str(h.get("value", ""))
            for h in ((data.get("payload") or {}).get("headers") or [])
        }
        labels = data.get("labelIds") or []
        out.append({
            "id": mid,
            "from": headers.get("from", ""),
            "subject": headers.get("subject", "(no subject)"),
            "date": headers.get("date", ""),
            "unread": "UNREAD" in labels,
            "snippet": str(data.get("snippet") or "")[:280],
        })
    return out


def send_gmail_oauth(
    config: dict[str, Any],
    *,
    to_email: str,
    subject: str,
    body: str,
    in_reply_to: str | None = None,
    twin_id: str | None = None,
    connectors_mod: Any = None,
) -> dict[str, Any]:
    """Send an email directly via Gmail REST API using OAuth 2.0 credentials."""
    from_email = str(config.get("user") or "me")
    msg = EmailMessage()
    msg["To"] = to_email
    if "@" in from_email:
        msg["From"] = from_email
    msg["Subject"] = subject or "Quick note from Loka"
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
        msg["References"] = in_reply_to
    msg.set_content(body)
    raw = base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")

    try:
        resp = _auth_request(
            "POST",
            f"{GMAIL_API}/messages/send",
            config,
            json_body={"raw": raw},
            twin_id=twin_id,
            connectors_mod=connectors_mod,
        )
        resp.raise_for_status()
        data = resp.json()
        return {
            "delivered": True,
            "channel": "gmail_oauth",
            "from_email": from_email,
            "to_email": to_email,
            "subject": msg["Subject"],
            "message_id": str(data.get("id") or ""),
            "error": None,
        }
    except Exception as exc:
        return {
            "delivered": False,
            "channel": "gmail_oauth",
            "from_email": from_email,
            "to_email": to_email,
            "subject": msg["Subject"],
            "message_id": None,
            "error": str(exc)[:240],
        }
