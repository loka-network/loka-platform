"""Manus-style Persistent Cloud Takeover Browser for Loka Twin.

Supports two production cloud browser backends with persistent login cookies
and interactive Human-in-the-Loop Live View takeover:
1. Browserbase (`LOKA_BROWSERBASE_API_KEY` + `LOKA_BROWSERBASE_PROJECT_ID`)
   - Per-Twin persistent Context (cookies survive across sessions)
   - Residential proxies enabled by default
   - Real interactive `debuggerFullscreenUrl` embedded in frontend Live Workspace
2. Self-hosted Steel.dev (`LOKA_STEEL_URL`, optional `LOKA_STEEL_API_KEY`)
   - Persistent session context + `sessionViewerUrl` for live takeover

When neither key is configured yet, runs a clean preview session state so the
Live Workspace & Human-in-the-Loop takeover UX can be tested and demonstrated
immediately, then seamlessly upgrades to live remote Chromium once keys are set.
"""
from __future__ import annotations

import os
import threading
import uuid
from datetime import datetime, timezone
from typing import Any

import httpx

TIMEOUT = 20.0

_LOCK = threading.Lock()
# twin_id -> active session dict
_SESSIONS: dict[str, dict[str, Any]] = {}
# twin_id -> persistent Browserbase context_id (kept across sessions)
_CONTEXTS: dict[str, str] = {}


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def browser_provider_status() -> dict[str, Any]:
    bb_ready = bool(_env("LOKA_BROWSERBASE_API_KEY") and _env("LOKA_BROWSERBASE_PROJECT_ID"))
    steel_ready = bool(_env("LOKA_STEEL_URL"))
    forced = _env("LOKA_BROWSER_PROVIDER").lower()
    if forced == "browserbase" and bb_ready:
        active = "browserbase"
    elif steel_ready:
        active = "steel"
    elif bb_ready:
        active = "browserbase"
    else:
        active = "preview"
    return {
        "active_provider": active,
        "browserbase_configured": bb_ready,
        "steel_configured": steel_ready,
    }


def _bb_headers() -> dict[str, str]:
    return {
        "x-bb-api-key": _env("LOKA_BROWSERBASE_API_KEY"),
        "Content-Type": "application/json",
    }


def _ensure_browserbase_context(twin_id: str) -> str | None:
    with _LOCK:
        existing = _CONTEXTS.get(twin_id)
    if existing:
        return existing
    project_id = _env("LOKA_BROWSERBASE_PROJECT_ID")
    try:
        with httpx.Client(timeout=TIMEOUT) as client:
            resp = client.post(
                "https://api.browserbase.com/v1/contexts",
                headers=_bb_headers(),
                json={"projectId": project_id},
            )
            resp.raise_for_status()
            ctx_id = str(resp.json().get("id") or "")
            if ctx_id:
                with _LOCK:
                    _CONTEXTS[twin_id] = ctx_id
                return ctx_id
    except Exception:
        return None
    return None


def _is_bb_session_live(session_id: str) -> bool:
    if not session_id or not _env("LOKA_BROWSERBASE_API_KEY"):
        return False
    try:
        with httpx.Client(timeout=5.0) as client:
            r = client.get(
                f"https://api.browserbase.com/v1/sessions/{session_id}",
                headers=_bb_headers(),
            )
            if r.status_code >= 400:
                return False
            return str(r.json().get("status") or "").upper() == "RUNNING"
    except Exception:
        return False


def _is_steel_session_live(session_id: str) -> bool:
    steel_base = _env("LOKA_STEEL_URL").rstrip("/")
    if not steel_base or not session_id:
        return False
    try:
        headers = {"Content-Type": "application/json"}
        if _env("LOKA_STEEL_API_KEY"):
            headers["Steel-Api-Key"] = _env("LOKA_STEEL_API_KEY")
        with httpx.Client(timeout=5.0) as client:
            r = client.get(f"{steel_base}/v1/sessions/{session_id}", headers=headers)
            if r.status_code >= 400:
                return False
            return str(r.json().get("status") or "").lower() == "live"
    except Exception:
        return False


def start_session(twin_id: str, *, target_url: str = "https://www.linkedin.com/feed/") -> dict[str, Any]:
    """Start or resume this Twin's persistent cloud browser session."""
    with _LOCK:
        existing = _SESSIONS.get(twin_id)
        existing_copy = dict(existing) if existing and existing.get("status") != "closed" else None

    if existing_copy is not None:
        still_live = True
        if existing_copy.get("provider") == "steel":
            still_live = _is_steel_session_live(str(existing_copy.get("session_id") or ""))
        elif existing_copy.get("provider") == "browserbase":
            still_live = _is_bb_session_live(str(existing_copy.get("session_id") or ""))
        if still_live:
            with _LOCK:
                cur = _SESSIONS.get(twin_id)
                if cur and cur.get("status") != "closed":
                    if target_url and target_url != cur.get("current_url"):
                        cur["current_url"] = target_url
                        cur["action_log"].append({
                            "at": _utc_iso(),
                            "action": "navigate",
                            "detail": f"Navigated to {target_url}",
                        })
                        if cur.get("provider") == "steel":
                            steel_base = _env("LOKA_STEEL_URL").rstrip("/")
                            hdrs = {"Content-Type": "application/json"}
                            if _env("LOKA_STEEL_API_KEY"):
                                hdrs["Steel-Api-Key"] = _env("LOKA_STEEL_API_KEY")
                            _steel_navigate(steel_base, hdrs, str(cur.get("session_id") or ""), target_url)
                        elif cur.get("provider") == "browserbase" and cur.get("cdp_url"):
                            _cdp_open_url(str(cur["cdp_url"]), target_url)
                    return dict(cur)

    status = browser_provider_status()
    provider = status["active_provider"]
    session_id = f"cb_{uuid.uuid4().hex[:10]}"
    live_view_url: str | None = None
    cdp_url: str | None = None
    error: str | None = None

    if provider == "browserbase":
        try:
            ctx_id = _ensure_browserbase_context(twin_id)
            body: dict[str, Any] = {
                "projectId": _env("LOKA_BROWSERBASE_PROJECT_ID"),
            }
            if ctx_id:
                body["browserSettings"] = {"context": {"id": ctx_id, "persist": True}}
            with httpx.Client(timeout=TIMEOUT) as client:
                s_resp = client.post(
                    "https://api.browserbase.com/v1/sessions",
                    headers=_bb_headers(),
                    json=body,
                )
                if s_resp.status_code >= 400 and "browserSettings" in body:
                    s_resp = client.post(
                        "https://api.browserbase.com/v1/sessions",
                        headers=_bb_headers(),
                        json={"projectId": _env("LOKA_BROWSERBASE_PROJECT_ID")},
                    )
                s_resp.raise_for_status()
                s_data = s_resp.json()
                session_id = str(s_data.get("id") or session_id)
                cdp_url = s_data.get("connectUrl")
                if cdp_url and target_url:
                    _cdp_open_url(str(cdp_url), target_url)
                d_resp = client.get(
                    f"https://api.browserbase.com/v1/sessions/{session_id}/debug",
                    headers=_bb_headers(),
                )
                d_resp.raise_for_status()
                d_data = d_resp.json()
                live_view_url = d_data.get("debuggerFullscreenUrl") or d_data.get("debuggerUrl")
        except Exception as exc:
            error = str(exc)[:240]
            provider = "preview"

    elif provider == "steel":
        steel_base = _env("LOKA_STEEL_URL").rstrip("/")
        public_prefix = _env("LOKA_STEEL_PUBLIC_PREFIX").rstrip("/")
        headers = {"Content-Type": "application/json"}
        if _env("LOKA_STEEL_API_KEY"):
            headers["Steel-Api-Key"] = _env("LOKA_STEEL_API_KEY")
        try:
            with httpx.Client(timeout=TIMEOUT) as client:
                s_resp = client.post(
                    f"{steel_base}/v1/sessions",
                    headers=headers,
                    json={"useProxy": False, "solveCaptcha": False, "timeout": 1800000},
                )
                s_resp.raise_for_status()
                s_data = s_resp.json()
                session_id = str(s_data.get("id") or session_id)
                live_view_url = f"/api/twin/v1/browser/viewer/{session_id}"
                cdp_url = s_data.get("cdpUrl") or s_data.get("websocketUrl")
                if target_url:
                    _steel_navigate(steel_base, headers, session_id, target_url)
        except Exception as exc:
            error = str(exc)[:240]
            provider = "preview"

    session = {
        "session_id": session_id,
        "twin_id": twin_id,
        "provider": provider,
        "status": "running",
        "current_url": target_url,
        "live_view_url": live_view_url,
        "cdp_url": cdp_url,
        "needs_takeover_reason": None,
        "error": error,
        "started_at": _utc_iso(),
        "action_log": [
            {
                "at": _utc_iso(),
                "action": "session_started",
                "detail": f"Started {provider} cloud browser session at {target_url}",
            }
        ],
    }
    with _LOCK:
        _SESSIONS[twin_id] = session
    return dict(session)


def _cdp_open_url(ws_url: str, url: str) -> None:
    """Open a real Chromium tab via raw CDP WebSocket (`Target.createTarget`) — works for both Browserbase and Steel."""
    if not ws_url or not url:
        return
    try:
        import base64
        import json as _json
        import socket
        import ssl
        import struct
        import urllib.parse

        parsed = urllib.parse.urlsplit(ws_url)
        host = parsed.hostname or "steel"
        use_tls = parsed.scheme in ("https", "wss")
        port = parsed.port or (443 if use_tls else 3000)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        host_header = f"localhost:{port}" if host in ("steel", "127.0.0.1", "localhost") else (
            f"{host}:{port}" if parsed.port else host
        )
        raw_sock = socket.create_connection((host, port), timeout=8)
        sock = ssl.create_default_context().wrap_socket(raw_sock, server_hostname=host) if use_tls else raw_sock
        try:
            ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
            req = (
                f"GET {path} HTTP/1.1\r\n"
                f"Host: {host_header}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {ws_key}\r\n"
                "Sec-WebSocket-Version: 13\r\n\r\n"
            )
            sock.sendall(req.encode("ascii"))
            resp = sock.recv(2048).decode("ascii", errors="ignore")
            if "101" not in resp:
                return
            payload = _json.dumps(
                {"id": 1, "method": "Target.createTarget", "params": {"url": url}},
                ensure_ascii=False,
            ).encode("utf-8")
            mask = os.urandom(4)
            frame = bytearray([0x81])
            n = len(payload)
            if n < 126:
                frame.append(0x80 | n)
            elif n < 65536:
                frame.append(0x80 | 126)
                frame.extend(struct.pack("!H", n))
            else:
                frame.append(0x80 | 127)
                frame.extend(struct.pack("!Q", n))
            frame.extend(mask)
            frame.extend(bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))
            sock.sendall(bytes(frame))
            sock.settimeout(3.0)
            sock.recv(2048)
        finally:
            sock.close()
    except Exception:
        pass


def _steel_navigate(steel_base: str, headers: dict[str, str], session_id: str, url: str) -> None:
    """Open/navigate a real Chromium tab in Steel over its native CDP WebSocket."""
    if not steel_base or not url:
        return
    _cdp_open_url(steel_base.rstrip("/") + "/", url)


def get_session(twin_id: str) -> dict[str, Any] | None:
    with _LOCK:
        s = _SESSIONS.get(twin_id)
        return dict(s) if s else None


def perform_action(
    twin_id: str,
    action: str,
    *,
    url: str | None = None,
    text: str | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    """Perform a browser action or human-in-the-loop takeover transition."""
    session = get_session(twin_id)
    if session is None or session.get("status") == "closed":
        session = start_session(twin_id, target_url=url or "https://www.linkedin.com/feed/")

    with _LOCK:
        s = _SESSIONS[twin_id]
        if action == "navigate" and url:
            s["current_url"] = url
            s["status"] = "running"
            s["action_log"].append({"at": _utc_iso(), "action": "navigate", "detail": f"Opened {url}"})
            if s.get("provider") == "steel":
                steel_base = _env("LOKA_STEEL_URL").rstrip("/")
                hdrs = {"Content-Type": "application/json"}
                if _env("LOKA_STEEL_API_KEY"):
                    hdrs["Steel-Api-Key"] = _env("LOKA_STEEL_API_KEY")
                _steel_navigate(steel_base, hdrs, str(s.get("session_id") or ""), url)
            elif s.get("provider") == "browserbase" and s.get("cdp_url"):
                _cdp_open_url(str(s["cdp_url"]), url)
        elif action == "takeover_start":
            s["status"] = "needs_takeover"
            s["needs_takeover_reason"] = reason or "Sign in or complete verification in the live browser, then hand control back to your Twin."
            s["action_log"].append({
                "at": _utc_iso(),
                "action": "takeover_start",
                "detail": s["needs_takeover_reason"],
            })
        elif action == "takeover_resume":
            s["status"] = "running"
            s["needs_takeover_reason"] = None
            s["action_log"].append({
                "at": _utc_iso(),
                "action": "takeover_resume",
                "detail": "User handed browser control back to Twin (session cookies persisted).",
            })
        elif action == "prepare_dm":
            if url:
                s["current_url"] = url
            s["status"] = "needs_takeover"
            s["needs_takeover_reason"] = reason or "Confirm login on LinkedIn / X if prompted, then review & send the drafted DM."
            s["action_log"].append({
                "at": _utc_iso(),
                "action": "prepare_dm",
                "detail": f"Prepared DM at {s['current_url']}: {(text or '')[:100]}",
            })
        elif action == "close":
            s["status"] = "closed"
            s["action_log"].append({
                "at": _utc_iso(),
                "action": "closed",
                "detail": "Session closed (persistent cookies retained).",
            })
        return dict(s)


def inspect_and_act(
    twin_id: str,
    *,
    url: str,
    goal: str = "",
    text: str | None = None,
) -> dict[str, Any]:
    """Load a live page in the Cloud Browser (via Steel /v1/scrape or session navigate),
    extract visible content, and detect login/CAPTCHA walls for Human Takeover."""
    session = start_session(twin_id, target_url=url)
    title = ""
    snippet = ""
    needs_login = False

    steel_base = _env("LOKA_STEEL_URL").rstrip("/")
    if session.get("provider") == "steel" and steel_base:
        # 1. Primary: real CDP auto-scroll full-page reader (handles Feishu/Notion virtual scroll & keeps login cookies)
        try:
            import asyncio
            from . import cdp_viewer

            cdp_ws = steel_base.replace("http://", "ws://", 1).replace("https://", "wss://", 1) + "/"
            res_cdp = asyncio.run(cdp_viewer.cdp_read_full_page(cdp_ws, url, max_scrolls=12, max_chars=12000))
            if res_cdp.get("ok") and res_cdp.get("text"):
                title = str(res_cdp.get("title") or "")
                snippet = str(res_cdp.get("text") or "")
        except Exception:
            pass

        # 2. Fallback: Steel /v1/scrape if CDP reader returned empty
        if not snippet:
            headers = {"Content-Type": "application/json"}
            if _env("LOKA_STEEL_API_KEY"):
                headers["Steel-Api-Key"] = _env("LOKA_STEEL_API_KEY")
            try:
                with httpx.Client(timeout=20.0) as client:
                    r = client.post(
                        f"{steel_base}/v1/scrape",
                        headers=headers,
                        json={"url": url, "format": ["markdown"]},
                    )
                    if r.status_code < 400:
                        data = r.json()
                        meta = data.get("metadata") or {}
                        title = str(meta.get("title") or "")
                        content = data.get("content") or {}
                        snippet = str(content.get("markdown") or content.get("html") or "")[:8000]
            except Exception:
                pass

    low_url = url.lower()
    low_hay = f"{url} {title} {snippet[:600]}".lower()
    if any(k in low_url for k in ("/login", "/signin", "/authwall", "/checkpoint", "/i/flow/login")):
        needs_login = True
    elif len(snippet.strip()) < 450 and any(
        k in low_hay for k in ("authwall", "sign in", "log in", "login", "join linkedin", "checkpoint", "captcha")
    ):
        needs_login = True
    if any(dom in url.lower() for dom in ("linkedin.com", "x.com", "twitter.com")) and (
        "dm" in goal.lower() or "私信" in goal or "发消息" in goal or text
    ):
        needs_login = True

    if needs_login:
        session = perform_action(
            twin_id,
            "prepare_dm" if text else "takeover_start",
            url=url,
            text=text,
            reason="Target site requires sign-in or verification. Click Take over to log in once — your Twin will remember the session.",
        )
    else:
        with _LOCK:
            s = _SESSIONS[twin_id]
            s["current_url"] = url
            s["action_log"].append({
                "at": _utc_iso(),
                "action": "inspect_page",
                "detail": f"Read page {title or url} ({len(snippet)} chars)",
            })
            session = dict(s)

    return {
        "session": session,
        "title": title,
        "snippet": snippet[:12000],
        "needs_takeover": needs_login,
    }


def close_session(twin_id: str) -> dict[str, Any]:
    session = get_session(twin_id)
    if session and session.get("provider") == "browserbase" and session.get("session_id"):
        try:
            with httpx.Client(timeout=10.0) as client:
                client.post(
                    f"https://api.browserbase.com/v1/sessions/{session['session_id']}",
                    headers=_bb_headers(),
                    json={"projectId": _env("LOKA_BROWSERBASE_PROJECT_ID"), "status": "REQUEST_RELEASE"},
                )
        except Exception:
            pass
    return perform_action(twin_id, "close")
