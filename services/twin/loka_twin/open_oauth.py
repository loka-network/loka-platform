"""Loka Twin Open Platform — Standard OAuth 2.0 Authorization Server & Scoped Twin API.

Allows external ecosystem apps (LokaWorld, LokaLab, Loka Crew, or future partners)
with completely independent user/Privy systems to connect a user's Loka Twin:
  1. User clicks "Connect Loka Twin" in partner app -> redirects to `/oauth/authorize`
  2. User signs into LokaChat (auto-creates Twin if new) and approves requested scopes
  3. Partner backend exchanges single-use `code` at `POST /v1/open/oauth/token`
  4. Partner calls scoped endpoints:
     - `GET  /v1/open/twin/profile`  (scope: twin:profile)
     - `POST /v1/open/twin/context`  (scope: twin:context:read — summary only, never raw private mail)
     - `POST /v1/open/twin/events`   (scope: twin:events:write — writes simulation insights to 15D memory)
     - `POST /v1/open/oauth/revoke`  (revokes access & refresh tokens)
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import secrets
import threading
import urllib.parse
from datetime import datetime, timedelta, timezone
from hmac import compare_digest
from typing import Any

log = logging.getLogger("loka_twin.open_oauth")
_LOCK = threading.Lock()

ACCESS_TOKEN_TTL_SEC = 3600  # 1 hour
CODE_TTL_SEC = 300           # 5 minutes

SCOPE_CATALOG: dict[str, dict[str, str]] = {
    "twin:profile": {
        "title_en": "Read your public Twin profile",
        "title_zh": "读取你的分身公开名片",
        "desc_en": "Display name, role, bio, and public expertise tags.",
        "desc_zh": "分身名称、角色定位、公开简介与专长标签。",
    },
    "twin:context:read": {
        "title_en": "Read topic-relevant 15D memory summaries",
        "title_zh": "按议题读取 15D 识海记忆摘要",
        "desc_en": "Curated persona & relevant project summaries for a topic. Raw emails and private contacts are never shared.",
        "desc_zh": "仅返回与当前议题相关的项目背景与决策偏好摘要，绝不泄露原始邮件正文或私人联系方式。",
    },
    "twin:events:write": {
        "title_en": "Save simulation & task insights back to your Twin",
        "title_zh": "将推演结论与任务产出回写进分身识海",
        "desc_en": "Allows the app to store completed reports and key takeaways in your 15D Memory Sea.",
        "desc_zh": "允许应用将推演报告摘要与核心结论同步回你的 15D 识海，帮助分身持续成长。",
    },
    "twin:trade:read": {
        "title_en": "Let your Twin see your exchange account",
        "title_zh": "让分身查看你的交易所账户",
        "desc_en": "Your Twin can read your balances, holdings and orders there. Other apps cannot.",
        "desc_zh": "分身可以查看你在交易所的余额、持仓和委托，其他应用看不到。",
    },
    "twin:trade:order": {
        "title_en": "Let your Twin ask for orders",
        "title_zh": "让分身发起订单",
        "desc_en": "Every order waits for your confirmation unless you set limits for automatic trading on the exchange page.",
        "desc_zh": "每一笔都要你确认；只有你在交易所页面设置了限额，分身才能在限额内直接下单。",
    },
}

DEFAULT_SCOPES = ["twin:profile", "twin:context:read", "twin:events:write"]


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _hash_token(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _pkce_s256(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def load_clients() -> dict[str, dict[str, Any]]:
    """Load pre-registered OAuth clients (built-in LokaWorld + optional LOKA_OPEN_CLIENTS_JSON)."""
    lw_secret = (os.getenv("LOKA_OPEN_LOKAWORLD_SECRET") or "loka_lw_dev_secret_change_me").strip()
    extra_redirects = [
        u.strip()
        for u in (os.getenv("LOKA_OPEN_LOKAWORLD_REDIRECT_URIS") or "").split(",")
        if u.strip()
    ]
    clients: dict[str, dict[str, Any]] = {
        "lokaworld": {
            "client_id": "lokaworld",
            "client_secret": lw_secret,
            "name": "LokaWorld",
            "description_en": "Multi-agent simulation world powered by your Digital Twin.",
            "description_zh": "让你的数字分身亲自参与多角色模拟推演。",
            "redirect_uris": [
                "https://lokaworld.vercel.app/api/auth/twin/callback",
                "https://lokaworld.vercel.app/twin/callback",
                "https://world.loka.global/api/auth/twin/callback",
                "https://world.loka.global/twin/callback",
                "http://localhost:5173/api/auth/twin/callback",
                "http://localhost:5173/twin/callback",
                "http://localhost:3000/api/auth/twin/callback",
                "http://127.0.0.1:5173/twin/callback",
                *extra_redirects,
            ],
            "allowed_scopes": list(DEFAULT_SCOPES),
        },
        "lokalab": {
            "client_id": "lokalab",
            "client_secret": (os.getenv("LOKA_OPEN_LOKALAB_SECRET") or "loka_lab_dev_secret_change_me").strip(),
            "name": "LokaLab",
            "description_en": "Unified Loka ecosystem workspace.",
            "description_zh": "Loka 生态统一工作台。",
            "redirect_uris": [
                "https://lab.loka.global/api/auth/twin/callback",
                "https://lokalab.global/api/auth/twin/callback",
                "http://localhost:3000/api/auth/twin/callback",
                "http://localhost:5173/api/auth/twin/callback",
            ],
            "allowed_scopes": list(DEFAULT_SCOPES),
        },
    }
    raw_json = (os.getenv("LOKA_OPEN_CLIENTS_JSON") or "").strip()
    if raw_json:
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, list):
                for c in parsed:
                    if isinstance(c, dict) and c.get("client_id") and c.get("client_secret"):
                        cid = str(c["client_id"]).strip()
                        clients[cid] = {
                            "client_id": cid,
                            "client_secret": str(c["client_secret"]).strip(),
                            "name": str(c.get("name") or cid),
                            "description_en": str(c.get("description_en") or c.get("description") or ""),
                            "description_zh": str(c.get("description_zh") or c.get("description") or ""),
                            "redirect_uris": [str(u).strip() for u in (c.get("redirect_uris") or []) if str(u).strip()],
                            "allowed_scopes": [
                                s for s in (c.get("allowed_scopes") or DEFAULT_SCOPES) if s in SCOPE_CATALOG
                            ] or list(DEFAULT_SCOPES),
                        }
        except Exception:
            pass
    return clients


def parse_scopes(raw: str | list[str] | None, allowed: list[str]) -> list[str]:
    if not raw:
        return list(allowed)
    if isinstance(raw, str):
        parts = [s.strip() for s in raw.replace(",", " ").split() if s.strip()]
    else:
        parts = [str(s).strip() for s in raw if str(s).strip()]
    valid = [s for s in parts if s in allowed and s in SCOPE_CATALOG]
    return list(dict.fromkeys(valid)) or list(allowed)


def validate_client_redirect(client_id: str, redirect_uri: str) -> dict[str, Any]:
    clients = load_clients()
    client = clients.get((client_id or "").strip())
    if not client:
        raise ValueError("unknown_client")
    clean_uri = (redirect_uri or "").strip()
    if not clean_uri or clean_uri not in client["redirect_uris"]:
        raise ValueError("invalid_redirect_uri")
    return client


def build_redirect_url(redirect_uri: str, params: dict[str, str]) -> str:
    parsed = urllib.parse.urlsplit(redirect_uri)
    existing = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    merged = existing + [(k, v) for k, v in params.items() if v is not None and v != ""]
    return urllib.parse.urlunsplit((
        parsed.scheme,
        parsed.netloc,
        parsed.path,
        urllib.parse.urlencode(merged),
        parsed.fragment,
    ))


class OpenOAuthStore:
    """Stores single-use authorization codes and hashed access/refresh grants in Postgres (with memory fallback)."""

    def __init__(self, database_url: str | None = None) -> None:
        self._dsn = (
            database_url if database_url is not None
            else os.getenv("DATABASE_URL") or os.getenv("LOKA_TWIN_DSN") or ""
        ).strip()
        self._pg_ready = False
        self._mem_codes: dict[str, dict[str, Any]] = {}
        self._mem_grants: dict[str, dict[str, Any]] = {}
        self._mem_events: dict[tuple[str, str, str], str] = {}
        if self._dsn:
            self._try_init_pg()

    def _conn(self):
        import psycopg
        from psycopg.rows import dict_row
        return psycopg.connect(self._dsn, row_factory=dict_row)

    def _try_init_pg(self) -> bool:
        if self._pg_ready or not self._dsn:
            return self._pg_ready
        stmts = [
            """CREATE TABLE IF NOT EXISTS open_oauth_codes (
                code TEXT PRIMARY KEY,
                client_id TEXT NOT NULL,
                owner_id TEXT NOT NULL,
                twin_id TEXT NOT NULL,
                scopes JSONB NOT NULL DEFAULT '[]'::jsonb,
                redirect_uri TEXT NOT NULL,
                code_challenge TEXT NOT NULL DEFAULT '',
                expires_at TIMESTAMPTZ NOT NULL,
                used BOOLEAN NOT NULL DEFAULT FALSE,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )""",
            """CREATE TABLE IF NOT EXISTS open_oauth_grants (
                grant_id TEXT PRIMARY KEY,
                client_id TEXT NOT NULL,
                client_name TEXT NOT NULL DEFAULT '',
                owner_id TEXT NOT NULL,
                twin_id TEXT NOT NULL,
                scopes JSONB NOT NULL DEFAULT '[]'::jsonb,
                access_token_hash TEXT NOT NULL,
                refresh_token_hash TEXT NOT NULL,
                access_expires_at TIMESTAMPTZ NOT NULL,
                revoked BOOLEAN NOT NULL DEFAULT FALSE,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )""",
            """CREATE TABLE IF NOT EXISTS open_app_events (
                client_id TEXT NOT NULL,
                twin_id TEXT NOT NULL,
                event_id TEXT NOT NULL,
                title TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
                PRIMARY KEY (client_id, twin_id, event_id)
            )""",
            "CREATE INDEX IF NOT EXISTS ix_open_grants_owner ON open_oauth_grants (owner_id, updated_at DESC)",
            "CREATE INDEX IF NOT EXISTS ix_open_grants_at ON open_oauth_grants (access_token_hash)",
            "CREATE INDEX IF NOT EXISTS ix_open_grants_rt ON open_oauth_grants (refresh_token_hash)",
        ]
        try:
            with self._conn() as conn:
                for sql in stmts:
                    conn.execute(sql)
                conn.commit()
            self._pg_ready = True
        except Exception:
            log.exception("oauth store cannot reach Postgres; keeping grants in memory until it can")
            self._pg_ready = False
        return self._pg_ready

    def issue_code(
        self,
        *,
        client_id: str,
        owner_id: str,
        twin_id: str,
        scopes: list[str],
        redirect_uri: str,
        code_challenge: str = "",
    ) -> str:
        code = f"loka_code_{secrets.token_urlsafe(24)}"
        exp = _now() + timedelta(seconds=CODE_TTL_SEC)
        if self._try_init_pg():
            with self._conn() as conn:
                conn.execute(
                    """INSERT INTO open_oauth_codes
                       (code, client_id, owner_id, twin_id, scopes, redirect_uri, code_challenge, expires_at, used)
                       VALUES (%s,%s,%s,%s,%s::jsonb,%s,%s,%s,FALSE)""",
                    (code, client_id, owner_id, twin_id, json.dumps(scopes), redirect_uri, code_challenge[:128], exp),
                )
                conn.commit()
            return code
        with _LOCK:
            self._mem_codes[code] = {
                "code": code,
                "client_id": client_id,
                "owner_id": owner_id,
                "twin_id": twin_id,
                "scopes": list(scopes),
                "redirect_uri": redirect_uri,
                "code_challenge": code_challenge[:128],
                "expires_at": exp,
                "used": False,
            }
        return code

    def exchange_code(
        self,
        *,
        client_id: str,
        client_secret: str,
        code: str,
        redirect_uri: str,
        code_verifier: str = "",
    ) -> dict[str, Any]:
        clients = load_clients()
        client = clients.get((client_id or "").strip())
        if not client or not compare_digest(client["client_secret"], (client_secret or "").strip()):
            raise ValueError("invalid_client")

        rec: dict[str, Any] | None = None
        if self._try_init_pg():
            with self._conn() as conn:
                row = conn.execute("SELECT * FROM open_oauth_codes WHERE code = %s", (code,)).fetchone()
                if not row or row["used"] or row["client_id"] != client_id or row["redirect_uri"] != redirect_uri:
                    raise ValueError("invalid_grant")
                if row["expires_at"] < _now():
                    raise ValueError("expired_code")
                if row["code_challenge"] and (not code_verifier or not compare_digest(row["code_challenge"], _pkce_s256(code_verifier))):
                    raise ValueError("invalid_pkce_verifier")
                # Two exchanges of one code can both read it unused; only one may take it.
                taken = conn.execute(
                    "UPDATE open_oauth_codes SET used = TRUE WHERE code = %s AND used = FALSE", (code,))
                if not taken.rowcount:
                    raise ValueError("invalid_grant")
                conn.commit()
                rec = dict(row)
        else:
            with _LOCK:
                row = self._mem_codes.get(code)
                if not row or row["used"] or row["client_id"] != client_id or row["redirect_uri"] != redirect_uri:
                    raise ValueError("invalid_grant")
                if row["expires_at"] < _now():
                    raise ValueError("expired_code")
                if row["code_challenge"] and (not code_verifier or not compare_digest(row["code_challenge"], _pkce_s256(code_verifier))):
                    raise ValueError("invalid_pkce_verifier")
                row["used"] = True
                rec = dict(row)

        return self._mint_grant(
            client_id=client_id,
            client_name=client["name"],
            owner_id=str(rec["owner_id"]),
            twin_id=str(rec["twin_id"]),
            scopes=list(rec["scopes"] or []),
        )

    def _mint_grant(
        self,
        *,
        client_id: str,
        client_name: str,
        owner_id: str,
        twin_id: str,
        scopes: list[str],
    ) -> dict[str, Any]:
        grant_id = f"gr_{secrets.token_hex(8)}"
        access_token = f"loka_at_{secrets.token_urlsafe(32)}"
        refresh_token = f"loka_rt_{secrets.token_urlsafe(32)}"
        at_hash = _hash_token(access_token)
        rt_hash = _hash_token(refresh_token)
        exp = _now() + timedelta(seconds=ACCESS_TOKEN_TTL_SEC)

        if self._try_init_pg():
            with self._conn() as conn:
                conn.execute(
                    """INSERT INTO open_oauth_grants
                       (grant_id, client_id, client_name, owner_id, twin_id, scopes,
                        access_token_hash, refresh_token_hash, access_expires_at, revoked)
                       VALUES (%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,FALSE)""",
                    (grant_id, client_id, client_name, owner_id, twin_id, json.dumps(scopes), at_hash, rt_hash, exp),
                )
                conn.commit()
        else:
            with _LOCK:
                now = _now()
                self._mem_grants[grant_id] = {
                    "grant_id": grant_id,
                    "client_id": client_id,
                    "client_name": client_name,
                    "owner_id": owner_id,
                    "twin_id": twin_id,
                    "scopes": list(scopes),
                    "access_token_hash": at_hash,
                    "refresh_token_hash": rt_hash,
                    "access_expires_at": exp,
                    "revoked": False,
                    "created_at": now,
                    "updated_at": now,
                }
        return {
            "token_type": "Bearer",
            "access_token": access_token,
            "refresh_token": refresh_token,
            "expires_in": ACCESS_TOKEN_TTL_SEC,
            "scope": " ".join(scopes),
            "twin_id": twin_id,
            "grant_id": grant_id,
        }

    def refresh(self, *, client_id: str, client_secret: str, refresh_token: str) -> dict[str, Any]:
        clients = load_clients()
        client = clients.get((client_id or "").strip())
        if not client or not compare_digest(client["client_secret"], (client_secret or "").strip()):
            raise ValueError("invalid_client")
        rt_hash = _hash_token(refresh_token)
        new_at = f"loka_at_{secrets.token_urlsafe(32)}"
        new_rt = f"loka_rt_{secrets.token_urlsafe(32)}"
        exp = _now() + timedelta(seconds=ACCESS_TOKEN_TTL_SEC)

        if self._try_init_pg():
            with self._conn() as conn:
                row = conn.execute(
                    "SELECT * FROM open_oauth_grants WHERE refresh_token_hash = %s AND client_id = %s AND revoked = FALSE",
                    (rt_hash, client_id),
                ).fetchone()
                if not row:
                    raise ValueError("invalid_grant")
                renewed = conn.execute(
                    """UPDATE open_oauth_grants
                       SET access_token_hash = %s, refresh_token_hash = %s, access_expires_at = %s, updated_at = NOW()
                       WHERE grant_id = %s AND refresh_token_hash = %s AND revoked = FALSE""",
                    (_hash_token(new_at), _hash_token(new_rt), exp, row["grant_id"], rt_hash),
                )
                if not renewed.rowcount:
                    raise ValueError("invalid_grant")
                conn.commit()
                return {
                    "token_type": "Bearer",
                    "access_token": new_at,
                    "refresh_token": new_rt,
                    "expires_in": ACCESS_TOKEN_TTL_SEC,
                    "scope": " ".join(list(row["scopes"] or [])),
                    "twin_id": str(row["twin_id"]),
                    "grant_id": str(row["grant_id"]),
                }
        with _LOCK:
            row = next(
                (
                    g
                    for g in self._mem_grants.values()
                    if g["refresh_token_hash"] == rt_hash and g["client_id"] == client_id and not g["revoked"]
                ),
                None,
            )
            if not row:
                raise ValueError("invalid_grant")
            row["access_token_hash"] = _hash_token(new_at)
            row["refresh_token_hash"] = _hash_token(new_rt)
            row["access_expires_at"] = exp
            row["updated_at"] = _now()
            return {
                "token_type": "Bearer",
                "access_token": new_at,
                "refresh_token": new_rt,
                "expires_in": ACCESS_TOKEN_TTL_SEC,
                "scope": " ".join(list(row["scopes"] or [])),
                "twin_id": str(row["twin_id"]),
                "grant_id": str(row["grant_id"]),
            }

    def verify_access_token(self, raw_token: str, *, required_scope: str) -> dict[str, Any]:
        if not raw_token or not raw_token.startswith("loka_at_"):
            raise ValueError("invalid_token")
        at_hash = _hash_token(raw_token)
        row: dict[str, Any] | None = None
        if self._try_init_pg():
            with self._conn() as conn:
                r = conn.execute(
                    "SELECT * FROM open_oauth_grants WHERE access_token_hash = %s AND revoked = FALSE",
                    (at_hash,),
                ).fetchone()
                row = dict(r) if r else None
        else:
            with _LOCK:
                r = next(
                    (g for g in self._mem_grants.values() if g["access_token_hash"] == at_hash and not g["revoked"]),
                    None,
                )
                row = dict(r) if r else None
        if not row:
            raise ValueError("invalid_token")
        if row["access_expires_at"] < _now():
            raise ValueError("expired_token")
        scopes = list(row.get("scopes") or [])
        if required_scope and required_scope not in scopes:
            raise PermissionError(f"missing_scope:{required_scope}")
        return row

    def revoke_by_token(self, *, client_id: str, client_secret: str, token: str) -> bool:
        clients = load_clients()
        client = clients.get((client_id or "").strip())
        if not client or not compare_digest(client["client_secret"], (client_secret or "").strip()):
            raise ValueError("invalid_client")
        h = _hash_token(token)
        if self._try_init_pg():
            with self._conn() as conn:
                res = conn.execute(
                    """UPDATE open_oauth_grants SET revoked = TRUE, updated_at = NOW()
                       WHERE client_id = %s AND (access_token_hash = %s OR refresh_token_hash = %s)""",
                    (client_id, h, h),
                )
                conn.commit()
                return (res.rowcount or 0) > 0
        with _LOCK:
            hit = False
            for g in self._mem_grants.values():
                if g["client_id"] == client_id and (g["access_token_hash"] == h or g["refresh_token_hash"] == h):
                    g["revoked"] = True
                    hit = True
            return hit

    def active_grant(self, twin_id: str, client_id: str, scope: str) -> str | None:
        """The newest permission this Twin's owner gave one app, if it covers ``scope``."""
        if self._try_init_pg():
            with self._conn() as conn:
                row = conn.execute(
                    """SELECT grant_id, scopes FROM open_oauth_grants
                       WHERE twin_id = %s AND client_id = %s AND revoked = FALSE
                       ORDER BY created_at DESC LIMIT 1""",
                    (twin_id, client_id),
                ).fetchone()
        else:
            with _LOCK:
                rows = [g for g in self._mem_grants.values()
                        if g["twin_id"] == twin_id and g["client_id"] == client_id and not g["revoked"]]
                row = max(rows, key=lambda g: g["created_at"]) if rows else None
        return str(row["grant_id"]) if row and scope in (row["scopes"] or []) else None

    def record_event(self, *, client_id: str, twin_id: str, event_id: str, title: str) -> bool:
        """False when this app already sent this event, so a repeated delivery changes nothing."""
        if self._try_init_pg():
            with self._conn() as conn:
                res = conn.execute(
                    """INSERT INTO open_app_events (client_id, twin_id, event_id, title) VALUES (%s,%s,%s,%s)
                       ON CONFLICT DO NOTHING""",
                    (client_id, twin_id, event_id, title),
                )
                conn.commit()
                return (res.rowcount or 0) > 0
        with _LOCK:
            key = (client_id, twin_id, event_id)
            if key in self._mem_events:
                return False
            self._mem_events[key] = title
            return True

    def recent_events(self, twin_id: str, client_id: str, limit: int) -> list[str]:
        """Titles of what this app reported last, newest first."""
        if self._try_init_pg():
            with self._conn() as conn:
                rows = conn.execute(
                    """SELECT title FROM open_app_events WHERE twin_id = %s AND client_id = %s
                       ORDER BY created_at DESC LIMIT %s""",
                    (twin_id, client_id, limit),
                ).fetchall()
            return [str(r["title"]) for r in rows]
        with _LOCK:
            titles = [t for (c, tw, _), t in self._mem_events.items() if c == client_id and tw == twin_id]
        return titles[::-1][:limit]

    def list_owner_grants(self, owner_id: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if self._try_init_pg():
            with self._conn() as conn:
                res = conn.execute(
                    """SELECT grant_id, client_id, client_name, twin_id, scopes, created_at, updated_at
                       FROM open_oauth_grants
                       WHERE owner_id = %s AND revoked = FALSE
                       ORDER BY updated_at DESC""",
                    (owner_id,),
                ).fetchall()
                rows = [dict(r) for r in res]
        else:
            with _LOCK:
                rows = [
                    dict(g)
                    for g in self._mem_grants.values()
                    if g["owner_id"] == owner_id and not g["revoked"]
                ]
                rows.sort(key=lambda x: str(x.get("updated_at") or ""), reverse=True)
        out = []
        for r in rows:
            ca = r.get("created_at")
            ua = r.get("updated_at")
            out.append({
                "grant_id": r["grant_id"],
                "client_id": r["client_id"],
                "client_name": r.get("client_name") or r["client_id"],
                "twin_id": r["twin_id"],
                "scopes": list(r.get("scopes") or []),
                "created_at": ca.isoformat() if isinstance(ca, datetime) else str(ca or ""),
                "updated_at": ua.isoformat() if isinstance(ua, datetime) else str(ua or ""),
            })
        return out

    def revoke_owner_grant(self, owner_id: str, grant_id: str) -> bool:
        if self._try_init_pg():
            with self._conn() as conn:
                res = conn.execute(
                    "UPDATE open_oauth_grants SET revoked = TRUE, updated_at = NOW() WHERE grant_id = %s AND owner_id = %s",
                    (grant_id, owner_id),
                )
                conn.commit()
                return (res.rowcount or 0) > 0
        with _LOCK:
            g = self._mem_grants.get(grant_id)
            if not g or g["owner_id"] != owner_id:
                return False
            g["revoked"] = True
            return True
