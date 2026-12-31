"""Connecting a source so the twin fetches from it itself, instead of being handed a file.

Each connector turns what the person pasted in on the connect screen -- a GitHub token, a mail
app password, a calendar's private iCal link -- into the same document the file readers make
(``scope, kind, title, meta, excerpt, state_text, features``), so everything after it (learning,
the sea, the preview desk) is unchanged.

No OAuth app is needed for any of them: each provider lets a person mint a read-only credential
in their own settings, and the connect screen walks them through where. That is slower for the
person than a "Sign in with Google" button and much faster to ship; an OAuth connector can
produce the same document later without anything downstream changing.

Credentials are held in this process only (``_held``). They are never written to the database
or a log: a restart forgets them and the screen asks to connect again. What is kept is the fact
of the connection -- the grant row -- and what was read through it, as contexts.
"""

from __future__ import annotations

import base64
import email
import hashlib
import hmac
import imaplib
import ipaddress
import json
import os
import re
import secrets
import socket
from datetime import date, datetime, timedelta, timezone
from email import policy
from typing import Any

import httpx

from . import readers
from .search import Unsafe, check_url
from .text import t

#: How much of everything fetched is kept as the excerpt the preview desk shows and the model
#: learns from. The same cap the file readers use.
EXCERPT_CHARS = readers.EXCERPT_CHARS
TIMEOUT = 20.0


class ConnectError(RuntimeError):
    """Something the person can fix: a wrong token, IMAP not turned on. Said to them as is."""


# ══════════════════════════════════════ held credentials ═════════════════════════════════

#: (twin_id, scope) -> {"config": what they pasted, "account": who it is, "synced_at": ...}
_held: dict[tuple[str, str], dict[str, Any]] = {}
_pool: Any = None


def init_store(pool: Any) -> None:
    """Attach Postgres ConnectionPool so connector credentials survive container restarts."""
    global _pool
    _pool = pool
    if _pool is not None:
        try:
            with _pool.connection() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS twin_connector_credentials (
                      twin_id      TEXT NOT NULL,
                      scope        TEXT NOT NULL,
                      account      TEXT NOT NULL DEFAULT '',
                      config_enc   TEXT NOT NULL,
                      synced_at    TIMESTAMPTZ,
                      items        INTEGER NOT NULL DEFAULT 0,
                      updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                      PRIMARY KEY (twin_id, scope)
                    )
                    """
                )
        except Exception:
            pass


def _cred_key() -> bytes:
    secret = (
        os.getenv("LOKA_CREDENTIALS_SECRET")
        or os.getenv("LOKA_TWIN_TOKEN")
        or os.getenv("LOKA_TWIN_DSN")
        or "loka-twin-local-dev-key"
    )
    return hashlib.sha256(f"loka-cred-v1:{secret}".encode("utf-8")).digest()


def _keystream(key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        out.extend(hashlib.sha256(key + nonce + counter.to_bytes(4, "big")).digest())
        counter += 1
    return bytes(out[:length])


def _encrypt_config(cfg: dict[str, Any]) -> str:
    plain = json.dumps(cfg, ensure_ascii=False).encode("utf-8")
    key = _cred_key()
    nonce = secrets.token_bytes(16)
    stream = _keystream(key, nonce, len(plain))
    ct = bytes(a ^ b for a, b in zip(plain, stream))
    mac = hmac.new(key, nonce + ct, hashlib.sha256).digest()
    return "v1:" + base64.urlsafe_b64encode(nonce + mac + ct).decode("ascii")


def _decrypt_config(token: str) -> dict[str, Any] | None:
    if not token or not token.startswith("v1:"):
        return None
    try:
        raw = base64.urlsafe_b64decode(token[3:].encode("ascii"))
        if len(raw) < 48:
            return None
        nonce, mac, ct = raw[:16], raw[16:48], raw[48:]
        key = _cred_key()
        expected = hmac.new(key, nonce + ct, hashlib.sha256).digest()
        if not hmac.compare_digest(mac, expected):
            return None
        stream = _keystream(key, nonce, len(ct))
        plain = bytes(a ^ b for a, b in zip(ct, stream))
        data = json.loads(plain.decode("utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def hold(twin_id: str, scope: str, config: dict[str, Any], account: str) -> None:
    entry = {"config": config, "account": account, "synced_at": None, "items": 0}
    _held[(twin_id, scope)] = entry
    if _pool is not None:
        try:
            enc = _encrypt_config(config)
            with _pool.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO twin_connector_credentials (twin_id, scope, account, config_enc, synced_at, items, updated_at)
                    VALUES (%s, %s, %s, %s, NULL, 0, NOW())
                    ON CONFLICT (twin_id, scope) DO UPDATE
                    SET account = EXCLUDED.account,
                        config_enc = EXCLUDED.config_enc,
                        updated_at = NOW()
                    """,
                    (twin_id, scope, account, enc),
                )
        except Exception:
            pass


def held(twin_id: str, scope: str) -> dict[str, Any] | None:
    cached = _held.get((twin_id, scope))
    if cached is not None:
        return cached
    if _pool is None:
        return None
    try:
        with _pool.connection() as conn:
            row = conn.execute(
                """
                SELECT account, config_enc, synced_at, items
                FROM twin_connector_credentials
                WHERE twin_id = %s AND scope = %s
                """,
                (twin_id, scope),
            ).fetchone()
        if not row:
            return None
        cfg = _decrypt_config(str(row["config_enc"]))
        if cfg is None:
            return None
        synced_at = row["synced_at"]
        if hasattr(synced_at, "astimezone"):
            synced_at = synced_at.astimezone(timezone.utc).isoformat()
        entry = {
            "config": cfg,
            "account": str(row["account"] or ""),
            "synced_at": synced_at,
            "items": int(row["items"] or 0),
        }
        _held[(twin_id, scope)] = entry
        return entry
    except Exception:
        return None


def drop(twin_id: str, scope: str) -> None:
    _held.pop((twin_id, scope), None)
    if _pool is not None:
        try:
            with _pool.connection() as conn:
                conn.execute(
                    "DELETE FROM twin_connector_credentials WHERE twin_id = %s AND scope = %s",
                    (twin_id, scope),
                )
        except Exception:
            pass


def list_connected_pairs() -> list[tuple[str, str]]:
    """Return all (twin_id, scope) pairs across both in-memory cache and Postgres."""
    pairs: set[tuple[str, str]] = set(_held.keys())
    if _pool is not None:
        try:
            with _pool.connection() as conn:
                rows = conn.execute(
                    "SELECT twin_id, scope FROM twin_connector_credentials"
                ).fetchall()
            for r in rows:
                tid = r["twin_id"] if isinstance(r, dict) else r[0]
                sc = r["scope"] if isinstance(r, dict) else r[1]
                if tid and sc:
                    pairs.add((str(tid), str(sc)))
        except Exception:
            pass
    return sorted(pairs)


def status(twin_id: str, scope: str) -> dict[str, Any] | None:
    """What the screen may show about a connection: never the credential itself."""
    h = held(twin_id, scope)
    if h is None:
        return None
    return {"account": h["account"], "synced_at": h["synced_at"], "items": h["items"],
            "method": h["config"].get("method")}


def mark_synced(twin_id: str, scope: str, items: int) -> None:
    h = held(twin_id, scope)
    now_iso = datetime.now(timezone.utc).isoformat()
    if h is not None:
        h["synced_at"] = now_iso
        h["items"] = items
    if _pool is not None:
        try:
            with _pool.connection() as conn:
                conn.execute(
                    """
                    UPDATE twin_connector_credentials
                    SET synced_at = NOW(), items = %s, updated_at = NOW()
                    WHERE twin_id = %s AND scope = %s
                    """,
                    (int(items), twin_id, scope),
                )
        except Exception:
            pass


# ══════════════════════════════════════════ GitHub ═══════════════════════════════════════

GITHUB = "https://api.github.com"
REPOS = 8
COMMITS = 5


def _gh(client: httpx.Client, path: str, **params: Any) -> Any:
    r = client.get(f"{GITHUB}{path}", params=params)
    if r.status_code == 401:
        raise ConnectError(t("connectors.gh_bad_token"))
    if r.status_code == 403:
        raise ConnectError(t("connectors.gh_forbidden"))
    r.raise_for_status()
    return r.json()


def github_check(token: str) -> str:
    """Who the token belongs to. Raises ConnectError if it does not work."""
    with _gh_client(token) as client:
        return str(_gh(client, "/user").get("login") or "")


def _gh_client(token: str) -> httpx.Client:
    return httpx.Client(timeout=TIMEOUT, headers={
        "Authorization": f"Bearer {token.strip()}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "loka-twin",
    })


def _refresh_github_access_token(refresh_token: str) -> tuple[str, str | None] | None:
    client_id = os.environ.get("LOKA_GITHUB_CLIENT_ID", "").strip()
    client_secret = os.environ.get("LOKA_GITHUB_CLIENT_SECRET", "").strip()
    if not (client_id and client_secret and refresh_token):
        return None
    try:
        with httpx.Client(timeout=TIMEOUT) as client:
            r = client.post(
                "https://github.com/login/oauth/access_token",
                headers={"Accept": "application/json"},
                data={
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "grant_type": "refresh_token",
                    "refresh_token": refresh_token,
                },
            )
            if r.status_code == 200:
                data = r.json() or {}
                new_tok = str(data.get("access_token") or "").strip()
                new_ref = str(data.get("refresh_token") or "").strip() or refresh_token
                if new_tok:
                    return new_tok, new_ref
    except Exception:
        return None
    return None


def github_fetch(
    token: str,
    refresh_token: str | None = None,
    *,
    on_refresh: Any = None,
) -> dict[str, Any]:
    """Their most recently pushed repositories: what each is, and what they did in it lately."""
    def _run(tok: str) -> dict[str, Any]:
        with _gh_client(tok) as client:
            login = str(_gh(client, "/user").get("login") or "")
            repos = _gh(client, "/user/repos", sort="pushed", per_page=REPOS,
                        affiliation="owner,collaborator,organization_member")
            blocks, langs, commits_seen = [], set(), 0
            for repo in repos[:REPOS]:
                full = repo["full_name"]
                lang = repo.get("language")
                if lang:
                    langs.add(lang)
                head = f"## {full}" + (f"（{lang}）" if lang else "")
                lines = [head]
                if repo.get("description"):
                    lines.append(repo["description"])
                pushed = (repo.get("pushed_at") or "")[:10]
                if pushed:
                    lines.append(t("connectors.gh_pushed", day=pushed))
                try:
                    mine = _gh(client, f"/repos/{full}/commits", author=login, per_page=COMMITS)
                except (ConnectError, httpx.HTTPError):
                    mine = []
                for c in mine[:COMMITS]:
                    msg = (c.get("commit", {}).get("message") or "").splitlines()[0][:120]
                    day = (c.get("commit", {}).get("author", {}).get("date") or "")[:10]
                    if msg:
                        lines.append(f"- {day} {msg}")
                        commits_seen += 1
                try:
                    r = client.get(f"{GITHUB}/repos/{full}/readme",
                                   headers={"Accept": "application/vnd.github.raw"})
                    if r.status_code == 200:
                        lines.append("README：" + re.sub(r"\s+", " ", r.text)[:400])
                except httpx.HTTPError:
                    pass
                blocks.append("\n".join(lines))
        excerpt = "\n\n".join(blocks)[:EXCERPT_CHARS]
        return {
            "scope": "git", "kind": "git",
            "title": f"GitHub · {login}",
            "meta": t("connectors.gh_meta", repos=len(repos), commits=commits_seen),
            "excerpt": excerpt,
            "state_text": t("connectors.gh_state", login=login, excerpt=excerpt[:2000]) if excerpt else "",
            "features": {"repos": len(repos), "commits": commits_seen,
                         "languages": sorted(langs)},
            "account": login,
        }

    try:
        return _run(token)
    except ConnectError:
        if refresh_token:
            refreshed = _refresh_github_access_token(refresh_token)
            if refreshed:
                new_tok, new_ref = refreshed
                if callable(on_refresh):
                    try:
                        on_refresh(new_tok, new_ref)
                    except Exception:
                        pass
                return _run(new_tok)
        raise


# ════════════════════════════════════════════ mail ═══════════════════════════════════════

#: Providers whose IMAP host the screen offers. A custom host is allowed but must be public.
IMAP_HOSTS = {
    "gmail": "imap.gmail.com",
    "qq": "imap.qq.com",
    "163": "imap.163.com",
    "126": "imap.126.com",
    "icloud": "imap.mail.me.com",
    "feishu": "imap.feishu.cn",
}
MAILS = 30


def _imap_host(provider: str, host: str | None) -> str:
    if provider in IMAP_HOSTS:
        return IMAP_HOSTS[provider]
    host = (host or "").strip()
    if not host or not re.fullmatch(r"[A-Za-z0-9.-]+", host):
        raise ConnectError(t("connectors.imap_bad_host"))
    try:
        infos = socket.getaddrinfo(host, 993, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise ConnectError(t("connectors.imap_no_host")) from exc
    for info in infos:
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise ConnectError(t("connectors.imap_private"))
    return host


def _imap_login(provider: str, host: str | None, user: str, password: str) -> imaplib.IMAP4_SSL:
    server = _imap_host(provider, host)
    try:
        box = imaplib.IMAP4_SSL(server, 993, timeout=TIMEOUT)
    except OSError as exc:
        raise ConnectError(t("connectors.imap_unreachable", server=server)) from exc
    try:
        box.login(user.strip(), password.replace(" ", ""))
    except imaplib.IMAP4.error as exc:
        raise ConnectError(t("connectors.imap_login")) from exc
    if provider == "163" or provider == "126":
        # NetEase refuses SELECT from a client that has not said who it is.
        try:
            imaplib.Commands["ID"] = ("AUTH", "SELECTED")
            box._simple_command("ID", '("name" "loka" "version" "1.0")')
        except Exception:
            pass
    return box


def mail_check(provider: str, host: str | None, user: str, password: str) -> str:
    box = _imap_login(provider, host, user, password)
    try:
        box.logout()
    except Exception:
        pass
    return user.strip()


def mail_fetch(provider: str, host: str | None, user: str, password: str) -> dict[str, Any]:
    """The most recent mail in the inbox, read-only, through the same filters as an export."""
    box = _imap_login(provider, host, user, password)
    try:
        ok, _ = box.select("INBOX", readonly=True)
        if ok != "OK":
            raise ConnectError(t("connectors.imap_no_inbox"))
        ok, data = box.search(None, "ALL")
        ids = (data[0] or b"").split()[-MAILS:] if ok == "OK" else []
        messages = []
        for mid in ids:
            ok, parts = box.fetch(mid, "(BODY.PEEK[])")
            if ok != "OK" or not parts or not isinstance(parts[0], tuple):
                continue
            messages.append(email.message_from_bytes(parts[0][1], policy=policy.default))
    finally:
        try:
            box.logout()
        except Exception:
            pass
    if not messages:
        raise ConnectError(t("connectors.imap_empty"))
    doc = readers._mail(messages, t("connectors.mail_name", user=user.strip()))
    doc["account"] = user.strip()
    return doc


# ══════════════════════════════════════════ calendar ═════════════════════════════════════

PAST_DAYS = 14
AHEAD_DAYS = 30


def _ics_url(url: str) -> str:
    url = url.strip()
    if url.startswith("webcal://"):
        url = "https://" + url[len("webcal://"):]
    try:
        check_url(url)
    except Unsafe as exc:
        raise ConnectError(t("connectors.ics_bad_url")) from exc
    return url


def _unfold(text: str) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        if line[:1] in (" ", "\t") and out:
            out[-1] += line[1:]
        else:
            out.append(line)
    return out


def _when(value: str) -> datetime | None:
    value = value.strip()
    for fmt in ("%Y%m%dT%H%M%SZ", "%Y%m%dT%H%M%S", "%Y%m%d"):
        try:
            moment = datetime.strptime(value, fmt)
        except ValueError:
            continue
        return moment.replace(tzinfo=timezone.utc) if fmt.endswith("Z") else moment
    return None


def _events(text: str) -> list[dict[str, Any]]:
    events, cur = [], None
    for line in _unfold(text):
        if line == "BEGIN:VEVENT":
            cur = {}
        elif line == "END:VEVENT" and cur is not None:
            events.append(cur)
            cur = None
        elif cur is not None and ":" in line:
            key, value = line.split(":", 1)
            name = key.split(";", 1)[0].upper()
            if name in ("SUMMARY", "LOCATION", "DTSTART", "RRULE"):
                cur[name] = value.replace("\\,", ",").replace("\\n", " ").strip()
    return events


def calendar_fetch(url: str) -> dict[str, Any]:
    """Two weeks back and a month ahead: what they did and what they have coming."""
    url = _ics_url(url)
    try:
        r = httpx.get(url, timeout=TIMEOUT, follow_redirects=False,
                      headers={"User-Agent": "loka-twin"})
    except httpx.HTTPError as exc:
        raise ConnectError(t("connectors.ics_unreachable")) from exc
    if r.status_code != 200 or "BEGIN:VCALENDAR" not in r.text:
        raise ConnectError(t("connectors.ics_not_calendar"))
    today = date.today()
    lo, hi = today - timedelta(days=PAST_DAYS), today + timedelta(days=AHEAD_DAYS)
    rows, recurring = [], []
    for ev in _events(r.text):
        when = _when(ev.get("DTSTART", ""))
        title = ev.get("SUMMARY") or t("connectors.ics_untitled")
        if ev.get("RRULE"):
            recurring.append(title)
            continue
        if when is None or not (lo <= when.date() <= hi):
            continue
        rows.append((when, title, ev.get("LOCATION") or ""))
    rows.sort(key=lambda x: x[0].replace(tzinfo=None))
    past = [x for x in rows if x[0].date() < today]
    ahead = [x for x in rows if x[0].date() >= today]

    def fmt(x: tuple[datetime, str, str]) -> str:
        stamp = x[0].strftime("%m-%d %H:%M") if (x[0].hour or x[0].minute) \
            else x[0].strftime("%m-%d")
        return f"- {stamp} {x[1]}" + (f"（{x[2]}）" if x[2] else "")

    parts = []
    if ahead:
        parts.append(t("connectors.ics_ahead") + "\n" + "\n".join(fmt(x) for x in ahead[:40]))
    if past:
        parts.append(t("connectors.ics_past") + "\n" + "\n".join(fmt(x) for x in past[-30:]))
    if recurring:
        parts.append(t("connectors.ics_recurring") + "、".join(dict.fromkeys(recurring[:15])))
    excerpt = "\n\n".join(parts)[:EXCERPT_CHARS]
    if not excerpt:
        raise ConnectError(t("connectors.ics_empty"))
    return {
        "scope": "calendar", "kind": "calendar",
        "title": t("connectors.ics_title"),
        "meta": t("connectors.ics_meta", ahead=len(ahead), past=len(past)),
        "excerpt": excerpt,
        "state_text": t("connectors.ics_state", excerpt=excerpt[:2000]),
        "features": {"ahead": len(ahead), "past": len(past), "recurring": len(recurring)},
        "account": "iCal",
    }


# ═══════════════════════════════════════ folder / files ══════════════════════════════════

UPLOAD_KINDS = (".md", ".markdown", ".txt", ".json", ".eml", ".mbox")
MAX_FILES = 40


def files_doc(scope: str, name: str, files: list[dict[str, str]]) -> dict[str, Any]:
    """Files the browser read from a folder (or one exported file) they picked.

    A single export -- a Telegram result.json, a chat .txt, an .eml or .mbox -- goes through the
    file readers exactly as if it had been pasted as a path. Several notes become one document,
    each under its own path.
    """
    files = [f for f in files if str(f.get("name", "")).lower().endswith(UPLOAD_KINDS)
             and str(f.get("text", "")).strip()][:MAX_FILES]
    if not files:
        raise ConnectError(t("connectors.files_none"))
    if len(files) == 1 and files[0]["name"].lower().endswith((".json", ".eml", ".mbox", ".txt")):
        import os
        import tempfile

        suffix = os.path.splitext(files[0]["name"])[1]
        with tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False,
                                         encoding="utf-8") as fh:
            fh.write(files[0]["text"])
            path = fh.name
        try:
            doc = readers.read(path)
        finally:
            os.unlink(path)
        doc["title"] = files[0]["name"]
        if scope in ("docs", "work_dir") and doc["kind"] == "docs":
            doc["scope"] = scope
        return doc
    body = "\n\n".join(f"## {f['name']}\n{f['text'].strip()}" for f in files)
    doc = readers._doc(body, name)
    doc["scope"] = scope
    doc["title"] = name
    doc["meta"] = t("connectors.files_meta", count=len(files))
    doc["features"] = {**doc.get("features", {}), "files": len(files)}
    return doc


# ══════════════════════════════════════════ Notion ═══════════════════════════════════════

NOTION_API = "https://api.notion.com/v1"
NOTION_VERSION = "2022-06-28"


def _notion_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Notion-Version": NOTION_VERSION,
        "Content-Type": "application/json",
    }


def _notion_title(item: dict[str, Any]) -> str:
    # Database title
    if isinstance(item.get("title"), list):
        txt = "".join(str(x.get("plain_text") or "") for x in item["title"]).strip()
        if txt:
            return txt
    # Page properties title
    props = item.get("properties")
    if isinstance(props, dict):
        for prop in props.values():
            if isinstance(prop, dict) and prop.get("type") == "title":
                txt = "".join(str(x.get("plain_text") or "") for x in prop.get("title") or []).strip()
                if txt:
                    return txt
    return "Untitled"


def notion_check(token: str) -> str:
    """Verify a Notion Internal Integration Token (read-only) and return its workspace/bot label."""
    try:
        with httpx.Client(timeout=TIMEOUT, headers=_notion_headers(token)) as client:
            r = client.get(f"{NOTION_API}/users/me")
    except httpx.HTTPError as exc:
        raise ConnectError("Cannot reach Notion API. Please check your network and try again.") from exc
    if r.status_code == 401:
        raise ConnectError("Invalid Notion integration token. Please check and paste a valid secret.")
    if r.status_code >= 400:
        raise ConnectError(f"Notion rejected the request (HTTP {r.status_code}).")
    data = r.json() if r.content else {}
    bot = data.get("bot") if isinstance(data.get("bot"), dict) else {}
    ws = bot.get("workspace_name") or data.get("name") or "Workspace"
    return str(ws)


def notion_fetch(token: str) -> dict[str, Any]:
    """Read recently updated pages/databases shared with the Notion integration."""
    account = notion_check(token)
    try:
        with httpx.Client(timeout=TIMEOUT, headers=_notion_headers(token)) as client:
            r = client.post(
                f"{NOTION_API}/search",
                json={"page_size": 25, "sort": {"direction": "descending", "timestamp": "last_edited_time"}},
            )
            if r.status_code >= 400:
                raise ConnectError(f"Notion search failed (HTTP {r.status_code}).")
            results = (r.json() or {}).get("results") or []
            lines: list[str] = []
            for item in results[:20]:
                if not isinstance(item, dict):
                    continue
                title = _notion_title(item)
                edited = str(item.get("last_edited_time") or "")[:10]
                kind = str(item.get("object") or "page")
                snippet = ""
                if kind == "page" and len(lines) < 6 and item.get("id"):
                    br = client.get(f"{NOTION_API}/blocks/{item['id']}/children", params={"page_size": 6})
                    if br.status_code == 200:
                        blocks = (br.json() or {}).get("results") or []
                        texts: list[str] = []
                        for blk in blocks:
                            btype = blk.get("type")
                            body = blk.get(btype) if isinstance(btype, str) else None
                            rich = body.get("rich_text") if isinstance(body, dict) else None
                            if isinstance(rich, list):
                                s = "".join(str(x.get("plain_text") or "") for x in rich).strip()
                                if s:
                                    texts.append(s)
                        if texts:
                            snippet = " — " + " ".join(texts)[:220]
                lines.append(f"- [{edited}] {title}{snippet}")
    except ConnectError:
        raise
    except httpx.HTTPError as exc:
        raise ConnectError("Cannot fetch pages from Notion API.") from exc

    if not lines:
        raise ConnectError("No shared pages found. Share at least one Notion page with your integration first.")
    excerpt = "\n".join(lines)[:EXCERPT_CHARS]
    return {
        "scope": "notion",
        "kind": "notion",
        "title": f"Notion · {account}",
        "meta": f"{len(lines)} recent pages",
        "excerpt": excerpt,
        "state_text": f"Recent Notion workspace pages and notes:\n{excerpt[:2000]}",
        "features": {"pages": len(lines)},
        "account": f"Notion · {account}",
    }


# ══════════════════════════════════════════ Slack ════════════════════════════════════════

SLACK_API = "https://slack.com/api"


def slack_check(token: str) -> str:
    """Verify a read-only Slack Bot/User OAuth token via auth.test."""
    try:
        with httpx.Client(timeout=TIMEOUT, headers={"Authorization": f"Bearer {token}"}) as client:
            r = client.post(f"{SLACK_API}/auth.test")
    except httpx.HTTPError as exc:
        raise ConnectError("Cannot reach Slack API. Please check your network and try again.") from exc
    data = r.json() if r.content else {}
    if r.status_code >= 400 or not data.get("ok"):
        raise ConnectError(f"Slack token check failed: {data.get('error') or f'HTTP {r.status_code}'}")
    team = data.get("team") or "Workspace"
    user = data.get("user") or ""
    return f"{team} ({user})" if user else str(team)


def slack_fetch(token: str) -> dict[str, Any]:
    """Read recent messages from Slack channels & DMs that the authorized user/bot is a member of."""
    account = slack_check(token)
    headers = {"Authorization": f"Bearer {token}"}
    lines: list[str] = []
    chan_count = 0
    msg_count = 0
    try:
        with httpx.Client(timeout=TIMEOUT, headers=headers) as client:
            # Prefer users.conversations so User Tokens (xoxp-) return channels & DMs the user is actually in
            cr = client.get(
                f"{SLACK_API}/users.conversations",
                params={"limit": 20, "exclude_archived": "true", "types": "public_channel,private_channel,im"},
            )
            cdata = cr.json() if cr.content else {}
            if not cdata.get("ok"):
                cr = client.get(
                    f"{SLACK_API}/conversations.list",
                    params={"limit": 20, "exclude_archived": "true", "types": "public_channel,private_channel,im"},
                )
                cdata = cr.json() if cr.content else {}
            if not cdata.get("ok"):
                raise ConnectError(f"Slack channel list failed: {cdata.get('error') or 'missing channels:read scope'}")
            raw_channels = [c for c in (cdata.get("channels") or []) if isinstance(c, dict)]
            # Put channels the user is a member of (or DMs) first
            channels = sorted(raw_channels, key=lambda c: (0 if (c.get("is_member") or c.get("is_im")) else 1))[:12]
            for ch in channels:
                cid = ch.get("id")
                cname = ch.get("name") or ("DM" if ch.get("is_im") else cid)
                if not cid:
                    continue
                hr = client.get(f"{SLACK_API}/conversations.history", params={"channel": cid, "limit": 10})
                hdata = hr.json() if hr.content else {}
                if not hdata.get("ok"):
                    continue
                msgs = [m for m in (hdata.get("messages") or [])
                        if isinstance(m, dict) and not m.get("subtype") and str(m.get("text") or "").strip()]
                if not msgs:
                    continue
                chan_count += 1
                lines.append(f"## #{cname}")
                for m in msgs[:8]:
                    msg_count += 1
                    lines.append(f"- {str(m['text']).strip()[:320]}")
    except ConnectError:
        raise
    except httpx.HTTPError as exc:
        raise ConnectError("Cannot fetch channel history from Slack API.") from exc

    excerpt = "\n".join(lines)[:EXCERPT_CHARS]
    return {
        "scope": "slack",
        "kind": "slack",
        "title": f"Slack · {account}",
        "meta": f"{chan_count} channels · {msg_count} messages",
        "excerpt": excerpt,
        "state_text": f"Recent Slack workspace discussions:\n{excerpt[:2000]}" if excerpt else "",
        "features": {"channels": chan_count, "messages": msg_count},
        "account": f"Slack · {account}",
    }


# ══════════════════════════════════════ Google Drive ═════════════════════════════════════

GDRIVE_API = "https://www.googleapis.com/drive/v3"


def gdrive_check(token: str) -> str:
    """Verify a read-only Google Drive OAuth access token."""
    try:
        with httpx.Client(timeout=TIMEOUT, headers={"Authorization": f"Bearer {token}"}) as client:
            r = client.get(f"{GDRIVE_API}/about", params={"fields": "user(displayName,emailAddress)"})
    except httpx.HTTPError as exc:
        raise ConnectError("Cannot reach Google Drive API. Please check your network and try again.") from exc
    if r.status_code == 401:
        raise ConnectError("Invalid or expired Google Drive access token.")
    if r.status_code >= 400:
        raise ConnectError(f"Google Drive rejected the request (HTTP {r.status_code}).")
    user = ((r.json() or {}).get("user") or {}) if r.content else {}
    return str(user.get("emailAddress") or user.get("displayName") or "Drive")


def gdrive_fetch(
    token: str,
    refresh_token: str | None = None,
    *,
    query: str = "",
    max_chars: int = 10000,
    on_refresh: Any = None,
) -> dict[str, Any]:
    """Read recently modified documents from Google Drive, with automatic Google OAuth token refresh on 401."""
    tok = token
    try:
        account = gdrive_check(tok)
    except ConnectError as exc:
        if "expired" in str(exc).lower() and refresh_token:
            new_tok = _refresh_google_access_token(refresh_token)
            if new_tok:
                tok = new_tok
                if callable(on_refresh):
                    try:
                        on_refresh(new_tok)
                    except Exception:
                        pass
                account = gdrive_check(tok)
            else:
                raise
        else:
            raise
    headers = {"Authorization": f"Bearer {tok}"}
    lines: list[str] = []
    clean_q = (query or "").strip()
    drive_q = "trashed = false and mimeType != 'application/vnd.google-apps.folder'"
    if clean_q:
        safe_q = clean_q.replace("\\", "\\\\").replace("'", "\\'")
        drive_q += f" and (name contains '{safe_q}' or fullText contains '{safe_q}')"
    try:
        with httpx.Client(timeout=TIMEOUT, headers=headers) as client:
            r = client.get(
                f"{GDRIVE_API}/files",
                params={
                    "pageSize": 10 if clean_q else 25,
                    "orderBy": "modifiedTime desc",
                    "q": drive_q,
                    "fields": "files(id,name,mimeType,modifiedTime,description,webViewLink)",
                },
            )
            if r.status_code >= 400:
                raise ConnectError(f"Google Drive file listing failed (HTTP {r.status_code}).")
            files = [f for f in ((r.json() or {}).get("files") or []) if isinstance(f, dict)]
            # Fallback to recent list if query returned nothing
            if not files and clean_q:
                r = client.get(
                    f"{GDRIVE_API}/files",
                    params={
                        "pageSize": 25,
                        "orderBy": "modifiedTime desc",
                        "q": "trashed = false and mimeType != 'application/vnd.google-apps.folder'",
                        "fields": "files(id,name,mimeType,modifiedTime,description,webViewLink)",
                    },
                )
                if r.status_code == 200:
                    files = [f for f in ((r.json() or {}).get("files") or []) if isinstance(f, dict)]

            full_export_budget = 3 if clean_q else 5
            per_doc_chars = 4500 if clean_q else 800
            exported = 0
            for f in files[:20]:
                name = str(f.get("name") or "Untitled")
                mod = str(f.get("modifiedTime") or "")[:10]
                mime = str(f.get("mimeType") or "")
                link = str(f.get("webViewLink") or "")
                body_text = ""
                if exported < full_export_budget and f.get("id"):
                    if mime == "application/vnd.google-apps.document":
                        er = client.get(f"{GDRIVE_API}/files/{f['id']}/export", params={"mimeType": "text/plain"})
                        if er.status_code == 200 and er.text.strip():
                            body_text = er.text.strip()[:per_doc_chars]
                            exported += 1
                    elif mime == "application/vnd.google-apps.spreadsheet":
                        er = client.get(f"{GDRIVE_API}/files/{f['id']}/export", params={"mimeType": "text/csv"})
                        if er.status_code == 200 and er.text.strip():
                            body_text = er.text.strip()[:per_doc_chars]
                            exported += 1
                    elif mime.startswith("text/") or mime == "application/json":
                        er = client.get(f"{GDRIVE_API}/files/{f['id']}", params={"alt": "media"})
                        if er.status_code == 200 and er.text.strip():
                            body_text = er.text.strip()[:per_doc_chars]
                            exported += 1
                header = f"## [{mod}] {name}" + (f" ({link})" if link else "")
                if body_text:
                    lines.append(f"{header}\n{body_text}")
                else:
                    desc = str(f.get("description") or "").strip()
                    lines.append(header + (f" — {desc[:180]}" if desc else ""))
    except ConnectError:
        raise
    except httpx.HTTPError as exc:
        raise ConnectError("Cannot fetch files from Google Drive API.") from exc

    excerpt = "\n\n".join(lines)[:max(EXCERPT_CHARS, max_chars)]
    return {
        "scope": "gdrive",
        "kind": "gdrive",
        "title": f"Google Drive · {account}",
        "meta": f"{len(lines)} files",
        "excerpt": excerpt,
        "state_text": f"Recent Google Drive documents:\n{excerpt[:2500]}" if excerpt else "",
        "features": {"files": len(lines)},
        "account": f"Google Drive · {account}",
    }


# ════════════════════════════════════ Google Calendar OAuth ═══════════════════════════════

GCAL_API = "https://www.googleapis.com/calendar/v3"


def _refresh_google_access_token(refresh_token: str) -> str | None:
    client_id = os.environ.get("LOKA_GOOGLE_CLIENT_ID", "").strip()
    client_secret = os.environ.get("LOKA_GOOGLE_CLIENT_SECRET", "").strip()
    if not (client_id and client_secret and refresh_token):
        return None
    try:
        with httpx.Client(timeout=TIMEOUT) as client:
            r = client.post(
                "https://oauth2.googleapis.com/token",
                data={
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "refresh_token": refresh_token,
                    "grant_type": "refresh_token",
                },
            )
            if r.status_code == 200:
                return str((r.json() or {}).get("access_token") or "") or None
    except Exception:
        return None
    return None


def gcal_events(
    access_token: str,
    refresh_token: str | None = None,
    *,
    time_min: datetime,
    time_max: datetime,
    on_refresh: Any = None,
) -> list[dict[str, Any]]:
    """The raw events between two moments, in order. A renewed token goes to ``on_refresh``."""
    params = {
        "timeMin": time_min.isoformat(),
        "timeMax": time_max.isoformat(),
        "singleEvents": "true",
        "orderBy": "startTime",
        "maxResults": 30,
    }
    tok = access_token
    try:
        with httpx.Client(timeout=TIMEOUT) as client:
            r = client.get(
                f"{GCAL_API}/calendars/primary/events",
                headers={"Authorization": f"Bearer {tok}"},
                params=params,
            )
            if r.status_code == 401 and refresh_token:
                new_tok = _refresh_google_access_token(refresh_token)
                if new_tok:
                    tok = new_tok
                    if callable(on_refresh):
                        try:
                            on_refresh(new_tok)
                        except Exception:
                            pass
                    r = client.get(
                        f"{GCAL_API}/calendars/primary/events",
                        headers={"Authorization": f"Bearer {tok}"},
                        params=params,
                    )
            if r.status_code == 401:
                raise ConnectError("Google Calendar token expired. Please reconnect Google Calendar.")
            if r.status_code >= 400:
                raise ConnectError(f"Google Calendar rejected the request (HTTP {r.status_code}).")
            return [e for e in ((r.json() or {}).get("items") or []) if isinstance(e, dict)]
    except ConnectError:
        raise
    except httpx.HTTPError as exc:
        raise ConnectError("Cannot fetch events from Google Calendar API.") from exc


def gcal_fetch(
    access_token: str,
    refresh_token: str | None = None,
    *,
    account: str = "Google Calendar",
    on_refresh: Any = None,
) -> dict[str, Any]:
    """Read upcoming and recent events from Google Calendar API v3 (OAuth read-only)."""
    now = datetime.now(timezone.utc)
    items = gcal_events(access_token, refresh_token, time_min=now - timedelta(days=3),
                        time_max=now + timedelta(days=14), on_refresh=on_refresh)

    lines: list[str] = []
    for ev in items[:25]:
        summary = str(ev.get("summary") or "Untitled event").strip()
        start_obj = ev.get("start") or {}
        when = str(start_obj.get("dateTime") or start_obj.get("date") or "")[:16].replace("T", " ")
        loc = str(ev.get("location") or "").strip()
        lines.append(f"- [{when}] {summary}" + (f" ({loc})" if loc else ""))

    excerpt = "\n".join(lines)[:EXCERPT_CHARS] if lines else "No upcoming events in the next 14 days."
    return {
        "scope": "calendar",
        "kind": "calendar",
        "title": f"Google Calendar · {account}",
        "meta": f"{len(lines)} events",
        "excerpt": excerpt,
        "state_text": f"Upcoming and recent Google Calendar events:\n{excerpt[:2000]}",
        "features": {"events": len(lines)},
        "account": account,
    }
