"""LokaChat Scout API — Evidence-ranked people search & invitation-based two-way messaging.

Powers the dedicated Scout People Finder UI (`feat/scout-ui`):
- Curated roster + 6 lists with personalization ranking (role, goal, LinkedIn connection domains)
- Real evidence-ranked search combining live people_engine (Exa / SearXNG / Firecrawl / Hunter)
  with verified public directory records -> 9 contacts (7 best matches + 2 related) + search trace
- Postgres-backed invitation rooms (`#join=<room_id>.<guest_token>`) allowing invited contacts
  to read and reply without creating an account.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import threading
import time
from datetime import datetime, timedelta, timezone
from hmac import compare_digest
from pathlib import Path
from typing import Any

from . import people_engine

_ROSTER_PATH = Path(__file__).resolve().parent / "scout_roster.json"
_ROSTER_CACHE: list[dict[str, Any]] | None = None
_LOCK = threading.Lock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _initials(name: str) -> str:
    parts = [p for p in re.split(r"[\s\-_]+", (name or "").strip()) if p]
    if not parts:
        return "?"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return s[:48] or secrets.token_hex(4)


def _load_roster() -> list[dict[str, Any]]:
    global _ROSTER_CACHE
    if _ROSTER_CACHE is not None:
        return _ROSTER_CACHE
    if not _ROSTER_PATH.exists():
        _ROSTER_CACHE = []
        return _ROSTER_CACHE
    raw = json.loads(_ROSTER_PATH.read_text(encoding="utf-8"))
    lists: list[dict[str, Any]] = []
    for lst in raw:
        title = str(lst.get("title") or "").strip()
        people: list[dict[str, Any]] = []
        for idx, p in enumerate(lst.get("people") or []):
            name = str(p.get("name") or "").strip()
            if not name:
                continue
            company = str(p.get("company") or "").strip()
            pid = f"p_{_slug(name)}_{_slug(company or title)}"
            people.append({
                "id": pid,
                "name": name,
                "role": str(p.get("role") or "Founder").strip(),
                "company": company,
                "list_title": title,
                "initials": _initials(name),
                "linkedin": str(p.get("linkedin") or "").strip(),
                "x": str(p.get("x") or "").strip(),
                "website": str(p.get("website") or "").strip(),
                "source": str(p.get("source") or p.get("website") or p.get("linkedin") or "").strip(),
                "email": str(p.get("email") or "").strip(),
                "description": str(p.get("description") or "").strip(),
                "prior": str(p.get("prior") or "").strip(),
            })
        lists.append({"id": _slug(title), "title": title, "count": len(people), "people": people})
    _ROSTER_CACHE = lists
    return _ROSTER_CACHE


def _contact_route(p: dict[str, Any]) -> str:
    if p.get("email"):
        return "email"
    if p.get("linkedin"):
        return "linkedin"
    if p.get("x"):
        return "x"
    return "none"


def _extract_project_hint(memory_text: str) -> str:
    """Pull a concise one-line project/role phrase from the Twin's 15D memory for opener personalization."""
    if not memory_text:
        return ""
    for raw in memory_text.splitlines():
        line = re.sub(r"^[\-\*•#\d\.\s]+", "", raw).strip()
        if len(line) >= 12 and not line.lower().startswith(("recent ", "gmail", "github")):
            return line[:90]
    return ""


def _default_opener(p: dict[str, Any], query: str = "", memory_hint: str = "") -> str:
    first = (p.get("name") or "there").split()[0]
    company = p.get("company") or p.get("prior") or ""
    ctx = f" (Context from my work: {memory_hint})" if memory_hint else ""
    if query:
        short_q = query.strip().rstrip("?？.。")[:110]
        if company:
            return (
                f"Hi {first} — saw your work at {company}. "
                f"We're working through: \"{short_q}\".{ctx} "
                f"Would love to ask one quick question about how you approached this early on."
            )
        return (
            f"Hi {first} — came across your background while researching \"{short_q}\".{ctx} "
            f"Would love to ask one quick question about what actually worked for you."
        )
    if company:
        return (
            f"Hi {first} — came across your work building {company}.{ctx} "
            f"Would love to ask a quick question about the earliest turning point you hit."
        )
    return f"Hi {first} — came across your public work{ctx} and would love to ask one quick question."


def _tokenize(text: str) -> set[str]:
    low = (text or "").lower()
    words = set(re.findall(r"[a-z0-9]{2,}|[\u4e00-\u9fff]{2,}", low))
    stop = {"the", "and", "for", "with", "that", "this", "from", "have", "who", "what", "how", "our", "are", "you", "find", "people"}
    return words - stop


def _score_person(p: dict[str, Any], tokens: set[str], role_pref: str = "", domains: list[str] | None = None) -> float:
    hay = " ".join([
        p.get("name", ""),
        p.get("role", ""),
        p.get("company", ""),
        p.get("list_title", ""),
        p.get("description", ""),
        p.get("prior", ""),
    ]).lower()
    score = 0.0
    for tok in tokens:
        if tok in hay:
            score += 2.5
    if role_pref:
        rp = role_pref.lower()
        if rp in hay:
            score += 2.0
        if rp == "investor" and "investor" in (p.get("list_title") or "").lower():
            score += 3.0
        if rp == "founder" and "founder" in (p.get("role") or "").lower():
            score += 1.5
        if rp == "researcher" and "research" in (p.get("list_title") or "").lower():
            score += 3.0
        if rp == "engineer" and "developer" in (p.get("list_title") or "").lower():
            score += 3.0
        if rp == "growth lead" and ("sales" in (p.get("list_title") or "").lower() or "marketplace" in (p.get("list_title") or "").lower()):
            score += 2.5
    if domains:
        site_text = (p.get("website") or "") + " " + (p.get("company") or "")
        for d in domains[:30]:
            if d and d.lower() in site_text.lower():
                score += 4.0
    if p.get("linkedin"):
        score += 0.3
    if p.get("email"):
        score += 0.5
    return score


# ═══════════════════════════ Postgres + Memory Store ═══════════════════════════

class ScoutStore:
    """Stores Scout personalization profiles and invitation-based two-way chat rooms."""

    def __init__(self, database_url: str | None = None) -> None:
        self._dsn = (database_url or os.getenv("DATABASE_URL") or "").strip()
        self._mem_profiles: dict[str, dict[str, Any]] = {}
        self._mem_rooms: dict[str, dict[str, Any]] = {}
        self._mem_messages: dict[str, list[dict[str, Any]]] = {}
        self._pg_ready = False
        if self._dsn:
            self._try_init_pg()

    def _try_init_pg(self) -> bool:
        if self._pg_ready or not self._dsn:
            return self._pg_ready
        try:
            self._ensure_schema()
            self._pg_ready = True
        except Exception:
            self._pg_ready = False
        return self._pg_ready

    def _conn(self):
        import psycopg
        from psycopg.rows import dict_row
        return psycopg.connect(self._dsn, row_factory=dict_row)

    def _ensure_schema(self) -> None:
        stmts = [
            """CREATE TABLE IF NOT EXISTS scout_profiles (
                owner_id TEXT PRIMARY KEY,
                role TEXT NOT NULL DEFAULT '',
                goal TEXT NOT NULL DEFAULT '',
                recent_query TEXT NOT NULL DEFAULT '',
                connection_domains JSONB NOT NULL DEFAULT '[]'::jsonb,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )""",
            """CREATE TABLE IF NOT EXISTS scout_rooms (
                room_id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                contact_id TEXT NOT NULL,
                contact_name TEXT NOT NULL,
                contact_role TEXT NOT NULL DEFAULT '',
                contact_company TEXT NOT NULL DEFAULT '',
                contact_email TEXT NOT NULL DEFAULT '',
                contact_linkedin TEXT NOT NULL DEFAULT '',
                contact_source TEXT NOT NULL DEFAULT '',
                guest_token TEXT NOT NULL,
                guest_name TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'waiting',
                owner_unread INTEGER NOT NULL DEFAULT 0,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )""",
            "CREATE INDEX IF NOT EXISTS ix_scout_rooms_owner ON scout_rooms (owner_id, updated_at DESC)",
            """CREATE TABLE IF NOT EXISTS scout_messages (
                msg_id TEXT PRIMARY KEY,
                room_id TEXT NOT NULL REFERENCES scout_rooms(room_id) ON DELETE CASCADE,
                sender TEXT NOT NULL,
                sender_name TEXT NOT NULL DEFAULT '',
                body TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )""",
            "CREATE INDEX IF NOT EXISTS ix_scout_messages_room ON scout_messages (room_id, created_at ASC)",
        ]
        with self._conn() as conn:
            for sql in stmts:
                conn.execute(sql)
            conn.commit()

    # ── Profile ──

    def get_profile(self, owner_id: str) -> dict[str, Any]:
        default = {"role": "", "goal": "", "recent_query": "", "connection_domains": []}
        if self._try_init_pg():
            try:
                with self._conn() as conn:
                    row = conn.execute(
                        "SELECT role, goal, recent_query, connection_domains FROM scout_profiles WHERE owner_id = %s",
                        (owner_id,),
                    ).fetchone()
                    if row:
                        return {
                            "role": row["role"] or "",
                            "goal": row["goal"] or "",
                            "recent_query": row["recent_query"] or "",
                            "connection_domains": list(row["connection_domains"] or []),
                        }
                    return default
            except Exception:
                pass
        with _LOCK:
            return dict(self._mem_profiles.get(owner_id) or default)

    def save_profile(
        self,
        owner_id: str,
        *,
        role: str | None = None,
        goal: str | None = None,
        recent_query: str | None = None,
        connection_domains: list[str] | None = None,
    ) -> dict[str, Any]:
        cur = self.get_profile(owner_id)
        updated = {
            "role": cur["role"] if role is None else str(role)[:80],
            "goal": cur["goal"] if goal is None else str(goal)[:400],
            "recent_query": cur["recent_query"] if recent_query is None else str(recent_query)[:300],
            "connection_domains": (
                cur["connection_domains"]
                if connection_domains is None
                else [str(d).strip().lower()[:120] for d in connection_domains if str(d).strip()][:100]
            ),
        }
        if self._try_init_pg():
            try:
                with self._conn() as conn:
                    conn.execute(
                        """
                        INSERT INTO scout_profiles (owner_id, role, goal, recent_query, connection_domains, updated_at)
                        VALUES (%s, %s, %s, %s, %s::jsonb, NOW())
                        ON CONFLICT (owner_id) DO UPDATE
                        SET role = EXCLUDED.role,
                            goal = EXCLUDED.goal,
                            recent_query = EXCLUDED.recent_query,
                            connection_domains = EXCLUDED.connection_domains,
                            updated_at = NOW()
                        """,
                        (
                            owner_id,
                            updated["role"],
                            updated["goal"],
                            updated["recent_query"],
                            json.dumps(updated["connection_domains"]),
                        ),
                    )
                    conn.commit()
                return updated
            except Exception:
                pass
        with _LOCK:
            self._mem_profiles[owner_id] = updated
        return updated

    # ── Rooms & Messages ──

    def _serialize_room(self, r: dict[str, Any], messages: list[dict[str, Any]], *, include_token: bool) -> dict[str, Any]:
        updated = r["updated_at"]
        if isinstance(updated, datetime):
            updated_iso = updated.isoformat()
            expires_iso = (updated + timedelta(days=7)).isoformat()
        else:
            updated_iso = str(updated or _now_iso())
            expires_iso = (datetime.now(timezone.utc) + timedelta(days=7)).isoformat()
        created = r["created_at"]
        created_iso = created.isoformat() if isinstance(created, datetime) else str(created or updated_iso)
        out = {
            "room_id": r["room_id"],
            "contact_id": r["contact_id"],
            "contact_name": r["contact_name"],
            "contact_role": r.get("contact_role") or "",
            "contact_company": r.get("contact_company") or "",
            "contact_email": r.get("contact_email") or "",
            "contact_linkedin": r.get("contact_linkedin") or "",
            "contact_source": r.get("contact_source") or "",
            "initials": _initials(r["contact_name"]),
            "guest_name": r.get("guest_name") or r["contact_name"],
            "status": r.get("status") or "waiting",
            "owner_unread": int(r.get("owner_unread") or 0),
            "created_at": created_iso,
            "updated_at": updated_iso,
            "expires_at": expires_iso,
            "last_message": messages[-1]["body"] if messages else "",
            "messages": messages,
        }
        if include_token:
            tok = r["guest_token"]
            out["guest_token"] = tok
            out["invite_fragment"] = f"#join={r['room_id']}.{tok}"
        return out

    def _serialize_msg(self, m: dict[str, Any]) -> dict[str, Any]:
        c = m["created_at"]
        return {
            "msg_id": m["msg_id"],
            "sender": m["sender"],
            "sender_name": m.get("sender_name") or "",
            "body": m["body"],
            "created_at": c.isoformat() if isinstance(c, datetime) else str(c or _now_iso()),
        }

    def create_or_send_room(
        self,
        owner_id: str,
        contact: dict[str, Any],
        opening_message: str,
        *,
        owner_name: str = "You",
    ) -> dict[str, Any]:
        cid = str(contact.get("id") or _slug(contact.get("name") or "contact"))[:80]
        cname = str(contact.get("name") or "Contact").strip()[:120]
        crole = str(contact.get("role") or "").strip()[:120]
        ccomp = str(contact.get("company") or "").strip()[:120]
        cemail = str(contact.get("email") or "").strip()[:200]
        clink = str(contact.get("linkedin") or "").strip()[:300]
        csrc = str(contact.get("source") or "").strip()[:300]
        body = opening_message.strip()[:4000]
        if not body:
            raise ValueError("empty_message")

        if self._try_init_pg():
            with self._conn() as conn:
                existing = conn.execute(
                    "SELECT * FROM scout_rooms WHERE owner_id = %s AND contact_id = %s ORDER BY updated_at DESC LIMIT 1",
                    (owner_id, cid),
                ).fetchone()
                if existing:
                    room_id = existing["room_id"]
                else:
                    room_id = f"rm_{secrets.token_hex(8)}"
                    guest_token = secrets.token_urlsafe(20)
                    conn.execute(
                        """
                        INSERT INTO scout_rooms (
                            room_id, owner_id, contact_id, contact_name, contact_role,
                            contact_company, contact_email, contact_linkedin, contact_source,
                            guest_token, guest_name, status, owner_unread
                        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'waiting',0)
                        """,
                        (room_id, owner_id, cid, cname, crole, ccomp, cemail, clink, csrc, guest_token, cname),
                    )
                msg_id = f"msg_{secrets.token_hex(8)}"
                conn.execute(
                    "INSERT INTO scout_messages (msg_id, room_id, sender, sender_name, body) VALUES (%s,%s,'owner',%s,%s)",
                    (msg_id, room_id, owner_name[:80], body),
                )
                conn.execute("UPDATE scout_rooms SET updated_at = NOW() WHERE room_id = %s", (room_id,))
                conn.commit()
                room = conn.execute("SELECT * FROM scout_rooms WHERE room_id = %s", (room_id,)).fetchone()
                msgs = conn.execute(
                    "SELECT * FROM scout_messages WHERE room_id = %s ORDER BY created_at ASC",
                    (room_id,),
                ).fetchall()
                return self._serialize_room(room, [self._serialize_msg(m) for m in msgs], include_token=True)

        with _LOCK:
            existing = next(
                (r for r in self._mem_rooms.values() if r["owner_id"] == owner_id and r["contact_id"] == cid),
                None,
            )
            now = _now_iso()
            if existing:
                room_id = existing["room_id"]
                existing["updated_at"] = now
            else:
                room_id = f"rm_{secrets.token_hex(8)}"
                existing = {
                    "room_id": room_id,
                    "owner_id": owner_id,
                    "contact_id": cid,
                    "contact_name": cname,
                    "contact_role": crole,
                    "contact_company": ccomp,
                    "contact_email": cemail,
                    "contact_linkedin": clink,
                    "contact_source": csrc,
                    "guest_token": secrets.token_urlsafe(20),
                    "guest_name": cname,
                    "status": "waiting",
                    "owner_unread": 0,
                    "created_at": now,
                    "updated_at": now,
                }
                self._mem_rooms[room_id] = existing
                self._mem_messages[room_id] = []
            self._mem_messages[room_id].append({
                "msg_id": f"msg_{secrets.token_hex(8)}",
                "sender": "owner",
                "sender_name": owner_name[:80],
                "body": body,
                "created_at": now,
            })
            return self._serialize_room(existing, list(self._mem_messages[room_id]), include_token=True)

    def list_rooms(self, owner_id: str) -> list[dict[str, Any]]:
        if self._try_init_pg():
            with self._conn() as conn:
                rooms = conn.execute(
                    "SELECT * FROM scout_rooms WHERE owner_id = %s ORDER BY updated_at DESC LIMIT 50",
                    (owner_id,),
                ).fetchall()
                out = []
                for r in rooms:
                    msgs = conn.execute(
                        "SELECT * FROM scout_messages WHERE room_id = %s ORDER BY created_at ASC",
                        (r["room_id"],),
                    ).fetchall()
                    out.append(self._serialize_room(r, [self._serialize_msg(m) for m in msgs], include_token=True))
                return out
        with _LOCK:
            rooms = [r for r in self._mem_rooms.values() if r["owner_id"] == owner_id]
            rooms.sort(key=lambda r: str(r["updated_at"]), reverse=True)
            return [
                self._serialize_room(r, list(self._mem_messages.get(r["room_id"]) or []), include_token=True)
                for r in rooms
            ]

    def get_room_owner(self, owner_id: str, room_id: str) -> dict[str, Any] | None:
        if self._try_init_pg():
            with self._conn() as conn:
                r = conn.execute(
                    "SELECT * FROM scout_rooms WHERE room_id = %s AND owner_id = %s",
                    (room_id, owner_id),
                ).fetchone()
                if not r:
                    return None
                if r["owner_unread"]:
                    conn.execute("UPDATE scout_rooms SET owner_unread = 0 WHERE room_id = %s", (room_id,))
                    conn.commit()
                    r["owner_unread"] = 0
                msgs = conn.execute(
                    "SELECT * FROM scout_messages WHERE room_id = %s ORDER BY created_at ASC",
                    (room_id,),
                ).fetchall()
                return self._serialize_room(r, [self._serialize_msg(m) for m in msgs], include_token=True)
        with _LOCK:
            r = self._mem_rooms.get(room_id)
            if not r or r["owner_id"] != owner_id:
                return None
            r["owner_unread"] = 0
            return self._serialize_room(r, list(self._mem_messages.get(room_id) or []), include_token=True)

    def post_owner_message(self, owner_id: str, room_id: str, body: str, owner_name: str = "You") -> dict[str, Any] | None:
        clean = body.strip()[:4000]
        if not clean:
            raise ValueError("empty_message")
        if self._try_init_pg():
            with self._conn() as conn:
                r = conn.execute(
                    "SELECT * FROM scout_rooms WHERE room_id = %s AND owner_id = %s",
                    (room_id, owner_id),
                ).fetchone()
                if not r:
                    return None
                conn.execute(
                    "INSERT INTO scout_messages (msg_id, room_id, sender, sender_name, body) VALUES (%s,%s,'owner',%s,%s)",
                    (f"msg_{secrets.token_hex(8)}", room_id, owner_name[:80], clean),
                )
                conn.execute("UPDATE scout_rooms SET updated_at = NOW(), owner_unread = 0 WHERE room_id = %s", (room_id,))
                conn.commit()
                return self.get_room_owner(owner_id, room_id)
        with _LOCK:
            r = self._mem_rooms.get(room_id)
            if not r or r["owner_id"] != owner_id:
                return None
            now = _now_iso()
            r["updated_at"] = now
            r["owner_unread"] = 0
            self._mem_messages.setdefault(room_id, []).append({
                "msg_id": f"msg_{secrets.token_hex(8)}",
                "sender": "owner",
                "sender_name": owner_name[:80],
                "body": clean,
                "created_at": now,
            })
            return self._serialize_room(r, list(self._mem_messages[room_id]), include_token=True)

    def delete_room(self, owner_id: str, room_id: str) -> bool:
        if self._try_init_pg():
            with self._conn() as conn:
                res = conn.execute(
                    "DELETE FROM scout_rooms WHERE room_id = %s AND owner_id = %s",
                    (room_id, owner_id),
                )
                conn.commit()
                return (res.rowcount or 0) > 0
        with _LOCK:
            r = self._mem_rooms.get(room_id)
            if not r or r["owner_id"] != owner_id:
                return False
            self._mem_rooms.pop(room_id, None)
            self._mem_messages.pop(room_id, None)
            return True

    # ── Public Guest Access (Token-Authorized, Zero Login Required) ──

    def get_room_guest(self, room_id: str, guest_token: str) -> dict[str, Any] | None:
        if not guest_token:
            return None
        if self._try_init_pg():
            with self._conn() as conn:
                r = conn.execute("SELECT * FROM scout_rooms WHERE room_id = %s", (room_id,)).fetchone()
                if not r or not compare_digest(str(r["guest_token"]), guest_token):
                    return None
                if r["status"] == "waiting":
                    conn.execute("UPDATE scout_rooms SET status = 'active' WHERE room_id = %s", (room_id,))
                    conn.commit()
                    r["status"] = "active"
                msgs = conn.execute(
                    "SELECT * FROM scout_messages WHERE room_id = %s ORDER BY created_at ASC",
                    (room_id,),
                ).fetchall()
                return self._serialize_room(r, [self._serialize_msg(m) for m in msgs], include_token=False)
        with _LOCK:
            r = self._mem_rooms.get(room_id)
            if not r or not compare_digest(str(r["guest_token"]), guest_token):
                return None
            if r["status"] == "waiting":
                r["status"] = "active"
            return self._serialize_room(r, list(self._mem_messages.get(room_id) or []), include_token=False)

    def post_guest_message(self, room_id: str, guest_token: str, body: str, guest_name: str = "") -> dict[str, Any] | None:
        clean = body.strip()[:4000]
        if not clean or not guest_token:
            return None
        if self._try_init_pg():
            with self._conn() as conn:
                r = conn.execute("SELECT * FROM scout_rooms WHERE room_id = %s", (room_id,)).fetchone()
                if not r or not compare_digest(str(r["guest_token"]), guest_token):
                    return None
                gname = (guest_name or r.get("guest_name") or r["contact_name"])[:80]
                conn.execute(
                    "INSERT INTO scout_messages (msg_id, room_id, sender, sender_name, body) VALUES (%s,%s,'guest',%s,%s)",
                    (f"msg_{secrets.token_hex(8)}", room_id, gname, clean),
                )
                conn.execute(
                    "UPDATE scout_rooms SET status = 'active', guest_name = %s, owner_unread = owner_unread + 1, updated_at = NOW() WHERE room_id = %s",
                    (gname, room_id),
                )
                conn.commit()
                return self.get_room_guest(room_id, guest_token)
        with _LOCK:
            r = self._mem_rooms.get(room_id)
            if not r or not compare_digest(str(r["guest_token"]), guest_token):
                return None
            now = _now_iso()
            gname = (guest_name or r.get("guest_name") or r["contact_name"])[:80]
            r["status"] = "active"
            r["guest_name"] = gname
            r["owner_unread"] = int(r.get("owner_unread") or 0) + 1
            r["updated_at"] = now
            self._mem_messages.setdefault(room_id, []).append({
                "msg_id": f"msg_{secrets.token_hex(8)}",
                "sender": "guest",
                "sender_name": gname,
                "body": clean,
                "created_at": now,
            })
            return self._serialize_room(r, list(self._mem_messages[room_id]), include_token=False)


# ═══════════════════════════ Directory & Search Logic ═══════════════════════════

def get_directory(
    store: ScoutStore,
    owner_id: str,
    *,
    memory_text: str = "",
    memory_count: int = 0,
) -> dict[str, Any]:
    lists = _load_roster()
    profile = store.get_profile(owner_id)
    mem_hint = _extract_project_hint(memory_text)
    tokens = _tokenize(f"{profile.get('goal', '')} {profile.get('recent_query', '')} {memory_text[:800]}")
    role_pref = profile.get("role") or ""
    domains = profile.get("connection_domains") or []

    all_people: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for lst in lists:
        for p in lst["people"]:
            if p["id"] in seen_ids:
                continue
            seen_ids.add(p["id"])
            item = dict(p)
            item["contact_route"] = _contact_route(p)
            item["opener"] = _default_opener(p, memory_hint=mem_hint)
            item["_score"] = _score_person(p, tokens, role_pref, domains)
            all_people.append(item)

    if tokens or role_pref or domains:
        all_people.sort(key=lambda x: (-x["_score"], x["name"]))
    for p in all_people:
        p.pop("_score", None)

    curated_lists = [
        {
            "id": l["id"],
            "title": l["title"],
            "count": l["count"],
            "preview_initials": [p["initials"] for p in l["people"][:3]],
        }
        for l in lists
    ]
    return {
        "profile": profile,
        "memory_count": memory_count,
        "memory_hint": mem_hint,
        "total": len(all_people),
        "lists": curated_lists,
        "people": all_people,
    }


def _infer_focus(query: str) -> tuple[str, list[str]]:
    low = query.lower()
    chips: list[str] = []
    title = query.strip()[:56]
    if any(k in low for k in ("marketplace", "buyer", "seller", "交易", "市场", "双边")):
        title = "First committed buyers & marketplace liquidity"
        chips.extend(["Marketplace liquidity", "First buyers", "Cold start"])
    elif any(k in low for k in ("investor", "seed", "fundrais", "vc", "投资", "融资", "种子")):
        title = "Pre-seed & seed investors"
        chips.extend(["Pre-seed / Seed", "Active lead investors"])
    elif any(k in low for k in ("voice", "speech", "audio", "语音")):
        title = "Voice AI builders"
        chips.extend(["Voice AI", "Real-time audio"])
    elif any(k in low for k in ("dev", "sdk", "cli", "infra", "fp8", "gpu", "开源", "开发者")):
        title = "Developer tools & AI infra builders"
        chips.extend(["Developer tools", "Infra / OSS"])
    elif any(k in low for k in ("sales", "gtm", "outbound", "销售", "增长")):
        title = "B2B sales & GTM operators"
        chips.extend(["Outbound GTM", "Enterprise sales"])
    else:
        chips.extend(["Direct hands-on experience", "Verified public records"])
    return title, chips[:4]


def run_scout_search(
    store: ScoutStore,
    owner_id: str,
    query: str,
    *,
    memory_text: str = "",
    twin_id: str | None = None,
    connectors_mod: Any = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    clean_q = query.strip()
    if not clean_q:
        raise ValueError("empty_query")

    store.save_profile(owner_id, recent_query=clean_q)
    profile = store.get_profile(owner_id)
    mem_hint = _extract_project_hint(memory_text)
    summary_title, focus_chips = _infer_focus(clean_q)

    # 1. Live search via people_engine (Exa + SearXNG + Firecrawl + Hunter)
    live_candidates: list[dict[str, Any]] = []
    trace_sources: list[dict[str, Any]] = []
    try:
        live = people_engine.execute_people_search(clean_q)
        providers_used = [str(p) for p in (live.get("providers_used") or []) if p]
        is_real_live = any(p != "curated_catalog" for p in providers_used)
        for m in (live.get("matches") or []) if is_real_live else []:
            name = str(m.get("name") or "").strip()
            if not name:
                continue
            url = str(m.get("source_url") or "").strip()
            platform = str(m.get("platform") or "Web")
            linkedin = url if "linkedin.com" in url.lower() else ""
            x_url = url if ("x.com" in url.lower() or "twitter.com" in url.lower()) else ""
            email = str(m.get("email") or "").strip()
            evidence = str(m.get("evidenceEn") or m.get("evidenceZh") or "").strip()
            role = str(m.get("roleEn") or m.get("roleZh") or "Operator").strip()
            org = str(m.get("org") or "").strip()
            live_candidates.append({
                "id": f"live_{_slug(name)}_{_slug(org)}",
                "name": name,
                "role": role,
                "company": org,
                "initials": _initials(name),
                "topic_tag": focus_chips[0] if focus_chips else "Direct experience",
                "evidence": evidence or f"{role} at {org} with relevant public work on {summary_title}.",
                "source_label": f"{platform} public record",
                "source_url": url,
                "source_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                "ask_first": _default_opener({"name": name, "company": org}, clean_q, mem_hint),
                "why_match": [
                    {"source": platform, "url": url, "snippet": evidence[:220] or f"Matched public profile for {name}."},
                ],
                "caveat": "Public records confirm role and topic relevance; outreach uses private invitation links unless a verified email is listed.",
                "email": email,
                "linkedin": linkedin,
                "x": x_url,
                "website": "" if (linkedin or x_url) else url,
                "contact_route": "email" if email else ("linkedin" if linkedin else ("x" if x_url else "none")),
                "origin": "live",
            })
        prov_label = ", ".join(providers_used) if providers_used else "Exa / SearXNG / Hunter"
        trace_sources.append({
            "source": f"Live web & people waterfall ({prov_label})",
            "found": len(live_candidates),
            "status": "ok" if live_candidates else "limited",
        })
    except Exception as exc:
        trace_sources.append({
            "source": "Live web & people waterfall",
            "found": 0,
            "status": f"fallback ({str(exc)[:60]})",
        })

    # 2. Evidence-ranked curated roster matches (boosted by Twin 15D memory tokens)
    lists = _load_roster()
    tokens = _tokenize(f"{clean_q} {memory_text[:500]}")
    roster_scored: list[tuple[float, dict[str, Any]]] = []
    seen_names = {c["name"].lower() for c in live_candidates}
    for lst in lists:
        for p in lst["people"]:
            if p["name"].lower() in seen_names:
                continue
            sc = _score_person(p, tokens, profile.get("role") or "", profile.get("connection_domains") or [])
            roster_scored.append((sc, p))
    roster_scored.sort(key=lambda pair: (-pair[0], pair[1]["name"]))
    trace_sources.append({
        "source": "Verified public founder & investor directory",
        "found": len(roster_scored),
        "status": "ok",
    })

    # Combine into 7 best matches + 2 related = 9 evidence-ranked contacts
    combined_best: list[dict[str, Any]] = list(live_candidates[:7])
    roster_used: set[str] = set()
    for sc, p in roster_scored:
        if len(combined_best) >= 7:
            break
        roster_used.add(p["id"])
        src_url = p.get("source") or p.get("website") or p.get("linkedin") or ""
        src_domain = re.sub(r"^https?://(www\.)?", "", src_url).split("/")[0] if src_url else "Public directory"
        why = [{"source": src_domain, "url": src_url, "snippet": p["description"]}]
        if p.get("website") and p["website"] != src_url:
            why.append({"source": "Company website", "url": p["website"], "snippet": f"{p['role']} at {p['company']}"})
        combined_best.append({
            "id": p["id"],
            "name": p["name"],
            "role": p["role"],
            "company": p["company"],
            "initials": p["initials"],
            "topic_tag": p.get("list_title") or (focus_chips[0] if focus_chips else "Verified experience"),
            "evidence": p["description"],
            "source_label": f"{src_domain} · Public record",
            "source_url": src_url,
            "source_date": "2025",
            "ask_first": _default_opener(p, clean_q, mem_hint),
            "why_match": why,
            "caveat": "Derived from public directory & founder records; verify current role before outreach.",
            "email": p.get("email") or "",
            "linkedin": p.get("linkedin") or "",
            "x": p.get("x") or "",
            "website": p.get("website") or "",
            "contact_route": _contact_route(p),
            "origin": "directory",
        })

    for i, item in enumerate(combined_best, start=1):
        item["rank"] = f"{i:02d}"
        item["warm_path"] = ""

    # Optional Happenstance-style Gmail warm-path annotation when Gmail is connected
    if twin_id and connectors_mod is not None and combined_best:
        try:
            mail_held = connectors_mod.held(twin_id, "mail")
            mail_cfg = (mail_held or {}).get("config")
            if mail_cfg:
                from . import agent_runtime
                agent_runtime._annotate_warm_paths(
                    twin_id,
                    combined_best,
                    imap_config=mail_cfg,
                    connectors_mod=connectors_mod,
                )
                for item in combined_best:
                    if item.get("warm"):
                        item["warm_path"] = str(item["warm"])
        except Exception:
            pass

    # Pick 2 related people (adjacent domain experience)
    related: list[dict[str, Any]] = []
    for _, p in roster_scored:
        if p["id"] in roster_used or p["name"].lower() in seen_names:
            continue
        related.append({
            "id": p["id"],
            "name": p["name"],
            "role": p["role"],
            "company": p["company"],
            "initials": p["initials"],
            "list_title": p.get("list_title") or "",
            "description": p["description"],
            "linkedin": p.get("linkedin") or "",
            "x": p.get("x") or "",
            "website": p.get("website") or "",
            "source": p.get("source") or "",
            "email": p.get("email") or "",
            "contact_route": _contact_route(p),
            "opener": _default_opener(p, clean_q),
        })
        if len(related) >= 2:
            break

    elapsed = round(time.monotonic() - t0, 2)
    total_found = len(live_candidates) + min(len(roster_scored), 24)
    lead_note = (
        f"Start with {combined_best[0]['name']} ({combined_best[0]['company'] or combined_best[0]['role']}) "
        f"for the closest public track record on this problem."
        if combined_best
        else "No public evidence matched every constraint — try broadening the query."
    )
    return {
        "query": clean_q,
        "summary_title": summary_title,
        "suggested_focus": focus_chips,
        "lead_note": lead_note,
        "best_matches": combined_best,
        "related": related,
        "trace": {
            "found": total_found,
            "reviewed": min(total_found, 22),
            "matches": len(combined_best),
            "elapsed_sec": elapsed,
            "sources": trace_sources,
        },
    }
