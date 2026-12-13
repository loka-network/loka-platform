"""Persistence layer for People Finder searches, Contacts/Outreach, and Recurring Schedules.

Automatically uses Postgres when LOKA_TWIN_DSN is configured (matching Store), and falls back
to clean thread-safe in-memory storage for unit tests and local dev.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
import threading
from typing import Any
import uuid


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime | str | None) -> str | None:
    if dt is None:
        return None
    if isinstance(dt, str):
        return dt
    return dt.astimezone(timezone.utc).isoformat()


def next_run_for(cadence: str, now: datetime | None = None) -> datetime:
    base = now or _utc_now()
    if cadence == "every_6h":
        return base + timedelta(hours=6)
    if cadence == "daily":
        return base + timedelta(days=1)
    return base + timedelta(days=7)


class PeopleStore:
    """Dual Postgres / in-memory store for people searches, contacts, preferences, and schedules."""

    def __init__(self, dsn: str | None = None) -> None:
        self._dsn = (dsn if dsn is not None else os.getenv("LOKA_TWIN_DSN", "")).strip()
        self._pool: Any = None
        self._lock = threading.Lock()
        # In-memory fallback buckets
        self._searches: dict[str, list[dict[str, Any]]] = {}
        self._prefs: dict[str, str] = {}
        self._contacts: dict[str, dict[str, dict[str, Any]]] = {}
        self._schedules: dict[str, dict[str, Any]] = {}
        if self._dsn:
            self._init_pg()

    def _init_pg(self) -> None:
        try:
            from psycopg.rows import dict_row
            from psycopg_pool import ConnectionPool

            self._pool = ConnectionPool(self._dsn, open=True, kwargs={"row_factory": dict_row})
        except Exception:
            self._pool = None

    @property
    def backend_name(self) -> str:
        return "postgres" if self._pool is not None else "memory"

    # ── Ranking Preferences ──

    def get_ranking_pref(self, twin_id: str) -> str:
        if self._pool is not None:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "SELECT ranking_pref FROM twin_people_preferences WHERE twin_id = %s",
                    (twin_id,),
                ).fetchone()
                return str(row["ranking_pref"]) if row else "auto"
        with self._lock:
            return self._prefs.get(twin_id, "auto")

    def set_ranking_pref(self, twin_id: str, pref: str) -> str:
        value = pref if pref in ("fit", "warm", "auto") else "auto"
        if self._pool is not None:
            with self._pool.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO twin_people_preferences (twin_id, ranking_pref, updated_at)
                    VALUES (%s, %s, NOW())
                    ON CONFLICT (twin_id) DO UPDATE SET ranking_pref = EXCLUDED.ranking_pref, updated_at = NOW()
                    """,
                    (twin_id, value),
                )
            return value
        with self._lock:
            self._prefs[twin_id] = value
        return value

    # ── Searches ──

    def save_search(self, twin_id: str, bundle: dict[str, Any]) -> dict[str, Any]:
        search_id = bundle.get("id") or f"search_{uuid.uuid4().hex[:12]}"
        created_at = bundle.get("at") or _iso(_utc_now())
        record = {
            "id": search_id,
            "twin_id": twin_id,
            "query": bundle["query"],
            "kind": bundle.get("kind", "all"),
            "criteria": bundle.get("criteria", []),
            "ranking_pref": bundle.get("ranking_pref", "auto"),
            "providers_used": bundle.get("providers_used", []),
            "matches": bundle.get("matches", []),
            "at": created_at,
        }
        if self._pool is not None:
            with self._pool.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO twin_people_searches
                      (search_id, twin_id, query, kind, criteria_json, ranking_pref, providers_used, matches_json)
                    VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s::jsonb, %s::jsonb)
                    """,
                    (
                        search_id,
                        twin_id,
                        record["query"],
                        record["kind"],
                        json.dumps(record["criteria"], ensure_ascii=False),
                        record["ranking_pref"],
                        json.dumps(record["providers_used"], ensure_ascii=False),
                        json.dumps(record["matches"], ensure_ascii=False),
                    ),
                )
            return record
        with self._lock:
            bucket = self._searches.setdefault(twin_id, [])
            bucket.insert(0, record)
            del bucket[30:]
        return record

    def list_searches(self, twin_id: str, limit: int = 15) -> list[dict[str, Any]]:
        cap = max(1, min(limit, 50))
        if self._pool is not None:
            with self._pool.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT search_id, twin_id, query, kind, criteria_json, ranking_pref,
                           providers_used, matches_json, created_at
                    FROM twin_people_searches
                    WHERE twin_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (twin_id, cap),
                ).fetchall()
                return [
                    {
                        "id": r["search_id"],
                        "twin_id": r["twin_id"],
                        "query": r["query"],
                        "kind": r["kind"],
                        "criteria": r["criteria_json"] or [],
                        "ranking_pref": r["ranking_pref"],
                        "providers_used": r["providers_used"] or [],
                        "matches": r["matches_json"] or [],
                        "at": _iso(r["created_at"]),
                    }
                    for r in rows
                ]
        with self._lock:
            return list(self._searches.get(twin_id, [])[:cap])

    # ── Contacts & Outreach Threads ──

    def list_contacts(self, twin_id: str) -> list[dict[str, Any]]:
        if self._pool is not None:
            with self._pool.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT contact_id, twin_id, person_id, person_json, status, unread,
                           take_over, policy, goal, messages_json, updated_at
                    FROM twin_contacts
                    WHERE twin_id = %s
                    ORDER BY updated_at DESC
                    """,
                    (twin_id,),
                ).fetchall()
                return [self._row_to_contact(r) for r in rows]
        with self._lock:
            items = list(self._contacts.get(twin_id, {}).values())
            items.sort(key=lambda c: str(c.get("updated_at") or ""), reverse=True)
            return items

    def upsert_contact(
        self,
        twin_id: str,
        *,
        person: dict[str, Any],
        goal: str = "",
        initial_draft: str = "",
    ) -> dict[str, Any]:
        person_id = str(person.get("id") or f"p_{uuid.uuid4().hex[:8]}")
        now_iso = _iso(_utc_now()) or ""
        # Check existing contact for same person_id (prevents duplicate outreach)
        existing = self.find_contact_by_person(twin_id, person_id)
        if existing is not None:
            return existing

        contact_id = f"c_{uuid.uuid4().hex[:10]}"
        messages: list[dict[str, Any]] = []
        if initial_draft:
            messages.append({
                "id": f"m_{uuid.uuid4().hex[:10]}",
                "sender": "twin",
                "text": initial_draft,
                "at": now_iso,
                "status": "draft",
            })
        record = {
            "id": contact_id,
            "twin_id": twin_id,
            "person": {**person, "id": person_id},
            "status": "draft_ready" if messages else "waiting",
            "unread": False,
            "take_over": False,
            "policy": "draft_review",
            "goal": goal,
            "messages": messages,
            "updated_at": now_iso,
        }
        if self._pool is not None:
            with self._pool.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO twin_contacts
                      (contact_id, twin_id, person_id, person_json, status, unread, take_over, policy, goal, messages_json, updated_at)
                    VALUES (%s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s::jsonb, NOW())
                    """,
                    (
                        contact_id,
                        twin_id,
                        person_id,
                        json.dumps(record["person"], ensure_ascii=False),
                        record["status"],
                        record["unread"],
                        record["take_over"],
                        record["policy"],
                        record["goal"],
                        json.dumps(record["messages"], ensure_ascii=False),
                    ),
                )
            return record
        with self._lock:
            self._contacts.setdefault(twin_id, {})[contact_id] = record
        return record

    def find_contact_by_person(self, twin_id: str, person_id: str) -> dict[str, Any] | None:
        if self._pool is not None:
            with self._pool.connection() as conn:
                row = conn.execute(
                    """
                    SELECT contact_id, twin_id, person_id, person_json, status, unread,
                           take_over, policy, goal, messages_json, updated_at
                    FROM twin_contacts
                    WHERE twin_id = %s AND person_id = %s
                    """,
                    (twin_id, person_id),
                ).fetchone()
                return self._row_to_contact(row) if row else None
        with self._lock:
            for rec in self._contacts.get(twin_id, {}).values():
                if rec["person"].get("id") == person_id:
                    return rec
            return None

    def get_contact(self, twin_id: str, contact_id: str) -> dict[str, Any] | None:
        if self._pool is not None:
            with self._pool.connection() as conn:
                row = conn.execute(
                    """
                    SELECT contact_id, twin_id, person_id, person_json, status, unread,
                           take_over, policy, goal, messages_json, updated_at
                    FROM twin_contacts
                    WHERE twin_id = %s AND contact_id = %s
                    """,
                    (twin_id, contact_id),
                ).fetchone()
                return self._row_to_contact(row) if row else None
        with self._lock:
            return self._contacts.get(twin_id, {}).get(contact_id)

    def update_contact(self, twin_id: str, contact_id: str, **fields: Any) -> dict[str, Any] | None:
        current = self.get_contact(twin_id, contact_id)
        if current is None:
            return None
        updated = {**current}
        for key in ("status", "unread", "take_over", "policy", "goal", "messages", "person"):
            if key in fields and fields[key] is not None:
                updated[key] = fields[key]
        updated["updated_at"] = _iso(_utc_now()) or ""
        if self._pool is not None:
            with self._pool.connection() as conn:
                conn.execute(
                    """
                    UPDATE twin_contacts
                    SET person_json = %s::jsonb, status = %s, unread = %s, take_over = %s,
                        policy = %s, goal = %s, messages_json = %s::jsonb, updated_at = NOW()
                    WHERE twin_id = %s AND contact_id = %s
                    """,
                    (
                        json.dumps(updated["person"], ensure_ascii=False),
                        updated["status"],
                        bool(updated["unread"]),
                        bool(updated["take_over"]),
                        updated["policy"],
                        updated["goal"],
                        json.dumps(updated["messages"], ensure_ascii=False),
                        twin_id,
                        contact_id,
                    ),
                )
            return updated
        with self._lock:
            self._contacts.setdefault(twin_id, {})[contact_id] = updated
        return updated

    # ── Recurring Schedules ──

    def create_schedule(
        self,
        twin_id: str,
        *,
        query: str,
        kind: str,
        criteria: list[dict[str, Any]],
        ranking_pref: str,
        cadence: str = "weekly",
        tz: str = "UTC",
    ) -> dict[str, Any]:
        schedule_id = f"sched_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        next_at = next_run_for(cadence, now)
        rec = {
            "id": schedule_id,
            "twin_id": twin_id,
            "query": query,
            "kind": kind,
            "criteria": criteria,
            "ranking_pref": ranking_pref,
            "cadence": cadence,
            "timezone": tz,
            "enabled": True,
            "next_run_at": _iso(next_at),
            "last_run_at": None,
            "last_match_count": 0,
            "created_at": _iso(now),
        }
        if self._pool is not None:
            with self._pool.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO twin_people_schedules
                      (schedule_id, twin_id, query, kind, criteria_json, ranking_pref, cadence, timezone, enabled, next_run_at)
                    VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s, TRUE, %s)
                    """,
                    (
                        schedule_id,
                        twin_id,
                        query,
                        kind,
                        json.dumps(criteria, ensure_ascii=False),
                        ranking_pref,
                        cadence,
                        tz,
                        next_at,
                    ),
                )
            return rec
        with self._lock:
            self._schedules[schedule_id] = rec
        return rec

    def list_schedules(self, twin_id: str) -> list[dict[str, Any]]:
        if self._pool is not None:
            with self._pool.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT schedule_id, twin_id, query, kind, criteria_json, ranking_pref,
                           cadence, timezone, enabled, next_run_at, last_run_at, last_match_count, created_at
                    FROM twin_people_schedules
                    WHERE twin_id = %s
                    ORDER BY created_at DESC
                    """,
                    (twin_id,),
                ).fetchall()
                return [self._row_to_schedule(r) for r in rows]
        with self._lock:
            return [s for s in self._schedules.values() if s["twin_id"] == twin_id]

    def delete_schedule(self, twin_id: str, schedule_id: str) -> bool:
        if self._pool is not None:
            with self._pool.connection() as conn:
                cur = conn.execute(
                    "DELETE FROM twin_people_schedules WHERE twin_id = %s AND schedule_id = %s",
                    (twin_id, schedule_id),
                )
                return cur.rowcount > 0
        with self._lock:
            rec = self._schedules.get(schedule_id)
            if rec and rec["twin_id"] == twin_id:
                del self._schedules[schedule_id]
                return True
            return False

    def due_schedules(self, now: datetime | None = None) -> list[dict[str, Any]]:
        cutoff = now or _utc_now()
        if self._pool is not None:
            with self._pool.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT schedule_id, twin_id, query, kind, criteria_json, ranking_pref,
                           cadence, timezone, enabled, next_run_at, last_run_at, last_match_count, created_at
                    FROM twin_people_schedules
                    WHERE enabled = TRUE AND next_run_at <= %s
                    ORDER BY next_run_at ASC
                    LIMIT 20
                    """,
                    (cutoff,),
                ).fetchall()
                return [self._row_to_schedule(r) for r in rows]
        cutoff_iso = _iso(cutoff) or ""
        with self._lock:
            return [
                s for s in self._schedules.values()
                if s.get("enabled") and str(s.get("next_run_at") or "") <= cutoff_iso
            ]

    def mark_schedule_ran(self, schedule_id: str, match_count: int) -> dict[str, Any] | None:
        now = _utc_now()
        if self._pool is not None:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "SELECT cadence FROM twin_people_schedules WHERE schedule_id = %s",
                    (schedule_id,),
                ).fetchone()
                if not row:
                    return None
                next_at = next_run_for(str(row["cadence"]), now)
                updated = conn.execute(
                    """
                    UPDATE twin_people_schedules
                    SET last_run_at = %s, next_run_at = %s, last_match_count = %s
                    WHERE schedule_id = %s
                    RETURNING schedule_id, twin_id, query, kind, criteria_json, ranking_pref,
                              cadence, timezone, enabled, next_run_at, last_run_at, last_match_count, created_at
                    """,
                    (now, next_at, match_count, schedule_id),
                ).fetchone()
                return self._row_to_schedule(updated) if updated else None
        with self._lock:
            rec = self._schedules.get(schedule_id)
            if not rec:
                return None
            rec["last_run_at"] = _iso(now)
            rec["next_run_at"] = _iso(next_run_for(rec["cadence"], now))
            rec["last_match_count"] = match_count
            return rec

    @staticmethod
    def _row_to_contact(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": row["contact_id"],
            "twin_id": row["twin_id"],
            "person": row["person_json"] or {},
            "status": row["status"],
            "unread": bool(row["unread"]),
            "take_over": bool(row["take_over"]),
            "policy": row["policy"],
            "goal": row["goal"],
            "messages": row["messages_json"] or [],
            "updated_at": _iso(row["updated_at"]),
        }

    @staticmethod
    def _row_to_schedule(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": row["schedule_id"],
            "twin_id": row["twin_id"],
            "query": row["query"],
            "kind": row["kind"],
            "criteria": row["criteria_json"] or [],
            "ranking_pref": row["ranking_pref"],
            "cadence": row["cadence"],
            "timezone": row["timezone"],
            "enabled": bool(row["enabled"]),
            "next_run_at": _iso(row["next_run_at"]),
            "last_run_at": _iso(row["last_run_at"]),
            "last_match_count": int(row["last_match_count"] or 0),
            "created_at": _iso(row["created_at"]),
        }
