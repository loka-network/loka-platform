"""Thread/coroutine-safe storage for Loka API extensions.

Supports pure in-memory storage by default and optional SQLite persistence
when ``LOKA_SQLITE_PATH`` (or explicit ``sqlite_path``) is provided.
Stores Nostr encrypted event receipts (without ever inspecting plaintext)
and real-time call signaling sessions.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def _extract_event_room_ids(event: dict[str, Any]) -> set[str]:
    """Collect room identifiers from optional metadata and NIP-01 tags."""
    rooms: set[str] = set()
    meta = event.get("meta")
    if isinstance(meta, dict):
        meta_room = meta.get("room_id")
        if isinstance(meta_room, str) and meta_room:
            rooms.add(meta_room)
    tags = event.get("tags")
    if isinstance(tags, list):
        for tag in tags:
            if (
                isinstance(tag, list)
                and len(tag) >= 2
                and isinstance(tag[0], str)
                and isinstance(tag[1], str)
                and tag[0] in {"room", "room_id", "d", "t"}
                and tag[1]
            ):
                rooms.add(tag[1])
    return rooms


class ExtensionStore:
    """Thread-safe in-memory + optional SQLite repository for extensions."""

    def __init__(self, sqlite_path: str | None = None) -> None:
        self._lock = threading.RLock()
        self._sqlite_path = (
            sqlite_path if sqlite_path is not None else os.environ.get("LOKA_SQLITE_PATH")
        )
        self._conn: sqlite3.Connection | None = None
        self._nostr_events: dict[str, dict[str, Any]] = {}
        self._calls: dict[str, dict[str, Any]] = {}
        self._auth_codes: dict[str, dict[str, Any]] = {}
        self._auth_users: dict[str, dict[str, Any]] = {}
        self._auth_email_index: dict[str, str] = {}
        self._email_invites: dict[str, dict[str, Any]] = {}
        self._training_entries: dict[str, dict[str, Any]] = {}
        self._training_seq: int = 0

        if self._sqlite_path:
            self._init_sqlite(self._sqlite_path)

    def _init_sqlite(self, path_str: str) -> None:
        path = Path(path_str)
        if path_str != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path_str, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS nostr_events (
                id TEXT PRIMARY KEY,
                pubkey TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                kind INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                stored_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS call_sessions (
                call_id TEXT PRIMARY KEY,
                callee_id TEXT NOT NULL,
                status TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS auth_codes (
                email TEXT PRIMARY KEY,
                code TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS auth_users (
                user_id TEXT PRIMARY KEY,
                email TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS email_invites (
                dedupe_key TEXT PRIMARY KEY,
                room_id TEXT NOT NULL,
                recipient_key TEXT NOT NULL,
                sent_at TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS twin_training_entries (
                memory_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.commit()
        self._conn = conn

        # Warm in-memory indices from SQLite
        for row in conn.execute("SELECT payload_json FROM nostr_events"):
            rec = json.loads(row["payload_json"])
            if isinstance(rec, dict) and isinstance(rec.get("id"), str):
                self._nostr_events[rec["id"]] = rec
        for row in conn.execute("SELECT payload_json FROM call_sessions"):
            rec = json.loads(row["payload_json"])
            if isinstance(rec, dict) and isinstance(rec.get("call_id"), str):
                self._calls[rec["call_id"]] = rec
        for row in conn.execute("SELECT email, code, expires_at, created_at FROM auth_codes"):
            self._auth_codes[str(row["email"])] = {
                "email": str(row["email"]),
                "code": str(row["code"]),
                "expires_at": str(row["expires_at"]),
                "created_at": str(row["created_at"]),
            }
        for row in conn.execute("SELECT payload_json FROM auth_users"):
            rec = json.loads(row["payload_json"])
            if isinstance(rec, dict) and isinstance(rec.get("user_id"), str):
                uid = rec["user_id"]
                self._auth_users[uid] = rec
                email = rec.get("email")
                if isinstance(email, str) and email:
                    self._auth_email_index[email.lower()] = uid
        for row in conn.execute("SELECT dedupe_key, payload_json FROM email_invites"):
            rec = json.loads(row["payload_json"])
            if isinstance(rec, dict):
                self._email_invites[str(row["dedupe_key"])] = rec
        for row in conn.execute("SELECT seq, payload_json FROM twin_training_entries"):
            rec = json.loads(row["payload_json"])
            if isinstance(rec, dict) and isinstance(rec.get("memory_id"), str):
                seq = int(row["seq"])
                rec["_seq"] = seq
                self._training_entries[rec["memory_id"]] = rec
                if seq > self._training_seq:
                    self._training_seq = seq

    # ------------------------------------------------------------------
    # Nostr event storage (deduplicated by event id, never inspects content)
    # ------------------------------------------------------------------

    def upsert_nostr_event(self, record: dict[str, Any]) -> tuple[dict[str, Any], bool, int]:
        """Store a Nostr event by id (deduplicating if already present).

        Returns ``(stored_record, created, total_stored)``.
        """
        event_id = str(record["id"])
        with self._lock:
            existing = self._nostr_events.get(event_id)
            if existing is not None:
                return dict(existing), False, len(self._nostr_events)

            stored = dict(record)
            self._nostr_events[event_id] = stored
            if self._conn is not None:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO nostr_events
                        (id, pubkey, created_at, kind, payload_json, stored_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event_id,
                        str(stored.get("pubkey", "")),
                        int(stored.get("created_at", 0)),
                        int(stored.get("kind", 0)),
                        json.dumps(stored, ensure_ascii=False),
                        str(stored.get("stored_at", "")),
                    ),
                )
                self._conn.commit()
            return dict(stored), True, len(self._nostr_events)

    def list_nostr_events(
        self,
        *,
        room_id: str | None = None,
        pubkey: str | None = None,
        kind: int | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Query stored Nostr events in reverse chronological order."""
        safe_limit = max(1, min(limit, 500))
        pubkey_norm = pubkey.lower() if pubkey else None
        with self._lock:
            items = list(self._nostr_events.values())

        filtered: list[dict[str, Any]] = []
        for ev in items:
            if pubkey_norm is not None and str(ev.get("pubkey", "")).lower() != pubkey_norm:
                continue
            if kind is not None and int(ev.get("kind", -1)) != kind:
                continue
            if room_id is not None and room_id not in _extract_event_room_ids(ev):
                continue
            filtered.append(dict(ev))

        filtered.sort(
            key=lambda e: (int(e.get("created_at", 0)), str(e.get("stored_at", ""))),
            reverse=True,
        )
        return filtered[:safe_limit]

    def clear_nostr_events(self) -> int:
        """Delete all stored Nostr events for the active session."""
        with self._lock:
            count = len(self._nostr_events)
            self._nostr_events.clear()
            if self._conn is not None:
                self._conn.execute("DELETE FROM nostr_events")
                self._conn.commit()
            return count

    def count_nostr_events(self) -> int:
        with self._lock:
            return len(self._nostr_events)

    # ------------------------------------------------------------------
    # Call session storage
    # ------------------------------------------------------------------

    def create_call(self, record: dict[str, Any]) -> dict[str, Any]:
        call_id = str(record["call_id"])
        with self._lock:
            stored = dict(record)
            self._calls[call_id] = stored
            if self._conn is not None:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO call_sessions
                        (call_id, callee_id, status, expires_at, payload_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        call_id,
                        str(stored.get("callee_id", "")),
                        str(stored.get("status", "ringing")),
                        str(stored.get("expires_at", "")),
                        json.dumps(stored, ensure_ascii=False),
                        str(stored.get("updated_at", "")),
                    ),
                )
                self._conn.commit()
            return dict(stored)

    def get_call(self, call_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._calls.get(call_id)
            return dict(rec) if rec is not None else None

    def update_call(self, call_id: str, **updates: Any) -> dict[str, Any] | None:
        with self._lock:
            rec = self._calls.get(call_id)
            if rec is None:
                return None
            rec.update(updates)
            if self._conn is not None:
                self._conn.execute(
                    """
                    UPDATE call_sessions
                    SET status = ?, payload_json = ?, updated_at = ?
                    WHERE call_id = ?
                    """,
                    (
                        str(rec.get("status", "")),
                        json.dumps(rec, ensure_ascii=False),
                        str(rec.get("updated_at", "")),
                        call_id,
                    ),
                )
                self._conn.commit()
            return dict(rec)

    def list_pending_calls(self, user_id: str, now: datetime | None = None) -> list[dict[str, Any]]:
        """Return currently ringing, non-expired calls addressed to ``user_id``."""
        current = now or datetime.now(UTC)
        pending: list[dict[str, Any]] = []
        with self._lock:
            for rec in self._calls.values():
                if rec.get("callee_id") != user_id or rec.get("status") != "ringing":
                    continue
                expires_raw = rec.get("expires_at")
                if isinstance(expires_raw, str):
                    try:
                        expires_dt = datetime.fromisoformat(expires_raw)
                        if expires_dt <= current:
                            rec["status"] = "ended"
                            rec["updated_at"] = current.isoformat()
                            if self._conn is not None:
                                self._conn.execute(
                                    """
                                    UPDATE call_sessions
                                    SET status = ?, payload_json = ?, updated_at = ?
                                    WHERE call_id = ?
                                    """,
                                    (
                                        "ended",
                                        json.dumps(rec, ensure_ascii=False),
                                        rec["updated_at"],
                                        rec["call_id"],
                                    ),
                                )
                                self._conn.commit()
                            continue
                    except ValueError:
                        pass
                pending.append(dict(rec))

        pending.sort(key=lambda c: str(c.get("created_at", "")), reverse=True)
        return pending

    # ------------------------------------------------------------------
    # Auth verification codes & user profiles
    # ------------------------------------------------------------------

    def set_auth_code(
        self,
        email: str,
        code: str,
        ttl_seconds: int = 600,
    ) -> dict[str, Any]:
        """Store or overwrite the active verification code for ``email``."""
        email_norm = email.strip().lower()
        now = datetime.now(UTC)
        record: dict[str, Any] = {
            "email": email_norm,
            "code": code,
            "created_at": now.isoformat(),
            "expires_at": (now + timedelta(seconds=ttl_seconds)).isoformat(),
        }
        with self._lock:
            self._auth_codes[email_norm] = record
            if self._conn is not None:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO auth_codes (email, code, expires_at, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        email_norm,
                        code,
                        record["expires_at"],
                        record["created_at"],
                    ),
                )
                self._conn.commit()
            return dict(record)

    def get_auth_code(self, email: str) -> dict[str, Any] | None:
        email_norm = email.strip().lower()
        with self._lock:
            rec = self._auth_codes.get(email_norm)
            return dict(rec) if rec is not None else None

    def clear_auth_code(self, email: str) -> None:
        email_norm = email.strip().lower()
        with self._lock:
            self._auth_codes.pop(email_norm, None)
            if self._conn is not None:
                self._conn.execute("DELETE FROM auth_codes WHERE email = ?", (email_norm,))
                self._conn.commit()

    def get_auth_user(self, user_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._auth_users.get(user_id)
            return dict(rec) if rec is not None else None

    def get_auth_user_by_email(self, email: str) -> dict[str, Any] | None:
        email_norm = email.strip().lower()
        with self._lock:
            uid = self._auth_email_index.get(email_norm)
            if uid is None:
                return None
            rec = self._auth_users.get(uid)
            return dict(rec) if rec is not None else None

    def upsert_auth_user(self, user: dict[str, Any]) -> dict[str, Any]:
        uid = str(user["user_id"])
        email_norm = str(user.get("email", "")).strip().lower()
        now_iso = utc_now_iso()
        with self._lock:
            stored = dict(user)
            stored["email"] = email_norm
            self._auth_users[uid] = stored
            if email_norm:
                self._auth_email_index[email_norm] = uid
            if self._conn is not None:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO auth_users (user_id, email, payload_json, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        uid,
                        email_norm,
                        json.dumps(stored, ensure_ascii=False),
                        now_iso,
                    ),
                )
                self._conn.commit()
            return dict(stored)

    # ------------------------------------------------------------------
    # Email invite receipts (deduplicated by room_id + recipient_key)
    # ------------------------------------------------------------------

    @staticmethod
    def _invite_dedupe_key(room_id: str, recipient_key: str) -> str:
        return f"{room_id}::{recipient_key}"

    def get_email_invite(self, room_id: str, recipient_key: str) -> dict[str, Any] | None:
        key = self._invite_dedupe_key(room_id, recipient_key)
        with self._lock:
            rec = self._email_invites.get(key)
            return dict(rec) if rec is not None else None

    def get_email_invite_by_id(self, invite_id: str) -> dict[str, Any] | None:
        with self._lock:
            for rec in self._email_invites.values():
                if rec.get("invite_id") == invite_id:
                    return dict(rec)
            return None

    def update_email_invite(self, invite_id: str, **updates: Any) -> dict[str, Any] | None:
        with self._lock:
            for dedupe_key, rec in self._email_invites.items():
                if rec.get("invite_id") != invite_id:
                    continue
                rec.update(updates)
                if self._conn is not None:
                    self._conn.execute(
                        """
                        UPDATE email_invites
                        SET payload_json = ?
                        WHERE dedupe_key = ?
                        """,
                        (
                            json.dumps(rec, ensure_ascii=False),
                            dedupe_key,
                        ),
                    )
                    self._conn.commit()
                return dict(rec)
            return None

    def upsert_email_invite(self, record: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        room_id = str(record["room_id"])
        recipient_key = str(record["recipient_key"])
        dedupe_key = self._invite_dedupe_key(room_id, recipient_key)
        with self._lock:
            existing = self._email_invites.get(dedupe_key)
            if existing is not None:
                return dict(existing), False
            stored = dict(record)
            self._email_invites[dedupe_key] = stored
            if self._conn is not None:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO email_invites
                        (dedupe_key, room_id, recipient_key, sent_at, payload_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        dedupe_key,
                        room_id,
                        recipient_key,
                        str(stored.get("sent_at", "")),
                        json.dumps(stored, ensure_ascii=False),
                    ),
                )
                self._conn.commit()
            return dict(stored), True

    def list_email_invites(
        self,
        *,
        room_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 500))
        with self._lock:
            items = list(self._email_invites.values())
        filtered = [
            dict(item)
            for item in items
            if room_id is None or item.get("room_id") == room_id
        ]
        filtered.sort(key=lambda item: str(item.get("sent_at", "")), reverse=True)
        return filtered[:safe_limit]

    # ------------------------------------------------------------------
    # Twin training memory storage (deduplicated, reverse chronological)
    # ------------------------------------------------------------------

    @staticmethod
    def _public_training_entry(record: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in record.items() if k != "_seq"}

    def add_twin_training_entries(
        self,
        user_id: str,
        records: list[dict[str, Any]],
        limit: int = 50,
    ) -> tuple[int, int, list[dict[str, Any]]]:
        """Deduplicate-insert training entries for ``user_id``.

        Returns ``(added_count, total_memories_for_user, recent_entries_desc)``.
        """
        added = 0
        with self._lock:
            for record in records:
                memory_id = str(record["memory_id"])
                if memory_id in self._training_entries:
                    continue
                self._training_seq += 1
                seq = self._training_seq
                stored = dict(record)
                stored["_seq"] = seq
                self._training_entries[memory_id] = stored
                added += 1
                if self._conn is not None:
                    public_payload = self._public_training_entry(stored)
                    self._conn.execute(
                        """
                        INSERT OR IGNORE INTO twin_training_entries
                            (memory_id, user_id, seq, created_at, payload_json)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            memory_id,
                            user_id,
                            seq,
                            str(stored.get("created_at", "")),
                            json.dumps(public_payload, ensure_ascii=False),
                        ),
                    )
            if added > 0 and self._conn is not None:
                self._conn.commit()

            user_items = [
                rec
                for rec in self._training_entries.values()
                if rec.get("user_id") == user_id
            ]
            user_items.sort(
                key=lambda r: (str(r.get("created_at", "")), int(r.get("_seq", 0))),
                reverse=True,
            )
            total = len(user_items)
            safe_limit = max(1, min(limit, 500))
            return (
                added,
                total,
                [self._public_training_entry(rec) for rec in user_items[:safe_limit]],
            )

    def list_twin_training_entries(
        self,
        user_id: str,
        limit: int = 50,
    ) -> tuple[int, int, int, list[dict[str, Any]]]:
        """Return ``(total_memories, user_conclusions, twin_conclusions, entries_desc)``."""
        safe_limit = max(1, min(limit, 500))
        with self._lock:
            user_items = [
                rec
                for rec in self._training_entries.values()
                if rec.get("user_id") == user_id
            ]
            user_items.sort(
                key=lambda r: (str(r.get("created_at", "")), int(r.get("_seq", 0))),
                reverse=True,
            )
            total = len(user_items)
            user_conclusions = sum(1 for rec in user_items if rec.get("source") == "user")
            twin_conclusions = sum(
                1 for rec in user_items if rec.get("source") in {"twin", "agent"}
            )
            entries = [self._public_training_entry(rec) for rec in user_items[:safe_limit]]
            return total, user_conclusions, twin_conclusions, entries
