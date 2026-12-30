"""Thread-safe SQLite WAL persistent storage for Loka Platform API extensions.

Defaults to ``<repo_root>/data/loka_studio.db`` (overridable via ``LOKA_SQLITE_PATH``,
including ``:memory:`` for isolated unit tests) with WAL journaling and foreign keys
enabled so every account, session, permission, trust passport commitment, compiled
voice room, chat message, Nostr event, invite, call, WebRTC signal, and training
memory survives process restarts.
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


def default_sqlite_path() -> str:
    """Resolve the portable default SQLite database path under ``Path.cwd() / data``."""
    return str(Path.cwd() / "data" / "loka_studio.db")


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
                and tag[0] in {"room", "room_id", "d", "t", "r"}
                and tag[1]
            ):
                rooms.add(tag[1])
    return rooms


class ExtensionStore:
    """Thread-safe SQLite WAL repository backing all Loka Studio extension modules."""

    def __init__(self, sqlite_path: str | None = None) -> None:
        self._lock = threading.RLock()
        env_path = (
            os.environ.get("LOKA_SQLITE_PATH", "").strip()
            or os.environ.get("LOKA_DB_PATH", "").strip()
        )
        resolved = sqlite_path if sqlite_path is not None else (env_path or default_sqlite_path())
        self.sqlite_path: str = resolved
        self.journal_mode: str = "memory"
        self._conn: sqlite3.Connection = self._init_sqlite(resolved)

    def _init_sqlite(self, path_str: str) -> sqlite3.Connection:
        if path_str != ":memory:":
            Path(path_str).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path_str, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        if path_str != ":memory:":
            mode_row = conn.execute("PRAGMA journal_mode=WAL;").fetchone()
            self.journal_mode = str(mode_row[0]).lower() if mode_row else "wal"
            conn.execute("PRAGMA synchronous=NORMAL;")
        else:
            self.journal_mode = "memory"

        self._ensure_schema(conn)
        return conn

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        # Migrate legacy dev auth_codes schema (which stored plaintext `code`) if present
        auth_cols = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(auth_codes)").fetchall()
        }
        if auth_cols and "code_hash" not in auth_cols:
            conn.execute("DROP TABLE auth_codes")

        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS accounts (
                account_id TEXT PRIMARY KEY,
                email TEXT NOT NULL DEFAULT '',
                name TEXT NOT NULL DEFAULT '',
                twin_name TEXT NOT NULL DEFAULT '',
                onboarded INTEGER NOT NULL DEFAULT 0,
                nostr_pubkey TEXT NOT NULL DEFAULT '',
                privy_user_id TEXT NOT NULL DEFAULT '',
                wallet_address TEXT NOT NULL DEFAULT '',
                phone TEXT NOT NULL DEFAULT '',
                phone_verified_at TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_accounts_email ON accounts(email);

            CREATE TABLE IF NOT EXISTS auth_codes (
                email TEXT PRIMARY KEY,
                code_hash TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                used INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sms_otps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                phone TEXT NOT NULL,
                email TEXT NOT NULL DEFAULT '',
                code_hash TEXT NOT NULL,
                expires_at INTEGER NOT NULL,
                created_at INTEGER NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                consumed INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_sms_otps_phone_created
                ON sms_otps (phone, created_at DESC);

            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                account_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_sessions_account ON sessions(account_id);

            CREATE TABLE IF NOT EXISTS twin_permissions (
                account_id TEXT PRIMARY KEY,
                scopes_json TEXT NOT NULL,
                actions_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS passport_commitments (
                commitment_id TEXT PRIMARY KEY,
                account_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                counterparty TEXT NOT NULL,
                amount_usd REAL NOT NULL,
                criterion TEXT NOT NULL,
                due_date TEXT NOT NULL,
                status TEXT NOT NULL,
                predicted_prob REAL NOT NULL,
                prev_hash TEXT NOT NULL,
                digest_sha256 TEXT NOT NULL,
                created_at TEXT NOT NULL,
                resolved_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_passport_account_seq
                ON passport_commitments(account_id, seq);

            CREATE TABLE IF NOT EXISTS voice_rooms (
                room_id TEXT PRIMARY KEY,
                account_id TEXT NOT NULL,
                idea_id TEXT,
                topic TEXT NOT NULL,
                participants_json TEXT NOT NULL,
                world_model_json TEXT NOT NULL,
                world_manifest_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                ended_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_voice_rooms_account
                ON voice_rooms(account_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS room_messages (
                message_id TEXT PRIMARY KEY,
                room_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                sender_key TEXT NOT NULL,
                sender_name TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                provider TEXT NOT NULL DEFAULT '',
                model TEXT NOT NULL DEFAULT '',
                nostr_event_id TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_room_messages_room_seq
                ON room_messages(room_id, seq);

            CREATE TABLE IF NOT EXISTS nostr_events (
                id TEXT PRIMARY KEY,
                pubkey TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                kind INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                stored_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS calls (
                call_id TEXT PRIMARY KEY,
                callee_id TEXT NOT NULL,
                status TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_calls_callee_status
                ON calls(callee_id, status);

            CREATE TABLE IF NOT EXISTS call_signals (
                signal_id TEXT PRIMARY KEY,
                call_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                sender_id TEXT NOT NULL,
                signal_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_call_signals_call_seq
                ON call_signals(call_id, seq);

            CREATE TABLE IF NOT EXISTS email_invites (
                dedupe_key TEXT PRIMARY KEY,
                invite_id TEXT NOT NULL DEFAULT '',
                room_id TEXT NOT NULL,
                recipient_key TEXT NOT NULL,
                accept_token TEXT NOT NULL DEFAULT '',
                sent_at TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_email_invites_room
                ON email_invites(room_id, sent_at DESC);

            CREATE TABLE IF NOT EXISTS twin_training (
                memory_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_twin_training_user_seq
                ON twin_training(user_id, seq DESC);

            CREATE TABLE IF NOT EXISTS external_agents (
                agent_id TEXT PRIMARY KEY,
                account_id TEXT NOT NULL,
                name TEXT NOT NULL,
                short TEXT NOT NULL DEFAULT '',
                role TEXT NOT NULL DEFAULT '',
                org TEXT NOT NULL DEFAULT '',
                bio TEXT NOT NULL DEFAULT '',
                mode TEXT NOT NULL,
                endpoint_url TEXT NOT NULL DEFAULT '',
                endpoint_protocol TEXT NOT NULL DEFAULT 'openai_compatible',
                auth_header_name TEXT NOT NULL DEFAULT 'Authorization',
                secret_key TEXT NOT NULL DEFAULT '',
                upstream_skill_url TEXT NOT NULL DEFAULT '',
                hf_model_id TEXT NOT NULL DEFAULT '',
                model TEXT NOT NULL DEFAULT '',
                tags_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_external_agents_account
                ON external_agents(account_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS prechat_sessions (
                session_id TEXT PRIMARY KEY,
                candidate_key TEXT NOT NULL,
                candidate_name TEXT NOT NULL,
                source_platform TEXT NOT NULL DEFAULT 'corpus',
                intent TEXT NOT NULL,
                mutual_fit_score INTEGER NOT NULL DEFAULT 0,
                verdict TEXT NOT NULL DEFAULT 'worth_exploring',
                model_used TEXT NOT NULL DEFAULT '',
                decision_status TEXT NOT NULL DEFAULT 'pending_review',
                approved_channel TEXT NOT NULL DEFAULT '',
                decision_note TEXT NOT NULL DEFAULT '',
                outreach_sent_at TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_prechat_sessions_created
                ON prechat_sessions(created_at DESC);

            CREATE TABLE IF NOT EXISTS intent_calibrations (
                id TEXT PRIMARY KEY,
                account_id TEXT NOT NULL,
                intent_id TEXT NOT NULL DEFAULT '',
                candidate_key TEXT NOT NULL,
                candidate_name TEXT NOT NULL DEFAULT '',
                verdict TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_intent_calibrations_account
                ON intent_calibrations(account_id, intent_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS bet_ledger (
                bet_id TEXT PRIMARY KEY,
                account_id TEXT NOT NULL,
                intent_id TEXT NOT NULL DEFAULT '',
                intent_title TEXT NOT NULL DEFAULT '',
                candidate_key TEXT NOT NULL DEFAULT '',
                candidate_name TEXT NOT NULL DEFAULT '',
                candidate_org TEXT NOT NULL DEFAULT '',
                playbook_id TEXT NOT NULL DEFAULT '',
                playbook_title TEXT NOT NULL DEFAULT '',
                locked_prob_pct INTEGER NOT NULL,
                locked_prob_low INTEGER NOT NULL,
                locked_prob_high INTEGER NOT NULL,
                outcomes_basis_count INTEGER NOT NULL DEFAULT 0,
                uncertain_label TEXT NOT NULL DEFAULT '',
                expected_value_usd INTEGER NOT NULL DEFAULT 0,
                check_in_date TEXT NOT NULL DEFAULT '',
                facts_snapshot_json TEXT NOT NULL DEFAULT '{}',
                clock_type TEXT NOT NULL DEFAULT 'fast',
                outcome_stage TEXT NOT NULL DEFAULT '',
                outcome_reason TEXT NOT NULL DEFAULT '',
                actor_type TEXT NOT NULL DEFAULT '',
                auditor_name TEXT NOT NULL DEFAULT '',
                outcome_note TEXT NOT NULL DEFAULT '',
                locked_at TEXT NOT NULL,
                settled_at TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_bet_ledger_account
                ON bet_ledger(account_id, locked_at DESC);
            CREATE INDEX IF NOT EXISTS idx_bet_ledger_candidate
                ON bet_ledger(account_id, candidate_key);

            CREATE TRIGGER IF NOT EXISTS trg_bet_ledger_immutable
            BEFORE UPDATE ON bet_ledger
            WHEN NEW.locked_prob_pct IS NOT OLD.locked_prob_pct
              OR NEW.locked_prob_low IS NOT OLD.locked_prob_low
              OR NEW.locked_prob_high IS NOT OLD.locked_prob_high
              OR NEW.facts_snapshot_json IS NOT OLD.facts_snapshot_json
            BEGIN
                SELECT RAISE(
                    ABORT,
                    'bet_ledger locked probabilities and facts snapshot are immutable'
                );
            END;

            CREATE TABLE IF NOT EXISTS approved_materials (
                material_id TEXT PRIMARY KEY,
                account_id TEXT NOT NULL,
                version INTEGER NOT NULL DEFAULT 1,
                topic TEXT NOT NULL,
                approved_answer TEXT NOT NULL,
                source_ref TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_approved_materials_account
                ON approved_materials(account_id, version DESC);

            CREATE TABLE IF NOT EXISTS reception_links (
                token TEXT PRIMARY KEY,
                account_id TEXT NOT NULL,
                owner_name TEXT NOT NULL,
                twin_name TEXT NOT NULL DEFAULT '',
                candidate_key TEXT NOT NULL DEFAULT '',
                candidate_name TEXT NOT NULL DEFAULT '',
                candidate_org TEXT NOT NULL DEFAULT '',
                intent_title TEXT NOT NULL DEFAULT '',
                materials_version INTEGER NOT NULL DEFAULT 1,
                active INTEGER NOT NULL DEFAULT 1,
                mini_twin_claimed_json TEXT NOT NULL DEFAULT '',
                match_score INTEGER NOT NULL DEFAULT 0,
                shared_highlights_json TEXT NOT NULL DEFAULT '[]',
                owner_email TEXT NOT NULL DEFAULT '',
                candidate_email TEXT NOT NULL DEFAULT '',
                counterparty_decision TEXT NOT NULL DEFAULT 'pending',
                counterparty_responded_at TEXT NOT NULL DEFAULT '',
                cc_intro_subject TEXT NOT NULL DEFAULT '',
                cc_intro_body TEXT NOT NULL DEFAULT '',
                cc_intro_status TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_reception_links_account
                ON reception_links(account_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS reception_messages (
                msg_id TEXT PRIMARY KEY,
                token TEXT NOT NULL,
                sender TEXT NOT NULL,
                content TEXT NOT NULL,
                cited_material_id TEXT NOT NULL DEFAULT '',
                cited_source_ref TEXT NOT NULL DEFAULT '',
                escalated_to_owner INTEGER NOT NULL DEFAULT 0,
                owner_reply TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_reception_messages_token
                ON reception_messages(token, created_at ASC);
            """
        )

        # Backfill columns if opening an older SQLite file created before this version
        account_cols = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(accounts)").fetchall()
        }
        if "privy_user_id" not in account_cols:
            conn.execute("ALTER TABLE accounts ADD COLUMN privy_user_id TEXT NOT NULL DEFAULT ''")
        if "wallet_address" not in account_cols:
            conn.execute("ALTER TABLE accounts ADD COLUMN wallet_address TEXT NOT NULL DEFAULT ''")
        if "phone" not in account_cols:
            conn.execute("ALTER TABLE accounts ADD COLUMN phone TEXT NOT NULL DEFAULT ''")
        if "phone_verified_at" not in account_cols:
            conn.execute(
                "ALTER TABLE accounts ADD COLUMN phone_verified_at TEXT NOT NULL DEFAULT ''"
            )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_accounts_privy_user_id ON accounts(privy_user_id)"
        )

        invite_cols = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(email_invites)").fetchall()
        }
        if "invite_id" not in invite_cols:
            conn.execute("ALTER TABLE email_invites ADD COLUMN invite_id TEXT NOT NULL DEFAULT ''")
        if "accept_token" not in invite_cols:
            conn.execute(
                "ALTER TABLE email_invites ADD COLUMN accept_token TEXT NOT NULL DEFAULT ''"
            )

        prechat_cols = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(prechat_sessions)").fetchall()
        }
        for col_name, col_def in (
            ("decision_status", "TEXT NOT NULL DEFAULT 'pending_review'"),
            ("approved_channel", "TEXT NOT NULL DEFAULT ''"),
            ("decision_note", "TEXT NOT NULL DEFAULT ''"),
            ("outreach_sent_at", "TEXT NOT NULL DEFAULT ''"),
            ("updated_at", "TEXT NOT NULL DEFAULT ''"),
        ):
            if col_name not in prechat_cols:
                conn.execute(f"ALTER TABLE prechat_sessions ADD COLUMN {col_name} {col_def}")

        reception_cols = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(reception_links)").fetchall()
        }
        for col_name, col_def in (
            ("match_score", "INTEGER NOT NULL DEFAULT 0"),
            ("shared_highlights_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("owner_email", "TEXT NOT NULL DEFAULT ''"),
            ("candidate_email", "TEXT NOT NULL DEFAULT ''"),
            ("counterparty_decision", "TEXT NOT NULL DEFAULT 'pending'"),
            ("counterparty_responded_at", "TEXT NOT NULL DEFAULT ''"),
            ("cc_intro_subject", "TEXT NOT NULL DEFAULT ''"),
            ("cc_intro_body", "TEXT NOT NULL DEFAULT ''"),
            ("cc_intro_status", "TEXT NOT NULL DEFAULT ''"),
        ):
            if col_name not in reception_cols:
                conn.execute(f"ALTER TABLE reception_links ADD COLUMN {col_name} {col_def}")
        conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Nostr event storage (deduplicated by event id, never inspects content)
    # ------------------------------------------------------------------

    def upsert_nostr_event(self, record: dict[str, Any]) -> tuple[dict[str, Any], bool, int]:
        """Store a Nostr event by id (deduplicating if already present)."""
        event_id = str(record["id"])
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM nostr_events WHERE id = ?",
                (event_id,),
            ).fetchone()
            if row is not None:
                total = int(self._conn.execute("SELECT COUNT(*) FROM nostr_events").fetchone()[0])
                existing: dict[str, Any] = json.loads(row["payload_json"])
                return existing, False, total

            stored = dict(record)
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
            total = int(self._conn.execute("SELECT COUNT(*) FROM nostr_events").fetchone()[0])
            return stored, True, total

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
            rows = self._conn.execute(
                "SELECT payload_json FROM nostr_events ORDER BY created_at DESC, stored_at DESC"
            ).fetchall()

        filtered: list[dict[str, Any]] = []
        for row in rows:
            ev: dict[str, Any] = json.loads(row["payload_json"])
            if pubkey_norm is not None and str(ev.get("pubkey", "")).lower() != pubkey_norm:
                continue
            if kind is not None and int(ev.get("kind", -1)) != kind:
                continue
            if room_id is not None and room_id not in _extract_event_room_ids(ev):
                continue
            filtered.append(ev)
            if len(filtered) >= safe_limit:
                break
        return filtered

    def clear_nostr_events(self) -> int:
        with self._lock:
            count = int(self._conn.execute("SELECT COUNT(*) FROM nostr_events").fetchone()[0])
            self._conn.execute("DELETE FROM nostr_events")
            self._conn.commit()
            return count

    def count_nostr_events(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM nostr_events").fetchone()[0])

    # ------------------------------------------------------------------
    # Call sessions & WebRTC signaling
    # ------------------------------------------------------------------

    def create_call(self, record: dict[str, Any]) -> dict[str, Any]:
        call_id = str(record["call_id"])
        stored = dict(record)
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO calls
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
            return stored

    def get_call(self, call_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM calls WHERE call_id = ?",
                (call_id,),
            ).fetchone()
            if row is None:
                return None
            rec: dict[str, Any] = json.loads(row["payload_json"])
            return rec

    def update_call(self, call_id: str, **updates: Any) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM calls WHERE call_id = ?",
                (call_id,),
            ).fetchone()
            if row is None:
                return None
            rec: dict[str, Any] = json.loads(row["payload_json"])
            rec.update(updates)
            self._conn.execute(
                """
                UPDATE calls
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
            return rec

    def list_pending_calls(self, user_id: str, now: datetime | None = None) -> list[dict[str, Any]]:
        """Return currently ringing, non-expired calls addressed to ``user_id``."""
        current = now or datetime.now(UTC)
        pending: list[dict[str, Any]] = []
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM calls WHERE callee_id = ? AND status = 'ringing'",
                (user_id,),
            ).fetchall()
            expired_ids: list[tuple[str, dict[str, Any]]] = []
            for row in rows:
                rec: dict[str, Any] = json.loads(row["payload_json"])
                expires_raw = rec.get("expires_at")
                if isinstance(expires_raw, str):
                    try:
                        if datetime.fromisoformat(expires_raw) <= current:
                            rec["status"] = "ended"
                            rec["updated_at"] = current.isoformat()
                            expired_ids.append((str(rec["call_id"]), rec))
                            continue
                    except ValueError:
                        pass
                pending.append(rec)

            for call_id, rec in expired_ids:
                self._conn.execute(
                    """
                    UPDATE calls
                    SET status = 'ended', payload_json = ?, updated_at = ?
                    WHERE call_id = ?
                    """,
                    (json.dumps(rec, ensure_ascii=False), rec["updated_at"], call_id),
                )
            if expired_ids:
                self._conn.commit()

        pending.sort(key=lambda c: str(c.get("created_at", "")), reverse=True)
        return pending

    def add_call_signal(self, record: dict[str, Any]) -> dict[str, Any]:
        call_id = str(record["call_id"])
        with self._lock:
            max_seq_row = self._conn.execute(
                "SELECT COALESCE(MAX(seq), 0) FROM call_signals WHERE call_id = ?",
                (call_id,),
            ).fetchone()
            seq = int(max_seq_row[0]) + 1 if max_seq_row else 1
            stored = dict(record)
            stored["seq"] = seq
            self._conn.execute(
                """
                INSERT INTO call_signals
                    (signal_id, call_id, seq, sender_id, signal_type, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(stored["signal_id"]),
                    call_id,
                    seq,
                    str(stored["sender_id"]),
                    str(stored["signal_type"]),
                    json.dumps(stored["payload"], ensure_ascii=False),
                    str(stored["created_at"]),
                ),
            )
            self._conn.commit()
            return stored

    def list_call_signals(
        self,
        call_id: str,
        *,
        after_seq: int = 0,
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT signal_id, call_id, seq, sender_id, signal_type, payload_json, created_at
                FROM call_signals
                WHERE call_id = ? AND seq > ?
                ORDER BY seq ASC
                """,
                (call_id, after_seq),
            ).fetchall()
        return [
            {
                "signal_id": str(r["signal_id"]),
                "call_id": str(r["call_id"]),
                "seq": int(r["seq"]),
                "sender_id": str(r["sender_id"]),
                "signal_type": str(r["signal_type"]),
                "payload": json.loads(r["payload_json"]),
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Accounts, HMAC auth codes, Bearer sessions & twin permissions
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_account(row: sqlite3.Row) -> dict[str, Any]:
        account_id = str(row["account_id"])
        name = str(row["name"])
        twin_suffix = account_id[4:] if account_id.startswith("usr_") else account_id
        phone = str(row["phone"]) if "phone" in row.keys() else ""
        phone_verified_at = (
            str(row["phone_verified_at"]) if "phone_verified_at" in row.keys() else ""
        )
        return {
            "id": account_id,
            "account_id": account_id,
            "user_id": account_id,
            "email": str(row["email"]),
            "phone": phone,
            "phone_verified_at": phone_verified_at,
            "phone_verified": bool(phone_verified_at.strip()),
            "name": name,
            "username": name,
            "twin_id": f"ai_{twin_suffix}",
            "twin_name": str(row["twin_name"]),
            "onboarded": bool(row["onboarded"]),
            "nostr_pubkey": str(row["nostr_pubkey"]),
            "privy_user_id": str(row["privy_user_id"]),
            "wallet_address": str(row["wallet_address"]),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }

    def set_auth_code_hash(
        self,
        email: str,
        code_hash: str,
        ttl_seconds: int = 600,
    ) -> dict[str, Any]:
        """Store or overwrite the HMAC-SHA256 hash of an active auth OTP."""
        email_norm = email.strip().lower()
        now = datetime.now(UTC)
        created_at = now.isoformat()
        expires_at = (now + timedelta(seconds=ttl_seconds)).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO auth_codes (email, code_hash, expires_at, used, created_at)
                VALUES (?, ?, ?, 0, ?)
                """,
                (email_norm, code_hash, expires_at, created_at),
            )
            self._conn.commit()
        return {
            "email": email_norm,
            "code_hash": code_hash,
            "expires_at": expires_at,
            "used": False,
            "created_at": created_at,
        }

    def get_auth_code(self, email: str) -> dict[str, Any] | None:
        email_norm = email.strip().lower()
        with self._lock:
            row = self._conn.execute(
                "SELECT email, code_hash, expires_at, used, created_at "
                "FROM auth_codes WHERE email = ?",
                (email_norm,),
            ).fetchone()
            if row is None:
                return None
            return {
                "email": str(row["email"]),
                "code_hash": str(row["code_hash"]),
                "expires_at": str(row["expires_at"]),
                "used": bool(row["used"]),
                "created_at": str(row["created_at"]),
            }

    def mark_auth_code_used(self, email: str) -> None:
        email_norm = email.strip().lower()
        with self._lock:
            self._conn.execute("UPDATE auth_codes SET used = 1 WHERE email = ?", (email_norm,))
            self._conn.commit()

    def clear_auth_code(self, email: str) -> None:
        email_norm = email.strip().lower()
        with self._lock:
            self._conn.execute("DELETE FROM auth_codes WHERE email = ?", (email_norm,))
            self._conn.commit()

    def get_auth_user(self, account_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM accounts WHERE account_id = ?",
                (account_id,),
            ).fetchone()
            return self._row_to_account(row) if row is not None else None

    def get_auth_user_by_email(self, email: str) -> dict[str, Any] | None:
        email_norm = email.strip().lower()
        if not email_norm:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM accounts WHERE email = ?",
                (email_norm,),
            ).fetchone()
            return self._row_to_account(row) if row is not None else None

    def get_account_by_privy_id(self, privy_user_id: str) -> dict[str, Any] | None:
        pid = privy_user_id.strip()
        if not pid:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM accounts WHERE privy_user_id = ?",
                (pid,),
            ).fetchone()
            return self._row_to_account(row) if row is not None else None

    def upsert_auth_user(self, user: dict[str, Any]) -> dict[str, Any]:
        account_id = str(user.get("account_id") or user.get("user_id") or "")
        email_norm = str(user.get("email", "")).strip().lower()
        now_iso = utc_now_iso()
        with self._lock:
            existing_row = self._conn.execute(
                "SELECT * FROM accounts WHERE account_id = ?",
                (account_id,),
            ).fetchone()
            created_at = (
                str(user.get("created_at") or "")
                or (str(existing_row["created_at"]) if existing_row is not None else now_iso)
            )
            privy_user_id = str(user.get("privy_user_id") or "").strip() or (
                str(existing_row["privy_user_id"]) if existing_row is not None else ""
            )
            wallet_address = str(user.get("wallet_address") or "").strip() or (
                str(existing_row["wallet_address"]) if existing_row is not None else ""
            )
            nostr_pubkey = str(user.get("nostr_pubkey") or "").strip() or (
                str(existing_row["nostr_pubkey"]) if existing_row is not None else ""
            )
            phone = str(user.get("phone") or "").strip() or (
                str(existing_row["phone"]) if existing_row is not None else ""
            )
            phone_verified_at = str(user.get("phone_verified_at") or "").strip() or (
                str(existing_row["phone_verified_at"]) if existing_row is not None else ""
            )
            self._conn.execute(
                """
                INSERT OR REPLACE INTO accounts
                    (account_id, email, name, twin_name, onboarded,
                     nostr_pubkey, privy_user_id, wallet_address,
                     phone, phone_verified_at, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    account_id,
                    email_norm,
                    str(user.get("name", "")),
                    str(user.get("twin_name", "")),
                    1 if user.get("onboarded") else 0,
                    nostr_pubkey,
                    privy_user_id,
                    wallet_address,
                    phone,
                    phone_verified_at,
                    created_at,
                    now_iso,
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM accounts WHERE account_id = ?",
                (account_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_account(row)

    def upsert_privy_account(
        self,
        privy_user_id: str,
        email: str | None = None,
        wallet_address: str | None = None,
        username: str | None = None,
        twin_name: str | None = None,
        nostr_npub: str | None = None,
    ) -> dict[str, Any]:
        """Idempotently map a Privy identity + embedded wallet to one unified account_id."""
        import hashlib

        pid = privy_user_id.strip()
        email_norm = (email or "").strip().lower()
        wallet_clean = (wallet_address or "").strip()
        username_clean = (username or "").strip()
        twin_clean = (twin_name or "").strip()
        nostr_clean = (nostr_npub or "").strip()
        now_iso = utc_now_iso()

        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM accounts WHERE privy_user_id = ?",
                (pid,),
            ).fetchone()
            if row is None and email_norm:
                row = self._conn.execute(
                    "SELECT * FROM accounts WHERE email = ?",
                    (email_norm,),
                ).fetchone()

            if row is not None:
                acc = self._row_to_account(row)
                account_id = acc["account_id"]
                final_email = email_norm or acc["email"]
                final_name = username_clean or acc["name"]
                final_twin = twin_clean or acc["twin_name"]
                final_onboarded = bool(acc["onboarded"] or final_twin)
                final_nostr = nostr_clean or acc["nostr_pubkey"]
                final_wallet = wallet_clean or acc["wallet_address"]
                final_phone = acc["phone"]
                final_phone_verified_at = acc["phone_verified_at"]
                created_at = acc["created_at"]
            else:
                seed = email_norm or pid
                account_id = f"usr_{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:12]}"
                final_email = email_norm
                final_name = username_clean
                final_twin = twin_clean
                final_onboarded = bool(final_twin)
                final_nostr = nostr_clean
                final_wallet = wallet_clean
                final_phone = ""
                final_phone_verified_at = ""
                created_at = now_iso

            self._conn.execute(
                """
                INSERT OR REPLACE INTO accounts
                    (account_id, email, name, twin_name, onboarded,
                     nostr_pubkey, privy_user_id, wallet_address,
                     phone, phone_verified_at, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    account_id,
                    final_email,
                    final_name,
                    final_twin,
                    1 if final_onboarded else 0,
                    final_nostr,
                    pid,
                    final_wallet,
                    final_phone,
                    final_phone_verified_at,
                    created_at,
                    now_iso,
                ),
            )
            self._conn.commit()
            saved = self._conn.execute(
                "SELECT * FROM accounts WHERE account_id = ?",
                (account_id,),
            ).fetchone()
            assert saved is not None
            return self._row_to_account(saved)

    def update_account_profile(
        self,
        account_id: str,
        username: str,
    ) -> dict[str, Any] | None:
        now_iso = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE accounts SET name = ?, updated_at = ? WHERE account_id = ?",
                (username.strip(), now_iso, account_id),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return None
            row = self._conn.execute(
                "SELECT * FROM accounts WHERE account_id = ?",
                (account_id,),
            ).fetchone()
            return self._row_to_account(row) if row is not None else None

    def update_account_phone(
        self,
        account_id: str,
        phone: str,
        verified_at: str,
    ) -> dict[str, Any] | None:
        now_iso = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE accounts
                SET phone = ?, phone_verified_at = ?, updated_at = ?
                WHERE account_id = ?
                """,
                (phone.strip(), verified_at.strip(), now_iso, account_id),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return None
            row = self._conn.execute(
                "SELECT * FROM accounts WHERE account_id = ?",
                (account_id,),
            ).fetchone()
            return self._row_to_account(row) if row is not None else None

    def save_sms_otp(
        self,
        phone: str,
        email: str,
        code_hash: str,
        expires_at: int,
        created_at: int,
    ) -> None:
        """Persist a hashed SMS OTP record for ``phone``."""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sms_otps
                    (phone, email, code_hash, expires_at, created_at, attempts, consumed)
                VALUES (?, ?, ?, ?, ?, 0, 0)
                """,
                (phone.strip(), email.strip().lower(), code_hash, expires_at, created_at),
            )
            self._conn.commit()

    def get_latest_sms_otp(self, phone: str) -> dict[str, Any] | None:
        """Fetch the most recent SMS OTP row for ``phone``."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT id, phone, email, code_hash, expires_at, created_at, attempts, consumed
                FROM sms_otps
                WHERE phone = ?
                ORDER BY created_at DESC, id DESC
                LIMIT 1
                """,
                (phone.strip(),),
            ).fetchone()
            if row is None:
                return None
            return {
                "id": int(row["id"]),
                "phone": str(row["phone"]),
                "email": str(row["email"]),
                "code_hash": str(row["code_hash"]),
                "expires_at": int(row["expires_at"]),
                "created_at": int(row["created_at"]),
                "attempts": int(row["attempts"]),
                "consumed": bool(row["consumed"]),
            }

    def increment_sms_otp_attempts(self, otp_id: int) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sms_otps SET attempts = attempts + 1 WHERE id = ?",
                (otp_id,),
            )
            self._conn.commit()

    def consume_sms_otp(self, otp_id: int) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sms_otps SET consumed = 1 WHERE id = ?",
                (otp_id,),
            )
            self._conn.commit()

    def create_session(
        self,
        *,
        token_hash: str,
        account_id: str,
        ttl_days: int = 30,
    ) -> dict[str, Any]:
        now = datetime.now(UTC)
        created_at = now.isoformat()
        expires_at = (now + timedelta(days=ttl_days)).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO sessions (token_hash, account_id, created_at, expires_at)
                VALUES (?, ?, ?, ?)
                """,
                (token_hash, account_id, created_at, expires_at),
            )
            self._conn.commit()
        return {
            "token_hash": token_hash,
            "account_id": account_id,
            "created_at": created_at,
            "expires_at": expires_at,
        }

    def get_session(self, token_hash: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT token_hash, account_id, created_at, expires_at "
                "FROM sessions WHERE token_hash = ?",
                (token_hash,),
            ).fetchone()
            if row is None:
                return None
            expires_raw = str(row["expires_at"])
            try:
                if datetime.fromisoformat(expires_raw) <= datetime.now(UTC):
                    self._conn.execute(
                        "DELETE FROM sessions WHERE token_hash = ?",
                        (token_hash,),
                    )
                    self._conn.commit()
                    return None
            except ValueError:
                pass
            return {
                "token_hash": str(row["token_hash"]),
                "account_id": str(row["account_id"]),
                "created_at": str(row["created_at"]),
                "expires_at": expires_raw,
            }

    def get_twin_permissions(self, account_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT account_id, scopes_json, actions_json, updated_at "
                "FROM twin_permissions WHERE account_id = ?",
                (account_id,),
            ).fetchone()
            if row is None:
                return None
            return {
                "account_id": str(row["account_id"]),
                "scopes": json.loads(row["scopes_json"]),
                "actions": json.loads(row["actions_json"]),
                "updated_at": str(row["updated_at"]),
            }

    def upsert_twin_permissions(
        self,
        account_id: str,
        scopes: dict[str, bool],
        actions: dict[str, bool],
    ) -> dict[str, Any]:
        updated_at = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO twin_permissions
                    (account_id, scopes_json, actions_json, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    account_id,
                    json.dumps(scopes, ensure_ascii=False),
                    json.dumps(actions, ensure_ascii=False),
                    updated_at,
                ),
            )
            self._conn.commit()
        return {
            "account_id": account_id,
            "scopes": dict(scopes),
            "actions": dict(actions),
            "updated_at": updated_at,
        }

    # ------------------------------------------------------------------
    # Trust Passport commitments (chained SHA-256 ledger)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_commitment(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "commitment_id": str(row["commitment_id"]),
            "account_id": str(row["account_id"]),
            "seq": int(row["seq"]),
            "counterparty": str(row["counterparty"]),
            "amount_usd": float(row["amount_usd"]),
            "criterion": str(row["criterion"]),
            "due_date": str(row["due_date"]),
            "status": str(row["status"]),
            "predicted_prob": float(row["predicted_prob"]),
            "prev_hash": str(row["prev_hash"]),
            "digest_sha256": str(row["digest_sha256"]),
            "created_at": str(row["created_at"]),
            "resolved_at": str(row["resolved_at"]) if row["resolved_at"] is not None else None,
        }

    def list_passport_commitments(self, account_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM passport_commitments WHERE account_id = ? ORDER BY seq ASC",
                (account_id,),
            ).fetchall()
        return [self._row_to_commitment(r) for r in rows]

    def get_passport_commitment(self, commitment_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM passport_commitments WHERE commitment_id = ?",
                (commitment_id,),
            ).fetchone()
            return self._row_to_commitment(row) if row is not None else None

    def get_last_passport_commitment(self, account_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM passport_commitments WHERE account_id = ? "
                "ORDER BY seq DESC LIMIT 1",
                (account_id,),
            ).fetchone()
            return self._row_to_commitment(row) if row is not None else None

    def create_passport_commitment(self, record: dict[str, Any]) -> dict[str, Any]:
        account_id = str(record["account_id"])
        with self._lock:
            max_seq_row = self._conn.execute(
                "SELECT COALESCE(MAX(seq), 0) FROM passport_commitments WHERE account_id = ?",
                (account_id,),
            ).fetchone()
            seq = int(max_seq_row[0]) + 1 if max_seq_row else 1
            self._conn.execute(
                """
                INSERT INTO passport_commitments
                    (commitment_id, account_id, seq, counterparty, amount_usd, criterion,
                     due_date, status, predicted_prob, prev_hash, digest_sha256,
                     created_at, resolved_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(record["commitment_id"]),
                    account_id,
                    seq,
                    str(record["counterparty"]),
                    float(record["amount_usd"]),
                    str(record["criterion"]),
                    str(record["due_date"]),
                    str(record["status"]),
                    float(record["predicted_prob"]),
                    str(record["prev_hash"]),
                    str(record["digest_sha256"]),
                    str(record["created_at"]),
                    record.get("resolved_at"),
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM passport_commitments WHERE commitment_id = ?",
                (str(record["commitment_id"]),),
            ).fetchone()
            assert row is not None
            return self._row_to_commitment(row)

    def update_passport_commitment(
        self,
        commitment_id: str,
        *,
        status: str,
        resolved_at: str,
        digest_sha256: str,
    ) -> dict[str, Any] | None:
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE passport_commitments
                SET status = ?, resolved_at = ?, digest_sha256 = ?
                WHERE commitment_id = ?
                """,
                (status, resolved_at, digest_sha256, commitment_id),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return None
            row = self._conn.execute(
                "SELECT * FROM passport_commitments WHERE commitment_id = ?",
                (commitment_id,),
            ).fetchone()
            return self._row_to_commitment(row) if row is not None else None

    # ------------------------------------------------------------------
    # Persistent voice rooms & chat messages
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_room(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "room_id": str(row["room_id"]),
            "account_id": str(row["account_id"]),
            "idea_id": str(row["idea_id"]) if row["idea_id"] is not None else None,
            "topic": str(row["topic"]),
            "participants": json.loads(row["participants_json"]),
            "world_model": json.loads(row["world_model_json"]),
            "world_manifest_hash": str(row["world_manifest_hash"]),
            "status": str(row["status"]),
            "created_at": str(row["created_at"]),
            "ended_at": str(row["ended_at"]) if row["ended_at"] is not None else None,
        }

    def create_voice_room(self, record: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO voice_rooms
                    (room_id, account_id, idea_id, topic, participants_json,
                     world_model_json, world_manifest_hash, status, created_at, ended_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(record["room_id"]),
                    str(record["account_id"]),
                    record.get("idea_id"),
                    str(record["topic"]),
                    json.dumps(record.get("participants", []), ensure_ascii=False),
                    json.dumps(record.get("world_model", {}), ensure_ascii=False),
                    str(record["world_manifest_hash"]),
                    str(record.get("status", "active")),
                    str(record["created_at"]),
                    record.get("ended_at"),
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM voice_rooms WHERE room_id = ?",
                (str(record["room_id"]),),
            ).fetchone()
            assert row is not None
            return self._row_to_room(row)

    def get_voice_room(self, room_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM voice_rooms WHERE room_id = ?",
                (room_id,),
            ).fetchone()
            return self._row_to_room(row) if row is not None else None

    def list_voice_rooms(
        self,
        *,
        account_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 200))
        with self._lock:
            if account_id is not None:
                rows = self._conn.execute(
                    "SELECT * FROM voice_rooms WHERE account_id = ? "
                    "ORDER BY created_at DESC LIMIT ?",
                    (account_id, safe_limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM voice_rooms ORDER BY created_at DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
        return [self._row_to_room(r) for r in rows]

    def end_voice_room(self, room_id: str) -> dict[str, Any] | None:
        ended_at = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE voice_rooms SET status = 'ended', ended_at = ? WHERE room_id = ?",
                (ended_at, room_id),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return None
            row = self._conn.execute(
                "SELECT * FROM voice_rooms WHERE room_id = ?",
                (room_id,),
            ).fetchone()
            return self._row_to_room(row) if row is not None else None

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> dict[str, Any]:
        message_id = str(row["message_id"])
        return {
            "id": message_id,
            "message_id": message_id,
            "room_id": str(row["room_id"]),
            "seq": int(row["seq"]),
            "sender_key": str(row["sender_key"]),
            "sender_name": str(row["sender_name"]),
            "role": str(row["role"]),
            "content": str(row["content"]),
            "provider": str(row["provider"]),
            "model": str(row["model"]),
            "nostr_event_id": str(row["nostr_event_id"]),
            "created_at": str(row["created_at"]),
        }

    def add_room_message(self, record: dict[str, Any]) -> dict[str, Any]:
        room_id = str(record["room_id"])
        with self._lock:
            max_seq_row = self._conn.execute(
                "SELECT COALESCE(MAX(seq), 0) FROM room_messages WHERE room_id = ?",
                (room_id,),
            ).fetchone()
            seq = int(max_seq_row[0]) + 1 if max_seq_row else 1
            self._conn.execute(
                """
                INSERT INTO room_messages
                    (message_id, room_id, seq, sender_key, sender_name, role,
                     content, provider, model, nostr_event_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(record["message_id"]),
                    room_id,
                    seq,
                    str(record.get("sender_key", "")),
                    str(record.get("sender_name", "")),
                    str(record.get("role", "user")),
                    str(record.get("content", "")),
                    str(record.get("provider", "")),
                    str(record.get("model", "")),
                    str(record.get("nostr_event_id", "")),
                    str(record["created_at"]),
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM room_messages WHERE message_id = ?",
                (str(record["message_id"]),),
            ).fetchone()
            assert row is not None
            return self._row_to_message(row)

    def list_room_messages(
        self,
        room_id: str,
        *,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            if limit is not None:
                rows = self._conn.execute(
                    """
                    SELECT * FROM (
                        SELECT * FROM room_messages
                        WHERE room_id = ?
                        ORDER BY seq DESC
                        LIMIT ?
                    ) ORDER BY seq ASC
                    """,
                    (room_id, max(1, limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM room_messages WHERE room_id = ? ORDER BY seq ASC",
                    (room_id,),
                ).fetchall()
        return [self._row_to_message(r) for r in rows]

    def count_room_messages(self, room_id: str) -> int:
        with self._lock:
            return int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM room_messages WHERE room_id = ?",
                    (room_id,),
                ).fetchone()[0]
            )

    # ------------------------------------------------------------------
    # Email invite receipts (deduplicated by room_id + recipient_key)
    # ------------------------------------------------------------------

    @staticmethod
    def _invite_dedupe_key(room_id: str, recipient_key: str) -> str:
        return f"{room_id}::{recipient_key}"

    def get_email_invite(self, room_id: str, recipient_key: str) -> dict[str, Any] | None:
        key = self._invite_dedupe_key(room_id, recipient_key)
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM email_invites WHERE dedupe_key = ?",
                (key,),
            ).fetchone()
            if row is None:
                return None
            rec: dict[str, Any] = json.loads(row["payload_json"])
            return rec

    def get_email_invite_by_id(self, invite_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM email_invites WHERE invite_id = ?",
                (invite_id,),
            ).fetchone()
            if row is not None:
                rec: dict[str, Any] = json.loads(row["payload_json"])
                return rec
            # Fallback scan for legacy rows lacking invite_id column value
            for r in self._conn.execute("SELECT payload_json FROM email_invites").fetchall():
                candidate: dict[str, Any] = json.loads(r["payload_json"])
                if candidate.get("invite_id") == invite_id:
                    return candidate
            return None

    def update_email_invite(self, invite_id: str, **updates: Any) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT dedupe_key, payload_json FROM email_invites WHERE invite_id = ?",
                (invite_id,),
            ).fetchone()
            dedupe_key: str | None = None
            rec: dict[str, Any] | None = None
            if row is not None:
                dedupe_key = str(row["dedupe_key"])
                rec = json.loads(row["payload_json"])
            else:
                for r in self._conn.execute(
                    "SELECT dedupe_key, payload_json FROM email_invites"
                ).fetchall():
                    candidate: dict[str, Any] = json.loads(r["payload_json"])
                    if candidate.get("invite_id") == invite_id:
                        dedupe_key = str(r["dedupe_key"])
                        rec = candidate
                        break
            if rec is None or dedupe_key is None:
                return None
            rec.update(updates)
            self._conn.execute(
                "UPDATE email_invites SET payload_json = ? WHERE dedupe_key = ?",
                (json.dumps(rec, ensure_ascii=False), dedupe_key),
            )
            self._conn.commit()
            return rec

    def upsert_email_invite(self, record: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        room_id = str(record["room_id"])
        recipient_key = str(record["recipient_key"])
        dedupe_key = self._invite_dedupe_key(room_id, recipient_key)
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM email_invites WHERE dedupe_key = ?",
                (dedupe_key,),
            ).fetchone()
            if row is not None:
                existing: dict[str, Any] = json.loads(row["payload_json"])
                return existing, False

            stored = dict(record)
            self._conn.execute(
                """
                INSERT OR IGNORE INTO email_invites
                    (dedupe_key, invite_id, room_id, recipient_key, accept_token,
                     sent_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dedupe_key,
                    str(stored.get("invite_id", "")),
                    room_id,
                    recipient_key,
                    str(stored.get("accept_token", "")),
                    str(stored.get("sent_at", "")),
                    json.dumps(stored, ensure_ascii=False),
                ),
            )
            self._conn.commit()
            return stored, True

    def list_email_invites(
        self,
        *,
        room_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 500))
        with self._lock:
            if room_id is not None:
                rows = self._conn.execute(
                    "SELECT payload_json FROM email_invites WHERE room_id = ? "
                    "ORDER BY sent_at DESC LIMIT ?",
                    (room_id, safe_limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT payload_json FROM email_invites ORDER BY sent_at DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
        return [json.loads(r["payload_json"]) for r in rows]

    # ------------------------------------------------------------------
    # Twin training memory storage (deduplicated, reverse chronological)
    # ------------------------------------------------------------------

    def add_twin_training_entries(
        self,
        user_id: str,
        records: list[dict[str, Any]],
        limit: int = 50,
    ) -> tuple[int, int, list[dict[str, Any]]]:
        """Deduplicate-insert training entries for ``user_id``."""
        added = 0
        with self._lock:
            max_seq_row = self._conn.execute(
                "SELECT COALESCE(MAX(seq), 0) FROM twin_training"
            ).fetchone()
            next_seq = int(max_seq_row[0]) if max_seq_row else 0

            for record in records:
                memory_id = str(record["memory_id"])
                exists = self._conn.execute(
                    "SELECT 1 FROM twin_training WHERE memory_id = ?",
                    (memory_id,),
                ).fetchone()
                if exists is not None:
                    continue
                next_seq += 1
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO twin_training
                        (memory_id, user_id, seq, created_at, payload_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        memory_id,
                        user_id,
                        next_seq,
                        str(record.get("created_at", "")),
                        json.dumps(record, ensure_ascii=False),
                    ),
                )
                added += 1
            if added > 0:
                self._conn.commit()

            total = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM twin_training WHERE user_id = ?",
                    (user_id,),
                ).fetchone()[0]
            )
            safe_limit = max(1, min(limit, 500))
            rows = self._conn.execute(
                "SELECT payload_json FROM twin_training WHERE user_id = ? "
                "ORDER BY created_at DESC, seq DESC LIMIT ?",
                (user_id, safe_limit),
            ).fetchall()
            return added, total, [json.loads(r["payload_json"]) for r in rows]

    def list_twin_training_entries(
        self,
        user_id: str,
        limit: int = 50,
    ) -> tuple[int, int, int, list[dict[str, Any]]]:
        """Return ``(total_memories, user_conclusions, twin_conclusions, entries_desc)``."""
        safe_limit = max(1, min(limit, 500))
        with self._lock:
            all_rows = self._conn.execute(
                "SELECT payload_json FROM twin_training WHERE user_id = ? "
                "ORDER BY created_at DESC, seq DESC",
                (user_id,),
            ).fetchall()
        all_items: list[dict[str, Any]] = [json.loads(r["payload_json"]) for r in all_rows]
        total = len(all_items)
        user_conclusions = sum(1 for rec in all_items if rec.get("source") == "user")
        twin_conclusions = sum(
            1 for rec in all_items if rec.get("source") in {"twin", "agent"}
        )
        return total, user_conclusions, twin_conclusions, all_items[:safe_limit]

    def delete_twin_training(self, entry_id: str) -> bool:
        """Delete a twin training entry by ``memory_id``; return True if removed."""
        cleaned = entry_id.strip()
        if not cleaned:
            return False
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM twin_training WHERE memory_id = ?",
                (cleaned,),
            )
            deleted = cur.rowcount > 0
            if deleted:
                self._conn.commit()
            return deleted

    # ------------------------------------------------------------------
    # Custom external trained agents registry (secret never exposed in lists)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_external_agent(
        row: sqlite3.Row,
        *,
        include_secret: bool = False,
    ) -> dict[str, Any]:
        agent_id = str(row["agent_id"])
        mode = str(row["mode"])
        runtime_map = {
            "endpoint": "external_endpoint",
            "github_skill": "github_skill",
            "hf_model": "hf_weights",
        }
        hf_model_id = str(row["hf_model_id"])
        secret = str(row["secret_key"])
        out: dict[str, Any] = {
            "agent_id": agent_id,
            "id": agent_id,
            "key": f"custom:{agent_id}",
            "account_id": str(row["account_id"]),
            "name": str(row["name"]),
            "short": str(row["short"]) or str(row["name"])[:18],
            "role": str(row["role"]),
            "org": str(row["org"]),
            "bio": str(row["bio"]),
            "mode": mode,
            "runtime_type": runtime_map.get(mode, "external_endpoint"),
            "endpoint_url": str(row["endpoint_url"]),
            "endpoint_protocol": str(row["endpoint_protocol"]),
            "auth_header_name": str(row["auth_header_name"]),
            "has_secret": bool(secret),
            "upstream_skill_url": str(row["upstream_skill_url"]),
            "hf_model_id": hf_model_id,
            "hf_url": f"https://huggingface.co/{hf_model_id}" if hf_model_id else "",
            "model": str(row["model"]),
            "tags": json.loads(row["tags_json"]),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }
        if include_secret:
            out["secret_key"] = secret
        return out

    def create_external_agent(self, record: dict[str, Any]) -> dict[str, Any]:
        agent_id = str(record["agent_id"])
        now_iso = utc_now_iso()
        created_at = str(record.get("created_at") or now_iso)
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO external_agents
                    (agent_id, account_id, name, short, role, org, bio, mode,
                     endpoint_url, endpoint_protocol, auth_header_name, secret_key,
                     upstream_skill_url, hf_model_id, model, tags_json,
                     created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    agent_id,
                    str(record.get("account_id", "me")),
                    str(record["name"]),
                    str(record.get("short", "")),
                    str(record.get("role", "")),
                    str(record.get("org", "")),
                    str(record.get("bio", "")),
                    str(record["mode"]),
                    str(record.get("endpoint_url", "")),
                    str(record.get("endpoint_protocol", "openai_compatible")),
                    str(record.get("auth_header_name", "Authorization")),
                    str(record.get("secret_key", "")),
                    str(record.get("upstream_skill_url", "")),
                    str(record.get("hf_model_id", "")),
                    str(record.get("model", "")),
                    json.dumps(record.get("tags", []), ensure_ascii=False),
                    created_at,
                    now_iso,
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM external_agents WHERE agent_id = ?",
                (agent_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_external_agent(row, include_secret=False)

    def list_external_agents(
        self,
        *,
        account_id: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            if account_id is not None:
                rows = self._conn.execute(
                    "SELECT * FROM external_agents WHERE account_id = ? ORDER BY created_at DESC",
                    (account_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM external_agents ORDER BY created_at DESC"
                ).fetchall()
        return [self._row_to_external_agent(r, include_secret=False) for r in rows]

    def get_external_agent(
        self,
        agent_id_or_key: str,
        *,
        include_secret: bool = False,
    ) -> dict[str, Any] | None:
        clean = agent_id_or_key.strip()
        if clean.startswith("custom:"):
            clean = clean[len("custom:") :]
        if not clean:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM external_agents WHERE agent_id = ?",
                (clean,),
            ).fetchone()
            return (
                self._row_to_external_agent(row, include_secret=include_secret)
                if row is not None
                else None
            )

    def delete_external_agent(self, agent_id: str) -> bool:
        clean = agent_id.strip()
        if clean.startswith("custom:"):
            clean = clean[len("custom:") :]
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM external_agents WHERE agent_id = ?",
                (clean,),
            )
            self._conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Twin-to-Twin Pre-Qualification sessions (Deal Orderbook)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_prechat_session(row: sqlite3.Row) -> dict[str, Any]:
        rec: dict[str, Any] = json.loads(row["payload_json"])
        decision_status = str(row["decision_status"] or rec.get("decision_status") or "")
        rec["decision_status"] = decision_status or "pending_review"
        rec["approved_channel"] = str(
            row["approved_channel"] or rec.get("approved_channel") or ""
        )
        rec["decision_note"] = str(row["decision_note"] or rec.get("decision_note") or "")
        rec["outreach_sent_at"] = str(
            row["outreach_sent_at"] or rec.get("outreach_sent_at") or ""
        )
        rec["updated_at"] = str(
            row["updated_at"] or rec.get("updated_at") or rec.get("created_at") or ""
        )
        return rec

    def save_prechat_session(self, record: dict[str, Any]) -> dict[str, Any]:
        """Persist a completed Twin-to-Twin pre-qualification session."""
        session_id = str(record["session_id"])
        stored = dict(record)
        raw_candidate = stored.get("candidate")
        candidate: dict[str, Any] = raw_candidate if isinstance(raw_candidate, dict) else {}
        raw_assessment = stored.get("assessment")
        assessment: dict[str, Any] = raw_assessment if isinstance(raw_assessment, dict) else {}
        created_at = str(stored.get("created_at") or utc_now_iso())
        decision_status = str(stored.get("decision_status") or "pending_review")
        approved_channel = str(stored.get("approved_channel") or "")
        decision_note = str(stored.get("decision_note") or "")
        outreach_sent_at = str(stored.get("outreach_sent_at") or "")
        updated_at = str(stored.get("updated_at") or created_at)
        stored["created_at"] = created_at
        stored["decision_status"] = decision_status
        stored["approved_channel"] = approved_channel
        stored["decision_note"] = decision_note
        stored["outreach_sent_at"] = outreach_sent_at
        stored["updated_at"] = updated_at
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO prechat_sessions
                    (session_id, candidate_key, candidate_name, source_platform, intent,
                     mutual_fit_score, verdict, model_used, decision_status, approved_channel,
                     decision_note, outreach_sent_at, updated_at, created_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    str(candidate.get("key", stored.get("candidate_key", ""))),
                    str(candidate.get("name", stored.get("candidate_name", ""))),
                    str(candidate.get("source_platform", stored.get("source_platform", "corpus"))),
                    str(stored.get("intent", "")),
                    int(assessment.get("mutual_fit_score", 0)),
                    str(assessment.get("verdict", "worth_exploring")),
                    str(stored.get("model_used", "")),
                    decision_status,
                    approved_channel,
                    decision_note,
                    outreach_sent_at,
                    updated_at,
                    created_at,
                    json.dumps(stored, ensure_ascii=False),
                ),
            )
            self._conn.commit()
        return stored

    def update_prechat_decision(
        self,
        session_id: str,
        decision_status: str,
        approved_channel: str = "",
        decision_note: str = "",
        outreach_sent: bool = False,
    ) -> dict[str, Any] | None:
        """Persist a Double Opt-In user decision on a Twin-to-Twin prechat session."""
        now_iso = utc_now_iso()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT decision_status, approved_channel, decision_note,
                       outreach_sent_at, updated_at, payload_json
                FROM prechat_sessions
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
            if row is None:
                return None

            rec = self._row_to_prechat_session(row)
            final_channel = approved_channel.strip() or str(rec.get("approved_channel") or "")
            final_note = decision_note.strip() if decision_note.strip() else str(
                rec.get("decision_note") or ""
            )
            final_outreach_at = (
                now_iso if outreach_sent else str(rec.get("outreach_sent_at") or "")
            )

            rec["decision_status"] = decision_status
            rec["approved_channel"] = final_channel
            rec["decision_note"] = final_note
            rec["outreach_sent_at"] = final_outreach_at
            rec["updated_at"] = now_iso

            self._conn.execute(
                """
                UPDATE prechat_sessions
                SET decision_status = ?,
                    approved_channel = ?,
                    decision_note = ?,
                    outreach_sent_at = ?,
                    updated_at = ?,
                    payload_json = ?
                WHERE session_id = ?
                """,
                (
                    decision_status,
                    final_channel,
                    final_note,
                    final_outreach_at,
                    now_iso,
                    json.dumps(rec, ensure_ascii=False),
                    session_id,
                ),
            )
            self._conn.commit()
            return rec

    def list_prechat_sessions(self, *, limit: int = 30) -> list[dict[str, Any]]:
        """Return recent Twin-to-Twin pre-qualification sessions sorted newest first."""
        safe_limit = max(1, min(limit, 200))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT decision_status, approved_channel, decision_note,
                       outreach_sent_at, updated_at, payload_json
                FROM prechat_sessions
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [self._row_to_prechat_session(r) for r in rows]

    def get_prechat_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT decision_status, approved_channel, decision_note,
                       outreach_sent_at, updated_at, payload_json
                FROM prechat_sessions
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
            if row is None:
                return None
            return self._row_to_prechat_session(row)

    # ------------------------------------------------------------------
    # Intent Calibration Trials
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_intent_calibration(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": str(row["id"]),
            "account_id": str(row["account_id"]),
            "intent_id": str(row["intent_id"]),
            "candidate_key": str(row["candidate_key"]),
            "candidate_name": str(row["candidate_name"]),
            "verdict": str(row["verdict"]),
            "reason": str(row["reason"]),
            "created_at": str(row["created_at"]),
        }

    def save_intent_calibrations(
        self,
        *,
        account_id: str,
        intent_id: str,
        records: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Persist calibration verdicts for an account + intent (upsert per candidate_key)."""
        saved: list[dict[str, Any]] = []
        now_iso = utc_now_iso()
        with self._lock:
            for item in records:
                cal_id = str(item["id"])
                cand_key = str(item["candidate_key"])
                cand_name = str(item.get("candidate_name", ""))
                verdict = str(item["verdict"])
                reason = str(item.get("reason", ""))
                created_at = str(item.get("created_at") or now_iso)
                self._conn.execute(
                    """
                    DELETE FROM intent_calibrations
                    WHERE account_id = ? AND intent_id = ? AND candidate_key = ?
                    """,
                    (account_id, intent_id, cand_key),
                )
                self._conn.execute(
                    """
                    INSERT INTO intent_calibrations
                        (id, account_id, intent_id, candidate_key, candidate_name,
                         verdict, reason, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cal_id,
                        account_id,
                        intent_id,
                        cand_key,
                        cand_name,
                        verdict,
                        reason,
                        created_at,
                    ),
                )
                saved.append(
                    {
                        "id": cal_id,
                        "account_id": account_id,
                        "intent_id": intent_id,
                        "candidate_key": cand_key,
                        "candidate_name": cand_name,
                        "verdict": verdict,
                        "reason": reason,
                        "created_at": created_at,
                    }
                )
            self._conn.commit()
        return saved

    def list_intent_calibrations(
        self,
        *,
        account_id: str,
        intent_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 500))
        with self._lock:
            if intent_id is not None:
                rows = self._conn.execute(
                    """
                    SELECT * FROM intent_calibrations
                    WHERE account_id = ? AND intent_id = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (account_id, intent_id, safe_limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM intent_calibrations
                    WHERE account_id = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (account_id, safe_limit),
                ).fetchall()
        return [self._row_to_intent_calibration(r) for r in rows]

    # ------------------------------------------------------------------
    # Immutable Bet Ledger (locked forecasts + facts snapshot cannot mutate)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_bet(row: sqlite3.Row) -> dict[str, Any]:
        raw_facts = str(row["facts_snapshot_json"] or "{}")
        try:
            parsed_facts: Any = json.loads(raw_facts)
        except ValueError:
            parsed_facts = {}
        return {
            "bet_id": str(row["bet_id"]),
            "account_id": str(row["account_id"]),
            "intent_id": str(row["intent_id"]),
            "intent_title": str(row["intent_title"]),
            "candidate_key": str(row["candidate_key"]),
            "candidate_name": str(row["candidate_name"]),
            "candidate_org": str(row["candidate_org"]),
            "playbook_id": str(row["playbook_id"]),
            "playbook_title": str(row["playbook_title"]),
            "locked_prob_pct": int(row["locked_prob_pct"]),
            "locked_prob_low": int(row["locked_prob_low"]),
            "locked_prob_high": int(row["locked_prob_high"]),
            "outcomes_basis_count": int(row["outcomes_basis_count"]),
            "uncertain_label": str(row["uncertain_label"]),
            "expected_value_usd": int(row["expected_value_usd"]),
            "check_in_date": str(row["check_in_date"]),
            "facts_snapshot_json": raw_facts,
            "facts_snapshot": parsed_facts,
            "clock_type": str(row["clock_type"]),
            "outcome_stage": str(row["outcome_stage"]),
            "outcome_reason": str(row["outcome_reason"]),
            "actor_type": str(row["actor_type"]),
            "auditor_name": str(row["auditor_name"]),
            "outcome_note": str(row["outcome_note"]),
            "locked_at": str(row["locked_at"]),
            "settled_at": str(row["settled_at"]),
        }

    def create_bet(self, record: dict[str, Any]) -> dict[str, Any]:
        """Immutably insert a new locked bet into ``bet_ledger`` (never overwrites)."""
        bet_id = str(record["bet_id"])
        locked_at = str(record.get("locked_at") or utc_now_iso())
        facts_json = record.get("facts_snapshot_json")
        if not isinstance(facts_json, str):
            facts_json = json.dumps(
                record.get("facts_snapshot", {}),
                sort_keys=True,
                ensure_ascii=False,
            )
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO bet_ledger
                    (bet_id, account_id, intent_id, intent_title, candidate_key,
                     candidate_name, candidate_org, playbook_id, playbook_title,
                     locked_prob_pct, locked_prob_low, locked_prob_high,
                     outcomes_basis_count, uncertain_label, expected_value_usd,
                     check_in_date, facts_snapshot_json, clock_type,
                     outcome_stage, outcome_reason, actor_type, auditor_name,
                     outcome_note, locked_at, settled_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    bet_id,
                    str(record.get("account_id", "me")),
                    str(record.get("intent_id", "")),
                    str(record.get("intent_title", "")),
                    str(record.get("candidate_key", "")),
                    str(record.get("candidate_name", "")),
                    str(record.get("candidate_org", "")),
                    str(record.get("playbook_id", "")),
                    str(record.get("playbook_title", "")),
                    int(record["locked_prob_pct"]),
                    int(record["locked_prob_low"]),
                    int(record["locked_prob_high"]),
                    int(record.get("outcomes_basis_count", 0)),
                    str(record.get("uncertain_label", "")),
                    int(record.get("expected_value_usd", 0)),
                    str(record.get("check_in_date", "")),
                    facts_json,
                    str(record.get("clock_type", "fast")),
                    "",
                    "",
                    "",
                    "",
                    "",
                    locked_at,
                    "",
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM bet_ledger WHERE bet_id = ?",
                (bet_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_bet(row)

    def get_bet(self, bet_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM bet_ledger WHERE bet_id = ?",
                (bet_id,),
            ).fetchone()
            return self._row_to_bet(row) if row is not None else None

    def list_bets(
        self,
        *,
        account_id: str | None = None,
        intent_id: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 500))
        with self._lock:
            if account_id is not None and intent_id is not None:
                rows = self._conn.execute(
                    """
                    SELECT * FROM bet_ledger
                    WHERE account_id = ? AND intent_id = ?
                    ORDER BY locked_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (account_id, intent_id, safe_limit),
                ).fetchall()
            elif account_id is not None:
                rows = self._conn.execute(
                    """
                    SELECT * FROM bet_ledger
                    WHERE account_id = ?
                    ORDER BY locked_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (account_id, safe_limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM bet_ledger
                    ORDER BY locked_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (safe_limit,),
                ).fetchall()
        return [self._row_to_bet(r) for r in rows]

    def count_settled_bets(
        self,
        *,
        account_id: str,
        playbook_id: str | None = None,
    ) -> int:
        with self._lock:
            if playbook_id is not None:
                row = self._conn.execute(
                    """
                    SELECT COUNT(*) FROM bet_ledger
                    WHERE account_id = ? AND playbook_id = ? AND outcome_stage != ''
                    """,
                    (account_id, playbook_id),
                ).fetchone()
            else:
                row = self._conn.execute(
                    """
                    SELECT COUNT(*) FROM bet_ledger
                    WHERE account_id = ? AND outcome_stage != ''
                    """,
                    (account_id,),
                ).fetchone()
            return int(row[0]) if row is not None else 0

    def has_candidate_bet(self, *, account_id: str, candidate_key: str) -> bool:
        clean_key = candidate_key.strip()
        if not clean_key:
            return False
        with self._lock:
            row = self._conn.execute(
                """
                SELECT 1 FROM bet_ledger
                WHERE account_id = ? AND candidate_key = ?
                LIMIT 1
                """,
                (account_id, clean_key),
            ).fetchone()
            return row is not None

    def settle_bet_outcome(
        self,
        bet_id: str,
        *,
        outcome_stage: str,
        outcome_reason: str,
        actor_type: str,
        auditor_name: str = "",
        outcome_note: str = "",
        settled_at: str | None = None,
    ) -> dict[str, Any] | None:
        """Record a real outcome without ever mutating locked forecast or facts columns."""
        ts = settled_at or utc_now_iso()
        with self._lock:
            existing = self._conn.execute(
                "SELECT bet_id FROM bet_ledger WHERE bet_id = ?",
                (bet_id,),
            ).fetchone()
            if existing is None:
                return None
            self._conn.execute(
                """
                UPDATE bet_ledger
                SET outcome_stage = ?,
                    outcome_reason = ?,
                    actor_type = ?,
                    auditor_name = ?,
                    outcome_note = ?,
                    settled_at = ?
                WHERE bet_id = ?
                """,
                (
                    outcome_stage,
                    outcome_reason,
                    actor_type,
                    auditor_name,
                    outcome_note,
                    ts,
                    bet_id,
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM bet_ledger WHERE bet_id = ?",
                (bet_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_bet(row)

    # ------------------------------------------------------------------
    # Approved Materials Vault (Versioned per Account)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_approved_material(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "material_id": str(row["material_id"]),
            "account_id": str(row["account_id"]),
            "version": int(row["version"]),
            "topic": str(row["topic"]),
            "approved_answer": str(row["approved_answer"]),
            "source_ref": str(row["source_ref"]),
            "updated_at": str(row["updated_at"]),
        }

    def get_approved_materials_version(self, account_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(version), 0) FROM approved_materials WHERE account_id = ?",
                (account_id,),
            ).fetchone()
            return int(row[0]) if row is not None else 0

    def list_approved_materials(self, account_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM approved_materials
                WHERE account_id = ?
                ORDER BY rowid ASC
                """,
                (account_id,),
            ).fetchall()
        return [self._row_to_approved_material(r) for r in rows]

    def upsert_approved_materials(
        self,
        account_id: str,
        items: list[dict[str, Any]],
        *,
        replace_all: bool = False,
    ) -> tuple[int, list[dict[str, Any]]]:
        """Upsert approved vault items and auto-increment the account's materials version."""
        now_iso = utc_now_iso()
        with self._lock:
            cur_row = self._conn.execute(
                "SELECT COALESCE(MAX(version), 0) FROM approved_materials WHERE account_id = ?",
                (account_id,),
            ).fetchone()
            next_version = (int(cur_row[0]) if cur_row is not None else 0) + 1

            if replace_all:
                self._conn.execute(
                    "DELETE FROM approved_materials WHERE account_id = ?",
                    (account_id,),
                )

            for item in items:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO approved_materials
                        (material_id, account_id, version, topic, approved_answer,
                         source_ref, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(item["material_id"]),
                        account_id,
                        next_version,
                        str(item["topic"]),
                        str(item["approved_answer"]),
                        str(item.get("source_ref", "")),
                        now_iso,
                    ),
                )

            # Synchronize version across all active items for this account
            self._conn.execute(
                "UPDATE approved_materials SET version = ? WHERE account_id = ?",
                (next_version, account_id),
            )
            self._conn.commit()
            rows = self._conn.execute(
                """
                SELECT * FROM approved_materials
                WHERE account_id = ?
                ORDER BY rowid ASC
                """,
                (account_id,),
            ).fetchall()
        return next_version, [self._row_to_approved_material(r) for r in rows]

    # ------------------------------------------------------------------
    # Invite-Only Reception Links & Messages
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_reception_link(row: sqlite3.Row) -> dict[str, Any]:
        raw_mini = str(row["mini_twin_claimed_json"] or "").strip()
        mini_twin: dict[str, Any] | None = None
        if raw_mini:
            try:
                parsed = json.loads(raw_mini)
                if isinstance(parsed, dict):
                    mini_twin = parsed
            except ValueError:
                mini_twin = None

        keys = set(row.keys())
        raw_highlights = (
            str(row["shared_highlights_json"] or "[]")
            if "shared_highlights_json" in keys
            else "[]"
        )
        shared_highlights: list[str] = []
        if raw_highlights.strip():
            try:
                parsed_hl = json.loads(raw_highlights)
                if isinstance(parsed_hl, list):
                    shared_highlights = [
                        str(item).strip()
                        for item in parsed_hl
                        if isinstance(item, str) and item.strip()
                    ]
            except ValueError:
                shared_highlights = []

        return {
            "token": str(row["token"]),
            "account_id": str(row["account_id"]),
            "owner_name": str(row["owner_name"]),
            "twin_name": str(row["twin_name"]),
            "candidate_key": str(row["candidate_key"]),
            "candidate_name": str(row["candidate_name"]),
            "candidate_org": str(row["candidate_org"]),
            "intent_title": str(row["intent_title"]),
            "materials_version": int(row["materials_version"]),
            "active": bool(row["active"]),
            "mini_twin_claimed_json": raw_mini,
            "mini_twin_claimed": mini_twin,
            "match_score": int(row["match_score"] or 0) if "match_score" in keys else 0,
            "shared_highlights_json": raw_highlights,
            "shared_highlights": shared_highlights,
            "owner_email": str(row["owner_email"] or "") if "owner_email" in keys else "",
            "candidate_email": (
                str(row["candidate_email"] or "") if "candidate_email" in keys else ""
            ),
            "counterparty_decision": (
                str(row["counterparty_decision"] or "pending")
                if "counterparty_decision" in keys
                else "pending"
            ),
            "counterparty_responded_at": (
                str(row["counterparty_responded_at"] or "")
                if "counterparty_responded_at" in keys
                else ""
            ),
            "cc_intro_subject": (
                str(row["cc_intro_subject"] or "") if "cc_intro_subject" in keys else ""
            ),
            "cc_intro_body": str(row["cc_intro_body"] or "") if "cc_intro_body" in keys else "",
            "cc_intro_status": (
                str(row["cc_intro_status"] or "") if "cc_intro_status" in keys else ""
            ),
            "created_at": str(row["created_at"]),
        }

    def create_reception_link(self, record: dict[str, Any]) -> dict[str, Any]:
        token = str(record["token"])
        created_at = str(record.get("created_at") or utc_now_iso())
        if "shared_highlights_json" in record and isinstance(record["shared_highlights_json"], str):
            shared_highlights_json = record["shared_highlights_json"]
        else:
            raw_hl = record.get("shared_highlights")
            hl_list = (
                [str(item).strip() for item in raw_hl if isinstance(item, str) and item.strip()]
                if isinstance(raw_hl, list)
                else []
            )
            shared_highlights_json = json.dumps(hl_list, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO reception_links
                    (token, account_id, owner_name, twin_name, candidate_key,
                     candidate_name, candidate_org, intent_title, materials_version,
                     active, mini_twin_claimed_json, match_score, shared_highlights_json,
                     owner_email, candidate_email, counterparty_decision,
                     counterparty_responded_at, cc_intro_subject, cc_intro_body,
                     cc_intro_status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    token,
                    str(record.get("account_id", "me")),
                    str(record["owner_name"]),
                    str(record.get("twin_name", "AI Twin")),
                    str(record.get("candidate_key", "")),
                    str(record.get("candidate_name", "")),
                    str(record.get("candidate_org", "")),
                    str(record.get("intent_title", "")),
                    int(record.get("materials_version", 1)),
                    1 if record.get("active", True) else 0,
                    str(record.get("mini_twin_claimed_json", "")),
                    int(record.get("match_score", 0) or 0),
                    shared_highlights_json,
                    str(record.get("owner_email", "")),
                    str(record.get("candidate_email", "")),
                    str(record.get("counterparty_decision", "pending") or "pending"),
                    str(record.get("counterparty_responded_at", "")),
                    str(record.get("cc_intro_subject", "")),
                    str(record.get("cc_intro_body", "")),
                    str(record.get("cc_intro_status", "")),
                    created_at,
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM reception_links WHERE token = ?",
                (token,),
            ).fetchone()
            assert row is not None
            return self._row_to_reception_link(row)

    def get_reception_link(self, token: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM reception_links WHERE token = ?",
                (token,),
            ).fetchone()
            return self._row_to_reception_link(row) if row is not None else None

    def list_reception_links(
        self,
        *,
        account_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 500))
        with self._lock:
            if account_id is not None:
                rows = self._conn.execute(
                    """
                    SELECT * FROM reception_links
                    WHERE account_id = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (account_id, safe_limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM reception_links
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (safe_limit,),
                ).fetchall()
        return [self._row_to_reception_link(r) for r in rows]

    def revoke_reception_link(self, token: str) -> dict[str, Any] | None:
        with self._lock:
            existing = self._conn.execute(
                "SELECT token FROM reception_links WHERE token = ?",
                (token,),
            ).fetchone()
            if existing is None:
                return None
            self._conn.execute(
                "UPDATE reception_links SET active = 0 WHERE token = ?",
                (token,),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM reception_links WHERE token = ?",
                (token,),
            ).fetchone()
            assert row is not None
            return self._row_to_reception_link(row)

    def save_reception_mini_twin(
        self,
        token: str,
        mini_twin: dict[str, Any],
    ) -> dict[str, Any] | None:
        serialized = json.dumps(mini_twin, ensure_ascii=False)
        with self._lock:
            existing = self._conn.execute(
                "SELECT token FROM reception_links WHERE token = ?",
                (token,),
            ).fetchone()
            if existing is None:
                return None
            self._conn.execute(
                "UPDATE reception_links SET mini_twin_claimed_json = ? WHERE token = ?",
                (serialized, token),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM reception_links WHERE token = ?",
                (token,),
            ).fetchone()
            assert row is not None
            return self._row_to_reception_link(row)

    def update_reception_response(
        self,
        token: str,
        *,
        counterparty_decision: str,
        counterparty_responded_at: str,
        candidate_email: str | None = None,
        cc_intro_subject: str = "",
        cc_intro_body: str = "",
        cc_intro_status: str = "",
    ) -> dict[str, Any] | None:
        with self._lock:
            existing = self._conn.execute(
                "SELECT candidate_email FROM reception_links WHERE token = ?",
                (token,),
            ).fetchone()
            if existing is None:
                return None
            resolved_candidate_email = (
                candidate_email.strip()
                if candidate_email is not None and candidate_email.strip()
                else str(existing["candidate_email"] or "")
            )
            self._conn.execute(
                """
                UPDATE reception_links
                SET counterparty_decision = ?,
                    counterparty_responded_at = ?,
                    candidate_email = ?,
                    cc_intro_subject = ?,
                    cc_intro_body = ?,
                    cc_intro_status = ?
                WHERE token = ?
                """,
                (
                    counterparty_decision,
                    counterparty_responded_at,
                    resolved_candidate_email,
                    cc_intro_subject,
                    cc_intro_body,
                    cc_intro_status,
                    token,
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM reception_links WHERE token = ?",
                (token,),
            ).fetchone()
            assert row is not None
            return self._row_to_reception_link(row)

    @staticmethod
    def _row_to_reception_message(row: sqlite3.Row) -> dict[str, Any]:
        sender = str(row["sender"])
        return {
            "msg_id": str(row["msg_id"]),
            "token": str(row["token"]),
            "sender": sender,
            "role": sender,
            "content": str(row["content"]),
            "cited_material_id": str(row["cited_material_id"]) or None,
            "cited_source_ref": str(row["cited_source_ref"]) or None,
            "escalated_to_owner": bool(row["escalated_to_owner"]),
            "owner_reply": str(row["owner_reply"]),
            "created_at": str(row["created_at"]),
        }

    def add_reception_message(self, record: dict[str, Any]) -> dict[str, Any]:
        msg_id = str(record["msg_id"])
        created_at = str(record.get("created_at") or utc_now_iso())
        sender = str(record.get("sender") or record.get("role") or "guest")
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO reception_messages
                    (msg_id, token, sender, content, cited_material_id,
                     cited_source_ref, escalated_to_owner, owner_reply, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    str(record["token"]),
                    sender,
                    str(record["content"]),
                    str(record.get("cited_material_id") or ""),
                    str(record.get("cited_source_ref") or ""),
                    1 if record.get("escalated_to_owner") else 0,
                    str(record.get("owner_reply") or ""),
                    created_at,
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM reception_messages WHERE msg_id = ?",
                (msg_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_reception_message(row)

    def list_reception_messages(
        self,
        token: str,
        *,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 500))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM reception_messages
                WHERE token = ?
                ORDER BY created_at ASC, rowid ASC
                LIMIT ?
                """,
                (token, safe_limit),
            ).fetchall()
        return [self._row_to_reception_message(r) for r in rows]
