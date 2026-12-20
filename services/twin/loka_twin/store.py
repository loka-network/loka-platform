"""Storage, behind one interface with two backends.

Postgres is the deployment target; the in-memory backend exists so the service runs, and the
whole flow can be exercised, before a database or a model is reachable. That mirrors how the
rest of this repo treats its backends, and it is also the only way the API contract could be
frozen today while the model side is still a document.

The one rule both backends enforce identically: a judgment, once written, cannot be changed.
In Postgres a trigger refuses the write; here the method simply does not exist. Both are the
same promise, and it is the promise the whole record rests on.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from threading import Lock
from typing import Any

Row = dict[str, Any]


def _now() -> datetime:
    return datetime.now(timezone.utc)


class SealViolation(RuntimeError):
    """An attempt to alter a sealed judgment."""


class Store(ABC):
    """What the service needs of a database, and nothing more."""

    # twins ───────────────────────────────────────────────────────────────────────────────
    @abstractmethod
    def create_twin(self, row: Row) -> None: ...
    @abstractmethod
    def get_twin(self, twin_id: str) -> Row | None: ...
    @abstractmethod
    def list_twins(self, *, owner_subject: str | None = None) -> list[Row]: ...
    @abstractmethod
    def update_profile(self, twin_id: str, profile: Row, resident_context: str) -> None: ...

    # grants ──────────────────────────────────────────────────────────────────────────────
    @abstractmethod
    def set_grant(self, twin_id: str, scope: str, granted: bool) -> None: ...
    @abstractmethod
    def list_grants(self, twin_id: str) -> list[Row]: ...

    # ontology ────────────────────────────────────────────────────────────────────────────
    @abstractmethod
    def put_ontology(self, row: Row) -> int: ...
    @abstractmethod
    def get_ontology(self, twin_id: str, version: int | None = None) -> Row | None: ...

    # contexts ────────────────────────────────────────────────────────────────────────────
    @abstractmethod
    def add_context(self, row: Row) -> None: ...
    @abstractmethod
    def save_brief(self, row: Row, *, refresh: bool) -> bool:
        """Atomically publish once, or refresh changed content on explicit request."""
    @abstractmethod
    def get_context(self, context_id: str) -> Row | None: ...
    @abstractmethod
    def list_contexts(self, twin_id: str, *, trigger: str | None = None,
                      limit: int = 200) -> list[Row]: ...
    @abstractmethod
    def set_context_reply(self, context_id: str, reply: Row) -> None:
        """Keep the answer it gave on the context it answered. Contexts are not sealed;
        judgments are, which is why a reply with no claim in it lives here and not there."""

    # judgments ───────────────────────────────────────────────────────────────────────────
    @abstractmethod
    def add_judgment(self, row: Row) -> None: ...
    @abstractmethod
    def get_judgment(self, judgment_id: str) -> Row | None: ...
    @abstractmethod
    def list_judgments(
        self, twin_id: str, *, since: datetime | None = None, spoke: bool | None = None
    ) -> list[Row]: ...
    @abstractmethod
    def count_spoken_since(self, twin_id: str, since: datetime) -> int: ...
    @abstractmethod
    def due_judgments(self, now: datetime, twin_id: str | None = None) -> list[Row]: ...
    @abstractmethod
    def overdue_unsettled(self, now: datetime, twin_id: str | None = None) -> int: ...

    # settlements ─────────────────────────────────────────────────────────────────────────
    @abstractmethod
    def add_settlement(self, row: Row) -> None: ...
    @abstractmethod
    def get_settlement(self, judgment_id: str) -> Row | None: ...
    @abstractmethod
    def settled_pairs(self, twin_id: str, domain: str) -> list[tuple[float, bool]]: ...
    @abstractmethod
    def domain_stats(self, twin_id: str) -> list[Row]: ...

    # calibration ─────────────────────────────────────────────────────────────────────────
    @abstractmethod
    def put_calibration(self, row: Row) -> None: ...
    @abstractmethod
    def get_calibration(self, twin_id: str, domain: str) -> Row | None: ...

    # emergent options ────────────────────────────────────────────────────────────────────
    @abstractmethod
    def bump_emergent(self, twin_id: str, option_text: str) -> int: ...
    @abstractmethod
    def pending_emergent(self, twin_id: str, threshold: int) -> list[Row]: ...
    @abstractmethod
    def resolve_emergent(self, twin_id: str, option_text: str, role_id: str | None) -> None: ...

    # asks ────────────────────────────────────────────────────────────────────────────────
    @abstractmethod
    def add_ask(self, row: Row) -> None: ...
    @abstractmethod
    def get_ask(self, ask_id: str) -> Row | None: ...

    def open_asks(self, twin_id: str) -> list[Row]: ...
    @abstractmethod
    def answer_ask(self, ask_id: str, answer: str) -> Row | None: ...
    @abstractmethod
    def asks_since(self, twin_id: str, since: datetime) -> int: ...
    @abstractmethod
    def list_asks(self, twin_id: str, *, limit: int = 200) -> list[Row]: ...

    # usage ───────────────────────────────────────────────────────────────────────────────
    @abstractmethod
    def add_usage(self, row: Row) -> None: ...
    @abstractmethod
    def usage_summary(self, twin_id: str) -> Row: ...

    # anchors ─────────────────────────────────────────────────────────────────────────────
    @abstractmethod
    def set_anchor(self, row: Row) -> None: ...
    @abstractmethod
    def get_anchor(self, judgment_id: str) -> Row | None: ...


# ═══════════════════════════════════════ in-memory ═══════════════════════════════════════


class MemoryStore(Store):
    """Everything in dicts. Used by the tests and by a deployment with no DSN set."""

    def __init__(self) -> None:
        self._twins: dict[str, Row] = {}
        self._grants: dict[tuple[str, str], Row] = {}
        self._ontologies: dict[tuple[str, int], Row] = {}
        self._contexts: dict[str, Row] = {}
        self._brief_lock = Lock()
        self._judgments: dict[str, Row] = {}
        self._settlements: dict[str, Row] = {}
        self._calibration: dict[tuple[str, str], Row] = {}
        self._emergent: dict[tuple[str, str], Row] = {}
        self._asks: dict[str, Row] = {}
        self._usage: list[Row] = []
        self._anchors: dict[str, Row] = {}

    # twins
    def create_twin(self, row: Row) -> None:
        self._twins[row["twin_id"]] = dict(row)

    def get_twin(self, twin_id: str) -> Row | None:
        row = self._twins.get(twin_id)
        return dict(row) if row else None

    def list_twins(self, *, owner_subject: str | None = None) -> list[Row]:
        return [dict(row) for row in self._twins.values()
                if owner_subject is None or row.get("owner_subject") == owner_subject]

    def update_profile(self, twin_id: str, profile: Row, resident_context: str) -> None:
        row = self._twins.get(twin_id)
        if row is None:
            return
        row["profile"] = dict(profile)
        row["resident_context"] = resident_context

    # grants
    def set_grant(self, twin_id: str, scope: str, granted: bool) -> None:
        self._grants[(twin_id, scope)] = {
            "twin_id": twin_id,
            "scope": scope,
            "granted_at": _now() if granted else self._grants.get(
                (twin_id, scope), {}
            ).get("granted_at", _now()),
            "revoked_at": None if granted else _now(),
        }

    def list_grants(self, twin_id: str) -> list[Row]:
        return [dict(v) for (t, _), v in self._grants.items() if t == twin_id]

    # ontology
    def put_ontology(self, row: Row) -> int:
        existing = [v for (t, _), v in self._ontologies.items() if t == row["twin_id"]]
        version = max((v["version"] for v in existing), default=0) + 1
        row = dict(row, version=version, created_at=_now())
        self._ontologies[(row["twin_id"], version)] = row
        return version

    def get_ontology(self, twin_id: str, version: int | None = None) -> Row | None:
        rows = [
            v
            for (t, _), v in self._ontologies.items()
            if t == twin_id and (version is None or v["version"] == version)
        ]
        if version is None:
            rows = [r for r in rows if r.get("state", "published") == "published"]
        if not rows:
            return None
        return dict(max(rows, key=lambda r: r["version"]))

    # contexts
    def add_context(self, row: Row) -> None:
        self._contexts[row["context_id"]] = dict(row)

    def save_brief(self, row: Row, *, refresh: bool) -> bool:
        with self._brief_lock:
            old = self._contexts.get(row["context_id"])
            if old and (not refresh or old["features"] == row["features"]):
                return False
            self.add_context(row)
            return True

    def get_context(self, context_id: str) -> Row | None:
        row = self._contexts.get(context_id)
        return dict(row) if row else None

    def list_contexts(self, twin_id: str, *, trigger: str | None = None,
                      limit: int = 200) -> list[Row]:
        rows = [dict(r) for r in self._contexts.values()
                if r["twin_id"] == twin_id and (trigger is None or r.get("trigger") == trigger)]
        rows.sort(key=lambda r: r["observed_at"])
        return rows[-limit:]

    def set_context_reply(self, context_id: str, reply: Row) -> None:
        row = self._contexts.get(context_id)
        if row is not None:
            row["features"] = {**(row.get("features") or {}), **reply}

    # judgments
    def add_judgment(self, row: Row) -> None:
        if row["judgment_id"] in self._judgments:
            raise SealViolation(f"judgment {row['judgment_id']} already sealed")
        # Defaults mirror the nullable columns in the schema, so a caller that omits one gets
        # the same answer from either backend.
        self._judgments[row["judgment_id"]] = {"silence_reason": None, **row}

    def get_judgment(self, judgment_id: str) -> Row | None:
        row = self._judgments.get(judgment_id)
        return dict(row) if row else None

    def list_judgments(
        self, twin_id: str, *, since: datetime | None = None, spoke: bool | None = None
    ) -> list[Row]:
        rows = [r for r in self._judgments.values() if r["twin_id"] == twin_id]
        if since is not None:
            rows = [r for r in rows if r["created_at"] >= since]
        if spoke is not None:
            rows = [r for r in rows if r["spoke"] is spoke]
        return [dict(r) for r in sorted(rows, key=lambda r: r["created_at"], reverse=True)]

    def count_spoken_since(self, twin_id: str, since: datetime) -> int:
        return len(self.list_judgments(twin_id, since=since, spoke=True))

    def due_judgments(self, now: datetime, twin_id: str | None = None) -> list[Row]:
        return [
            dict(r)
            for r in self._judgments.values()
            if r.get("due_at")
            and r["due_at"] <= now
            and r["judgment_id"] not in self._settlements
            and (twin_id is None or r["twin_id"] == twin_id)
        ]

    def overdue_unsettled(self, now: datetime, twin_id: str | None = None) -> int:
        return len(self.due_judgments(now, twin_id))

    # settlements
    def add_settlement(self, row: Row) -> None:
        self._settlements[row["judgment_id"]] = dict(row)

    def get_settlement(self, judgment_id: str) -> Row | None:
        row = self._settlements.get(judgment_id)
        return dict(row) if row else None

    def settled_pairs(self, twin_id: str, domain: str) -> list[tuple[float, bool]]:
        out = []
        for jid, s in self._settlements.items():
            if s["outcome"] != "passed":
                continue
            j = self._judgments.get(jid)
            if j and j["twin_id"] == twin_id and j["domain"] == domain:
                out.append((float(j["confidence_raw"]), bool(s["correct"])))
        return out

    def domain_stats(self, twin_id: str) -> list[Row]:
        domains: dict[str, Row] = {}
        for j in self._judgments.values():
            if j["twin_id"] != twin_id:
                continue
            d = domains.setdefault(
                j["domain"],
                {"domain": j["domain"], "judged": 0, "settled": 0, "correct": 0,
                 "held": 0, "held_and_right": 0, "spoke_settled": 0, "spoke_correct": 0},
            )
            d["judged"] += 1
            if not j["spoke"]:
                d["held"] += 1
            s = self._settlements.get(j["judgment_id"])
            if s and s["outcome"] == "passed":
                d["settled"] += 1
                if j["spoke"]:
                    d["spoke_settled"] += 1
                if s["correct"]:
                    d["correct"] += 1
                    # The cost of staying quiet: it was right and said nothing. Counted here
                    # because without it the only measured outcome is of what it chose to say,
                    # and a twin graded solely on that learns that silence is never wrong.
                    if j["spoke"]:
                        d["spoke_correct"] += 1
                    else:
                        d["held_and_right"] += 1
        return list(domains.values())

    # calibration
    def put_calibration(self, row: Row) -> None:
        self._calibration[(row["twin_id"], row["domain"])] = dict(row)

    def get_calibration(self, twin_id: str, domain: str) -> Row | None:
        row = self._calibration.get((twin_id, domain))
        return dict(row) if row else None

    # emergent
    def bump_emergent(self, twin_id: str, option_text: str) -> int:
        row = self._emergent.setdefault(
            (twin_id, option_text),
            {
                "twin_id": twin_id,
                "option_text": option_text,
                "hit_count": 0,
                "promoted_to_role": None,
                "declined": False,
                "first_seen": _now(),
            },
        )
        row["hit_count"] += 1
        row["last_seen"] = _now()
        return int(row["hit_count"])

    def pending_emergent(self, twin_id: str, threshold: int) -> list[Row]:
        return [
            dict(r)
            for (t, _), r in self._emergent.items()
            if t == twin_id
            and r["hit_count"] >= threshold
            and not r["declined"]
            and r["promoted_to_role"] is None
        ]

    def resolve_emergent(self, twin_id: str, option_text: str, role_id: str | None) -> None:
        row = self._emergent.get((twin_id, option_text))
        if row is None:
            return
        if role_id:
            row["promoted_to_role"] = role_id
        else:
            row["declined"] = True

    # asks
    def add_ask(self, row: Row) -> None:
        # Defaults mirror the column defaults in 001_init.sql and 002, so that both backends
        # answer the same question the same way. A field Postgres fills and this one does not
        # is a KeyError that only ever appears in the configuration nobody runs the tests in.
        self._asks[row["ask_id"]] = {
            "answer": None, "answered_at": None, "meta": {}, "created_at": _now(), **row
        }

    def get_ask(self, ask_id: str) -> Row | None:
        row = self._asks.get(ask_id)
        return dict(row) if row else None

    def open_asks(self, twin_id: str) -> list[Row]:
        return [
            dict(r)
            for r in self._asks.values()
            if r["twin_id"] == twin_id and r.get("answered_at") is None
        ]

    def answer_ask(self, ask_id: str, answer: str) -> Row | None:
        row = self._asks.get(ask_id)
        if row is None:
            return None
        row["answer"] = answer
        row["answered_at"] = _now()
        return dict(row)

    def list_asks(self, twin_id: str, *, limit: int = 200) -> list[Row]:
        rows = [dict(r) for r in self._asks.values() if r["twin_id"] == twin_id]
        rows.sort(key=lambda r: r["created_at"])
        return rows[-limit:]

    def asks_since(self, twin_id: str, since: datetime) -> int:
        return len(
            [
                r
                for r in self._asks.values()
                if r["twin_id"] == twin_id and r["created_at"] >= since
            ]
        )

    # usage
    def add_usage(self, row: Row) -> None:
        self._usage.append(dict(row))

    def usage_summary(self, twin_id: str) -> Row:
        # Defaults mirror the column defaults in migrations/001_init.sql, so a caller that
        # omits a field gets the same answer from either backend rather than a KeyError here
        # and a zero there.
        rows = [r for r in self._usage if r["twin_id"] == twin_id]
        return {
            "calls": len(rows),
            "tokens_in": sum(int(r.get("tokens_in", 0)) for r in rows),
            "tokens_out": sum(int(r.get("tokens_out", 0)) for r in rows),
            "amount": sum(float(r.get("amount", 0)) for r in rows),
        }

    # anchors
    def set_anchor(self, row: Row) -> None:
        self._anchors[row["judgment_id"]] = dict(row)

    def get_anchor(self, judgment_id: str) -> Row | None:
        row = self._anchors.get(judgment_id)
        return dict(row) if row else None


# ═══════════════════════════════════════ postgres ════════════════════════════════════════


class PostgresStore(Store):
    """psycopg over the schema in migrations/001_init.sql.

    Synchronous on purpose: the endpoints are declared ``def`` rather than ``async def``, so
    FastAPI runs them in its threadpool and nothing here can block the event loop. At one
    judgment per user per few minutes, a pool of ten is not the constraint, and sync code is
    the kind that can be read for correctness on the day it ships.
    """

    def __init__(self, dsn: str) -> None:
        from psycopg_pool import ConnectionPool  # imported late: optional dependency

        self._pool = ConnectionPool(dsn, min_size=1, max_size=10, open=True)

    def migrate(self, *sql_paths: str) -> None:
        """Apply each file in order, each in its own transaction.

        There is no migrations table and there deliberately is not one yet: every file here is
        written to be idempotent (``IF NOT EXISTS`` throughout), so the whole set runs on every
        start and the schema converges whatever state it was in. That holds while migrations
        are additive. The first one that has to rewrite data needs a ledger, and that is the
        moment to add one rather than now.
        """
        for sql_path in sql_paths:
            with open(sql_path, encoding="utf-8") as fh:
                ddl = fh.read()
            with self._pool.connection() as conn:
                conn.execute(ddl)

    def _q(self, sql: str, params: tuple[Any, ...] = ()) -> list[Row]:
        from psycopg.rows import dict_row

        with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, params)
            return list(cur.fetchall()) if cur.description else []

    def _x(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        with self._pool.connection() as conn:
            conn.execute(sql, params)

    @staticmethod
    def _j(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, default=str)

    # twins
    def create_twin(self, row: Row) -> None:
        self._x(
            """INSERT INTO twins (twin_id, display_name, nostr_pubkey, npub, eth_address,
                                  chain_id, key_custody, wallet_state, profile,
                                  resident_context, quiet_hours, timezone,
                                  cold_start_until, daily_speak_cap, created_at, owner_subject)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s::jsonb,%s,%s,%s,%s,%s)""",
            (
                row["twin_id"], row["display_name"], row["nostr_pubkey"], row["npub"],
                row["eth_address"], row.get("chain_id"), row.get("key_custody", "managed"),
                row.get("wallet_state", "created"), self._j(row.get("profile") or {}),
                row.get("resident_context", ""), self._j(row.get("quiet_hours") or []),
                row.get("timezone", "UTC"), row["cold_start_until"],
                row.get("daily_speak_cap", 3), row.get("created_at", _now()), row.get("owner_subject"),
            ),
        )

    def update_profile(self, twin_id: str, profile: Row, resident_context: str) -> None:
        """Overwrite, not append.

        The profile is what the twin is told about someone, and when they say something new
        about what they are doing the old answer is simply wrong — keeping both and leaving
        the model to reconcile them is how a context turns into a pile.
        """
        self._x(
            "UPDATE twins SET profile=%s::jsonb, resident_context=%s WHERE twin_id=%s",
            (self._j(profile), resident_context, twin_id),
        )

    def get_twin(self, twin_id: str) -> Row | None:
        rows = self._q("SELECT * FROM twins WHERE twin_id = %s", (twin_id,))
        return rows[0] if rows else None

    def list_twins(self, *, owner_subject: str | None = None) -> list[Row]:
        if owner_subject is None:
            return self._q("SELECT * FROM twins ORDER BY created_at DESC")
        return self._q("SELECT * FROM twins WHERE owner_subject=%s ORDER BY created_at DESC",
                       (owner_subject,))

    # grants
    def set_grant(self, twin_id: str, scope: str, granted: bool) -> None:
        if granted:
            self._x(
                """INSERT INTO grants (twin_id, scope) VALUES (%s,%s)
                   ON CONFLICT (twin_id, scope)
                   DO UPDATE SET granted_at = now(), revoked_at = NULL""",
                (twin_id, scope),
            )
        else:
            self._x(
                "UPDATE grants SET revoked_at = now() WHERE twin_id=%s AND scope=%s",
                (twin_id, scope),
            )

    def list_grants(self, twin_id: str) -> list[Row]:
        return self._q("SELECT * FROM grants WHERE twin_id = %s ORDER BY scope", (twin_id,))

    # ontology
    def put_ontology(self, row: Row) -> int:
        res = self._q(
            """INSERT INTO ontologies
                      (twin_id, version, state, roles, rules, permissions, core, source)
               SELECT %s,
                      COALESCE((SELECT max(version) FROM ontologies WHERE twin_id=%s), 0) + 1,
                      %s, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb, %s
               RETURNING version""",
            (
                row["twin_id"], row["twin_id"], row.get("state", "published"),
                self._j(row["roles"]), self._j(row["rules"]), self._j(row["permissions"]),
                self._j(row["core"]) if row.get("core") else None,
                row["source"],
            ),
        )
        return int(res[0]["version"])

    def get_ontology(self, twin_id: str, version: int | None = None) -> Row | None:
        if version is None:
            rows = self._q(
                """SELECT * FROM ontologies WHERE twin_id=%s AND state='published'
                   ORDER BY version DESC LIMIT 1""",
                (twin_id,),
            )
        else:
            rows = self._q(
                "SELECT * FROM ontologies WHERE twin_id=%s AND version=%s", (twin_id, version)
            )
        return rows[0] if rows else None

    # contexts
    def add_context(self, row: Row) -> None:
        self._x(
            """INSERT INTO contexts (context_id, twin_id, state_text, features, trigger,
                                     observed_at)
               VALUES (%s,%s,%s,%s::jsonb,%s,%s)""",
            (
                row["context_id"], row["twin_id"], row["state_text"],
                self._j(row.get("features", {})), row.get("trigger"), row["observed_at"],
            ),
        )

    def save_brief(self, row: Row, *, refresh: bool) -> bool:
        changed = self._q(
            """INSERT INTO contexts (context_id, twin_id, state_text, features, trigger, observed_at)
               VALUES (%s, %s, '', %s::jsonb, 'note', %s)
               ON CONFLICT (context_id) DO UPDATE
               SET features = EXCLUDED.features, observed_at = EXCLUDED.observed_at
               WHERE %s AND contexts.twin_id = EXCLUDED.twin_id
                 AND contexts.features IS DISTINCT FROM EXCLUDED.features
               RETURNING context_id""",
            (row["context_id"], row["twin_id"], self._j(row["features"]), row["observed_at"], refresh),
        )
        return bool(changed)

    def get_context(self, context_id: str) -> Row | None:
        rows = self._q("SELECT * FROM contexts WHERE context_id = %s", (context_id,))
        return rows[0] if rows else None

    def set_context_reply(self, context_id: str, reply: Row) -> None:
        self._x(
            "UPDATE contexts SET features = COALESCE(features, '{}'::jsonb) || %s::jsonb "
            "WHERE context_id = %s",
            (self._j(reply), context_id),
        )

    def list_contexts(self, twin_id: str, *, trigger: str | None = None,
                      limit: int = 200) -> list[Row]:
        if trigger is None:
            return self._q(
                """SELECT * FROM (SELECT * FROM contexts WHERE twin_id=%s
                                  ORDER BY observed_at DESC LIMIT %s) t
                   ORDER BY observed_at""",
                (twin_id, limit),
            )
        return self._q(
            """SELECT * FROM (SELECT * FROM contexts WHERE twin_id=%s AND trigger=%s
                              ORDER BY observed_at DESC LIMIT %s) t
               ORDER BY observed_at""",
            (twin_id, trigger, limit),
        )

    # judgments
    def add_judgment(self, row: Row) -> None:
        self._x(
            """INSERT INTO judgments (judgment_id, twin_id, context_id, ontology_version, domain,
                                      questions, results, conclusion, confidence_raw, confidence,
                                      confidence_state, baseline, spoke, tone, silence_reason,
                                      utterance_text,
                                      seal_hash, seal_salt, due_at, verify_by, created_at)
               VALUES (%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s,
                       %s,%s,%s,%s,%s)""",
            (
                row["judgment_id"], row["twin_id"], row["context_id"], row["ontology_version"],
                row["domain"], self._j(row["questions"]), self._j(row["results"]),
                row["conclusion"], row["confidence_raw"], row["confidence"],
                row["confidence_state"], self._j(row.get("baseline")), row["spoke"],
                row.get("tone"), row.get("silence_reason"), row.get("utterance_text"),
                row["seal_hash"], row["seal_salt"],
                row.get("due_at"), row.get("verify_by"), row.get("created_at", _now()),
            ),
        )

    def get_judgment(self, judgment_id: str) -> Row | None:
        rows = self._q("SELECT * FROM judgments WHERE judgment_id = %s", (judgment_id,))
        return rows[0] if rows else None

    def list_judgments(
        self, twin_id: str, *, since: datetime | None = None, spoke: bool | None = None
    ) -> list[Row]:
        sql = "SELECT * FROM judgments WHERE twin_id = %s"
        params: list[Any] = [twin_id]
        if since is not None:
            sql += " AND created_at >= %s"
            params.append(since)
        if spoke is not None:
            sql += " AND spoke = %s"
            params.append(spoke)
        return self._q(sql + " ORDER BY created_at DESC", tuple(params))

    def count_spoken_since(self, twin_id: str, since: datetime) -> int:
        rows = self._q(
            "SELECT count(*) AS n FROM judgments WHERE twin_id=%s AND spoke AND created_at>=%s",
            (twin_id, since),
        )
        return int(rows[0]["n"])

    def due_judgments(self, now: datetime, twin_id: str | None = None) -> list[Row]:
        sql = """SELECT j.* FROM judgments j
                 LEFT JOIN settlements s USING (judgment_id)
                 WHERE j.due_at IS NOT NULL AND j.due_at <= %s AND s.judgment_id IS NULL"""
        params: list[Any] = [now]
        if twin_id:
            sql += " AND j.twin_id = %s"
            params.append(twin_id)
        return self._q(sql, tuple(params))

    def overdue_unsettled(self, now: datetime, twin_id: str | None = None) -> int:
        return len(self.due_judgments(now, twin_id))

    # settlements
    def add_settlement(self, row: Row) -> None:
        self._x(
            """INSERT INTO settlements (judgment_id, outcome, correct, evidence, settled_by)
               VALUES (%s,%s,%s,%s,%s)""",
            (
                row["judgment_id"], row["outcome"], row.get("correct"), row.get("evidence"),
                row.get("settled_by", "rule"),
            ),
        )

    def get_settlement(self, judgment_id: str) -> Row | None:
        rows = self._q("SELECT * FROM settlements WHERE judgment_id = %s", (judgment_id,))
        return rows[0] if rows else None

    def settled_pairs(self, twin_id: str, domain: str) -> list[tuple[float, bool]]:
        rows = self._q(
            """SELECT j.confidence_raw AS c, s.correct AS ok
               FROM judgments j JOIN settlements s USING (judgment_id)
               WHERE j.twin_id=%s AND j.domain=%s AND s.outcome='passed'
               ORDER BY j.created_at""",
            (twin_id, domain),
        )
        return [(float(r["c"]), bool(r["ok"])) for r in rows]

    def domain_stats(self, twin_id: str) -> list[Row]:
        return self._q(
            """SELECT j.domain,
                      count(*)                                            AS judged,
                      count(*) FILTER (WHERE s.outcome='passed')          AS settled,
                      count(*) FILTER (WHERE s.correct)                   AS correct,
                      count(*) FILTER (WHERE NOT j.spoke)                 AS held,
                      count(*) FILTER (WHERE NOT j.spoke AND s.correct)   AS held_and_right,
                      count(*) FILTER (WHERE j.spoke AND s.outcome='passed') AS spoke_settled,
                      count(*) FILTER (WHERE j.spoke AND s.correct)       AS spoke_correct
               FROM judgments j LEFT JOIN settlements s USING (judgment_id)
               WHERE j.twin_id = %s GROUP BY j.domain""",
            (twin_id,),
        )

    # calibration
    def put_calibration(self, row: Row) -> None:
        self._x(
            """INSERT INTO calibration (twin_id, domain, n_samples, curve, ece, fitted_at)
               VALUES (%s,%s,%s,%s::jsonb,%s, now())
               ON CONFLICT (twin_id, domain) DO UPDATE
               SET n_samples=EXCLUDED.n_samples, curve=EXCLUDED.curve,
                   ece=EXCLUDED.ece, fitted_at=now()""",
            (row["twin_id"], row["domain"], row["n_samples"], self._j(row["curve"]),
             row.get("ece")),
        )

    def get_calibration(self, twin_id: str, domain: str) -> Row | None:
        rows = self._q(
            "SELECT * FROM calibration WHERE twin_id=%s AND domain=%s", (twin_id, domain)
        )
        return rows[0] if rows else None

    # emergent
    def bump_emergent(self, twin_id: str, option_text: str) -> int:
        rows = self._q(
            """INSERT INTO emergent_options (twin_id, option_text, hit_count)
               VALUES (%s,%s,1)
               ON CONFLICT (twin_id, option_text) DO UPDATE
               SET hit_count = emergent_options.hit_count + 1, last_seen = now()
               RETURNING hit_count""",
            (twin_id, option_text),
        )
        return int(rows[0]["hit_count"])

    def pending_emergent(self, twin_id: str, threshold: int) -> list[Row]:
        return self._q(
            """SELECT * FROM emergent_options
               WHERE twin_id=%s AND hit_count>=%s AND NOT declined AND promoted_to_role IS NULL
               ORDER BY hit_count DESC""",
            (twin_id, threshold),
        )

    def resolve_emergent(self, twin_id: str, option_text: str, role_id: str | None) -> None:
        if role_id:
            self._x(
                """UPDATE emergent_options SET promoted_to_role=%s
                   WHERE twin_id=%s AND option_text=%s""",
                (role_id, twin_id, option_text),
            )
        else:
            self._x(
                "UPDATE emergent_options SET declined=TRUE WHERE twin_id=%s AND option_text=%s",
                (twin_id, option_text),
            )

    # asks
    def add_ask(self, row: Row) -> None:
        self._x(
            """INSERT INTO asks (ask_id, twin_id, judgment_id, question, options, reason, meta)
               VALUES (%s,%s,%s,%s,%s::jsonb,%s,%s::jsonb)""",
            (
                row["ask_id"], row["twin_id"], row.get("judgment_id"), row["question"],
                self._j(row["options"]), row["reason"], self._j(row.get("meta") or {}),
            ),
        )

    def get_ask(self, ask_id: str) -> Row | None:
        rows = self._q("SELECT * FROM asks WHERE ask_id=%s", (ask_id,))
        return rows[0] if rows else None

    def open_asks(self, twin_id: str) -> list[Row]:
        return self._q(
            "SELECT * FROM asks WHERE twin_id=%s AND answered_at IS NULL ORDER BY created_at",
            (twin_id,),
        )

    def answer_ask(self, ask_id: str, answer: str) -> Row | None:
        rows = self._q(
            "UPDATE asks SET answer=%s, answered_at=now() WHERE ask_id=%s RETURNING *",
            (answer, ask_id),
        )
        return rows[0] if rows else None

    def list_asks(self, twin_id: str, *, limit: int = 200) -> list[Row]:
        return self._q(
            """SELECT * FROM (SELECT * FROM asks WHERE twin_id=%s
                              ORDER BY created_at DESC LIMIT %s) a ORDER BY created_at""",
            (twin_id, limit),
        )

    def asks_since(self, twin_id: str, since: datetime) -> int:
        rows = self._q(
            "SELECT count(*) AS n FROM asks WHERE twin_id=%s AND created_at>=%s",
            (twin_id, since),
        )
        return int(rows[0]["n"])

    # usage
    def add_usage(self, row: Row) -> None:
        self._x(
            """INSERT INTO usage_ledger (entry_id, twin_id, ref_id, purpose, provider, model,
                                         tokens_in, tokens_out, unit_price, amount, state)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (
                row["entry_id"], row["twin_id"], row.get("ref_id"), row["purpose"],
                row["provider"], row["model"], row.get("tokens_in", 0), row.get("tokens_out", 0),
                row.get("unit_price", 0), row.get("amount", 0), row.get("state", "settled"),
            ),
        )

    def usage_summary(self, twin_id: str) -> Row:
        rows = self._q(
            """SELECT count(*) AS calls, COALESCE(sum(tokens_in),0) AS tokens_in,
                      COALESCE(sum(tokens_out),0) AS tokens_out, COALESCE(sum(amount),0) AS amount
               FROM usage_ledger WHERE twin_id=%s""",
            (twin_id,),
        )
        row = rows[0]
        return {
            "calls": int(row["calls"]),
            "tokens_in": int(row["tokens_in"]),
            "tokens_out": int(row["tokens_out"]),
            "amount": float(row["amount"]),
        }

    # anchors
    def set_anchor(self, row: Row) -> None:
        self._x(
            """INSERT INTO judgment_anchors (judgment_id, nostr_event_id, relays, onchain_tx)
               VALUES (%s,%s,%s::jsonb,%s)
               ON CONFLICT (judgment_id) DO UPDATE
               SET nostr_event_id=EXCLUDED.nostr_event_id, relays=EXCLUDED.relays,
                   onchain_tx=EXCLUDED.onchain_tx, anchored_at=now()""",
            (
                row["judgment_id"], row.get("nostr_event_id"), self._j(row.get("relays", [])),
                row.get("onchain_tx"),
            ),
        )

    def get_anchor(self, judgment_id: str) -> Row | None:
        rows = self._q("SELECT * FROM judgment_anchors WHERE judgment_id=%s", (judgment_id,))
        return rows[0] if rows else None


def migration_paths() -> list[str]:
    """Every schema file, in order, resolved relative to this module rather than to the tree.

    The SQL sits *inside* the package and is shipped as package data. It used to sit beside it,
    which worked under ``pip install -e`` — an editable install points at the source tree, where
    the file is one directory up — and failed in the image, where the package is installed into
    site-packages and nothing outside it comes along. A service that cannot find its own schema
    does not start, so this path is resolved the one way that holds in both.

    Ordering is by filename, which is why they are numbered. Discovered rather than listed so
    that adding a migration is adding a file.
    """
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "migrations")
    return sorted(
        os.path.join(here, name) for name in os.listdir(here) if name.endswith(".sql")
    )


def build_store() -> Store:
    """Postgres when ``LOKA_TWIN_DSN`` is set, else in-memory.

    No silent fallback on a failed connection: a service that was meant to be durable and
    quietly started answering from a dict would lose a day of sealed judgments before anyone
    noticed, and those are exactly the records that cannot be recreated.
    """
    dsn = os.getenv("LOKA_TWIN_DSN")
    if not dsn:
        return MemoryStore()
    store = PostgresStore(dsn)
    store.migrate(*migration_paths())
    return store
