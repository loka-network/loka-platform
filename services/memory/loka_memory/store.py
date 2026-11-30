"""Storage for the memory layer: one interface, an in-memory backend and Postgres.

Rows are plain dicts, like the twin's store. The in-memory backend is what the tests and a
deployment without a DSN run on; Postgres keeps everything in the ``memory`` schema (see
migrations/), so the layer can later become its own service without moving data.

Embeddings are stored as REAL[] and compared in Python. A twin's sea is thousands of nodes,
not millions, and the deployed Postgres has no pgvector; when one twin's sea outgrows a linear
scan, that is the day to add the extension, not before.
"""

from __future__ import annotations

import copy
import json
import os
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from threading import Lock
from typing import Any

Row = dict[str, Any]

NODE_COLUMNS = (
    "node_id", "twin_id", "kind", "label", "norm_label", "summary", "about", "origin", "state",
    "s", "e", "c", "i", "q", "stability", "mentions", "access", "mastery", "slot_key",
    "version", "superseded_by", "locked", "sealed", "region", "attrs", "embedding",
    "ontology_version", "last_mentioned_at", "created_at", "updated_at",
)


def now() -> datetime:
    return datetime.now(UTC)


class MemoryStore(ABC):
    # records ─────────────────────────────────────────────────────────────────────────────
    @abstractmethod
    def add_record(self, row: Row) -> None: ...
    @abstractmethod
    def get_record(self, record_id: str) -> Row | None: ...
    @abstractmethod
    def list_records(self, twin_id: str, *, limit: int = 200,
                     since: datetime | None = None) -> list[Row]:
        """Oldest first."""
    @abstractmethod
    def update_record(self, record_id: str, *, text: str | None = None,
                      meta: Row | None = None) -> None: ...

    # nodes ───────────────────────────────────────────────────────────────────────────────
    @abstractmethod
    def put_node(self, row: Row) -> None:
        """Insert or replace by node_id."""
    @abstractmethod
    def get_node(self, node_id: str) -> Row | None: ...
    @abstractmethod
    def list_nodes(self, twin_id: str, *, kinds: tuple[str, ...] | None = None,
                   states: tuple[str, ...] | None = None) -> list[Row]: ...
    @abstractmethod
    def delete_node(self, node_id: str) -> None:
        """Really gone, with its evidence and edges. Only on the owner's request."""

    # evidence ────────────────────────────────────────────────────────────────────────────
    @abstractmethod
    def add_evidence(self, row: Row) -> None: ...
    @abstractmethod
    def list_evidence(self, node_id: str) -> list[Row]: ...
    @abstractmethod
    def reassign_evidence(self, from_node: str, to_node: str) -> None: ...

    # edges ───────────────────────────────────────────────────────────────────────────────
    @abstractmethod
    def put_edge(self, row: Row) -> None:
        """Insert or replace by (src, dst, rel)."""
    @abstractmethod
    def get_edge(self, src: str, dst: str, rel: str) -> Row | None: ...
    @abstractmethod
    def list_edges(self, twin_id: str) -> list[Row]: ...
    @abstractmethod
    def delete_edge(self, src: str, dst: str, rel: str) -> None: ...

    # traces / snapshots / state ──────────────────────────────────────────────────────────
    @abstractmethod
    def add_trace(self, row: Row) -> None: ...
    @abstractmethod
    def get_trace(self, trace_id: str) -> Row | None: ...
    @abstractmethod
    def list_traces(self, twin_id: str, *, limit: int = 50,
                    since: datetime | None = None) -> list[Row]:
        """Newest first."""
    @abstractmethod
    def put_snapshot(self, twin_id: str, day: str, stats: Row) -> None: ...
    @abstractmethod
    def list_snapshots(self, twin_id: str) -> list[Row]:
        """Oldest first."""
    @abstractmethod
    def get_state(self, twin_id: str, key: str) -> Any: ...

    # rehearsals ──────────────────────────────────────────────────────────────────────────
    @abstractmethod
    def put_rehearsal(self, row: Row) -> None:
        """Insert or replace by rehearsal_id."""
    @abstractmethod
    def get_rehearsal(self, rehearsal_id: str) -> Row | None: ...
    @abstractmethod
    def list_rehearsals(self, twin_id: str, *, states: tuple[str, ...] | None = None,
                        limit: int = 200) -> list[Row]:
        """Newest first."""
    @abstractmethod
    def put_state(self, twin_id: str, key: str, value: Any) -> None: ...

    @abstractmethod
    def add_feedback(self, row: Row) -> bool:
        """Insert once. Conflicts with a reused ID or an active sample for that rehearsal."""

    @abstractmethod
    def get_feedback(self, twin_id: str, feedback_id: str) -> Row | None: ...

    @abstractmethod
    def list_feedback(self, twin_id: str, *, limit: int | None = None) -> list[Row]:
        """Active samples, newest first, with the source rehearsal's context."""

    @abstractmethod
    def withdraw_feedback(self, twin_id: str, feedback_id: str, at: datetime) -> bool: ...


# ═══════════════════════════════════════ in-memory ═══════════════════════════════════════


class InMemoryStore(MemoryStore):
    def __init__(self) -> None:
        self._records: dict[str, Row] = {}
        self._nodes: dict[str, Row] = {}
        self._evidence: dict[str, Row] = {}
        self._edges: dict[tuple[str, str, str], Row] = {}
        self._traces: dict[str, Row] = {}
        self._snapshots: dict[tuple[str, str], Row] = {}
        self._state: dict[tuple[str, str], Any] = {}
        self._rehearsals: dict[str, Row] = {}
        self._feedback: dict[str, Row] = {}
        self._feedback_lock = Lock()

    def add_record(self, row: Row) -> None:
        self._records[row["record_id"]] = {"meta": {}, "created_at": now(), **copy.deepcopy(row)}

    def get_record(self, record_id: str) -> Row | None:
        row = self._records.get(record_id)
        return copy.deepcopy(row) if row else None

    def list_records(self, twin_id: str, *, limit: int = 200,
                     since: datetime | None = None) -> list[Row]:
        rows = [r for r in self._records.values() if r["twin_id"] == twin_id
                and (since is None or r["said_at"] >= since)]
        rows.sort(key=lambda r: r["said_at"])
        return copy.deepcopy(rows[-limit:])

    def update_record(self, record_id: str, *, text: str | None = None,
                      meta: Row | None = None) -> None:
        row = self._records.get(record_id)
        if row is None:
            return
        if text is not None:
            row["text"] = text
        if meta is not None:
            row["meta"] = copy.deepcopy(meta)

    def put_node(self, row: Row) -> None:
        self._nodes[row["node_id"]] = copy.deepcopy(row)

    def get_node(self, node_id: str) -> Row | None:
        row = self._nodes.get(node_id)
        return copy.deepcopy(row) if row else None

    def list_nodes(self, twin_id: str, *, kinds: tuple[str, ...] | None = None,
                   states: tuple[str, ...] | None = None) -> list[Row]:
        rows = [n for n in self._nodes.values() if n["twin_id"] == twin_id
                and (kinds is None or n["kind"] in kinds)
                and (states is None or n["state"] in states)]
        rows.sort(key=lambda n: n["created_at"])
        return copy.deepcopy(rows)

    def delete_node(self, node_id: str) -> None:
        self._nodes.pop(node_id, None)
        for key in [k for k, e in self._evidence.items() if e["node_id"] == node_id]:
            del self._evidence[key]
        for key in [k for k in self._edges if node_id in (k[0], k[1])]:
            del self._edges[key]

    def add_evidence(self, row: Row) -> None:
        self._evidence[row["evidence_id"]] = {"created_at": now(), **copy.deepcopy(row)}

    def list_evidence(self, node_id: str) -> list[Row]:
        rows = [e for e in self._evidence.values() if e["node_id"] == node_id]
        rows.sort(key=lambda e: e["created_at"])
        return copy.deepcopy(rows)

    def reassign_evidence(self, from_node: str, to_node: str) -> None:
        for e in self._evidence.values():
            if e["node_id"] == from_node:
                e["node_id"] = to_node

    def put_edge(self, row: Row) -> None:
        self._edges[(row["src"], row["dst"], row["rel"])] = copy.deepcopy(row)

    def get_edge(self, src: str, dst: str, rel: str) -> Row | None:
        row = self._edges.get((src, dst, rel))
        return copy.deepcopy(row) if row else None

    def list_edges(self, twin_id: str) -> list[Row]:
        return copy.deepcopy([e for e in self._edges.values() if e["twin_id"] == twin_id])

    def delete_edge(self, src: str, dst: str, rel: str) -> None:
        self._edges.pop((src, dst, rel), None)

    def add_trace(self, row: Row) -> None:
        self._traces[row["trace_id"]] = {"created_at": now(), **copy.deepcopy(row)}

    def get_trace(self, trace_id: str) -> Row | None:
        row = self._traces.get(trace_id)
        return copy.deepcopy(row) if row else None

    def list_traces(self, twin_id: str, *, limit: int = 50,
                    since: datetime | None = None) -> list[Row]:
        rows = [t for t in self._traces.values() if t["twin_id"] == twin_id
                and (since is None or t["created_at"] >= since)]
        rows.sort(key=lambda t: t["created_at"], reverse=True)
        return copy.deepcopy(rows[:limit])

    def put_snapshot(self, twin_id: str, day: str, stats: Row) -> None:
        self._snapshots[(twin_id, day)] = {"twin_id": twin_id, "day": day,
                                           "stats": copy.deepcopy(stats), "created_at": now()}

    def list_snapshots(self, twin_id: str) -> list[Row]:
        rows = [s for (tid, _), s in self._snapshots.items() if tid == twin_id]
        rows.sort(key=lambda s: s["day"])
        return copy.deepcopy(rows)

    def get_state(self, twin_id: str, key: str) -> Any:
        return copy.deepcopy(self._state.get((twin_id, key)))

    def put_state(self, twin_id: str, key: str, value: Any) -> None:
        self._state[(twin_id, key)] = copy.deepcopy(value)

    def put_rehearsal(self, row: Row) -> None:
        self._rehearsals[row["rehearsal_id"]] = {"created_at": now(), **copy.deepcopy(row)}

    def get_rehearsal(self, rehearsal_id: str) -> Row | None:
        row = self._rehearsals.get(rehearsal_id)
        return copy.deepcopy(row) if row else None

    def list_rehearsals(self, twin_id: str, *, states: tuple[str, ...] | None = None,
                        limit: int = 200) -> list[Row]:
        rows = [r for r in self._rehearsals.values() if r["twin_id"] == twin_id
                and (states is None or r["state"] in states)]
        rows.sort(key=lambda r: r["created_at"], reverse=True)
        return copy.deepcopy(rows[:limit])

    def add_feedback(self, row: Row) -> bool:
        with self._feedback_lock:
            if row["feedback_id"] in self._feedback or any(
                old["rehearsal_id"] == row["rehearsal_id"] and old["withdrawn_at"] is None
                for old in self._feedback.values()
            ):
                return False
            self._feedback[row["feedback_id"]] = {**row, "withdrawn_at": None}
            return True

    def get_feedback(self, twin_id: str, feedback_id: str) -> Row | None:
        with self._feedback_lock:
            row = self._feedback.get(feedback_id)
            return dict(row) if row and row["twin_id"] == twin_id else None

    def list_feedback(self, twin_id: str, *, limit: int | None = None) -> list[Row]:
        with self._feedback_lock:
            rows = [dict(row) for row in self._feedback.values()
                    if row["twin_id"] == twin_id and row["withdrawn_at"] is None]
        rows.sort(key=lambda row: (row["created_at"], row["feedback_id"]), reverse=True)
        for row in rows[:limit]:
            source = self._rehearsals[row["rehearsal_id"]]
            row.update(situation=source["situation"], prediction=source["prediction"])
        return rows[:limit]

    def withdraw_feedback(self, twin_id: str, feedback_id: str, at: datetime) -> bool:
        with self._feedback_lock:
            row = self._feedback.get(feedback_id)
            if row is None or row["twin_id"] != twin_id:
                return False
            if row["withdrawn_at"] is None:
                # Keep the idempotency key so a delayed save cannot resurrect the sample.
                row.update(choice="", reason="", withdrawn_at=at)
            return True


# ═══════════════════════════════════════ postgres ════════════════════════════════════════


class PostgresMemoryStore(MemoryStore):
    """psycopg over the ``memory`` schema. Synchronous, like the twin's store."""

    _JSON_NODE = ("attrs",)

    def __init__(self, dsn: str) -> None:
        from psycopg_pool import ConnectionPool  # optional dependency

        self._pool = ConnectionPool(dsn, min_size=1, max_size=10, open=True)

    def migrate(self) -> None:
        for path in migration_paths():
            with open(path, encoding="utf-8") as fh, self._pool.connection() as conn:
                conn.execute(fh.read())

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

    # records
    def add_record(self, row: Row) -> None:
        self._x("""INSERT INTO memory.records (record_id, twin_id, said_at, speaker, channel,
                                               text, meta)
                   VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb) ON CONFLICT (record_id) DO NOTHING""",
                (row["record_id"], row["twin_id"], row["said_at"], row["speaker"],
                 row["channel"], row["text"], self._j(row.get("meta") or {})))

    def get_record(self, record_id: str) -> Row | None:
        rows = self._q("SELECT * FROM memory.records WHERE record_id=%s", (record_id,))
        return rows[0] if rows else None

    def list_records(self, twin_id: str, *, limit: int = 200,
                     since: datetime | None = None) -> list[Row]:
        if since is None:
            rows = self._q("""SELECT * FROM memory.records WHERE twin_id=%s
                              ORDER BY said_at DESC LIMIT %s""", (twin_id, limit))
        else:
            rows = self._q("""SELECT * FROM memory.records WHERE twin_id=%s AND said_at>=%s
                              ORDER BY said_at DESC LIMIT %s""", (twin_id, since, limit))
        return list(reversed(rows))

    def update_record(self, record_id: str, *, text: str | None = None,
                      meta: Row | None = None) -> None:
        if text is not None:
            self._x("UPDATE memory.records SET text=%s WHERE record_id=%s", (text, record_id))
        if meta is not None:
            self._x("UPDATE memory.records SET meta=%s::jsonb WHERE record_id=%s",
                    (self._j(meta), record_id))

    # nodes
    def put_node(self, row: Row) -> None:
        values = []
        for col in NODE_COLUMNS:
            v = row.get(col)
            if col == "attrs":
                v = self._j(v or {})
            elif col in ("created_at", "updated_at") and v is None:
                v = now()
            values.append(v)
        cols = ", ".join(NODE_COLUMNS)
        marks = ", ".join("%s::jsonb" if c == "attrs" else "%s" for c in NODE_COLUMNS)
        updates = ", ".join(f"{c}=EXCLUDED.{c}" for c in NODE_COLUMNS if c != "node_id")
        self._x(f"INSERT INTO memory.nodes ({cols}) VALUES ({marks}) "
                f"ON CONFLICT (node_id) DO UPDATE SET {updates}", tuple(values))

    def get_node(self, node_id: str) -> Row | None:
        rows = self._q("SELECT * FROM memory.nodes WHERE node_id=%s", (node_id,))
        return rows[0] if rows else None

    def list_nodes(self, twin_id: str, *, kinds: tuple[str, ...] | None = None,
                   states: tuple[str, ...] | None = None) -> list[Row]:
        sql = "SELECT * FROM memory.nodes WHERE twin_id=%s"
        params: list[Any] = [twin_id]
        if kinds is not None:
            sql += " AND kind = ANY(%s)"
            params.append(list(kinds))
        if states is not None:
            sql += " AND state = ANY(%s)"
            params.append(list(states))
        return self._q(sql + " ORDER BY created_at", tuple(params))

    def delete_node(self, node_id: str) -> None:
        self._x("DELETE FROM memory.evidence WHERE node_id=%s", (node_id,))
        self._x("DELETE FROM memory.edges WHERE src=%s OR dst=%s", (node_id, node_id))
        self._x("DELETE FROM memory.nodes WHERE node_id=%s", (node_id,))

    # evidence
    def add_evidence(self, row: Row) -> None:
        self._x("""INSERT INTO memory.evidence (evidence_id, twin_id, node_id, level, record_id,
                                                source_url, quote)
                   VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                (row["evidence_id"], row["twin_id"], row["node_id"], row["level"],
                 row.get("record_id"), row.get("source_url"), row.get("quote") or ""))

    def list_evidence(self, node_id: str) -> list[Row]:
        return self._q("SELECT * FROM memory.evidence WHERE node_id=%s ORDER BY created_at",
                       (node_id,))

    def reassign_evidence(self, from_node: str, to_node: str) -> None:
        self._x("UPDATE memory.evidence SET node_id=%s WHERE node_id=%s", (to_node, from_node))

    # edges
    def put_edge(self, row: Row) -> None:
        self._x("""INSERT INTO memory.edges (twin_id, src, dst, rel, weight, co_activations,
                                             evidence_ids, updated_at)
                   VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb, now())
                   ON CONFLICT (src, dst, rel) DO UPDATE SET weight=EXCLUDED.weight,
                       co_activations=EXCLUDED.co_activations,
                       evidence_ids=EXCLUDED.evidence_ids, updated_at=now()""",
                (row["twin_id"], row["src"], row["dst"], row["rel"], row.get("weight", 0.3),
                 row.get("co_activations", 0), self._j(row.get("evidence_ids") or [])))

    def get_edge(self, src: str, dst: str, rel: str) -> Row | None:
        rows = self._q("SELECT * FROM memory.edges WHERE src=%s AND dst=%s AND rel=%s",
                       (src, dst, rel))
        return rows[0] if rows else None

    def list_edges(self, twin_id: str) -> list[Row]:
        return self._q("SELECT * FROM memory.edges WHERE twin_id=%s", (twin_id,))

    def delete_edge(self, src: str, dst: str, rel: str) -> None:
        self._x("DELETE FROM memory.edges WHERE src=%s AND dst=%s AND rel=%s", (src, dst, rel))

    # traces / snapshots / state
    def add_trace(self, row: Row) -> None:
        self._x("""INSERT INTO memory.traces (trace_id, twin_id, query, audience, lit, chosen,
                                              diagnosis, ontology_version)
                   VALUES (%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s,%s)""",
                (row["trace_id"], row["twin_id"], row["query"], row.get("audience", "owner"),
                 self._j(row.get("lit") or []), self._j(row.get("chosen") or []),
                 row.get("diagnosis"), row["ontology_version"]))

    def get_trace(self, trace_id: str) -> Row | None:
        rows = self._q("SELECT * FROM memory.traces WHERE trace_id=%s", (trace_id,))
        return rows[0] if rows else None

    def list_traces(self, twin_id: str, *, limit: int = 50,
                    since: datetime | None = None) -> list[Row]:
        if since is None:
            return self._q("""SELECT * FROM memory.traces WHERE twin_id=%s
                              ORDER BY created_at DESC LIMIT %s""", (twin_id, limit))
        return self._q("""SELECT * FROM memory.traces WHERE twin_id=%s AND created_at>=%s
                          ORDER BY created_at DESC LIMIT %s""", (twin_id, since, limit))

    def put_snapshot(self, twin_id: str, day: str, stats: Row) -> None:
        self._x("""INSERT INTO memory.snapshots (twin_id, day, stats) VALUES (%s,%s,%s::jsonb)
                   ON CONFLICT (twin_id, day) DO UPDATE SET stats=EXCLUDED.stats""",
                (twin_id, day, self._j(stats)))

    def list_snapshots(self, twin_id: str) -> list[Row]:
        return self._q("SELECT * FROM memory.snapshots WHERE twin_id=%s ORDER BY day",
                       (twin_id,))

    def get_state(self, twin_id: str, key: str) -> Any:
        rows = self._q("SELECT value FROM memory.state WHERE twin_id=%s AND key=%s",
                       (twin_id, key))
        return rows[0]["value"] if rows else None

    def put_state(self, twin_id: str, key: str, value: Any) -> None:
        self._x("""INSERT INTO memory.state (twin_id, key, value) VALUES (%s,%s,%s::jsonb)
                   ON CONFLICT (twin_id, key) DO UPDATE SET value=EXCLUDED.value""",
                (twin_id, key, self._j(value)))

    _REHEARSAL = ("rehearsal_id", "twin_id", "situation", "about_node", "prediction", "options",
                  "confidence", "basis", "due_at", "state", "outcome", "correct", "settled_by",
                  "settled_at")

    def put_rehearsal(self, row: Row) -> None:
        cols = self._REHEARSAL
        values = [self._j(row.get(c) or []) if c in ("options", "basis") else row.get(c)
                  for c in cols]
        marks = ", ".join("%s::jsonb" if c in ("options", "basis") else "%s" for c in cols)
        updates = ", ".join(f"{c}=EXCLUDED.{c}" for c in cols if c != "rehearsal_id")
        self._x(f"INSERT INTO memory.rehearsals ({', '.join(cols)}) VALUES ({marks}) "
                f"ON CONFLICT (rehearsal_id) DO UPDATE SET {updates}", tuple(values))

    def get_rehearsal(self, rehearsal_id: str) -> Row | None:
        rows = self._q("SELECT * FROM memory.rehearsals WHERE rehearsal_id=%s", (rehearsal_id,))
        return rows[0] if rows else None

    def list_rehearsals(self, twin_id: str, *, states: tuple[str, ...] | None = None,
                        limit: int = 200) -> list[Row]:
        if states is None:
            return self._q("""SELECT * FROM memory.rehearsals WHERE twin_id=%s
                              ORDER BY created_at DESC LIMIT %s""", (twin_id, limit))
        return self._q("""SELECT * FROM memory.rehearsals WHERE twin_id=%s AND state = ANY(%s)
                          ORDER BY created_at DESC LIMIT %s""", (twin_id, list(states), limit))

    def add_feedback(self, row: Row) -> bool:
        columns = ("feedback_id", "twin_id", "rehearsal_id", "choice", "reason", "created_at")
        return bool(self._q("""INSERT INTO memory.decision_feedback
                             (feedback_id, twin_id, rehearsal_id, choice, reason, created_at)
                             VALUES (%s,%s,%s,%s,%s,%s)
                             ON CONFLICT DO NOTHING RETURNING feedback_id""",
                            tuple(row[key] for key in columns)))

    def get_feedback(self, twin_id: str, feedback_id: str) -> Row | None:
        rows = self._q("""SELECT * FROM memory.decision_feedback
                          WHERE twin_id=%s AND feedback_id=%s""", (twin_id, feedback_id))
        return rows[0] if rows else None

    def list_feedback(self, twin_id: str, *, limit: int | None = None) -> list[Row]:
        return self._q("""SELECT f.*, r.situation, r.prediction
                         FROM memory.decision_feedback f JOIN memory.rehearsals r
                           ON f.rehearsal_id=r.rehearsal_id AND f.twin_id=r.twin_id
                         WHERE f.twin_id=%s AND f.withdrawn_at IS NULL
                         ORDER BY f.created_at DESC, f.feedback_id DESC LIMIT %s""",
                       (twin_id, limit))

    def withdraw_feedback(self, twin_id: str, feedback_id: str, at: datetime) -> bool:
        return bool(self._q("""UPDATE memory.decision_feedback
                             SET choice='', reason='', withdrawn_at=COALESCE(withdrawn_at,%s)
                             WHERE twin_id=%s AND feedback_id=%s RETURNING feedback_id""",
                            (at, twin_id, feedback_id)))


def migration_paths() -> list[str]:
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "migrations")
    return sorted(os.path.join(here, n) for n in os.listdir(here) if n.endswith(".sql"))


def build_store(dsn: str | None = None) -> MemoryStore:
    """Postgres when a DSN is given (or ``LOKA_TWIN_DSN`` is set), else in-memory.

    Same DSN as the twin by default: one database, two schemas. No silent fallback on a failed
    connection, for the same reason the twin gives -- a store meant to be durable that quietly
    answered from a dict would lose memories nobody can recreate.
    """
    dsn = dsn or os.getenv("LOKA_MEMORY_DSN") or os.getenv("LOKA_TWIN_DSN")
    if not dsn:
        return InMemoryStore()
    store = PostgresMemoryStore(dsn)
    store.migrate()
    return store
