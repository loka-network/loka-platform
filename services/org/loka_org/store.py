"""Storage for organisations, their tokens and their ontology versions: two backends.

Postgres is the deployment target (``LOKA_ORG_DSN``); the in-memory backend runs the service and
its tests with no database. Both enforce the same two rules: an organisation has at most one
draft, and a published version is frozen.

Edits to a draft are compare-and-set on its revision number. Several department heads fill in
the same draft; without the check, two of them saving at once would each overwrite the other's
section with the copy they loaded, and neither would be told.
"""

from __future__ import annotations

import json
import threading
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Any

Row = dict[str, Any]


class Conflict(RuntimeError):
    """The draft changed since the caller loaded it, or a uniqueness rule was hit."""


class Frozen(RuntimeError):
    """An attempt to change a published version."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


class Store(ABC):
    @abstractmethod
    def create_org(self, org_id: str, name: str) -> None: ...

    @abstractmethod
    def get_org(self, org_id: str) -> Row | None: ...

    @abstractmethod
    def add_token(self, token_hash: str, org_id: str, department: str, label: str) -> None: ...

    @abstractmethod
    def token(self, token_hash: str) -> Row | None: ...

    @abstractmethod
    def department_tokens(self, org_id: str, department: str) -> list[Row]:
        """Who holds tokens for a department: label and created_at, never the hash."""

    @abstractmethod
    def revoke_department(self, org_id: str, department: str) -> int:
        """Revoke every token of a department; how many there were."""

    @abstractmethod
    def draft(self, org_id: str) -> Row | None: ...

    @abstractmethod
    def insert_draft(self, row: Row) -> None:
        """Raises Conflict if the organisation already has a draft."""

    @abstractmethod
    def delete_draft(self, org_id: str) -> None: ...

    @abstractmethod
    def update_draft(self, ontology_id: str, yaml: str, expected_revision: int,
                     note: str) -> Row:
        """Replace the draft's text if its revision is still ``expected_revision``."""

    @abstractmethod
    def publish(self, ontology_id: str, version: str, yaml: str, note: str) -> Row:
        """Freeze the draft as ``version``. Raises Conflict if the version is taken."""

    @abstractmethod
    def published(self, org_id: str, version: str | None = None) -> Row | None:
        """A published version, or the latest one."""

    @abstractmethod
    def versions(self, org_id: str) -> list[Row]: ...


class MemoryStore(Store):
    def __init__(self) -> None:
        self._orgs: dict[str, Row] = {}
        self._tokens: dict[str, Row] = {}
        self._ontologies: dict[str, Row] = {}
        self._lock = threading.Lock()

    def create_org(self, org_id: str, name: str) -> None:
        with self._lock:
            if org_id in self._orgs:
                raise Conflict(f"organisation {org_id} exists")
            self._orgs[org_id] = {"org_id": org_id, "name": name, "created_at": _now()}

    def get_org(self, org_id: str) -> Row | None:
        org = self._orgs.get(org_id)
        return dict(org) if org else None

    def add_token(self, token_hash: str, org_id: str, department: str, label: str) -> None:
        self._tokens[token_hash] = {
            "org_id": org_id, "department": department, "label": label, "created_at": _now()
        }

    def token(self, token_hash: str) -> Row | None:
        row = self._tokens.get(token_hash)
        return dict(row) if row else None

    def department_tokens(self, org_id: str, department: str) -> list[Row]:
        return [{"label": r["label"], "created_at": r["created_at"]}
                for r in self._tokens.values()
                if r["org_id"] == org_id and r["department"] == department]

    def revoke_department(self, org_id: str, department: str) -> int:
        with self._lock:
            gone = [h for h, r in self._tokens.items()
                    if r["org_id"] == org_id and r["department"] == department]
            for h in gone:
                del self._tokens[h]
            return len(gone)

    def draft(self, org_id: str) -> Row | None:
        for row in self._ontologies.values():
            if row["org_id"] == org_id and row["state"] == "draft":
                return _copy(row)
        return None

    def insert_draft(self, row: Row) -> None:
        with self._lock:
            if self.draft(row["org_id"]) is not None:
                raise Conflict(f"organisation {row['org_id']} already has a draft")
            now = _now()
            self._ontologies[row["ontology_id"]] = _copy(
                {**row, "state": "draft", "version": None, "revision": 1,
                 "created_at": now, "updated_at": now, "published_at": None}
            )

    def delete_draft(self, org_id: str) -> None:
        with self._lock:
            for oid, row in list(self._ontologies.items()):
                if row["org_id"] == org_id and row["state"] == "draft":
                    del self._ontologies[oid]

    def update_draft(self, ontology_id: str, yaml: str, expected_revision: int,
                     note: str) -> Row:
        with self._lock:
            row = self._ontologies[ontology_id]
            if row["state"] != "draft":
                raise Frozen(f"ontology {ontology_id} is published and frozen")
            if row["revision"] != expected_revision:
                raise Conflict(
                    f"the draft is at revision {row['revision']}, not {expected_revision}; "
                    "someone saved since you loaded it — reload and reapply your change"
                )
            row["yaml"] = yaml
            row["revision"] += 1
            row["history"].append(note)
            row["updated_at"] = _now()
            return _copy(row)

    def publish(self, ontology_id: str, version: str, yaml: str, note: str) -> Row:
        with self._lock:
            row = self._ontologies[ontology_id]
            if row["state"] != "draft":
                raise Frozen(f"ontology {ontology_id} is already published")
            if any(r["org_id"] == row["org_id"] and r["version"] == version
                   for r in self._ontologies.values()):
                raise Conflict(f"version {version} is already published")
            row.update(state="published", version=version, yaml=yaml, published_at=_now())
            row["history"].append(note)
            return _copy(row)

    def published(self, org_id: str, version: str | None = None) -> Row | None:
        rows = [r for r in self._ontologies.values()
                if r["org_id"] == org_id and r["state"] == "published"
                and (version is None or r["version"] == version)]
        if not rows:
            return None
        return _copy(max(rows, key=lambda r: r["published_at"]))

    def versions(self, org_id: str) -> list[Row]:
        rows = [r for r in self._ontologies.values()
                if r["org_id"] == org_id and r["state"] == "published"]
        return [_copy(r) for r in sorted(rows, key=lambda r: r["published_at"])]


def _copy(row: Row) -> Row:
    out = dict(row)
    out["history"] = list(row.get("history") or [])
    out["provenance"] = dict(row.get("provenance") or {})
    return out


class PostgresStore(Store):
    """psycopg over migrations/001_init.sql. Sync, like the twin: endpoints run in a threadpool."""

    def __init__(self, dsn: str) -> None:
        from psycopg_pool import ConnectionPool  # optional dependency

        self._pool = ConnectionPool(dsn, min_size=1, max_size=10, open=True)

    def migrate(self, *sql_paths: str) -> None:
        for path in sql_paths:
            with open(path, encoding="utf-8") as fh:
                ddl = fh.read()
            with self._pool.connection() as conn:
                conn.execute(ddl)

    def _q(self, sql: str, params: tuple[Any, ...] = ()) -> list[Row]:
        from psycopg.rows import dict_row

        with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, params)
            return [_normal(r) for r in cur.fetchall()] if cur.description else []

    def _x(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        with self._pool.connection() as conn:
            return conn.execute(sql, params).rowcount

    def create_org(self, org_id: str, name: str) -> None:
        from psycopg import errors

        try:
            self._x("INSERT INTO orgs (org_id, name) VALUES (%s, %s)", (org_id, name))
        except errors.UniqueViolation as exc:
            raise Conflict(f"organisation {org_id} exists") from exc

    def get_org(self, org_id: str) -> Row | None:
        rows = self._q("SELECT * FROM orgs WHERE org_id = %s", (org_id,))
        return rows[0] if rows else None

    def add_token(self, token_hash: str, org_id: str, department: str, label: str) -> None:
        self._x(
            "INSERT INTO org_tokens (token_hash, org_id, department, label) "
            "VALUES (%s, %s, %s, %s)",
            (token_hash, org_id, department, label),
        )

    def token(self, token_hash: str) -> Row | None:
        rows = self._q("SELECT * FROM org_tokens WHERE token_hash = %s", (token_hash,))
        return rows[0] if rows else None

    def department_tokens(self, org_id: str, department: str) -> list[Row]:
        return self._q(
            "SELECT label, created_at FROM org_tokens WHERE org_id = %s AND department = %s "
            "ORDER BY created_at",
            (org_id, department),
        )

    def revoke_department(self, org_id: str, department: str) -> int:
        return self._x("DELETE FROM org_tokens WHERE org_id = %s AND department = %s",
                       (org_id, department))

    def draft(self, org_id: str) -> Row | None:
        rows = self._q(
            "SELECT * FROM org_ontologies WHERE org_id = %s AND state = 'draft'", (org_id,)
        )
        return rows[0] if rows else None

    def insert_draft(self, row: Row) -> None:
        from psycopg import errors

        try:
            self._x(
                """INSERT INTO org_ontologies (ontology_id, org_id, state, yaml, source,
                                              provenance, history, based_on)
                   VALUES (%s, %s, 'draft', %s, %s, %s::jsonb, %s::jsonb, %s)""",
                (row["ontology_id"], row["org_id"], row["yaml"], row.get("source", ""),
                 json.dumps(row.get("provenance") or {}, ensure_ascii=False),
                 json.dumps(row.get("history") or [], ensure_ascii=False),
                 row.get("based_on")),
            )
        except errors.UniqueViolation as exc:
            raise Conflict(f"organisation {row['org_id']} already has a draft") from exc

    def delete_draft(self, org_id: str) -> None:
        self._x("DELETE FROM org_ontologies WHERE org_id = %s AND state = 'draft'", (org_id,))

    def update_draft(self, ontology_id: str, yaml: str, expected_revision: int,
                     note: str) -> Row:
        rows = self._q(
            """UPDATE org_ontologies
                  SET yaml = %s, revision = revision + 1, updated_at = now(),
                      history = history || to_jsonb(%s::text)
                WHERE ontology_id = %s AND state = 'draft' AND revision = %s
            RETURNING *""",
            (yaml, note, ontology_id, expected_revision),
        )
        if rows:
            return rows[0]
        current = self._q("SELECT * FROM org_ontologies WHERE ontology_id = %s", (ontology_id,))
        if current and current[0]["state"] != "draft":
            raise Frozen(f"ontology {ontology_id} is published and frozen")
        rev = current[0]["revision"] if current else "?"
        raise Conflict(
            f"the draft is at revision {rev}, not {expected_revision}; "
            "someone saved since you loaded it — reload and reapply your change"
        )

    def publish(self, ontology_id: str, version: str, yaml: str, note: str) -> Row:
        from psycopg import errors

        try:
            rows = self._q(
                """UPDATE org_ontologies
                      SET state = 'published', version = %s, yaml = %s, published_at = now(),
                          updated_at = now(), history = history || to_jsonb(%s::text)
                    WHERE ontology_id = %s AND state = 'draft'
                RETURNING *""",
                (version, yaml, note, ontology_id),
            )
        except errors.UniqueViolation as exc:
            raise Conflict(f"version {version} is already published") from exc
        if not rows:
            raise Frozen(f"ontology {ontology_id} is not a draft")
        return rows[0]

    def published(self, org_id: str, version: str | None = None) -> Row | None:
        if version is None:
            rows = self._q(
                """SELECT * FROM org_ontologies WHERE org_id = %s AND state = 'published'
                   ORDER BY published_at DESC LIMIT 1""",
                (org_id,),
            )
        else:
            rows = self._q(
                """SELECT * FROM org_ontologies
                    WHERE org_id = %s AND state = 'published' AND version = %s""",
                (org_id, version),
            )
        return rows[0] if rows else None

    def versions(self, org_id: str) -> list[Row]:
        return self._q(
            """SELECT * FROM org_ontologies WHERE org_id = %s AND state = 'published'
               ORDER BY published_at""",
            (org_id,),
        )


def _normal(row: Row) -> Row:
    out = dict(row)
    for k, v in out.items():
        if isinstance(v, datetime):
            out[k] = v.isoformat()
    return out
