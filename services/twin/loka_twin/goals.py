"""What the person is working toward, and the steps to it.

Progress is steps finished out of steps listed. Nothing here is estimated.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from datetime import UTC, date, datetime
from typing import Any

log = logging.getLogger(__name__)

MAX_ACTIVE = 20
MAX_STEPS = 20

_TABLE = """
CREATE TABLE IF NOT EXISTS twin_goals (
    id TEXT PRIMARY KEY,
    twin_id TEXT NOT NULL,
    title TEXT NOT NULL,
    due DATE,
    steps JSONB NOT NULL DEFAULT '[]'::jsonb,
    status TEXT NOT NULL DEFAULT 'active',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_twin_goals_twin ON twin_goals (twin_id, status, created_at);
"""


class GoalError(ValueError):
    """Too many, or nothing to save. The message is a short code."""


def _clean(text: Any, limit: int) -> str:
    return " ".join(str(text or "").split())[:limit]


def _steps(titles: list[Any]) -> list[dict[str, Any]]:
    return [{"id": f"s_{uuid.uuid4().hex[:6]}", "title": title, "done": False}
            for title in (_clean(x, 160) for x in titles) if title]


def parse_due(raw: Any) -> str | None:
    try:
        return date.fromisoformat(str(raw or "")[:10]).isoformat()
    except ValueError:
        return None


class GoalStore:
    """Postgres when there is a pool, memory for tests and local runs.

    A database error is raised, never papered over with memory: a goal that looks saved and is
    gone after a restart is worse than one that says it was not saved.
    """

    def __init__(self, pool: Any = None) -> None:
        self._pool = pool
        self._lock = threading.Lock()
        self._rows: dict[str, dict[str, Any]] = {}
        if pool is not None:
            try:
                with pool.connection() as conn:
                    conn.execute(_TABLE)
            except Exception:
                log.warning("could not create twin_goals", exc_info=True)

    @staticmethod
    def _public(row: dict[str, Any]) -> dict[str, Any]:
        def iso(v: Any) -> Any:
            return v.isoformat() if isinstance(v, (date, datetime)) else v
        return {k: iso(row[k]) for k in
                ("id", "title", "due", "steps", "status", "created_at", "updated_at")}

    def list(self, twin_id: str) -> list[dict[str, Any]]:
        """Everything not dropped, oldest first."""
        return [self._public(r) for r in self._all(twin_id) if r["status"] != "dropped"]

    def ever(self, twin_id: str) -> bool:
        return bool(self._all(twin_id))

    def _all(self, twin_id: str) -> list[dict[str, Any]]:
        if self._pool is not None:
            with self._pool.connection() as conn:
                return conn.execute(
                    "SELECT * FROM twin_goals WHERE twin_id = %s ORDER BY created_at",
                    (twin_id,)).fetchall()
        with self._lock:
            mine = [r for r in self._rows.values() if r["twin_id"] == twin_id]
            return json.loads(json.dumps(mine))

    def create(self, twin_id: str, title: str, *, due: str | None = None,
               steps: list[Any] | None = None) -> dict[str, Any]:
        title = _clean(title, 160)
        if not title:
            raise GoalError("title_required")
        if sum(1 for r in self._all(twin_id) if r["status"] == "active") >= MAX_ACTIVE:
            raise GoalError("too_many_goals")
        now = datetime.now(UTC)
        row = {"id": f"goal_{uuid.uuid4().hex[:10]}", "twin_id": twin_id, "title": title,
               "due": parse_due(due), "steps": _steps(steps or [])[:MAX_STEPS],
               "status": "active", "created_at": now.isoformat(), "updated_at": now.isoformat()}
        if self._pool is not None:
            with self._pool.connection() as conn:
                conn.execute(
                    "INSERT INTO twin_goals (id, twin_id, title, due, steps) "
                    "VALUES (%s, %s, %s, %s, %s::jsonb)",
                    (row["id"], twin_id, title, row["due"],
                     json.dumps(row["steps"], ensure_ascii=False)))
        else:
            with self._lock:
                self._rows[row["id"]] = row
        return self._public(row)

    def change(self, twin_id: str, goal_id: str, **patch: Any) -> dict[str, Any] | None:
        """Apply `_apply`'s changes to one goal in one go, so two at once do not undo each other."""
        if self._pool is None:
            with self._lock:
                row = self._rows.get(goal_id)
                if row is None or row["twin_id"] != twin_id:
                    return None
                new = _apply(json.loads(json.dumps(row)), **patch)
                self._rows[goal_id] = new
                return self._public(new)
        with self._pool.connection() as conn:
            row = conn.execute("SELECT * FROM twin_goals WHERE id = %s AND twin_id = %s FOR UPDATE",
                               (goal_id, twin_id)).fetchone()
            if row is None:
                return None
            new = _apply(dict(row), **patch)
            conn.execute(
                "UPDATE twin_goals SET title = %s, due = %s, steps = %s::jsonb, status = %s, "
                "updated_at = NOW() WHERE id = %s",
                (new["title"], new["due"], json.dumps(new["steps"], ensure_ascii=False),
                 new["status"], goal_id))
            return self._public(new)


def _apply(row: dict[str, Any], *, title: str | None = None, due: str | None = None,
           status: str | None = None, add_steps: list[Any] | None = None,
           done_steps: list[str] | None = None, reopen_steps: list[str] | None = None,
           remove_steps: list[str] | None = None) -> dict[str, Any]:
    if title is not None:
        row["title"] = _clean(title, 160) or row["title"]
    if due is not None:                         # "" clears it
        row["due"] = parse_due(due)
    if status is not None:
        row["status"] = status
    steps = [s for s in row["steps"] if s["id"] not in (remove_steps or [])]
    for step in steps:
        if step["id"] in (done_steps or []):
            step["done"] = True
        elif step["id"] in (reopen_steps or []):
            step["done"] = False
    added = _steps(add_steps or [])
    if len(steps) + len(added) > MAX_STEPS and added:
        raise GoalError("too_many_steps")
    row["steps"] = steps + added
    row["updated_at"] = datetime.now(UTC).isoformat()
    return row


def for_model(goals: list[dict[str, Any]]) -> list[str]:
    """Active goals as lines the model can read and refer back to by id."""
    lines = []
    for g in [g for g in goals if g["status"] == "active"][:8]:
        due = f", due {g['due']}" if g.get("due") else ""
        lines.append(f"- [{g['id']}] {g['title']}{due}")
        lines += [f"  - [{s['id']}] ({'done' if s['done'] else 'to do'}) {s['title']}"
                  for s in g["steps"]]
    return lines


def save(store: GoalStore, twin_id: str, args: dict[str, Any]) -> dict[str, Any]:
    """The chat tool: start a goal, or change one that is already there."""
    def listed(key: str) -> list[Any]:
        value = args.get(key)
        return value if isinstance(value, list) else []
    try:
        goal_id = str(args.get("goal_id") or "")
        if goal_id:
            goal = store.change(
                twin_id, goal_id, title=args.get("title") or None, due=args.get("due") or None,
                status="done" if args.get("finished") is True else None,
                add_steps=listed("add_steps"), done_steps=listed("done_steps"),
                remove_steps=listed("remove_steps"))
            if goal is None:
                return {"error": "no_such_goal"}
        else:
            goal = store.create(twin_id, str(args.get("title") or ""), due=args.get("due"),
                                steps=listed("add_steps"))
    except GoalError as exc:
        return {"error": str(exc)}
    return {"ok": True, "goal": goal}
