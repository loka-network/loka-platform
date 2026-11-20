"""Promises: the one kind of memory that is about the future.

A promise has a day. Before it, the twin should bring it up -- a promise coming due surfaces in
recall even when nothing in the conversation matched it (three days ahead), and the heartbeat
reminds once, from noon the day before. After it, it is history: three days past due it is
archived (kept, not deleted), so a promise from March does not keep surfacing in June.

Days are naive local dates as the model wrote them ("2026-11-21" or "2026-11-21 15:00"),
compared in the owner's own clock.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from .store import Row

EXPIRE_AFTER = timedelta(days=3)
#: How far ahead a promise starts coming to mind in conversation: today, tomorrow, the day after.
SURFACE_WITHIN_HOURS = 72
#: When the heartbeat reminds. A promise for a day is due at the end of it, so this is from
#: noon the day before -- a reminder on the day itself is often too late to act on.
REMIND_WITHIN = timedelta(hours=36)


def local_now(at: datetime, zone: str | None) -> datetime:
    try:
        return at.astimezone(ZoneInfo(zone or "UTC")).replace(tzinfo=None)
    except Exception:
        return at.replace(tzinfo=None)


def due_at(node: Row) -> datetime | None:
    raw = (node.get("attrs") or {}).get("due_at")
    if not raw:
        return None
    try:
        when = datetime.fromisoformat(str(raw))
    except ValueError:
        return None
    # A bare date is due at the end of that day, not at the midnight before it.
    if len(str(raw)) <= 10:
        when = when.replace(hour=23, minute=59)
    return when.replace(tzinfo=None)


def due(mem: Any, twin_id: str, *, within_hours: float = SURFACE_WITHIN_HOURS,
        zone: str | None = None,
        at: datetime | None = None) -> list[Row]:
    """Live promises coming due within the window, soonest first. Past-due ones that have not
    expired yet are included -- an overdue promise is the most urgent kind."""
    now = local_now(at or mem.now(), zone)
    horizon = now + timedelta(hours=within_hours)
    out = []
    for node in mem.store.list_nodes(twin_id, kinds=("promise",), states=("active",)):
        when = due_at(node)
        if when is not None and when <= horizon and now - when < EXPIRE_AFTER \
                and not node.get("sealed"):
            out.append((when, node))
    return [n for _, n in sorted(out, key=lambda x: x[0])]


def expire(mem: Any, twin_id: str, at: datetime, zone: str | None = None) -> dict[str, Any]:
    """The night's step: promises well past their day are archived as kept history."""
    now = local_now(at, zone)
    n = 0
    for node in mem.store.list_nodes(twin_id, kinds=("promise",), states=("active", "dormant")):
        when = due_at(node)
        if when is not None and now - when >= EXPIRE_AFTER:
            node["state"] = "archived"
            node["attrs"]["expired"] = True
            node["updated_at"] = at
            mem.store.put_node(node)
            n += 1
    return {"expired": n}


def to_remind(mem: Any, twin_id: str, zone: str | None = None,
              at: datetime | None = None) -> list[Row]:
    """Promises due within a day that it has not reminded about yet."""
    return [p for p in due(mem, twin_id, within_hours=REMIND_WITHIN.total_seconds() / 3600,
                           zone=zone, at=at)
            if not (p.get("attrs") or {}).get("reminded")]
