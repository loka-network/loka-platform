"""The heartbeat: what a twin does with its time when nobody is talking to it.

Called on every tick (the twin's scheduler already calls tick hourly). It decides; the caller
runs what it decided, because studying needs the twin's search and notes code and the twin
owns its own threads.

    consolidate  once a day, in the small hours of their clock (or when a day has passed)
    study        the top gap on the frontier, if today's budget allows and nothing is
                 being studied already
    ask          a gap it failed to close three times becomes a question for the owner
    rest         otherwise -- the expected answer

What it is doing is written to state, so "what is it doing right now" is a read, not a guess.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from . import gaps, proactive, promises, rehearse, retention
from .text import clip

#: Studies per twin per day: the GPU and search budget, per person.
STUDY_PER_DAY = int(os.getenv("LOKA_MEMORY_STUDY_PER_DAY", "3"))
#: Local hours the night's consolidation may run in.
NIGHT_HOURS = range(2, 6)
#: Rehearse in the morning of their day, so the day's predictions exist before the day does.
REHEARSE_FROM_HOUR = 8


def _local_hour(at: datetime, zone: str | None) -> int:
    try:
        return at.astimezone(ZoneInfo(zone or "UTC")).hour
    except Exception:
        return at.hour


def _today(mem: Any, twin_id: str, at: datetime) -> dict[str, Any]:
    day = at.date().isoformat()
    budget = mem.store.get_state(twin_id, "budget") or {}
    if budget.get("day") != day:
        budget = {"day": day, "studied": 0}
    return budget


def decide(mem: Any, twin_id: str, *, zone: str | None = None,
           at: datetime | None = None) -> list[dict[str, Any]]:
    at = at or mem.now()
    zone = zone or mem.store.get_state(twin_id, "zone")
    actions: list[dict[str, Any]] = []
    last = mem.store.get_state(twin_id, "last_consolidation")
    last_at = datetime.fromisoformat(last["at"]) if last else None
    if last_at is None or (at - last_at >= timedelta(hours=20)
                           and _local_hour(at, zone) in NIGHT_HOURS) \
            or at - last_at >= timedelta(hours=36):
        actions.append({"do": "consolidate"})
    budget = _today(mem, twin_id, at)
    if budget["studied"] < STUDY_PER_DAY:
        gap = gaps.next_to_study(mem.store, twin_id, at)
        if gap is not None:
            actions.append({"do": "study", "gap_id": gap["node_id"], "topic": gap["label"],
                            "priority": gap["attrs"]["priority"]})
    if _local_hour(at, zone) >= REHEARSE_FROM_HOUR and rehearse.due_today(mem, twin_id, at):
        actions.append({"do": "rehearse"})
    if retention.due_for_purge(mem, twin_id, at):
        actions.append({"do": "purge"})
    for promise in promises.to_remind(mem, twin_id, zone=zone, at=at):
        actions.append({"do": "remind", "node_id": promise["node_id"], "label": promise["label"],
                        "due_at": promise["attrs"].get("due_at")})
    for gap in gaps.frontier(mem.store, twin_id, at):
        if gap["attrs"].get("ask_owner") and not gap["attrs"].get("asked_owner"):
            actions.append({"do": "ask", "gap_id": gap["node_id"], "topic": gap["label"]})
            break
    # Consciousness-driven proactive interaction: perceive stimuli -> inner thoughts -> speak gate
    proactive.perceive_and_think(mem, twin_id, zone=zone, at=at)
    gated = proactive.evaluate_gate(mem, twin_id, zone=zone, commit_reach=True, at=at)
    for thought in gated["proactive_reach"]:
        actions.append({
            "do": "proactive",
            "thought_id": thought["thought_id"],
            "stimulus": thought["stimulus"],
            "content": thought["content"],
            "drive": thought["drive_score"],
            "basis_nodes": thought["basis_nodes"],
        })
    return actions


def set_doing(mem: Any, twin_id: str, what: str, detail: str = "",
              at: datetime | None = None) -> None:
    at = at or mem.now()
    mem.store.put_state(twin_id, "doing", {"what": what, "detail": clip(detail, 80),
                                           "since": at.isoformat()})
    log = mem.store.get_state(twin_id, "activity") or []
    log.append({"what": what, "detail": clip(detail, 80), "at": at.isoformat()})
    mem.store.put_state(twin_id, "activity", log[-30:])


def spend_study(mem: Any, twin_id: str, at: datetime | None = None) -> None:
    at = at or mem.now()
    budget = _today(mem, twin_id, at)
    budget["studied"] += 1
    mem.store.put_state(twin_id, "budget", budget)


def status(mem: Any, twin_id: str, at: datetime | None = None) -> dict[str, Any]:
    at = at or mem.now()
    budget = _today(mem, twin_id, at)
    return {
        "doing": mem.store.get_state(twin_id, "doing") or {"what": "rest", "detail": ""},
        "activity": list(reversed(mem.store.get_state(twin_id, "activity") or []))[:15],
        "last_consolidation": mem.store.get_state(twin_id, "last_consolidation"),
        "last_relearn": mem.store.get_state(twin_id, "last_relearn"),
        "rehearsals_open": len(mem.store.list_rehearsals(twin_id, states=("open",))),
        "keep_raw_hours": getattr(mem, "keep_raw_hours", None),
        "study_today": {"done": budget["studied"], "budget": STUDY_PER_DAY},
        "frontier_top": [gaps.summary(g) for g in gaps.frontier(mem.store, twin_id, at)[:5]],
        "promises_due": [{"node_id": p["node_id"], "label": p["label"],
                          "due_at": p["attrs"].get("due_at")}
                         for p in promises.due(mem, twin_id,
                                               zone=mem.store.get_state(twin_id, "zone"),
                                               at=at)],
        "inner_thoughts": proactive.summary(mem, twin_id, at=at)["counts"],
    }
