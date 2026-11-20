"""The frontier: what the twin knows it does not know, and which of it to study first.

A gap is a node like any other (kind ``gap``), so it sits in the sea where the thing it is about
sits, and closing it is visible: the concept it learned is linked to the gap it ``fills``.

Where gaps come from, and how much each source weighs:

    asked          the owner said "go and look up X"                       1.0
    recall_empty   it was asked about something and found nothing          0.8
    unknown_term   the owner used a term it has never seen                 0.7
    failed_quiz    it studied something and could not explain part of it   0.7
    contradiction  two sources disagree                                    0.6
    low_confidence a judgment it holds weakly is coming due                0.5

    priority = relevance × frequency × recency × (1 − mastery/3) × weight
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any

from .nodes import GAP_OPEN, add_evidence, find, link, mention, new_node
from .store import MemoryStore, Row

WEIGHT = {"asked": 1.0, "recall_empty": 0.8, "unknown_term": 0.7, "failed_quiz": 0.7,
          "contradiction": 0.6, "low_confidence": 0.5}

#: After a study that found nothing, wait this long before trying again.
RETRY_AFTER = timedelta(days=3)
#: And give up after this many tries -- by then it is a question for the owner, not the web.
MAX_ATTEMPTS = 3


def open_gap(store: MemoryStore, twin_id: str, label: str, *, reason: str,
             ontology_version: str, at: datetime, about: Row | None = None,
             quote: str = "", record_id: str | None = None) -> Row:
    """Open a gap, or bring an existing open one up again."""
    existing = find(store, twin_id, "gap", label,
                    states=("open", "studying", "waiting", "dropped", "closed"))
    if existing is not None and existing["state"] in ("dropped", "closed"):
        # Dropped by the owner: stays dropped. Closed: reopen only for a stronger reason.
        if existing["state"] == "dropped" or WEIGHT.get(reason, 0.5) <= WEIGHT.get(
                existing["attrs"].get("reason", ""), 0.5):
            return existing
        existing["state"] = "open"
    if existing is not None:
        gap = mention(existing, at, by_owner=reason in ("asked", "unknown_term"))
        if WEIGHT.get(reason, 0) > WEIGHT.get(gap["attrs"].get("reason", ""), 0):
            gap["attrs"]["reason"] = reason
    else:
        gap = new_node(twin_id, "gap", label, ontology_version=ontology_version,
                       origin="system", state="open", at=at, q=1.0,
                       attrs={"reason": reason, "attempts": 0, "privacy": 0.0})
        gap["mentions"] = 1
        gap["last_mentioned_at"] = at
    if about is not None:
        gap["attrs"]["about_node"] = about["node_id"]
    gap["attrs"]["priority"] = priority(store, gap, at)
    store.put_node(gap)
    if about is not None:
        link(store, twin_id, gap["node_id"], about["node_id"], "gap_of", weight=0.5)
    if quote:
        add_evidence(store, gap, level="observation", quote=quote, record_id=record_id)
    return gap


def priority(store: MemoryStore, gap: Row, at: datetime) -> float:
    attrs = gap.get("attrs") or {}
    weight = WEIGHT.get(attrs.get("reason", ""), 0.5)
    frequency = 1.0 - math.exp(-int(gap.get("mentions") or 1) / 3.0)
    last = gap.get("last_mentioned_at") or gap.get("created_at") or at
    if last.tzinfo is None:
        last = last.replace(tzinfo=at.tzinfo)
    recency = math.exp(-max(0.0, (at - last).total_seconds()) / 86400.0 / 14.0)
    mastery = 0
    relevance = 0.6
    about_id = attrs.get("about_node")
    if about_id:
        about = store.get_node(about_id)
        if about is not None:
            relevance = 1.0
            if about.get("mastery") is not None:
                mastery = int(about["mastery"])
    if attrs.get("reason") == "asked":
        relevance = 1.0
    return round(relevance * (0.4 + 0.6 * frequency) * recency * (1 - mastery / 3.0) * weight, 4)


def frontier(store: MemoryStore, twin_id: str, at: datetime, *,
             include_waiting: bool = True) -> list[Row]:
    """Open gaps, most worth studying first. Waiting ones whose retry time has passed count
    as open."""
    out = []
    for gap in store.list_nodes(twin_id, kinds=("gap",), states=GAP_OPEN):
        retry = (gap.get("attrs") or {}).get("retry_after")
        if gap["state"] == "waiting" and retry and datetime.fromisoformat(retry) > at:
            if not include_waiting:
                continue
        gap["attrs"]["priority"] = priority(store, gap, at)
        out.append(gap)
    out.sort(key=lambda g: g["attrs"]["priority"], reverse=True)
    return out


def next_to_study(store: MemoryStore, twin_id: str, at: datetime,
                  minimum: float = 0.05) -> Row | None:
    for gap in frontier(store, twin_id, at, include_waiting=False):
        if gap["state"] == "studying":
            return None          # one at a time
        if gap["attrs"]["priority"] >= minimum:
            return gap
    return None


def mark(store: MemoryStore, gap: Row, outcome: str, at: datetime,
         filled_by: Row | None = None) -> Row:
    """studying | closed | failed | dropped."""
    attrs = gap["attrs"]
    if outcome == "studying":
        gap["state"] = "studying"
    elif outcome == "closed":
        gap["state"] = "closed"
        attrs["closed_at"] = at.isoformat()
        if filled_by is not None:
            link(store, gap["twin_id"], filled_by["node_id"], gap["node_id"], "fills",
                 weight=0.8)
    elif outcome == "failed":
        attrs["attempts"] = int(attrs.get("attempts") or 0) + 1
        gap["state"] = "waiting"
        attrs["retry_after"] = (at + RETRY_AFTER * attrs["attempts"]).isoformat()
        if attrs["attempts"] >= MAX_ATTEMPTS:
            attrs["ask_owner"] = True
    elif outcome == "dropped":
        gap["state"] = "dropped"
    gap["updated_at"] = at
    store.put_node(gap)
    return gap


def summary(gap: Row) -> dict[str, Any]:
    attrs = gap.get("attrs") or {}
    return {"node_id": gap["node_id"], "label": gap["label"], "state": gap["state"],
            "reason": attrs.get("reason"), "priority": attrs.get("priority", 0),
            "attempts": attrs.get("attempts", 0), "retry_after": attrs.get("retry_after"),
            "ask_owner": bool(attrs.get("ask_owner"))}
