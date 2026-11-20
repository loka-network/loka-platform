"""Forgetting, on three lines: how much it mattered, how often it came back, what crowds it.

    λ = λbase(layer) · (1 − α·e) · (1 − β·c) · (1 + γ·i)
    retention = exp(−λ · days since the owner last brought it up)

Emotional weight (e) and consolidation (c, which grows with the owner's re-mentions) slow the
fade; interference (i, similar things competing) speeds it. Nothing is deleted: a node that has
faded goes dormant, and one that has faded and never mattered much is archived, where it still
exists and comes back the moment the owner mentions it.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

from .layers import DECAY_BASE, LAYER_OF
from .store import MemoryStore, Row

ALPHA, BETA, GAMMA = 0.5, 0.6, 0.5

#: Below this it is dormant: still recallable, but only by a strong match.
DORMANT_BELOW = 0.30
#: Archived only when all three hold. A significant memory is never archived by time alone.
ARCHIVE_AFTER_DAYS = 30
ARCHIVE_SIGNIFICANCE = 0.45
ARCHIVE_BELOW = 0.06


def _aware_days(node: Row, at: datetime) -> float:
    ref = node.get("last_mentioned_at") or node.get("created_at")
    if ref is None:
        return 0.0
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=at.tzinfo)
    return max(0.0, (at - ref).total_seconds() / 86400.0)


def rate(node: Row) -> float:
    base = DECAY_BASE.get(LAYER_OF.get(node["kind"], 2), 0.012)
    e, c, i = float(node.get("e") or 0), float(node.get("c") or 0), float(node.get("i") or 0)
    stability = max(1.0, float(node.get("stability") or 1.0))
    sig = float(node["s"] if node.get("s") is not None else 0.5)
    return (base * (1 - ALPHA * e) * (1 - BETA * c) * (1 + GAMMA * i) * (1.5 - sig)
            / math.sqrt(stability))


def retention(node: Row, at: datetime) -> float:
    if node.get("locked") or node["kind"] in ("value", "gap", "source"):
        return 1.0
    return math.exp(-rate(node) * _aware_days(node, at))


def decay_pass(store: MemoryStore, twin_id: str, at: datetime) -> dict[str, Any]:
    """Move faded nodes down to dormant or archived. Never up: waking is a mention's job."""
    moved = {"dormant": 0, "archived": 0}
    for node in store.list_nodes(twin_id, states=("active", "dormant", "candidate")):
        r = retention(node, at)
        days = _aware_days(node, at)
        target = node["state"]
        if (days >= ARCHIVE_AFTER_DAYS and float(node.get("s") or 0) < ARCHIVE_SIGNIFICANCE
                and r < ARCHIVE_BELOW):
            target = "archived"
        elif r < DORMANT_BELOW and node["state"] == "active":
            target = "dormant"
        if target != node["state"]:
            node["state"] = target
            node["updated_at"] = at
            store.put_node(node)
            moved[target] += 1
    return moved
