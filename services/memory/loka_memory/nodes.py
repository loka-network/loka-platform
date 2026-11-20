"""Creating, finding, mentioning and linking nodes. The verbs everything else is written in."""

from __future__ import annotations

import math
import uuid
from datetime import datetime
from typing import Any

from .layers import PRIVACY_OF
from .store import MemoryStore, Row, now
from .text import clip, norm_label

#: States a thing it knows can be in. Archived is not deleted: forgetting an experience is not
#: erasing what it changed. Only the owner deletes.
LIVE = ("candidate", "active", "dormant")
KNOWN = ("candidate", "active", "dormant", "archived")

#: States of a gap on the frontier.
GAP_OPEN = ("open", "studying", "waiting")
GAP_STATES = ("open", "studying", "waiting", "closed", "dropped")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def new_node(
    twin_id: str, kind: str, label: str, *, ontology_version: str, summary: str = "",
    about: str = "owner", origin: str = "owner_said", state: str = "candidate",
    q: float = 0.6, s: float = 0.5, e: float = 0.0, at: datetime | None = None,
    **extra: Any,
) -> Row:
    at = at or now()
    row: Row = {
        "node_id": new_id("n"), "twin_id": twin_id, "kind": kind,
        "label": clip(label, 60), "norm_label": norm_label(label),
        "summary": clip(summary, 400), "about": about, "origin": origin, "state": state,
        "s": s, "e": e, "c": 0.0, "i": 0.0, "q": q, "stability": 1.0, "mentions": 0,
        "access": 1.0, "mastery": 0 if kind == "concept" else None, "slot_key": None,
        "version": 1, "superseded_by": None, "locked": kind == "value", "sealed": False,
        "region": None, "attrs": {"privacy": PRIVACY_OF.get(kind, 0.3)}, "embedding": None,
        "ontology_version": ontology_version, "last_mentioned_at": None,
        "created_at": at, "updated_at": at,
    }
    row.update(extra)
    return row


def find(store: MemoryStore, twin_id: str, kind: str, label: str,
         states: tuple[str, ...] = KNOWN) -> Row | None:
    """The current node of this kind with this label, if there is one. Superseded versions
    are history, not candidates for a match."""
    key = norm_label(label)
    if not key:
        return None
    for node in store.list_nodes(twin_id, kinds=(kind,), states=states):
        if node["norm_label"] == key and not node.get("superseded_by"):
            return node
    return None


def mention(node: Row, at: datetime, *, by_owner: bool) -> Row:
    """Someone brought it up again.

    Only the owner's own words make a memory more stable. Recall does not count: a twin that
    strengthened whatever it kept bringing up would talk itself into thinking its own habits
    were the person's priorities.
    """
    node["mentions"] = int(node.get("mentions") or 0) + 1
    node["last_mentioned_at"] = at
    node["updated_at"] = at
    if by_owner:
        node["stability"] = float(node.get("stability") or 1.0) * 1.5 + 1.0
        node["c"] = 1.0 - math.exp(-node["mentions"] / 3.0)
    if node["state"] in ("dormant", "archived"):
        node["state"] = "active"
    return node


def add_evidence(store: MemoryStore, node: Row, *, level: str, quote: str = "",
                 record_id: str | None = None, source_url: str | None = None) -> str:
    evidence_id = new_id("ev")
    store.add_evidence({
        "evidence_id": evidence_id, "twin_id": node["twin_id"], "node_id": node["node_id"],
        "level": level, "record_id": record_id, "source_url": source_url,
        "quote": clip(quote, 300),
    })
    return evidence_id


def link(store: MemoryStore, twin_id: str, src: str, dst: str, rel: str, *,
         weight: float = 0.3, bump: float = 0.1, evidence_id: str | None = None) -> Row:
    """Make the edge, or make an existing one stronger."""
    if src == dst:
        return {}
    edge = store.get_edge(src, dst, rel)
    if edge is None:
        edge = {"twin_id": twin_id, "src": src, "dst": dst, "rel": rel, "weight": weight,
                "co_activations": 0, "evidence_ids": []}
    else:
        edge["weight"] = min(1.0, float(edge["weight"]) + bump)
    if evidence_id and evidence_id not in edge["evidence_ids"]:
        edge["evidence_ids"] = [*edge["evidence_ids"], evidence_id][-20:]
    store.put_edge(edge)
    return edge


def public(node: Row) -> Row:
    """A node as the API shows it: no embedding, timestamps as strings."""
    out = {k: v for k, v in node.items() if k not in ("embedding", "norm_label")}
    for key in ("created_at", "updated_at", "last_mentioned_at"):
        if isinstance(out.get(key), datetime):
            out[key] = out[key].isoformat()
    return out
