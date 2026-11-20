"""The write gate: what goes straight in, what waits in the candidate pool, what never enters.

A model reading one chat line is a weak witness. So the rule is about evidence, not about how
confident the model sounds:

  * a project, a fact, an event or a judgment the owner states in their own words, with the
    words found in the message, is active at once -- they said it;
  * a person, topic or concept mentioned in passing is a candidate until it comes up a second
    time -- one mention of a name is not knowing someone;
  * what came from material they handed over is active if its quote checks out;
  * what it read on the web is active as the twin's own knowledge (about=world), never as the
    owner's view;
  * tendencies and values never enter from extraction at all: they are reached by consolidation
    across scenes, and a value only by the owner confirming it.
"""

from __future__ import annotations

from .store import Row

STATED_AT_ONCE = frozenset({"project", "fact", "event", "judgment", "promise"})
NEEDS_REPEAT = frozenset({"person", "topic", "concept"})
PROMOTE_AT_MENTIONS = 2


def initial_state(kind: str, origin: str) -> str:
    if kind in ("tendency", "value"):
        return "candidate"
    if origin in ("owner_material", "research", "system"):
        return "active"
    if kind in STATED_AT_ONCE:
        return "active"
    return "candidate"


def promote(node: Row) -> bool:
    """Candidate -> active once it has come up often enough. Returns whether it moved."""
    if node["state"] != "candidate" or node["kind"] in ("tendency", "value"):
        return False
    if int(node.get("mentions") or 0) >= PROMOTE_AT_MENTIONS:
        node["state"] = "active"
        return True
    return False
