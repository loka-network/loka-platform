"""loka_memory -- the twin's memory layer and its sea (识海).

    records  (L0)  what was said or read, exactly
    the sea  (L1-L4 + frontier)  nodes with evidence, edges typed by the sea ontology
    recall   seeds -> spreading activation -> spotlight -> hedged lines
    study    the frontier's gaps -> research -> self-test -> mastery
    night    merge, wire, fade, regions, sink, snapshot
    runtime  the heartbeat that decides what to do with idle time

Public API: ``Memory``. Everything else is an implementation detail.
"""

from .memory import Memory, NotFound, Refused
from .ontology import SeaSchema, load_schema
from .store import InMemoryStore, MemoryStore, build_store

__all__ = ["Memory", "NotFound", "Refused", "SeaSchema", "load_schema", "InMemoryStore",
           "MemoryStore", "build_store"]
