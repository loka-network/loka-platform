"""The Postgres store against a real server: the same flow the in-memory tests run.

Skipped unless ``LOKA_MEMORY_DSN`` (or ``LOKA_TWIN_DSN``) is set:

    export LOKA_MEMORY_DSN="postgresql://loka:loka@localhost:5433/loka"
"""

from __future__ import annotations

import os
import uuid

import pytest
from loka_memory import Memory
from loka_memory.nodes import find
from loka_memory.store import build_store

DSN = os.getenv("LOKA_MEMORY_DSN") or os.getenv("LOKA_TWIN_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="set LOKA_MEMORY_DSN to run the Postgres tests")

from test_memory import LOKA, LOKA_X, NOTES, Clock, Model  # noqa: E402


def test_the_whole_flow_on_postgres() -> None:
    model, clock = Model(), Clock()
    mem = Memory(build_store(DSN), model, embedder=None, shadow=False, clock=clock)
    twin = f"twin_pg_{uuid.uuid4().hex[:6]}"
    mem.seed(twin, {"about": "做区块链后端的", "current_thing": "PoUW 接链"}, name="东琪",
             core={"question": "要不要辞职创业"})
    model.extractions[LOKA] = LOKA_X
    mem.ingest(twin, LOKA)
    mem.ingest(twin, LOKA)
    assert find(mem.store, twin, "person", "业鑫")["state"] == "active"
    found = mem.recall(twin, "业鑫最近在忙什么")
    assert found["chosen"][0]["label"] == "业鑫"
    assert mem.store.get_trace(found["trace_id"])["chosen"]

    gap = mem.ask_to_study(twin, "PoUW")
    mem.begin_study(twin, gap["node_id"])
    done = mem.finish_study(twin, gap["node_id"], NOTES)
    assert done["concept"]["mastery"] == 1 and done["gap"]["state"] == "closed"

    night = mem.consolidate(twin)
    assert all(step["ok"] for step in night["steps"].values())
    assert mem.snapshots(twin)[-1]["stats"]["nodes"] >= 4

    sea = mem.sea(twin, include_archived=True)
    assert {"person", "project", "concept", "source", "gap"} <= {n["kind"] for n in sea["nodes"]}
    node = find(mem.store, twin, "project", "Loka 分身")
    mem.correct(twin, node["node_id"], "delete")
    assert mem.store.get_node(node["node_id"]) is None



def test_decision_feedback_round_trips_with_a_database_timezone() -> None:
    from psycopg.conninfo import make_conninfo

    assert DSN
    dsn = make_conninfo(DSN, options="-c timezone=Asia/Shanghai")
    clock = Clock()
    store = build_store(dsn)
    twin = f"twin_pg_{uuid.uuid4().hex}"
    rehearsal = f"rh_pg_{uuid.uuid4().hex}"
    feedback_id = uuid.uuid4().hex
    choice, reason = "等回滚验证完成再发布", "恢复服务还没验证过"
    try:
        store.put_rehearsal({
            "rehearsal_id": rehearsal, "twin_id": twin,
            "situation": "主网发布前回滚验证还没完成，你怎么选？",
            "prediction": "照常发布", "confidence": 0.5, "state": "open",
        })
        mem = Memory(store, None, shadow=False, clock=clock)
        saved = mem.save_decision_feedback(twin, rehearsal, feedback_id, choice, reason)
        assert mem.rehearsals(twin)["feedback"] == [saved]
        assert mem.save_decision_feedback(twin, rehearsal, feedback_id, choice, reason) == saved
        mem.withdraw_decision_feedback(twin, feedback_id)
        assert mem.rehearsals(twin)["feedback"] == []
        assert store.get_feedback(twin, feedback_id)["choice"] == ""
    finally:
        store._pool.close()
