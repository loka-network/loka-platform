"""Tests for industrial People Finder engine and PeopleStore persistence."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import importlib.util
from pathlib import Path
import sys


def _load(rel: str, name: str):
    path = Path(__file__).resolve().parents[1] / "loka_twin" / rel
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_plan_verification_and_tie_breaker_ranking():
    eng = _load("people_engine.py", "loka_twin_people_engine_test")
    plan = eng.extract_plan("Find seed investors backing AI subscription apps in San Francisco")
    assert plan["kind"] == "investors"
    assert any(c["required"] for c in plan["criteria"])
    assert any(not c["required"] for c in plan["criteria"])

    # Run with offline fallback (no external keys set in test env)
    warm_res = eng.execute_people_search(plan["query"], kind="investors", criteria=plan["criteria"], ranking_pref="warm")
    assert len(warm_res["matches"]) >= 2
    assert warm_res["matches"][0].get("via")  # warm intro ranked first!
    assert all("checks" in m for m in warm_res["matches"])


def test_people_store_contacts_prefs_and_schedules():
    store_mod = _load("people_store.py", "loka_twin_people_store_test")
    store = store_mod.PeopleStore(dsn="")
    assert store.backend_name == "memory"

    assert store.get_ranking_pref("t1") == "auto"
    assert store.set_ranking_pref("t1", "warm") == "warm"
    assert store.get_ranking_pref("t1") == "warm"

    c1 = store.upsert_contact(
        "t1",
        person={"id": "p_1", "name": "Robin Patel", "org": "Northbridge"},
        goal="Seed funding",
        initial_draft="Hi Robin",
    )
    assert c1["status"] == "draft_ready"
    # Upsert same person_id deduplicates
    c1_dup = store.upsert_contact("t1", person={"id": "p_1", "name": "Robin Patel"})
    assert c1_dup["id"] == c1["id"]

    updated = store.update_contact("t1", c1["id"], take_over=True, status="waiting")
    assert updated and updated["take_over"] is True

    sched = store.create_schedule(
        "t1",
        query="Find AI investors",
        kind="investors",
        criteria=[{"id": "c1", "text": "Seed AI", "required": True}],
        ranking_pref="warm",
        cadence="daily",
        tz="Asia/Shanghai",
    )
    assert len(store.list_schedules("t1")) == 1
    # Check due_schedules in the future
    due = store.due_schedules(now=datetime.now(timezone.utc) + timedelta(days=2))
    assert any(s["id"] == sched["id"] for s in due)
    ran = store.mark_schedule_ran(sched["id"], 4)
    assert ran and ran["last_match_count"] == 4
    assert store.delete_schedule("t1", sched["id"]) is True
    assert len(store.list_schedules("t1")) == 0
