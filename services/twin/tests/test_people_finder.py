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



def _load_outreach_mail():
    p = Path(__file__).resolve().parents[1] / "loka_twin" / "outreach_mail.py"
    spec = importlib.util.spec_from_file_location("loka_twin_outreach_mail", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_resolve_smtp_from_connected_imap(monkeypatch):
    om = _load_outreach_mail()
    for k in ("LOKA_SMTP_HOST", "LOKA_SMTP_USER", "LOKA_SMTP_PASSWORD", "LOKA_RESEND_API_KEY", "LOKA_OUTREACH_FROM"):
        monkeypatch.delenv(k, raising=False)
    cfg = om.resolve_smtp_config({"provider": "gmail", "user": "founder@gmail.com", "password": "app-pw"})
    assert cfg is not None
    assert cfg["host"] == "smtp.gmail.com"
    assert cfg["port"] == 465
    assert cfg["use_ssl"] is True
    assert cfg["from_email"] == "founder@gmail.com"

    custom = om.resolve_smtp_config({"provider": "custom", "host": "imap.company.io", "user": "a@company.io", "password": "pw"})
    assert custom is not None and custom["host"] == "smtp.company.io"


def test_send_outreach_email_mocked_smtp(monkeypatch):
    om = _load_outreach_mail()
    sent = {}

    class FakeSMTP:
        def __init__(self, host, port, timeout=None, context=None):
            sent["host"] = host
            sent["port"] = port

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def login(self, user, pw):
            sent["user"] = user

        def send_message(self, msg):
            sent["to"] = msg["To"]
            sent["subject"] = msg["Subject"]
            sent["message_id"] = msg["Message-ID"]

    monkeypatch.setattr(om.smtplib, "SMTP_SSL", FakeSMTP)
    res = om.send_outreach_email(
        "investor@fund.vc",
        "Intro from Loka",
        "Hi there, would love to connect.",
        imap_config={"provider": "gmail", "user": "me@gmail.com", "password": "secret"},
    )
    assert res["delivered"] is True
    assert res["channel"] == "smtp"
    assert sent["host"] == "smtp.gmail.com"
    assert sent["to"] == "investor@fund.vc"
    assert res["message_id"] == sent["message_id"]


def test_inbound_email_reply_matches_contact_and_drafts_followup():
    om = _load_outreach_mail()
    ps = _load("people_store.py", "loka_twin_people_store_outreach")
    store = ps.PeopleStore(None)
    c = store.upsert_contact(
        "t1",
        person={"id": "p_robin", "name": "Robin Patel", "email": "robin@northbridge.vc", "org": "Northbridge"},
        goal="Seed round",
        initial_draft="Hi Robin",
    )
    updated = om.ingest_inbound_reply(
        store,
        "t1",
        from_email="Robin@Northbridge.vc",
        subject="Re: Seed round",
        body="Happy to chat Thursday afternoon!",
        message_id="<reply-001@northbridge.vc>",
    )
    assert updated is not None
    assert updated["id"] == c["id"]
    assert updated["status"] == "needs_reply"
    assert updated["unread"] is True
    # Appended inbound contact reply + auto-generated twin draft
    assert updated["messages"][-2]["sender"] == "contact"
    assert updated["messages"][-2]["delivery_status"] == "received_email"
    assert updated["messages"][-1]["sender"] == "twin"
    assert updated["messages"][-1]["status"] == "draft"

    # Dedup: same Message-ID must not be ingested twice
    dup = om.ingest_inbound_reply(
        store,
        "t1",
        from_email="robin@northbridge.vc",
        subject="Re: Seed round",
        body="Happy to chat Thursday afternoon!",
        message_id="<reply-001@northbridge.vc>",
    )
    assert dup is None
