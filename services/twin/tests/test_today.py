"""What the Twin had in mind when it answered, and what the Today page is built from."""
from __future__ import annotations

import importlib
import json
from datetime import datetime, timezone
from typing import Any

import pytest
from fastapi.testclient import TestClient
from loka_twin import agent_runtime, connectors, proactive_engine

app_module = importlib.import_module("loka_twin.app")
client = TestClient(app_module.app)


@pytest.fixture
def twin() -> str:
    return client.post("/v1/twins", json={"display_name": "Owner"}).json()["twin_id"]


def _found(*chosen: dict[str, Any], traits: tuple[dict[str, Any], ...] = ()) -> dict[str, Any]:
    return {"chosen": [{"summary": "", "q": 0.9, **c} for c in chosen], "traits": list(traits)}


@pytest.fixture
def model(monkeypatch):
    """A stand-in model that keeps what it was sent and answers with the next line given."""
    sent: list[list[dict[str, Any]]] = []
    replies: list[Any] = []

    def call(messages, **_k):
        sent.append([dict(m) for m in messages])
        reply = replies.pop(0) if replies else {"content": "ok"}
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(agent_runtime, "_llm_config", lambda: ("https://llm.test", "k", "m"))
    monkeypatch.setattr(agent_runtime, "_call_llm_with_tools", call)
    return sent, replies


def _ask(twin: str, prompt: str, **extra: Any) -> dict[str, Any]:
    body = client.post(f"/v1/twins/{twin}/agent/run", json={"prompt": prompt, **extra}).text
    return json.loads(body.split("event: answer\ndata: ", 1)[1].split("\n", 1)[0])


def _last_reply(twin: str) -> dict[str, Any]:
    rows = client.get(f"/v1/twins/{twin}/messages").json()["messages"]
    return [r for r in rows if r["kind"] == "replied_by_twin"][-1]


def test_an_answer_reads_memory_first_and_says_which(monkeypatch, model, twin) -> None:
    calls = []

    def recall(_tid, q, **kw):
        calls.append((q, kw))
        return _found({"node_id": "n1", "label": "No company above half"},
                      {"node_id": "n2", "label": "Just chatting lately", "filled": True},
                      traits=({"node_id": "n3", "kind": "preference", "label": "Verdict first"},))

    monkeypatch.setattr(app_module._memory, "recall", recall)
    answer = _ask(twin, "Should I buy more?")
    system = model[0][0][0]["content"]
    assert "No company above half" in system and "Verdict first" in system
    assert "Just chatting lately" not in system
    assert answer["memories"] == ["n1", "n3"] and "read_memory" not in answer
    assert _last_reply(twin)["memories"] == ["n1", "n3"]
    assert calls == [("Should I buy more?", {"open_gaps": False})]


def test_what_it_looks_up_while_working_counts_once(monkeypatch, model, twin) -> None:
    monkeypatch.setattr(app_module._memory, "recall", lambda _t, q, **_k: _found(
        {"node_id": "n1", "label": "A"}, *([{"node_id": "n2", "label": "B"}] if q == "deeper" else [])))
    model[1].extend([
        {"tool_calls": [{"id": "1", "function": {"name": "recall_memory", "arguments": '{"query":"deeper"}'}}]},
        {"content": "done"}])
    assert _ask(twin, "hello there")["memories"] == ["n1", "n2"]


def test_no_memories_are_claimed_when_the_model_never_answered(monkeypatch, model, twin) -> None:
    monkeypatch.setattr(app_module._memory, "recall", lambda *_a, **_k: _found({"node_id": "n1", "label": "A"}))
    model[1].append(RuntimeError("down"))
    assert _ask(twin, "hello there")["memories"] == []
    assert _last_reply(twin)["memories"] is None


def test_a_broken_memory_does_not_stop_the_answer(monkeypatch, model, twin) -> None:
    def broken(*_a, **_k):
        raise RuntimeError("no memory")

    monkeypatch.setattr(app_module._memory, "recall", broken)
    assert _ask(twin, "hello there")["text"] == "ok"


def test_the_choices_on_the_card_reach_the_model() -> None:
    text = agent_runtime._who_and_what_it_knows(
        {"twin_name": "Nora", "tone": "Direct", "goal": "Five customers", "role": "Investor"}, [],
        datetime(2027, 1, 2, 15, 0))
    for part in ("Nora", "blunt", "Five customers", "Investor", "2027-01-02 15:00"):
        assert part in text
    # Values nobody chose are not passed off as facts about the person.
    assert agent_runtime._who_and_what_it_knows({"twin_name": "My Twin", "role": "Founder"}, [], None) == ""


NOW = datetime(2027, 1, 1, 2, 0, tzinfo=timezone.utc)      # Friday 10:00 in Shanghai


@pytest.mark.parametrize(("said", "due", "title"), [
    ("明天下午三点提醒我给李然报价", "01-02 15:00", "给李然报价"),
    ("提醒我明天下午3点半给李然报价", "01-02 15:30", "给李然报价"),
    ("明天3点提醒我开会", "01-02 15:00", "开会"),
    ("明天上午10点提醒我开会", "01-02 10:00", "开会"),
    ("明天15:20提醒我开会", "01-02 15:20", "开会"),
    ("明天提醒我开会", "01-02 09:00", "开会"),
    ("明天下午提醒我开会", "01-02 14:00", "开会"),
    ("后天早上八点提醒我开会", "01-03 08:00", "开会"),
    ("今晚八点提醒我开会", "01-01 20:00", "开会"),
    ("晚上十二点提醒我睡觉", "01-02 00:00", "睡觉"),
    ("早上8点提醒我开会", "01-02 08:00", "开会"),
    ("周一下午两点提醒我开会", "01-04 14:00", "开会"),
    ("30分钟后提醒我开会", "01-01 10:30", "开会"),
    ("记得早一点跟进张总", "01-01 14:00", "早一点跟进张总"),
    ("remind me tomorrow at 3pm to call Li", "01-02 15:00", None),
])
def test_a_reminder_is_set_for_the_time_they_said(said: str, due: str, title: str | None) -> None:
    got = proactive_engine.extract_followup_from_message(said, now_utc=NOW)
    assert got is not None
    assert got["due_at"].astimezone(proactive_engine._safe_tz("Asia/Shanghai")).strftime("%m-%d %H:%M") == due
    if title:
        assert got["title"] == title


def test_a_reminder_uses_the_clock_where_the_person_is(model, twin) -> None:
    _ask(twin, "明天下午三点提醒我开会", timezone="America/New_York")
    due = client.get(f"/v1/twins/{twin}/activity").json()["followups"][0]["due_at"]
    local = datetime.fromisoformat(due).astimezone(proactive_engine._safe_tz("America/New_York"))
    assert (local.hour, local.minute) == (15, 0)
    assert _ask(twin, "hello there", timezone="Not/AZone")["text"] == "ok"


def test_todays_calendar(monkeypatch, twin) -> None:
    url = f"/v1/twins/{twin}/calendar/today?tz=Asia/Shanghai"
    assert client.get(url).json()["events"] is None
    connectors.hold(twin, "calendar", {"method": "google_oauth", "access_token": "t"}, "me")
    asked: dict[str, Any] = {}

    def events(_token, _refresh, **kw):
        asked.update(kw)
        return [
            {"id": "a", "summary": "Call", "start": {"dateTime": "2027-01-01T10:00:00+08:00"},
             "end": {"dateTime": "2027-01-01T11:00:00+08:00"}},
            {"id": "b", "summary": "Holiday", "start": {"date": "2027-01-01"}},
            {"id": "c", "status": "cancelled"},
            {"id": "d", "attendees": [{"self": True, "responseStatus": "declined"}]},
        ]

    try:
        monkeypatch.setattr(connectors, "gcal_events", events)
        got = client.get(url).json()["events"]
        assert [(e["title"], e["start"]) for e in got] == [
            ("Call", "2027-01-01T10:00:00+08:00"), ("Holiday", None)]
        assert asked["time_min"].hour == 0 and (asked["time_max"] - asked["time_min"]).days == 1

        def fail(*_a, **_k):
            raise connectors.ConnectError("expired token abc")

        monkeypatch.setattr(connectors, "gcal_events", fail)
        failed = client.get(url)
        assert failed.status_code == 502 and "abc" not in failed.text
    finally:
        connectors.drop(twin, "calendar")


def test_drafts_waiting_to_be_read_are_named(monkeypatch, twin) -> None:
    monkeypatch.setattr(app_module._people_store, "list_contacts", lambda _t: [
        {"status": "draft_ready", "person": {"name": "Li"}}, {"status": "waiting", "person": {"name": "Wu"}}])
    assert client.get(f"/v1/twins/{twin}/activity").json()["drafts"] == ["Li"]
