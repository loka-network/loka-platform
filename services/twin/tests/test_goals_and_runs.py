"""Work that outlives the page that asked for it, and the goals it can keep."""

from __future__ import annotations

import importlib
import json
import threading
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient
from loka_twin import agent_runtime, goals, runs

app_module = importlib.import_module("loka_twin.app")
client = TestClient(app_module.app)


@pytest.fixture
def twin() -> str:
    return client.post("/v1/twins", json={"display_name": "Owner"}).json()["twin_id"]


@pytest.fixture
def model(monkeypatch):
    """A model that waits to be told it may answer, so a test can act while it is busy."""

    class Model:
        sent: list[Any] = []
        replies: list[Any] = []
        go = threading.Event()

    held = Model()
    held.sent, held.replies, held.go = [], [], threading.Event()

    def call(messages, **_k):
        held.sent.append([dict(m) for m in messages])
        assert held.go.wait(5)
        reply = held.replies.pop(0) if held.replies else {"content": "ok"}
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(agent_runtime, "_llm_config", lambda: ("https://llm.test", "k", "m"))
    monkeypatch.setattr(agent_runtime, "_call_llm_with_tools", call)
    monkeypatch.setattr(
        app_module._memory, "recall", lambda *_a, **_k: {"chosen": [], "traits": []}
    )
    return held


def _tool(name: str, **args: Any) -> dict[str, Any]:
    return {
        "content": None,
        "tool_calls": [{"id": "c1", "function": {"name": name, "arguments": json.dumps(args)}}],
    }


def _until(check, seconds: float = 5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if found := check():
            return found
        time.sleep(0.01)
    raise AssertionError("did not happen in time")


def _ask_and_leave(twin: str, prompt: str, session: str = "main") -> str:
    """Start a run the way the endpoint does, and never read what it streams."""
    app_module.run_twin_agent_sse(twin, app_module.AgentRunBody(prompt=prompt, session_id=session))
    return _until(lambda: [m["run_id"] for m in _thread(twin, session) if m.get("run_id")])[-1]


def _thread(twin: str, session: str = "main") -> list[dict[str, Any]]:
    return client.get(f"/v1/twins/{twin}/messages", params={"session": session}).json()["messages"]


def _live(twin: str) -> list[dict[str, Any]]:
    return client.get(f"/v1/twins/{twin}/agent/runs").json()["runs"]


def _done(twin: str) -> None:
    _until(lambda: not _live(twin))


def test_the_work_finishes_after_the_page_is_closed(model, twin) -> None:
    run_id = _ask_and_leave(twin, "Compare the two")
    live = _live(twin)
    assert [(r["id"], r["prompt"], r["session_id"]) for r in live] == [
        (run_id, "Compare the two", "main")
    ]
    model.replies = [{"content": "The first one."}]
    model.go.set()
    _done(twin)
    rows = _thread(twin)
    assert [(r["kind"], r["text"]) for r in rows] == [
        ("said_by_user", "Compare the two"),
        ("replied_by_twin", "The first one."),
    ]
    assert "run_id" not in rows[0] and "interrupted" not in rows[0]


def test_a_page_that_comes_back_sees_it_from_the_start(model, twin) -> None:
    run_id = _ask_and_leave(twin, "Go")
    model.replies = [_tool("search_chat_history", query="x"), {"content": "Here."}]
    model.go.set()
    body = client.get(f"/v1/twins/{twin}/agent/runs/{run_id}/stream").text
    assert body.index("event: step") < body.index("event: answer") < body.index("event: done")
    # A moment too late still works; something that never was does not.
    assert "Here." in client.get(f"/v1/twins/{twin}/agent/runs/{run_id}/stream").text
    assert client.get(f"/v1/twins/{twin}/agent/runs/run_no/stream").status_code == 404


def test_the_message_is_not_part_of_its_own_history(model, twin) -> None:
    model.go.set()
    client.post(f"/v1/twins/{twin}/agent/run", json={"prompt": "Only once"})
    assert [m["content"] for m in model.sent[0]].count("Only once") == 1


def test_one_conversation_does_one_thing_at_a_time(model, twin) -> None:
    _ask_and_leave(twin, "First")
    again = client.post(f"/v1/twins/{twin}/agent/run", json={"prompt": "Second"})
    assert again.status_code == 409
    _ask_and_leave(twin, "Elsewhere", session="s_b")
    assert len(_live(twin)) == 2
    model.go.set()
    _done(twin)
    assert [m["text"] for m in _thread(twin) if m["kind"] == "said_by_user"] == ["First"]
    assert client.post(f"/v1/twins/{twin}/agent/run", json={"prompt": "Second"}).status_code == 200


def test_stopping_means_the_next_step_never_runs(monkeypatch, model, twin) -> None:
    ran = []
    monkeypatch.setattr(
        agent_runtime,
        "_execute_tool",
        lambda name, *_a, **_k: (ran.append(name), ({}, None, "done"))[1],
    )
    run_id = _ask_and_leave(twin, "Send the email")
    assert client.post(f"/v1/twins/{twin}/agent/runs/{run_id}/stop").json()["ok"]
    assert _live(twin)[0]["stopping"] is True
    model.replies = [_tool("send_outreach_email", to_email="a@b.c")]
    model.go.set()
    _done(twin)
    assert ran == []
    assert _thread(twin)[-1]["text"] == "Stopped. Nothing had been done yet."


def test_stopping_names_what_was_already_done(monkeypatch, model, twin) -> None:
    started = threading.Event()
    let_go = threading.Event()

    def tool(name, *_a, **_k):
        started.set()
        assert let_go.wait(5)
        return {}, None, "done"

    monkeypatch.setattr(agent_runtime, "_execute_tool", tool)
    model.replies = [_tool("read_emails"), _tool("send_outreach_email")]
    model.go.set()
    run_id = _ask_and_leave(twin, "看看邮件")
    assert started.wait(5)
    client.post(f"/v1/twins/{twin}/agent/runs/{run_id}/stop")
    let_go.set()
    _done(twin)
    last = _thread(twin)[-1]
    assert last["text"].startswith("已停下。停下前做完的：") and len(last["steps"]) == 1


def test_a_message_cut_off_by_a_restart_says_so(model, twin) -> None:
    _ask_and_leave(twin, "Long one")
    with runs._lock:
        kept = runs._runs.pop(twin)  # what a new process knows: nothing
    row = _thread(twin)[-1]
    assert row["kind"] == "said_by_user" and row["interrupted"] is True and "run_id" not in row
    runs._runs[twin] = kept
    model.go.set()
    _done(twin)


def test_a_crash_ends_the_run_instead_of_leaving_it_working(monkeypatch, model, twin) -> None:
    def broken(*_a, **_k):
        raise RuntimeError("boom")
        yield

    monkeypatch.setattr(agent_runtime, "stream_agent_run", broken)
    body = client.post(f"/v1/twins/{twin}/agent/run", json={"prompt": "Go"}).text
    assert "event: answer" not in body and "boom" not in body
    assert _live(twin) == [] and _thread(twin)[-1]["interrupted"] is True


@pytest.mark.parametrize(
    ("reply", "title"),
    [({"content": "Here."}, "Done"), (RuntimeError("down"), "This didn't get done")],
)
def test_devices_hear_about_it_only_when_nobody_was_watching(
    monkeypatch, model, twin, reply, title
) -> None:
    told = []
    monkeypatch.setattr(runs, "SEEN_GRACE_SECONDS", 0.3)
    monkeypatch.setattr(
        app_module, "_tell_them_it_ended", lambda run, ok: told.append((run.prompt, ok))
    )
    model.replies = [reply]
    model.go.set()
    client.post(f"/v1/twins/{twin}/agent/run", json={"prompt": "Watched"})
    time.sleep(0.4)
    assert told == []
    model.go.clear()
    model.replies = [reply]
    _ask_and_leave(twin, "Left")
    model.go.set()
    _until(lambda: told)
    assert told == [("Left", title == "Done")]


def test_a_started_service_can_reach_devices_from_a_run(monkeypatch, model) -> None:
    """Goes through startup, which the other tests skip."""
    told = []

    async def deliver(twin_id, **event):
        told.append((twin_id, event["title"], event["body"]))

    monkeypatch.setattr(app_module.push_hub, "deliver", deliver)
    monkeypatch.setattr(runs, "SEEN_GRACE_SECONDS", 0.1)
    monkeypatch.setattr(app_module, "_main_loop", None)
    with TestClient(app_module.app) as started:
        twin_id = started.post("/v1/twins", json={"display_name": "Owner"}).json()["twin_id"]
        _ask_and_leave(twin_id, "帮我看看")
        model.go.set()
        _until(lambda: told)
    assert told == [(twin_id, "做完了", "帮我看看")]


# ── goals ──


def _goals(twin: str) -> dict[str, Any]:
    return client.get(f"/v1/twins/{twin}/goals").json()


def test_a_goal_moves_by_finishing_its_steps(twin) -> None:
    assert _goals(twin) == {"goals": [], "fresh": True}
    goal = client.post(
        f"/v1/twins/{twin}/goals",
        json={
            "title": " Five paying  customers ",
            "due": "2027-03-31",
            "steps": ["Call Li", " ", "Send quote"],
        },
    ).json()["goal"]
    assert goal["title"] == "Five paying customers" and goal["due"] == "2027-03-31"
    assert [s["title"] for s in goal["steps"]] == ["Call Li", "Send quote"]
    url, (first, second) = f"/v1/twins/{twin}/goals/{goal['id']}", [s["id"] for s in goal["steps"]]
    goal = client.patch(url, json={"done_steps": [first], "add_steps": ["Follow up"]}).json()[
        "goal"
    ]
    assert [s["done"] for s in goal["steps"]] == [True, False, False]
    goal = client.patch(
        url, json={"reopen_steps": [first], "remove_steps": [second], "due": ""}
    ).json()["goal"]
    assert [(s["title"], s["done"]) for s in goal["steps"]] == [
        ("Call Li", False),
        ("Follow up", False),
    ]
    assert goal["due"] is None
    client.patch(url, json={"status": "dropped"})
    assert _goals(twin) == {"goals": [], "fresh": False}


def test_goals_belong_to_one_twin_and_have_limits(twin) -> None:
    other = client.post("/v1/twins", json={"display_name": "Other"}).json()["twin_id"]
    goal = client.post(f"/v1/twins/{twin}/goals", json={"title": "Mine"}).json()["goal"]
    assert _goals(other)["goals"] == []
    assert (
        client.patch(f"/v1/twins/{other}/goals/{goal['id']}", json={"title": "x"}).status_code
        == 404
    )
    assert client.post(f"/v1/twins/{twin}/goals", json={"title": "  "}).status_code == 422
    full = client.patch(
        f"/v1/twins/{twin}/goals/{goal['id']}", json={"add_steps": ["s"] * goals.MAX_STEPS}
    )
    assert full.status_code == 200
    assert (
        client.patch(f"/v1/twins/{twin}/goals/{goal['id']}", json={"add_steps": ["x"]}).status_code
        == 422
    )


def test_chat_can_start_and_update_a_goal(model, twin) -> None:
    model.go.set()
    model.replies = [
        _tool("save_goal", title="Ship it", add_steps=["Write", "Test"]),
        {"content": "Saved."},
    ]
    client.post(f"/v1/twins/{twin}/agent/run", json={"prompt": "Keep a goal: ship it"})
    goal = _goals(twin)["goals"][0]
    assert goal["title"] == "Ship it"
    model.replies = [
        _tool("save_goal", goal_id=goal["id"], done_steps=[goal["steps"][0]["id"]]),
        {"content": "Updated."},
    ]
    client.post(f"/v1/twins/{twin}/agent/run", json={"prompt": "I finished writing"})
    assert (
        goal["id"] in model.sent[2][0]["content"] and "(to do) Write" in model.sent[2][0]["content"]
    )
    goal = _goals(twin)["goals"][0]
    assert [s["done"] for s in goal["steps"]] == [True, False] and goal["title"] == "Ship it"


def test_a_goal_that_could_not_be_saved_is_never_called_saved(monkeypatch, model, twin) -> None:
    def down(*_a, **_k):
        raise OSError("db down")

    monkeypatch.setattr(app_module._goal_store, "create", down)
    model.go.set()
    model.replies = [_tool("save_goal", title="Ship it"), {"content": "Not saved."}]
    client.post(f"/v1/twins/{twin}/agent/run", json={"prompt": "Keep a goal"})
    assert json.loads(model.sent[1][-1]["content"]) == {"error": "not_saved"}
