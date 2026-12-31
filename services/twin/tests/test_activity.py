"""What the conversation page needs after a reload, and the record of what was really done."""
from __future__ import annotations

import importlib
import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from loka_twin import agent_runtime

app_module = importlib.import_module("loka_twin.app")

client = TestClient(app_module.app)


@pytest.fixture
def twin() -> str:
    return client.post("/v1/twins", json={"display_name": "Owner"}).json()["twin_id"]


def _run(monkeypatch: pytest.MonkeyPatch, twin: str, prompt: str, *events: tuple[str, dict[str, Any]],
         session: str = "main") -> None:
    def stream(*_a: Any, **_k: Any):
        for name, payload in events:
            yield f"event: {name}\ndata: {json.dumps(payload)}\n\n"

    monkeypatch.setattr(app_module.agent_runtime, "stream_agent_run", stream)
    assert client.post(f"/v1/twins/{twin}/agent/run",
                       json={"prompt": prompt, "session_id": session}).status_code == 200


def _step(tool: str, title: str, status: str = "done") -> tuple[str, dict[str, Any]]:
    return "step", {"id": tool, "tool": tool, "title": title, "status": status}


def _replies(twin: str) -> list[dict[str, Any]]:
    rows = client.get(f"/v1/twins/{twin}/messages").json()["messages"]
    return [r for r in rows if r["kind"] == "replied_by_twin"]


def test_the_confirm_button_is_still_there_after_a_reload(monkeypatch, twin) -> None:
    link = {"type": "link", "url": "https://exchange.test/confirm/1", "labelZh": "去确认", "labelEn": "Confirm"}
    _run(monkeypatch, twin, "buy", _step("exchange_order", "Order", "running"), _step("exchange_order", "Order"),
         ("answer", {"text": "Waiting for you.", "actions": [
             link, {"type": "link", "url": "javascript:alert(1)"}, {"type": "oauth"}, {"type": "other"}, "x"]}))
    reply = _replies(twin)[-1]
    assert reply["actions"] == [link]
    assert reply["steps"] == ["Order"]


def test_a_plain_answer_carries_no_buttons(monkeypatch, twin) -> None:
    _run(monkeypatch, twin, "hello", ("answer", {"text": "Hi.", "actions": []}))
    assert _replies(twin)[-1]["actions"] is None and _replies(twin)[-1]["steps"] is None


def test_activity_lists_work_and_leaves_small_talk_out(monkeypatch, twin) -> None:
    _run(monkeypatch, twin, "hello", _step("recall_memory", "Recall"), ("answer", {"text": "Hi."}))
    _run(monkeypatch, twin, "read my mail", _step("recall_memory", "Recall"), _step("read_emails", "Read mail"),
         ("answer", {"text": "Two new."}), session="s_side")
    _run(monkeypatch, twin, "open the site", _step("browser_inspect_and_act", "Open", "needs_takeover"),
         ("answer", {"text": "Please sign in."}))
    items = client.get(f"/v1/twins/{twin}/activity").json()["items"]
    assert [(i["title"], i["steps"], i["waiting"]) for i in items] == [
        ("open the site", ["Open"], True), ("read my mail", ["Read mail"], False)]
    assert items[1]["session_id"] == "s_side"


def test_a_new_twin_has_no_activity_and_nobody_elses(monkeypatch, twin) -> None:
    _run(monkeypatch, twin, "read my mail", _step("read_emails", "Read mail"), ("answer", {"text": "ok"}))
    other = client.post("/v1/twins", json={"display_name": "Other"}).json()["twin_id"]
    body = client.get(f"/v1/twins/{other}/activity").json()
    assert (body["items"], body["running"], body["followups"]) == ([], [], [])
    assert client.get("/v1/twins/nobody/activity").status_code == 404


def test_activity_shows_synced_apps_running_reads_and_notes(monkeypatch, twin) -> None:
    app_module.connectors.hold(twin, "mail", {"method": "google_oauth"}, "me@example.test")
    app_module.connectors.mark_synced(twin, "mail", 7)
    try:
        app_module._new_job(twin, "notes.pdf")
        app_module._store.add_context({
            "context_id": "ctx_note_activity", "twin_id": twin, "state_text": "", "trigger": "note",
            "observed_at": app_module._now(), "features": {"reply": "**Good morning**\nTwo meetings."}})
        body = client.get(f"/v1/twins/{twin}/activity").json()
        by_kind = {i["kind"]: i for i in body["items"]}
        assert by_kind["sync"]["count"] == 7 and by_kind["sync"]["scope"] == "mail"
        assert by_kind["note"]["title"] == "Good morning"
        assert body["running"][0]["name"] == "notes.pdf"
    finally:
        app_module.connectors.drop(twin, "mail")


def test_a_model_failure_does_not_show_server_details(monkeypatch) -> None:
    monkeypatch.setattr(agent_runtime, "_llm_config", lambda: ("https://llm.test", "secret-key", "m"))

    def fail(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("balance too low at https://llm.test")

    monkeypatch.setattr(agent_runtime, "_call_llm_with_tools", fail)
    out = "".join(agent_runtime.stream_agent_run("tw", "你好", people_store=None))
    answer = json.loads(out.split("event: answer\ndata: ", 1)[1].split("\n", 1)[0])
    assert "请过一会儿再发一次" in answer["text"]
    assert "twin.env" not in out and "llm.test" not in out
