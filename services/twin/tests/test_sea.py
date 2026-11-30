"""The memory layer, as the twin uses it.

What has to hold:

  * registering gives the sea its first nodes, each with the words it came from;
  * what the owner says is remembered, and the voice is handed what comes to mind about it;
  * "go and look up X" closes a gap with knowledge marked as the twin's own reading;
  * the owner's corrections work, and one twin cannot touch another twin's sea.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Iterator
from contextlib import contextmanager

from fastapi.testclient import TestClient
from loka_twin import search
from loka_twin.app import app

client = TestClient(app)
app_module = importlib.import_module("loka_twin.app")

REGISTRATION = {"display_name": "东琪", "about": "做区块链后端的，在把 PoUW 接进链里",
                "timezone": "Asia/Shanghai", "current_thing": "Loka 分身的记忆层"}

SAID = "我这周在跟业鑫对接 Loka 分身的接口"
EXTRACTED = {
    "nodes": [{"kind": "project", "label": "Loka 分身", "summary": "AI 分身",
               "quote": "Loka 分身的接口"},
              {"kind": "person", "label": "业鑫", "summary": "同事", "quote": "跟业鑫对接"}],
    "links": [{"src": "业鑫", "rel": "works_on", "dst": "Loka 分身"}],
    "significance": 0.6, "emotion": 0.1,
}
PAGE = {"url": "https://example.org/pouw", "title": "什么是 PoUW",
        "text": "PoUW 把挖矿的算力用在有用的计算上，比如矩阵乘法。" * 20}


@contextmanager
def _model() -> Iterator[list[str]]:
    """The model, search and fetch, faked. Yields the system prompts the voice was given."""
    backend = app_module._backend
    original_complete, original_converse = backend.complete, backend.converse
    original_name = getattr(backend, "name", "stub")
    systems: list[str] = []
    real_search, real_fetch = search.search, search.fetch

    def complete(system: str, user: str):
        if user.startswith("整理记忆"):
            return json.dumps(EXTRACTED if SAID in user else {}, ensure_ascii=False), 1, 1
        if user.startswith("自测出题"):
            return json.dumps({"question": "PoUW 是什么？", "key_points": ["有用计算"]},
                              ensure_ascii=False), 1, 1
        if user.startswith("自测作答"):
            return json.dumps({"answer": "把挖矿算力用于有用计算"}, ensure_ascii=False), 1, 1
        if user.startswith("自测判卷"):
            return json.dumps({"passed": True, "missing": ""}), 1, 1
        if "搜索关键词" in user:
            return "[]", 1, 1
        if "哪些结果可能真的在讲" in user:
            return "[1]", 1, 1
        if "记笔记" in user:
            return json.dumps({"relevant": True, "summary": "PoUW 是把挖矿算力用于有用计算的共识。",
                               "points": [{"text": "Pearl 用矩阵乘法当工作量", "source": 1}],
                               "matters": "你在做的 PoUW 整合可以参考"},
                              ensure_ascii=False), 1, 1
        return None

    def converse(messages, temperature=0.7):
        systems.append(messages[0]["content"])
        return "嗯，收到。", 1, 1

    backend.complete = complete  # type: ignore[method-assign]
    backend.converse = converse  # type: ignore[method-assign]
    search.search = lambda query, limit=6: [  # type: ignore[assignment]
        {"title": "什么是 PoUW", "url": PAGE["url"], "snippet": "PoUW"}]
    search.fetch = lambda url: PAGE  # type: ignore[assignment]
    try:
        yield systems
    finally:
        backend.complete, backend.converse = original_complete, original_converse
        backend.name = original_name
        search.search, search.fetch = real_search, real_fetch  # type: ignore[assignment]


def _twin() -> str:
    return client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]


def test_registration_gives_the_sea_its_first_nodes() -> None:
    twin_id = _twin()
    sea = client.get(f"/v1/twins/{twin_id}/sea").json()
    kinds = {n["kind"] for n in sea["nodes"]}
    assert {"person", "project"} <= kinds
    project = next(n for n in sea["nodes"] if n["kind"] == "project")
    assert project["layer"] == 2 and project["evidence_count"] == 1
    detail = client.get(f"/v1/twins/{twin_id}/sea/nodes/{project['node_id']}").json()
    assert detail["evidence"][0]["quote"] == "Loka 分身的记忆层"
    assert detail["evidence"][0]["record"]["channel"] == "registration"
    assert client.get("/health").json()["memory"]["ontology"] == "twin-sea-v1"


def test_what_they_say_is_remembered_and_comes_back_to_the_voice() -> None:
    twin_id = _twin()
    with _model() as systems:
        client.post(f"/v1/twins/{twin_id}/tell", json={"text": SAID})
        client.post(f"/v1/twins/{twin_id}/tell", json={"text": SAID})
        found = client.get(f"/v1/twins/{twin_id}/recall", params={"q": "业鑫那边怎么样"}).json()
        assert found["chosen"][0]["label"] == "业鑫"
        client.post(f"/v1/twins/{twin_id}/tell", json={"text": "业鑫那边进展怎么样了？"})
    assert "业鑫" in systems[-1] and "我记得" in systems[-1]
    scene = client.get(f"/v1/twins/{twin_id}/scene", params={"q": "Loka 分身"}).json()
    assert "Loka 分身" in scene["recall"] and "做区块链后端的" in scene["profile"]
    traces = client.get(f"/v1/twins/{twin_id}/sea/traces").json()["traces"]
    assert traces and traces[0]["chosen"]
    sea = client.get(f"/v1/twins/{twin_id}/sea").json()
    person = next(node for node in sea["nodes"] if node["label"] == "业鑫")
    detail = client.get(f"/v1/twins/{twin_id}/sea/nodes/{person['node_id']}").json()
    assert any(e["quote"] == "跟业鑫对接" and e["record"]["excerpt"] == SAID
               for e in detail["evidence"])


def test_looking_something_up_closes_a_gap_with_its_own_reading() -> None:
    twin_id = _twin()
    with _model():
        client.post(f"/v1/twins/{twin_id}/tell", json={"text": "去查一下 PoUW 的验证"})
    gaps = client.get(f"/v1/twins/{twin_id}/sea/frontier").json()["gaps"]
    assert all(g["label"] != "PoUW 的验证" for g in gaps)       # closed, so off the frontier
    sea = client.get(f"/v1/twins/{twin_id}/sea", params={"archived": True}).json()
    concept = next(n for n in sea["nodes"] if n["kind"] == "concept")
    assert concept["about"] == "world" and concept["mastery"] == 1
    closed = next(n for n in sea["nodes"] if n["kind"] == "gap")
    assert closed["state"] == "closed"
    assert any(n["kind"] == "source" for n in sea["nodes"])


def test_the_owner_corrects_and_another_twin_cannot_touch_it() -> None:
    twin_id, other = _twin(), _twin()
    node = next(n for n in client.get(f"/v1/twins/{twin_id}/sea").json()["nodes"]
                if n["kind"] == "project")
    url = f"/v1/twins/{twin_id}/sea/nodes/{node['node_id']}"
    assert client.patch(url, json={"action": "edit", "summary": "做记忆层"}).json()[
        "node"]["summary"] == "做记忆层"
    assert client.patch(url, json={"action": "confirm"}).status_code == 409
    assert client.patch(url, json={"action": "fly"}).status_code == 422
    assert client.get(f"/v1/twins/{other}/sea/nodes/{node['node_id']}").status_code == 404
    assert client.patch(f"/v1/twins/{other}/sea/nodes/{node['node_id']}",
                        json={"action": "delete"}).status_code == 404
    assert client.patch(url, json={"action": "delete"}).json()["deleted"] is True
    assert client.get(url).status_code == 404


def test_asking_it_to_learn_and_the_night_and_what_it_is_doing() -> None:
    twin_id = _twin()
    gap = client.post(f"/v1/twins/{twin_id}/sea/frontier", json={"topic": "再质押"}).json()
    assert gap["gap"]["state"] == "open"
    assert client.get(f"/v1/twins/{twin_id}/sea/frontier").json()["gaps"][0]["label"] == "再质押"
    night = client.post(f"/v1/twins/{twin_id}/sea/consolidate").json()
    assert night["steps"]["fade"]["ok"]
    snaps = client.get(f"/v1/twins/{twin_id}/sea/snapshots").json()["snapshots"]
    assert snaps and snaps[-1]["stats"]["nodes"] >= 2
    status = client.get(f"/v1/twins/{twin_id}/runtime").json()
    assert status["frontier_top"][0]["label"] == "再质押"
    assert status["activity"][0]["what"] == "rest"


def test_structured_output_is_asked_for_once_and_dropped_on_a_server_without_it(monkeypatch):
    """vLLM holds the reply to the schema; a server that refuses the option (a 4xx) is asked
    plainly from then on, without a second refused request per call."""
    import httpx
    from loka_twin.judge import ChatBackend

    sent: list[dict] = []

    def post(url, headers=None, json=None, timeout=None):
        sent.append(json)
        request = httpx.Request("POST", url)
        if "response_format" in json:
            return httpx.Response(400, request=request, json={"error": "unsupported"})
        return httpx.Response(200, request=request, json={
            "choices": [{"message": {"content": '{"same": true}'}}], "usage": {}})

    monkeypatch.setattr(httpx, "post", post)
    backend = ChatBackend("http://model.invalid/v1", None, "qwen")
    schema = {"type": "object", "properties": {"same": {"type": "boolean"}}}
    assert backend.complete_json("s", "u", schema)[0] == '{"same": true}'
    assert backend.structured is False
    assert backend.complete_json("s", "u", schema)[0] == '{"same": true}'
    assert ["response_format" in body for body in sent] == [True, False, False]


def test_a_server_that_keeps_to_the_schema_is_asked_with_it(monkeypatch):
    import httpx
    from loka_twin.judge import ChatBackend

    sent: list[dict] = []

    def post(url, headers=None, json=None, timeout=None):
        sent.append(json)
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"message": {"content": "{}"}}], "usage": {}})

    monkeypatch.setattr(httpx, "post", post)
    backend = ChatBackend("http://model.invalid/v1", None, "qwen")
    backend.complete_json("s", "u", {"type": "object"})
    assert backend.structured is True
    assert sent[0]["response_format"]["json_schema"]["schema"] == {"type": "object"}


def test_the_heartbeat_reminds_of_a_promise_due_tomorrow() -> None:
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    # A time, not a bare day: a bare day is due at its end, which is more than 36 hours away
    # when this runs early in the morning, and the test would depend on the clock.
    tomorrow = (datetime.now(ZoneInfo("Asia/Shanghai")) + timedelta(hours=20)).strftime(
        "%Y-%m-%d %H:%M")
    said = "答应业鑫明天把接口文档发给他"
    extraction = {"nodes": [{"kind": "promise", "label": "明天给业鑫发接口文档",
                             "quote": "把接口文档发给他", "due": tomorrow}]}
    twin_id = _twin()
    with _model():
        backend = app_module._backend
        faked = backend.complete

        def with_promise(system: str, user: str):
            if user.startswith("整理记忆") and said in user:
                return json.dumps(extraction, ensure_ascii=False), 1, 1
            return faked(system, user)

        backend.complete = with_promise  # type: ignore[method-assign]
        client.post(f"/v1/twins/{twin_id}/tell", json={"text": said})
        assert client.get(f"/v1/twins/{twin_id}/runtime").json()["promises_due"][0][
            "label"] == "明天给业鑫发接口文档"
        client.post(f"/v1/twins/{twin_id}/tick")
        client.post(f"/v1/twins/{twin_id}/tick")
    texts = [m["text"] for m in client.get(f"/v1/twins/{twin_id}/messages").json()["messages"]]
    assert sum("提醒一下：「明天给业鑫发接口文档」" in t for t in texts) == 1


def test_relearning_runs_in_the_background_and_reports_back() -> None:
    twin_id = _twin()
    with _model():
        client.post(f"/v1/twins/{twin_id}/tell", json={"text": SAID})
        body = client.post(f"/v1/twins/{twin_id}/sea/relearn").json()
    assert body["queued"] is True
    status = client.get(f"/v1/twins/{twin_id}/runtime").json()
    assert status["last_relearn"]["records"] == 1 and status["doing"]["what"] == "rest"
    assert status["keep_raw_hours"] is None


def test_the_owner_adopts_a_new_kind_through_the_api() -> None:
    twin_id = _twin()
    memory = app_module._memory
    from loka_memory.nodes import new_node
    for label in ["BTC 仓位 30%", "ETH 仓位成本 2400", "SOL 仓位加到 10%", "BTC 仓位止损 58000",
                  "周会定在周一", "Loka 上线", "PoUW 验证", "业鑫在做 Agent"]:
        memory.store.put_node(new_node(twin_id, "fact", label, state="active",
                                       ontology_version=memory.schema.version))
    position = {"name": "Position", "label": "仓位", "hint": "持有的仓位",
                "properties": [{"name": "symbol", "type": "string"}],
                "ids": ["m1", "m2", "m3", "m4"], "related_to": ["project"]}
    with _model():
        backend = app_module._backend
        faked = backend.complete

        def proposing(system: str, user: str):
            if user.startswith("发现新类型"):
                return json.dumps({"types": [position]}, ensure_ascii=False), 1, 1
            return faked(system, user)

        backend.complete = proposing  # type: ignore[method-assign]
        assert client.post(f"/v1/twins/{twin_id}/sea/types/discover").json()["proposed"] == 1
    draft = client.get(f"/v1/twins/{twin_id}/sea/types").json()["proposals"][0]
    url = f"/v1/twins/{twin_id}/sea/types/{draft['id']}"
    assert client.post(url, json={"action": "maybe"}).status_code == 422
    assert client.post(url, json={"action": "accept"}).json()["proposal"]["moved"] == 4
    assert client.post(url, json={"action": "accept"}).status_code == 409
    kinds = {n["kind"] for n in client.get(f"/v1/twins/{twin_id}/sea").json()["nodes"]}
    assert "position" in kinds
    types = client.get(f"/v1/twins/{twin_id}/sea/types").json()
    assert types["types"][0]["name"] == "Position" and types["ontology_version"].endswith(".1")


def test_rehearsing_and_grading_through_the_api() -> None:
    twin_id, other = _twin(), _twin()
    with _model():
        backend = app_module._backend
        faked = backend.complete

        def predicting(system: str, user: str):
            if user.startswith("预演："):
                return json.dumps({"prediction": "会先上线再优化", "options": [],
                                   "confidence": 0.6, "basis": []}, ensure_ascii=False), 1, 1
            return faked(system, user)

        backend.complete = predicting  # type: ignore[method-assign]
        client.post(f"/v1/twins/{twin_id}/tell", json={"text": SAID})
        assert client.post(f"/v1/twins/{twin_id}/sea/rehearse").json()["rehearsed"] >= 1
    body = client.get(f"/v1/twins/{twin_id}/sea/rehearsals").json()
    first = body["open"][0]
    assert first["prediction"] == "会先上线再优化" and first["confidence"] <= 0.4
    url = f"/v1/twins/{twin_id}/sea/rehearsals/{first['rehearsal_id']}"
    assert client.post(f"/v1/twins/{other}/sea/rehearsals/{first['rehearsal_id']}",
                       json={"correct": True}).status_code == 404
    assert client.post(url, json={"correct": True, "outcome": "确实先上线了"}).json()[
        "state"] == "settled"
    assert client.post(url, json={"correct": True}).status_code == 409
    assert client.get(f"/v1/twins/{twin_id}/sea/rehearsals").json()["stats"]["accuracy"] == 1.0


def test_confirmed_scenario_feedback_is_private_idempotent_and_withdrawable() -> None:
    twin, other = _twin(), _twin()
    root = f"/v1/twins/{twin}"
    situation = "主网发布回滚验证还没完成，你会怎么选？"
    prediction = "今晚照常发布"
    choice = "等回滚验证完成再发布"
    reason = "设备恢复方案还没通过测试"

    with _model():
        backend = app_module._backend
        complete = backend.complete

        def predict(system: str, user: str):
            if user.startswith("预演："):
                return json.dumps({"prediction": prediction, "options": [choice],
                                   "confidence": 0.8, "basis": []}), 1, 1
            return complete(system, user)

        backend.complete = predict  # type: ignore[method-assign]
        request = {"situation": situation, "language": "zh"}
        preview = client.post(f"{root}/sea/rehearsals/preview", json=request)
        assert preview.status_code == 200, preview.text
        rehearsal = preview.json()["rehearsal_id"]
        assert client.post(f"{root}/sea/rehearsals/preview", json=request).json()["rehearsal_id"] == rehearsal

    list_url = f"{root}/sea/rehearsals"
    before = client.get(list_url).json()
    assert before["open"][0]["prediction"] == prediction and before["feedback"] == []
    endpoint = f"{list_url}/{rehearsal}/feedback"
    data = {"feedback_id": "a" * 32, "choice": choice, "reason": reason, "confirmed": True}
    assert client.post(endpoint, json={**data, "confirmed": False}).status_code == 422
    assert client.post(endpoint.replace(twin, other), json=data).status_code == 404
    saved = client.post(endpoint, json=data)
    assert saved.status_code == 200
    assert saved.json()["situation"] == situation and saved.json()["source"] == "owner"
    assert client.post(endpoint, json=data).json() == saved.json()
    assert client.post(endpoint, json={**data, "feedback_id": "b" * 32}).status_code == 409
    after = client.get(list_url).json()
    assert after["feedback"] == [saved.json()]
    assert after["open"][0]["state"] == "open"
    assert after["stats"]["settled"] == 0

    scene_url = f"{root}/scene"
    params = {"q": "主网发布回滚验证目前怎么样"}
    examples = client.get(scene_url, params=params).json()["decision_feedback"]
    assert examples == [{"feedback_id": data["feedback_id"], "situation": situation,
                         "choice": choice, "reason": reason}]
    assert client.get(scene_url, params={**params, "audience": "contact:other"}).json()["decision_feedback"] == []
    assert client.get(scene_url, params={"q": "晚饭吃什么"}).json()["decision_feedback"] == []

    withdraw = f"{root}/sea/decision-feedback/{data['feedback_id']}"
    assert client.delete(withdraw.replace(twin, other)).status_code == 404
    assert client.delete(withdraw).status_code == 204
    assert client.delete(withdraw).status_code == 204
    assert client.get(list_url).json()["feedback"] == []
    assert client.get(scene_url, params=params).json()["decision_feedback"] == []
    assert client.post(endpoint, json=data).status_code == 409
    assert client.post(endpoint, json={**data, "feedback_id": "b" * 32}).status_code == 200



def test_price_replay_saves_only_on_confirmation_and_does_not_score() -> None:
    twin_id = _twin()
    base = f"/v1/twins/{twin_id}/sea"
    url = f"{base}/decision-feedback/price-replay"
    before = client.get(f"{base}/rehearsals").json()
    draft = {"feedback_id": "a4" * 16, "language": "zh", "point": 2,
             "reason": "没有新消息，我会先观察"}
    assert client.post(url, json={**draft, "confirmed": False}).status_code == 422
    assert client.get(f"{base}/rehearsals").json()["feedback"] == before["feedback"]
    saved = client.post(url, json={**draft, "confirmed": True})
    assert saved.status_code == 200
    item = saved.json()
    assert item["choice"] == "不入场" and item["prediction"] == "等回调再买"
    assert item["situation"].startswith("假设价格回放")
    assert client.post(url, json={**draft, "confirmed": True}).json() == item
    current = client.get(f"{base}/rehearsals").json()
    assert current["open"] == before["open"] and current["stats"] == before["stats"]
    assert current["feedback"] == [item, *before["feedback"]]
    assert client.post(f"{base}/rehearsals/{item['rehearsal_id']}",
                       json={"correct": True}).status_code == 409
    assert client.delete(f"{base}/decision-feedback/{item['feedback_id']}").status_code == 204
    assert client.get(f"{base}/rehearsals").json()["feedback"] == before["feedback"]
