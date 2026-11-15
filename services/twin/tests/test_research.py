"""Going off to learn things on its own.

What has to hold:

  * "去查一下 X" is a request to go and read, answered at once and done in the background;
  * what it read lands as material: notes on the desk, the pages it came from, learned lines;
  * left alone, it picks its own topic from what it knows of them;
  * it never fetches anything inside the network it runs in, however a result is dressed up.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient
from loka_twin import incoming, search
from loka_twin.app import app

client = TestClient(app)
app_module = importlib.import_module("loka_twin.app")

REGISTRATION = {"display_name": "东琪", "about": "做区块链后端的，在把 PoUW 接进链里",
                "timezone": "Asia/Shanghai"}

PAGE = {"url": "https://example.org/pouw", "title": "什么是 PoUW",
        "text": "PoUW 把挖矿的算力用在有用的计算上，比如矩阵乘法。" * 20}


@contextmanager
def _web_and_model(topics: list[dict] | None = None) -> Iterator[list[str]]:
    """Search, fetch and the model, all faked; yields the queries searched."""
    backend = app_module._backend
    original = backend.complete
    queries: list[str] = []
    real_search, real_fetch = search.search, search.fetch

    def complete(system: str, user: str):
        if "列出 1 到 3 个" in user:
            return json.dumps(topics or [], ensure_ascii=False), 1, 1
        if "搜索关键词" in user:          # query planning: no better idea than the topic
            return "[]", 1, 1
        if "哪些结果可能真的在讲" in user:
            return "[1]", 1, 1
        return json.dumps({
            "relevant": True,
            "summary": "PoUW 是把挖矿算力用于有用计算的共识。",
            "points": [{"text": "Pearl 用矩阵乘法当工作量", "source": 1},
                       {"text": "验证成本比重新计算低", "source": 1}],
            "matters": "你在做的 PoUW 整合可以参考它的验证方式",
        }, ensure_ascii=False), 1, 1

    def fake_search(query: str, limit: int = 6):
        queries.append(query)
        return [{"title": "什么是 PoUW", "url": PAGE["url"], "snippet": "PoUW 简介"}]

    backend.complete = complete  # type: ignore[method-assign]
    search.search, search.fetch = fake_search, lambda url: PAGE  # type: ignore[assignment]
    try:
        yield queries
    finally:
        backend.complete = original  # type: ignore[method-assign]
        search.search, search.fetch = real_search, real_fetch  # type: ignore[assignment]


def _twin() -> str:
    return client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]


def test_asking_it_to_look_something_up_sends_it_off() -> None:
    assert incoming.research_topic("去查一下 Pearl 的 PoUW") == "Pearl 的 PoUW"
    assert incoming.research_topic("帮我查查零知识证明。") == "零知识证明"
    assert incoming.research_topic("今天改了一天 bug") is None

    twin_id = _twin()
    with _web_and_model() as queries:
        body = client.post(f"/v1/twins/{twin_id}/tell",
                           json={"text": "去查一下 Pearl 的 PoUW"}).json()
    assert body["why_not"] == "research" and "Pearl 的 PoUW" in body["reply"]
    assert queries == ["Pearl 的 PoUW"]

    job = client.get(f"/v1/twins/{twin_id}/jobs").json()["jobs"][0]
    assert job["kind"] == "research" and job["status"] == "done"
    src = client.get(f"/v1/twins/{twin_id}/sources").json()["sources"][0]
    assert src["kind"] == "web" and src["title"] == "Pearl 的 PoUW"
    assert src["links"] == [{"title": "什么是 PoUW", "url": PAGE["url"]}]
    assert [x["text"] for x in src["learned"]] == [
        "Pearl 用矩阵乘法当工作量", "验证成本比重新计算低"]
    assert src["learned"][0]["source_url"] == PAGE["url"]
    assert "参考它的验证方式" in src["excerpt"]


def test_left_alone_it_picks_its_own_topic() -> None:
    twin_id = _twin()
    picks = [{"topic": "PoUW 验证", "query": "proof of useful work verification", "why": "x"}]
    with _web_and_model(picks) as queries:
        body = client.post(f"/v1/twins/{twin_id}/research", json={}).json()
    assert body["queued"] is True
    assert queries == ["proof of useful work verification"]
    src = client.get(f"/v1/twins/{twin_id}/sources").json()["sources"][0]
    assert src["title"] == "PoUW 验证"


def test_nothing_found_is_said_rather_than_invented() -> None:
    twin_id = _twin()
    with _web_and_model([]):
        client.post(f"/v1/twins/{twin_id}/research", json={})
    job = client.get(f"/v1/twins/{twin_id}/jobs").json()["jobs"][0]
    assert job["status"] == "failed"
    assert client.get(f"/v1/twins/{twin_id}/sources").json()["sources"] == []


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:8781/health", "http://10.0.0.5/", "http://169.254.169.254/latest",
    "http://[::1]/", "file:///etc/passwd", "ftp://example.org/x", "http://user:pw@example.org/",
])
def test_it_never_fetches_inside_the_network(url: str) -> None:
    with pytest.raises(search.Unsafe):
        search.check_url(url)


def test_a_bing_redirect_is_unwrapped_to_the_real_page() -> None:
    wrapped = "https://www.bing.com/ck/a?!&&p=abc&u=a1aHR0cHM6Ly9leGFtcGxlLm9yZy94&ntb=1"
    assert search._unwrap_bing(wrapped) == "https://example.org/x"


def test_a_page_is_reduced_to_its_article() -> None:
    title, text = search.extract(
        "<html><title>T</title><nav>菜单菜单菜单菜单菜单菜单菜单</nav>"
        "<article><p>这一段是正文，长度足够被保留下来。</p></article></html>"
    )
    assert title == "T" and "正文" in text and "菜单" not in text


def test_pages_about_something_else_are_not_kept() -> None:
    """A dictionary entry for the word "pearl" is not something it learned about Pearl."""
    twin_id = _twin()
    with _web_and_model():
        backend = app_module._backend
        faked = backend.complete

        def irrelevant(system: str, user: str):
            if "记笔记" in user:
                return json.dumps({"relevant": False, "summary": "词典释义", "points": []}), 1, 1
            return faked(system, user)

        backend.complete = irrelevant  # type: ignore[method-assign]
        client.post(f"/v1/twins/{twin_id}/research", json={"topic": "Pearl 的 PoUW"})
    job = client.get(f"/v1/twins/{twin_id}/jobs").json()["jobs"][0]
    assert job["status"] == "failed"
    assert client.get(f"/v1/twins/{twin_id}/sources").json()["sources"] == []


def test_asking_whether_it_can_look_things_up_is_not_an_errand() -> None:
    """A question about the ability carries the same marker as a request to use it.

    "Can you look things up online for me?" was sent off to search for "things online": a
    question about what it is became a nonsense errand, and the person watched it research a
    fragment of their own sentence. The yes-or-no ending is what tells them apart, and a
    topic that is only a filler word is no topic at all.
    """
    for question in ("你能上网帮我查资料吗？", "你能不能查一下资料呢", "帮我查一下资料"):
        assert incoming.research_topic(question) is None

    for errand, topic in (("帮我查一下 Pearl 的 PoUW", "Pearl 的 PoUW"),
                          ("研究一下 EigenLayer 的再质押", "EigenLayer 的再质押")):
        assert incoming.research_topic(errand) == topic


def test_an_empty_searxng_falls_back_instead_of_finding_nothing(monkeypatch) -> None:
    """The first deployment's SearXNG answered every query with 200 and zero results -- every
    engine behind it blocked -- and every research job "failed" in a second."""
    monkeypatch.setenv("LOKA_SEARCH_URL", "http://searxng:8080")
    monkeypatch.setattr(search, "_searxng", lambda base, q: [])
    monkeypatch.setattr(search, "_keyless", lambda q: [
        {"title": "hetu-project/pearl-pouw-analysis", "url": "https://github.com/x/y",
         "snippet": "PoUW"}])
    assert [r["url"] for r in search.search("pearl pouw")] == ["https://github.com/x/y"]


def test_it_comes_back_to_say_it_found_nothing() -> None:
    """It said "I'll go and look" and then, when the search failed, never said anything."""
    twin_id = _twin()
    with _web_and_model():
        backend = app_module._backend
        faked = backend.complete

        def irrelevant(system: str, user: str):
            if "记笔记" in user:
                return json.dumps({"relevant": False, "summary": "", "points": []}), 1, 1
            return faked(system, user)

        backend.complete = irrelevant  # type: ignore[method-assign]
        client.post(f"/v1/twins/{twin_id}/tell", json={"text": "去查一下 Pearl 的 PoUW"})
    last = client.get(f"/v1/twins/{twin_id}/messages").json()["messages"][-1]
    assert last["kind"] == "replied_by_twin" and "没找到" in last["text"]


def test_it_comes_back_to_say_what_it_found() -> None:
    twin_id = _twin()
    with _web_and_model():
        client.post(f"/v1/twins/{twin_id}/tell", json={"text": "去查一下 Pearl 的 PoUW"})
    last = client.get(f"/v1/twins/{twin_id}/messages").json()["messages"][-1]
    assert "查完「Pearl 的 PoUW」了" in last["text"] and "矩阵乘法" in last["text"]
