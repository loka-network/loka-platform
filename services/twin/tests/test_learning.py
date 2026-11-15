"""Handing it a file, what it learns from it, and the day's summary.

What has to hold:

  * an exported email, chat or note is read, opened on the desk and recorded as material,
    and handing it over opens that scope -- nothing else;
  * verification codes and bills are skipped before anything is stored;
  * a learned line only highlights words that are really in the material;
  * a line marked wrong never comes back, in the summary or anywhere else;
  * the summary is built from rows: nothing in it that is not on record.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from fastapi.testclient import TestClient
from loka_twin import learning, readers
from loka_twin.app import app

client = TestClient(app)
app_module = importlib.import_module("loka_twin.app")

REGISTRATION = {"display_name": "东琪", "about": "做区块链后端的", "timezone": "Asia/Shanghai"}

EML = """From: =?utf-8?b?546L56OK?= <wang@example.com>
To: me@example.com
Subject: =?utf-8?b?5ZGo5LiJ5o6l5Y+j6IO95LiN6IO95o+Q5YmN?=
Date: Sun, 15 Nov 2026 16:42:00 +0800
Content-Type: text/plain; charset=utf-8

客户把演示挪到周三上午了，结算接口能不能周二晚上先给一个能跑的版本？
"""

CODE_MAIL = """From: Bank <noreply@bank.example>
Subject: Your verification code
Content-Type: text/plain; charset=utf-8

123456
"""


@contextmanager
def _learning(*items: dict) -> Iterator[None]:
    backend = app_module._backend
    original = backend.complete

    def complete(system: str, user: str):
        return json.dumps(list(items), ensure_ascii=False), 10, 10

    backend.complete = complete  # type: ignore[method-assign]
    try:
        yield
    finally:
        backend.complete = original  # type: ignore[method-assign]


def _twin() -> str:
    return client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]


def test_an_email_is_read_opened_and_learned_from(tmp_path: Path) -> None:
    mail = tmp_path / "wang.eml"
    mail.write_text(EML, encoding="utf-8")
    twin_id = _twin()
    learned = [
        {"text": "你这周真正的截止是周二晚上", "quote": "周二晚上先给一个能跑的版本",
         "about": "work"},
        {"text": "老王常把时间往前提", "quote": "这句原文里没有", "about": "people"},
    ]
    with _learning(*learned):
        body = client.post(f"/v1/twins/{twin_id}/tell", json={"text": str(mail)}).json()

    # Received at once, read in the background: the reply is an acknowledgement, not a report.
    assert body["why_not"] == "queued" and "后台" in body["reply"]
    job = client.get(f"/v1/twins/{twin_id}/jobs").json()["jobs"][0]
    assert job["status"] == "done" and job["learned"] == 2
    sources = client.get(f"/v1/twins/{twin_id}/sources").json()["sources"]
    assert len(sources) == 1
    src = sources[0]
    assert src["kind"] == "mail" and "结算接口" in src["excerpt"]
    # The quote that is on the page is kept; the one that is not is dropped, the line kept.
    assert src["learned"][0]["quote"] == "周二晚上先给一个能跑的版本"
    assert src["learned"][1]["quote"] == ""

    grants = {s["id"]: s["granted"] for s in
              client.get(f"/v1/twins/{twin_id}/grants").json()["may_request"]}
    assert grants["mail"] is True and grants["chat"] is False


def test_codes_and_bills_are_skipped_before_anything_is_kept(tmp_path: Path) -> None:
    mbox = tmp_path / "inbox.mbox"
    mbox.write_text("From x\n" + CODE_MAIL + "\nFrom y\n" + EML, encoding="utf-8")
    doc = readers.read(str(mbox))
    assert doc["features"] == {"messages": 1, "skipped": 1}
    assert "123456" not in doc["excerpt"]


def test_a_chat_export_and_a_note_are_read_as_what_they_are(tmp_path: Path) -> None:
    tg = tmp_path / "result.json"
    tg.write_text(json.dumps({"name": "后端组", "messages": [
        {"type": "message", "from": "小李", "text": "节点那边还没压测完"},
        {"type": "message", "from": "东琪", "text": [{"type": "bold", "text": "先切测试网"}]},
    ]}, ensure_ascii=False), encoding="utf-8")
    chat = readers.read(str(tg))
    assert chat["scope"] == "chat" and "东琪: 先切测试网" in chat["excerpt"]

    note = tmp_path / "plan.md"
    note.write_text("# 分身改版\n先做舞台，再接邮箱。", encoding="utf-8")
    doc = readers.read(str(note))
    assert doc["scope"] == "docs" and doc["title"] == "分身改版"


def test_a_wrong_line_never_comes_back(tmp_path: Path) -> None:
    mail = tmp_path / "wang.eml"
    mail.write_text(EML, encoding="utf-8")
    twin_id = _twin()
    with _learning({"text": "老王是需求方", "quote": "", "about": "people"},
                   {"text": "你讨厌开会", "quote": "", "about": "style"}):
        client.post(f"/v1/twins/{twin_id}/tell", json={"text": str(mail)})
        src = client.get(f"/v1/twins/{twin_id}/sources").json()["sources"][0]
        marked = client.post(f"/v1/twins/{twin_id}/learned",
                             json={"context_id": src["context_id"], "index": 1,
                                   "verdict": "wrong"})
        assert marked.status_code == 200
        digest = client.get(f"/v1/twins/{twin_id}/digest").json()

    texts = [i["text"] for g in digest["groups"] for i in g["items"]]
    assert "老王是需求方" in texts and "你讨厌开会" not in texts
    assert digest["unsure"]["text"] == "老王是需求方"
    assert client.post(f"/v1/twins/{twin_id}/learned",
                       json={"context_id": src["context_id"], "index": 9,
                             "verdict": "right"}).status_code == 404


def test_the_summary_is_only_what_is_on_record() -> None:
    built = learning.digest(day="2026-11-15", materials=[], from_chat=[], skipped=0)
    assert built["total"] == 0 and built["groups"] == [] and built["unsure"] is None


def test_what_it_cannot_read_says_why(tmp_path: Path) -> None:
    junk = tmp_path / "x.json"
    junk.write_text("[1, 2]", encoding="utf-8")
    twin_id = _twin()
    body = client.post(f"/v1/twins/{twin_id}/material", json={"source": str(junk)})
    assert body.json()["queued"] is True
    # It looked like something it reads; finding out it is not happens in the job, which says
    # why instead of failing silently.
    job = client.get(f"/v1/twins/{twin_id}/jobs").json()["jobs"][0]
    assert job["status"] == "failed" and "Telegram" in job["error"]
    # A path that is not there at all is refused at once.
    missing = client.post(f"/v1/twins/{twin_id}/material", json={"source": "/no/such/x.eml"})
    assert missing.status_code == 422
