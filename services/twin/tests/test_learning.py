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
    # The line whose quote is not in the email is dropped, not kept without a source.
    assert job["status"] == "done" and job["learned"] == 1
    sources = client.get(f"/v1/twins/{twin_id}/sources").json()["sources"]
    assert len(sources) == 1
    src = sources[0]
    assert src["kind"] == "mail" and "结算接口" in src["excerpt"]
    assert [x["quote"] for x in src["learned"]] == ["周二晚上先给一个能跑的版本"]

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
    with _learning({"text": "老王是需求方", "quote": "结算接口能不能周二晚上", "about": "people"},
                   {"text": "你讨厌开会", "quote": "客户把演示挪到周三上午", "about": "style"}):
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


def test_what_they_told_it_is_not_passed_off_as_what_it_read(tmp_path: Path) -> None:
    """They ticked "ship at 70 points" at registration; the model handed it back as something
    it learned from their email, filed under the email. A line with no words in the material
    behind it is not something it learned from the material."""
    mail = tmp_path / "wang.eml"
    mail.write_text(EML, encoding="utf-8")
    twin_id = _twin()
    with _learning(
        {"text": "你倾向于 70 分就先上线", "quote": "", "about": "style"},
        {"text": "你倾向于 70 分就先上线", "quote": "做到 70 分能上", "about": "style"},
        {"text": "演示挪到了周三", "quote": "演示挪到周三上午了", "about": "work"},
    ):
        client.post(f"/v1/twins/{twin_id}/tell", json={"text": str(mail)})
    learned = client.get(f"/v1/twins/{twin_id}/sources").json()["sources"][0]["learned"]
    assert [x["text"] for x in learned] == ["演示挪到了周三"]


def test_a_quote_is_found_despite_the_spaces_the_model_drops() -> None:
    excerpt = "改动集中在：x/ 占 80%，utils/ 占 13%。"
    items = [{"text": "你主要在改 x/", "quote": "x/占80%，utils/", "about": "work"},
             {"text": "太短的引用不算", "quote": "x/", "about": "work"}]
    kept = learning._validated(items, excerpt)
    assert [k["quote"] for k in kept] == ["x/ 占 80%，utils/"]


def test_a_real_quote_does_not_launder_the_profile() -> None:
    """A real quote attached to a line whose substance is the profile is still the profile."""
    who = "做区块链后端的。做事上：先交付再打磨。手头悬着：分身产品明天演示，后端还没部署"
    excerpt = "近 365 天 166 个提交。分支 5 个：3 个合进来了，2 个开了之后 30 天以上没再动过。"
    items = [
        {"text": "你习惯先交付再打磨，有两个分支搁置了", "quote": "2 个开了之后 30 天以上没再动过"},
        {"text": "你正在为分身产品做演示", "quote": "近 365 天 166 个提交"},
        {"text": "你有两个分支开了一个月没再动", "quote": "2 个开了之后 30 天以上没再动过"},
    ]
    kept = learning._validated(items, excerpt, who=who)
    assert [k["text"] for k in kept] == ["你有两个分支开了一个月没再动"]


def test_a_name_from_the_profile_is_the_profile_in_any_script() -> None:
    """The run of Chinese cannot see a Latin name, and a profile is mostly names.

    Caught without case, because a model that recases a name has still taken it from the
    profile. Two-letter words are left alone: dropping every line that says "AI" would throw
    away lines that are genuinely about the material.
    """
    who = "做 Web3 和 AI 基础设施，Loka Labs 创始人"
    excerpt = "改动集中在：x/ 占 80%，utils/ 占 13%。"
    quote = "改动集中在：x/ 占 80%"
    lifted = ["你在 Loka Labs 的改动集中在 x/", "你在 LOKA labs 的改动集中在 x/",
              "你的 Web3 改动集中在 x/"]
    for text in lifted:
        assert learning._validated([{"text": text, "quote": quote}], excerpt, who=who) == []
    kept = learning._validated(
        [{"text": "你用 AI 改了 utils，改动集中在那", "quote": quote}], excerpt, who=who
    )
    assert [k["text"] for k in kept] == ["你用 AI 改了 utils，改动集中在那"]
