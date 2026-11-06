"""Reading a person out of what they wrote, and refusing to half-do it.

The model path is the real one here: the four either/or questions are ours with our options,
so mapping them is arithmetic, but turning "搞大模型推理优化，在一家 AI 创业公司" into this
person's domain and this person's words is not something a rule can do — it can only answer in
our vocabulary, which is how a twin ends up asking a founder which of their drives wants to
finish the paper.

So most of this file is about the failures. A model that times out, answers in prose, fills
three of four roles or omits the voice that says stop must leave no trace in the ontology: the
rule path runs instead and ``source`` records which one it was. A half-filled extraction is
worse than none, because the thing the user reads on the last screen of registration is four
roles in one voice, and three good ones beside an empty one is what they would get.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from loka_twin import composer, profile
from loka_twin.app import app

client = TestClient(app)

GOOD = {
    "domain": "判断一个架构该不该继续改",
    "question": "这版架构还值得接着改吗？",
    "yes": "值得",
    "no": "不值得",
    "conclusion": "这版架构不值得再改了",
    "roles": [
        {"label": "想把它做对的", "stance": "再有两周就成型", "loud_when": "刚跑通一块的时候",
         "stop": False},
        {"label": "觉得该推倒的", "stance": "这地基撑不住", "loud_when": "又在打补丁的时候",
         "stop": True},
        {"label": "想赶紧上线的", "stance": "不上线等于零", "loud_when": "看到竞品发版",
         "stop": False},
        {"label": "怕被人说不行的", "stance": "这样交出去丢人", "loud_when": "要给人演示之前",
         "stop": False},
    ],
}

REGISTRATION: dict[str, Any] = {
    "display_name": "小张",
    "about": "搞大模型推理优化，在一家 AI 创业公司",
    "years_in_field": "3-8年",
    "dilemmas": {"ship_vs_polish": "ship", "finish_vs_stop": "finish",
                 "hold_vs_explore": "hold", "self_vs_others": "self"},
    "current_thing": "这个架构已经改了三个月，不知道该上线还是推倒重来",
}


class FakeBackend:
    """A model that answers with whatever it was handed."""

    name = "fake"
    model = "fake"

    def __init__(self, reply: str | None) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def complete(self, system: str, user: str) -> tuple[str, int, int] | None:
        self.prompts.append(user)
        return None if self.reply is None else (self.reply, 100, 50)


def _extract(reply: str | None) -> dict[str, Any] | None:
    return profile.extract_ontology(FakeBackend(reply), REGISTRATION)


# ══════════════════════════════════ when it works ════════════════════════════════════════


def test_it_uses_the_model_and_keeps_the_words(monkeypatch: pytest.MonkeyPatch) -> None:
    got = _extract(json.dumps(GOOD, ensure_ascii=False))
    assert got is not None
    assert got["core"]["domain"] == "判断一个架构该不该继续改"
    assert [r["label"] for r in got["roles"]] == [r["label"] for r in GOOD["roles"]]


def test_prose_around_the_json_is_tolerated() -> None:
    """Models wrap JSON in explanation however firmly told not to."""
    wrapped = "好的，整理如下：\n```json\n" + json.dumps(GOOD, ensure_ascii=False) + "\n```"
    assert _extract(wrapped) is not None


def test_what_it_was_told_reaches_the_prompt() -> None:
    backend = FakeBackend(json.dumps(GOOD, ensure_ascii=False))
    profile.extract_ontology(backend, REGISTRATION)
    prompt = backend.prompts[0]
    assert "搞大模型推理优化" in prompt
    assert "3-8年" in prompt
    assert "推倒重来" in prompt            # the thing hanging over them
    assert "先做完再说" in prompt          # and how they answered the dilemmas


def test_the_stopping_voice_keeps_the_id_the_rules_name() -> None:
    """Otherwise a twin built from someone's own words loses the rule this product is for:
    after a fortnight of sunk effort, raise the voice that says stop."""
    got = _extract(json.dumps(GOOD, ensure_ascii=False))
    assert got is not None
    stopper = next(r for r in got["roles"] if r["label"] == "觉得该推倒的")
    assert stopper["id"] == "skeptic"
    assert profile.rules_for(got["roles"]), "the skeptic rule must survive extraction"


# ═════════════════════════════════ when it does not ══════════════════════════════════════


@pytest.mark.parametrize(
    "reply, why",
    [
        (None, "模型不可用或超时"),
        ("", "空回复"),
        ("我觉得他是个很努力的人。", "答了散文"),
        ("{", "JSON 截断"),
        (json.dumps({**GOOD, "roles": GOOD["roles"][:3]}, ensure_ascii=False), "只给了三个角色"),
        (json.dumps({**GOOD, "domain": ""}, ensure_ascii=False), "领域是空的"),
        (json.dumps({k: v for k, v in GOOD.items() if k != "question"},
                    ensure_ascii=False), "少了 question"),
        (json.dumps({**GOOD, "yes": "值得", "no": "值得"}, ensure_ascii=False), "是非两面一样"),
        (json.dumps({**GOOD, "conclusion": "这" * 60}, ensure_ascii=False), "结论写成了一段话"),
        (json.dumps({**GOOD, "roles": [{**r, "stop": False} for r in GOOD["roles"]]},
                    ensure_ascii=False), "没有一个劝停的声音"),
        (json.dumps({**GOOD, "roles": [{**r, "stop": True} for r in GOOD["roles"]]},
                    ensure_ascii=False), "四个都说自己是劝停的"),
        (json.dumps({**GOOD, "roles": [GOOD["roles"][1]] * 4}, ensure_ascii=False), "四个一样"),
        (json.dumps({**GOOD, "roles": [{**r, "stance": r["label"]} for r in GOOD["roles"]]},
                    ensure_ascii=False), "名字和主张是同一句话"),
    ],
)
def test_anything_off_falls_back_rather_than_half_filling(reply: str | None, why: str) -> None:
    assert _extract(reply) is None, f"{why} 本应回落"


def test_registration_still_works_with_no_model_at_all() -> None:
    """The failure that must never reach a user: signing up and being told to try later
    because an API was slow."""
    created = client.post("/v1/twins", json=REGISTRATION)
    assert created.status_code == 201
    body = created.json()
    assert len(body["retelling"]["roles"]) == 4

    onto = client.get(f"/v1/twins/{body['twin_id']}/ontology").json()
    assert onto["source"] == "rules_from_registration"   # named, not disguised
    assert onto["core"] == composer.DEFAULT_CORE         # and the question falls back too


# ══════════════════════════════ when not to disturb ══════════════════════════════════════


def _quiet(reply: str | None) -> list[dict[str, object]]:
    return profile.parse_quiet_hours(FakeBackend(reply), "晚上十点以后别烦我")


def test_a_sentence_becomes_windows() -> None:
    got = _quiet('[{"from": "22:00", "to": "09:00", "days": [1,2,3,4,5,6,7]}]')
    assert got == [{"from": "22:00", "to": "09:00", "days": [1, 2, 3, 4, 5, 6, 7]}]


def test_a_window_without_days_means_every_day() -> None:
    got = _quiet('[{"from": "22:00", "to": "09:00"}]')
    assert got[0]["days"] == [1, 2, 3, 4, 5, 6, 7]


def test_the_readable_windows_survive_an_unreadable_one() -> None:
    """Per window rather than all-or-nothing: two working windows beat none, and the dropped
    one shows up as missing from what we tell the user we understood."""
    got = _quiet('[{"from": "22:00", "to": "09:00"}, {"from": "nope", "to": "14:00"}]')
    assert len(got) == 1


@pytest.mark.parametrize(
    "reply, why",
    [
        (None, "模型不可用"),
        ("", "空回复"),
        ("我觉得他晚上不想被打扰。", "答了散文"),
        ("[]", "读不出时间"),
        ('[{"from": "25:00", "to": "09:00"}]', "不是合法时间"),
        ('[{"from": "22:00", "to": "22:00"}]', "零长度"),
        ('[{"to": "09:00"}]', "缺一头"),
    ],
)
def test_unreadable_means_no_restriction_not_silence(reply: str | None, why: str) -> None:
    """A twin that fell silent because it could not read a sentence would look broken."""
    assert _quiet(reply) == [], why


def test_nothing_written_costs_nothing() -> None:
    backend = FakeBackend("[]")
    assert profile.parse_quiet_hours(backend, None) == []
    assert profile.parse_quiet_hours(backend, "   ") == []
    assert backend.prompts == [], "an empty box must not cost a model call"


def test_what_was_understood_is_said_back() -> None:
    assert profile.describe_quiet([]) == "随时都能说"
    everyday = profile.describe_quiet([{"from": "22:00", "to": "09:00",
                                        "days": [1, 2, 3, 4, 5, 6, 7]}])
    assert "每天" in everyday and "22:00" in everyday and "09:00" in everyday
    wednesday = profile.describe_quiet([{"from": "14:00", "to": "18:00", "days": [3]}])
    assert "周三" in wednesday
