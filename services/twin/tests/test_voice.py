"""The twin answers like someone who was listening, not like a ledger reading itself aloud.

What has to hold:

  * the model writes the reply, and it sees the conversation so far;
  * the ledger's claim reaches the reply only as a hint, and is still sealed;
  * being spoken to always gets an answer -- including "what did you mean", which used to get
    silence;
  * a draft that reads as a machine is sent back once, and trimmed if it misses again;
  * without a model the fixed wording still answers.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from contextlib import contextmanager

from fastapi.testclient import TestClient
from loka_twin import incoming, voice
from loka_twin.app import app
from loka_twin.text import t

client = TestClient(app)
app_module = importlib.import_module("loka_twin.app")

REGISTRATION = {
    "display_name": "小张",
    "about": "做区块链后端的",
    "years_in_field": "3-8年",
    "dilemmas": {"ship_vs_polish": "ship"},
    "current_thing": "对话层做了两周，在犹豫要不要推倒重做",
}


@contextmanager
def _talking(*replies: str) -> Iterator[list[list[dict[str, str]]]]:
    """A model that answers with ``replies`` in turn and records what it was shown."""
    backend = app_module._backend
    seen: list[list[dict[str, str]]] = []
    queue = list(replies)

    def converse(messages: list[dict[str, str]], *, temperature: float = 0.7):
        seen.append(messages)
        text = queue.pop(0) if queue else "嗯"
        return text, 10, 5

    original = backend.converse
    backend.converse = converse  # type: ignore[method-assign]
    try:
        yield seen
    finally:
        backend.converse = original  # type: ignore[method-assign]


def _twin() -> str:
    return client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]


def test_the_reply_is_what_the_model_wrote_and_it_saw_the_thread() -> None:
    twin_id = _twin()
    replies = ("一整天都在填坑啊\n是越改越多那种吗", "我是说先别推倒，问题在回复是模板拼的")
    with _talking(*replies) as seen:
        first = client.post(f"/v1/twins/{twin_id}/tell", json={"text": "今天改了一天bug，有点累"})
        second = client.post(f"/v1/twins/{twin_id}/tell", json={"text": "你刚才那句什么意思？"})

    assert first.json()["reply"] == "一整天都在填坑啊\n是越改越多那种吗"
    assert first.json()["bubbles"] == ["一整天都在填坑啊", "是越改越多那种吗"]

    # The second call carried the first exchange: that is what makes "what did you mean"
    # answerable at all.
    shown = "\n".join(m["content"] for m in seen[-1])
    assert "今天改了一天bug" in shown and "一整天都在填坑啊" in shown
    assert second.json()["reply"]

    thread = client.get(f"/v1/twins/{twin_id}/messages").json()["messages"]
    kinds = [m["kind"] for m in thread if m["kind"] != "asked_by_twin"]
    # Each thing said is followed by exactly one answer, in order.
    assert kinds[-4:] == ["said_by_user", kinds[-3], "said_by_user", kinds[-1]]
    assert all(k in ("said_by_twin", "replied_by_twin") for k in (kinds[-3], kinds[-1]))


def test_what_did_you_mean_is_never_met_with_silence() -> None:
    assert incoming.classify("你刚才那句什么意思？没看懂") == "about_the_chat"
    twin_id = _twin()
    with _talking("哦我说绕了。我意思是先别重写"):
        body = client.post(
            f"/v1/twins/{twin_id}/tell", json={"text": "你刚才那句什么意思？没看懂"}
        ).json()
    assert body["reply"] == "哦我说绕了。我意思是先别重写"
    assert "judgment_id" not in body, "there is nothing in it to be held to"


def test_the_claim_is_a_hint_to_the_voice_and_still_sealed() -> None:
    twin_id = _twin()
    with _talking("我倾向先别推，模板换掉就好一大半") as seen:
        body = client.post(
            f"/v1/twins/{twin_id}/tell", json={"text": "这版对话层要不要推倒重做"}
        ).json()

    assert body["judgment_id"] and body["seal_hash"]
    system = seen[0][0]["content"]
    if body["spoke"]:
        # The claim was offered as a hint, and what went on record as said is the voice.
        assert body["conclusion"] in system
        assert body["reply"] == "我倾向先别推，模板换掉就好一大半"
        said = [m for m in client.get(f"/v1/twins/{twin_id}/messages").json()["messages"]
                if m.get("judgment_id") == body["judgment_id"]]
        assert said and said[0]["text"] == body["reply"]


def test_a_reply_that_reads_as_a_machine_is_sent_back() -> None:
    twin_id = _twin()
    with _talking("作为一个AI，我理解你的感受。", "那就先睡，明天再看") as seen:
        body = client.post(f"/v1/twins/{twin_id}/tell", json={"text": "好累啊今天"}).json()
    assert body["reply"] == "那就先睡，明天再看"
    assert len(seen) >= 2
    assert seen[1][-1]["role"] == "user" and "AI" in seen[1][-1]["content"]


def test_a_second_miss_is_trimmed_rather_than_sent() -> None:
    assert voice.problems("1. 先休息\n2. 再说") != []
    with _talking("首先你要休息😀\n这事不急", "首先你要休息\n这事不急"):
        twin_id = _twin()
        body = client.post(f"/v1/twins/{twin_id}/tell", json={"text": "好累啊今天"}).json()
    assert body["reply"] == "这事不急"


def test_without_a_model_the_fixed_wording_still_answers() -> None:
    twin_id = _twin()
    body = client.post(f"/v1/twins/{twin_id}/tell", json={"text": "你刚才那句什么意思"}).json()
    assert body["reply"] == t("about_the_chat.reply")


def test_answering_never_comes_with_a_quiz() -> None:
    """A learning ask is how it starts a conversation, not how it answers one."""
    twin_id = _twin()
    with _talking("嗯，听着就累"):
        body = client.post(f"/v1/twins/{twin_id}/tell", json={"text": "今天改了一天bug"}).json()
    assert body.get("learning_ask") is None


def test_the_system_prompt_names_them_and_what_it_already_thinks() -> None:
    prompt = voice.system_prompt(
        name="小张", who="做区块链后端的。", beliefs=[("这版月底上不了线", 0.72)],
        roles=[{"label": "及时止损", "stance": "效果差就别硬修"}],
    )
    assert "小张" in prompt and "做区块链后端的" in prompt
    assert "这版月底上不了线" in prompt and voice.sure_words(0.72) in prompt
    assert "及时止损" in prompt


def test_the_bubbles_are_at_most_three() -> None:
    assert voice.bubbles("a\nb\nc\nd") == ["a", "bcd"]
    assert voice.clean("<think>hmm</think>\n分身：好的") == "好的"


def test_goodbyes_and_who_are_you_are_answered_not_judged() -> None:
    assert incoming.classify("你是AI吗") == "who_are_you"
    assert incoming.classify("好吧，那我先去睡了") == "small_talk"
    assert incoming.classify("这版结算层要不要推倒重来") == "judgeable"
    twin_id = _twin()
    with _talking("是，我是你的 AI 分身"):
        body = client.post(f"/v1/twins/{twin_id}/tell", json={"text": "你是AI吗"}).json()
    assert body["reply"] == "是，我是你的 AI 分身"
    assert "judgment_id" not in body


def test_a_question_after_a_question_is_dropped() -> None:
    history = [{"role": "user", "content": "好累"}, {"role": "assistant", "content": "怎么了？"}]
    assert voice._fewer_questions(["先睡吧", "明天还改吗？"], history) == ["先睡吧"]
    # Not when it is all there is to say, and not when it did not just ask.
    assert voice._fewer_questions(["明天还改吗？"], history) == ["明天还改吗？"]
    calm = [{"role": "assistant", "content": "先睡吧。"}]
    assert voice._fewer_questions(["好", "明天还改吗？"], calm) == ["好", "明天还改吗？"]
