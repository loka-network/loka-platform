"""What the twin raises when nobody has told it anything.

The case that matters most here is the first day. A twin registered an hour ago has no
judgments, no settlements and nothing due, so anything that drew only on the ledger would have
nothing to say and the product would open on a blank screen — the exact failure the growth
stages were built to remove. What it does have is what registration told it, and the thing
hanging over the person is the seed of the first conversation.

The second thing being checked is the opposite: that it keeps quiet. A twin that finds
something to say every time a scheduler pokes it is a twin nobody believes, so "nothing to
raise" has to be the common answer and has to be reported as an answer rather than as a
failure.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi.testclient import TestClient
from loka_twin import composer, selfcontext
from loka_twin.app import app
from test_twin import _open_asks

client = TestClient(app)

NOW = datetime(2026, 11, 6, 12, 0, tzinfo=timezone.utc)
CORE = composer.DEFAULT_CORE

REGISTRATION: dict[str, Any] = {
    "display_name": "小张",
    "about": "做链上合约审计，顺便自己炒币",
    "years_in_field": "1-3年",
    "dilemmas": {"ship_vs_polish": "polish", "finish_vs_stop": "finish",
                 "hold_vs_explore": "explore", "self_vs_others": "self"},
    "current_thing": "有个仓位已经浮亏 40%，不知道该割还是该扛",
}


def _twin(**overrides: Any) -> dict[str, Any]:
    return {
        "twin_id": "t1",
        "profile": {"current_thing": "有个仓位已经浮亏 40%"},
        "resident_context": "做链上合约审计，顺便自己炒币。",
        "created_at": NOW - timedelta(days=1),
        **overrides,
    }


def _judgment(**overrides: Any) -> dict[str, Any]:
    return {
        "judgment_id": "j_1", "conclusion": "该割了", "spoke": True,
        "created_at": NOW - timedelta(days=1), "due_at": NOW - timedelta(days=1),
        **overrides,
    }


def _build(twin: dict[str, Any], **kwargs: Any) -> dict[str, Any] | None:
    defaults = {"due": [], "unanswered": [], "last_contact": None, "now": NOW}
    return selfcontext.build(twin, CORE, **{**defaults, **kwargs})


# ═══════════════════════════════════ the first day ═══════════════════════════════════════


def test_a_twin_with_an_empty_record_still_has_something_to_raise() -> None:
    """The whole point. Registration is an hour old, nothing has happened, and the thing they
    said was hanging over them is a situation that can be judged."""
    got = _build(_twin())
    assert got is not None
    assert "浮亏 40%" in got["state_text"]
    assert CORE["question"] in got["state_text"]
    assert got["trigger"] == "first_thing_on_their_mind"
    assert got["features"]["self_written"] is True


def test_who_they_are_travels_with_it() -> None:
    got = _build(_twin())
    assert got is not None
    assert "合约审计" in got["state_text"], "the resident paragraph goes in as it always does"


def test_when_they_skipped_it_the_twin_asks_for_something_to_look_at() -> None:
    """It does not manufacture a judgment out of a profile. Pronouncing on someone it knows
    nothing about is guessing, the person can tell, and asking is the only move here that
    changes the situation."""
    got = _build(_twin(profile={"about": "做链上合约审计"}), has_material=False)
    assert got is not None
    assert got["kind"] == "material"
    assert "做链上合约审计" in got["question"]
    assert [o["id"] for o in got["options"]] == ["point_repo", "tell_me", "not_now"]
    assert "不出你的电脑" in got["why"], "it says what leaves the machine, because that is the ask"


# ═══════════════════════════════ once there is a record ══════════════════════════════════


def test_a_commitment_coming_due_outranks_everything() -> None:
    """The one question only the twin knows to ask."""
    got = _build(_twin(), due=[_judgment()], last_contact=NOW - timedelta(days=2))
    assert got is not None
    assert got["trigger"] == "own_commitment_due"
    assert "该割了" in got["state_text"]
    assert got["features"]["about_judgment"] == "j_1"


def test_a_claim_nobody_moved_on_is_raised_while_it_is_still_live() -> None:
    old = _judgment(created_at=NOW - timedelta(days=selfcontext.NUDGE_AFTER_DAYS + 1),
                    due_at=NOW + timedelta(days=20))
    got = _build(_twin(), unanswered=[old], last_contact=NOW - timedelta(days=2))
    assert got is not None
    assert got["trigger"] == "no_movement"


def test_a_claim_made_yesterday_is_left_alone() -> None:
    """Chasing something the day after saying it is nagging, not judgement."""
    fresh = _judgment(created_at=NOW - timedelta(hours=20))
    got = _build(_twin(profile={}), unanswered=[fresh],
                 last_contact=NOW - timedelta(hours=20))
    assert got is None


# ══════════════════════════════════ staying quiet ════════════════════════════════════════


def test_it_does_not_speak_twice_in_an_hour() -> None:
    """The scheduler calls often. This is what stops that becoming chatter."""
    assert _build(_twin(), last_contact=NOW - timedelta(minutes=30)) is None
    assert _build(_twin(), last_contact=NOW - timedelta(hours=1)) is None


def test_the_gap_is_what_releases_it() -> None:
    just_over = NOW - timedelta(hours=selfcontext.MIN_GAP_HOURS, minutes=1)
    assert _build(_twin(), last_contact=just_over) is not None


def test_a_twin_with_nothing_and_recent_contact_says_nothing() -> None:
    """Having nothing to raise is the common answer, not a failure."""
    assert _build(_twin(profile={}), last_contact=NOW - timedelta(days=1)) is None


def test_long_silence_is_itself_worth_naming() -> None:
    """Silence that is never named is indistinguishable from a service that stopped running."""
    got = _build(_twin(profile={}),
                 last_contact=NOW - timedelta(days=selfcontext.QUIET_AFTER_DAYS + 1))
    assert got is not None
    assert got["trigger"] == "nothing_to_go_on"


def test_asking_again_later_is_worded_differently() -> None:
    """"We have just met" stops being true, and a twin repeating it sounds like it is not
    paying attention."""
    first = _build(_twin(profile={"about": "x"}, created_at=NOW), has_material=False)
    later = _build(_twin(profile={"about": "x"}, created_at=NOW - timedelta(days=9)),
                   last_contact=NOW - timedelta(days=9), has_material=False)
    assert first and later and first["question"] != later["question"]


# ════════════════════════════════════ end to end ═════════════════════════════════════════


def test_a_brand_new_twin_opens_by_asking_for_something_to_look_at() -> None:
    """Registered seconds ago, no device, no uploads, nothing in the ledger.

    This asserted the opposite until the person pointed out that their twin had never once
    asked them for anything. It had not, and could not: the sentence typed at registration
    counted as material, so the branch that asks was unreachable from the twin's first
    minute and it judged a paraphrase of that sentence forever instead. A description of the
    work is not the work, and opening with a verdict built out of one is the guessing this
    whole design exists to avoid."""
    twin_id = client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]
    body = client.post(f"/v1/twins/{twin_id}/tick").json()

    assert body["material_ask"], "it has nothing of theirs and has to say so"
    assert body["material_ask"]["options"], "and say what would help"
    # Asking is not a claim: there is nothing in it to be right or wrong about, so nothing
    # is sealed and nothing can come due.
    assert body["spoke"] is None and "seal_hash" not in body
    assert body["stage"]["level"] == 0


def test_tick_is_safe_to_call_on_a_schedule() -> None:
    twin_id = client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]
    client.post(f"/v1/twins/{twin_id}/tick")
    second = client.post(f"/v1/twins/{twin_id}/tick").json()
    assert second["spoke"] is None, "it just spoke; it has nothing to add"
    assert second["reason"]


def test_tick_on_an_unknown_twin_is_a_404() -> None:
    assert client.post("/v1/twins/twin_nope/tick").status_code == 404


def test_a_twin_told_nothing_asks_for_something_rather_than_guessing() -> None:
    """Screen three is skippable and often skipped. This is what happens then."""
    payload = {k: v for k, v in REGISTRATION.items() if k != "current_thing"}
    twin_id = client.post("/v1/twins", json=payload).json()["twin_id"]

    body = client.post(f"/v1/twins/{twin_id}/tick").json()
    assert body["spoke"] is None, "there is no claim in asking to be shown something"
    ask = body["material_ask"]
    assert ask["question"] and ask["why"]
    assert [o["id"] for o in ask["options"]] == ["point_repo", "tell_me", "not_now"]

    # Nothing was sealed: a request is not a commitment, and an unsettleable row in the
    # ledger would break the one number the whole record rests on.
    assert client.get(f"/v1/twins/{twin_id}/record").json()["overdue_unsettled"] == 0
    assert client.get(f"/v1/twins/{twin_id}/messages").json()["held_today"] == 0


def test_it_asks_for_material_once_and_then_waits() -> None:
    """A twin that asks for your files every morning is not eager, it is a nag."""
    payload = {k: v for k, v in REGISTRATION.items() if k != "current_thing"}
    twin_id = client.post("/v1/twins", json=payload).json()["twin_id"]

    first = client.post(f"/v1/twins/{twin_id}/tick").json()
    second = client.post(f"/v1/twins/{twin_id}/tick").json()
    assert second["material_ask"]["ask_id"] == first["material_ask"]["ask_id"]
    assert len(_open_asks(twin_id)) == 1


def test_telling_it_something_answers_the_request_and_changes_what_it_sees() -> None:
    payload = {k: v for k, v in REGISTRATION.items() if k != "current_thing"}
    twin_id = client.post("/v1/twins", json=payload).json()["twin_id"]
    client.post(f"/v1/twins/{twin_id}/tick")

    told = client.post(f"/v1/twins/{twin_id}/tell",
                       json={"text": "有个仓位浮亏 40%，不知道该割还是该扛"})
    assert told.status_code == 200
    body = told.json()
    assert "浮亏 40%" in body["resident_context"]

    open_texts = [a["text"] for a in _open_asks(twin_id)]
    assert not any("能给我看点东西吗" in q for q in open_texts), "the request is answered"

    # It answered rather than acknowledging. Being told something and replying "noted" is a
    # receipt, not a conversation, and the gates that keep it from interrupting are about
    # starting one — they do not apply when the person spoke first.
    assert body["spoke"] is True
    assert body["conclusion"]

    # And now it has something concrete to judge instead of something to ask for.
    after = client.post(f"/v1/twins/{twin_id}/tick").json()
    assert after.get("material_ask") is None


def test_telling_it_nothing_is_rejected() -> None:
    twin_id = client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]
    assert client.post(f"/v1/twins/{twin_id}/tell", json={"text": "   "}).status_code == 422


def test_telling_it_early_changes_what_it_is_for() -> None:
    """Day one, nothing riding on the old reading, so the question follows what they said."""
    payload = {k: v for k, v in REGISTRATION.items() if k != "current_thing"}
    twin_id = client.post("/v1/twins", json=payload).json()["twin_id"]
    before = client.get(f"/v1/twins/{twin_id}/ontology").json()["core"]["question"]

    told = client.post(f"/v1/twins/{twin_id}/tell", json={"text": "仓位浮亏 40%，该割还是该扛"})
    after = client.get(f"/v1/twins/{twin_id}/ontology").json()["core"]["question"]
    # Under the stub no extraction happens, so this holds either way: the question may change,
    # and if it does the caller is told so rather than it moving underneath them.
    assert told.json()["rewrote_ontology"] is (after != before)


def test_telling_it_late_leaves_the_record_alone() -> None:
    """Once there are settled judgments the record outranks the question. Re-reading them
    would move that record into a different domain to make a better-fitting question, which
    is how a standing in something becomes a standing in nothing."""
    twin_id = client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]
    judgment_id = client.post(
        "/v1/contexts",
        json={"twin_id": twin_id, "state_text": "他又在看盘", "features": {}},
    ).json()["judgment_id"]
    client.post(f"/v1/judgments/{judgment_id}/settle",
                json={"correct": True, "evidence": "后来割了"})

    before = client.get(f"/v1/twins/{twin_id}/ontology").json()
    told = client.post(f"/v1/twins/{twin_id}/tell", json={"text": "换了件事，在写一个新合约"})
    after = client.get(f"/v1/twins/{twin_id}/ontology").json()

    assert told.json()["rewrote_ontology"] is False
    assert after["core"] == before["core"]
    assert after["version"] == before["version"]
    # ...but it did take in what they said.
    assert "新合约" in told.json()["resident_context"]


# ════════════════════════════════════ the thread ═════════════════════════════════════════


def test_being_spoken_to_always_gets_an_answer() -> None:
    """Every gate is about *starting* a conversation. Being asked something and going quiet
    is not restraint, it is rudeness, and a twin that does it once is not asked again."""
    twin_id = client.post("/v1/twins", json={**REGISTRATION, "daily_speak_cap": 0}).json()[
        "twin_id"
    ]
    # Unprompted, with the cap at zero, it says nothing.
    unprompted = client.post(
        "/v1/contexts", json={"twin_id": twin_id, "state_text": "他又在看盘", "features": {}}
    ).json()
    assert unprompted["spoke"] is False

    # Spoken to, it answers anyway.
    answered = client.post(f"/v1/twins/{twin_id}/tell", json={"text": "又跌了 5 个点"}).json()
    assert answered["spoke"] is True
    assert answered["utterance"]


def test_the_thread_has_both_sides_in_order() -> None:
    twin_id = client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]
    client.post(f"/v1/twins/{twin_id}/tick")
    client.post(f"/v1/twins/{twin_id}/tell", json={"text": "又跌了 5 个点，我有点慌"})

    body = client.get(f"/v1/twins/{twin_id}/messages").json()
    kinds = [m["kind"] for m in body["messages"]]
    assert "said_by_user" in kinds
    assert "said_by_twin" in kinds or "asked_by_twin" in kinds

    at = [str(m["at"]) for m in body["messages"]]
    assert at == sorted(at), "oldest first"

    mine = next(m for m in body["messages"] if m["kind"] == "said_by_user")
    assert mine["text"] == "又跌了 5 个点，我有点慌"

    # Every claim in the thread carries what makes it a record rather than a chat log.
    for message in body["messages"]:
        if message["kind"] == "said_by_twin":
            assert len(message["seal_hash"]) == 64
            assert message["due_at"] and message["confidence"] is not None


def test_it_does_not_ask_the_same_question_twice() -> None:
    """Two identical questions minutes apart is a twin that is not listening, and in a thread
    the repetition is right there on the screen."""
    twin_id = client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]
    for _ in range(3):
        client.post(f"/v1/twins/{twin_id}/tell", json={"text": "又跌了点"})

    questions = [a["text"] for a in _open_asks(twin_id)]
    assert len(questions) == len(set(questions))


def test_the_held_count_sits_under_the_thread() -> None:
    twin_id = client.post("/v1/twins", json={**REGISTRATION, "daily_speak_cap": 0}).json()[
        "twin_id"
    ]
    for _ in range(3):
        client.post("/v1/contexts",
                    json={"twin_id": twin_id, "state_text": "他又在看盘", "features": {}})
    assert client.get(f"/v1/twins/{twin_id}/messages").json()["held_today"] == 3


def test_two_different_things_get_two_different_claims() -> None:
    """The claim is about what was said, not about the twin's standing question.

    This used to assert the opposite -- that the claim is the same every time, because it was
    always the one sentence extracted at registration and only its probability moved. On screen
    that read as a fortune cookie: three replies, the same advice, a different number, none of
    it about what the person had just told it."""
    twin_id = client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]
    first = client.post(f"/v1/twins/{twin_id}/tell", json={"text": "又跌了 5 个点"}).json()
    second = client.post(f"/v1/twins/{twin_id}/tell", json={"text": "要不要再补一次仓"}).json()

    assert first["conclusion"] != second["conclusion"]


def test_it_does_not_say_the_same_sentence_twice() -> None:
    """When the claim really has not moved, saying the whole sentence again reads as not
    having listened, so it says that instead."""
    twin_id = client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]
    said = "又跌了 5 个点"
    first = client.post(f"/v1/twins/{twin_id}/tell", json={"text": said}).json()
    second = client.post(f"/v1/twins/{twin_id}/tell", json={"text": said}).json()

    assert first["conclusion"] == second["conclusion"], "the claim has not changed"
    assert first["utterance"] != second["utterance"], "but it does not say it the same way"
    assert "没变" in second["utterance"]
