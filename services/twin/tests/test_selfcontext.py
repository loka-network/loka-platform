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

import pytest
from fastapi.testclient import TestClient
from loka_twin import composer, selfcontext
from loka_twin.app import app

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


def test_when_they_skipped_it_the_twin_asks_for_it() -> None:
    """A twin that knows someone's trade but not what they are stuck on cannot be specific
    about anything yet, and asking is how that stops being true."""
    got = _build(_twin(profile={}))
    assert got is not None
    assert got["trigger"] == "nothing_to_go_on"
    assert CORE["question"] in got["state_text"]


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


# ════════════════════════════════════ end to end ═════════════════════════════════════════


def test_tick_makes_a_brand_new_twin_speak_with_no_observer_at_all() -> None:
    """Registered seconds ago, no device, no uploads, nothing in the ledger."""
    twin_id = client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]
    body = client.post(f"/v1/twins/{twin_id}/tick").json()

    assert body["spoke"] is not None, "a new twin must have something to open with"
    assert len(body["seal_hash"]) == 64         # sealed like any other judgment
    assert body["learning_ask"], "stage 0, so it asks rather than claims"
    assert body["stage"]["level"] == 0


def test_tick_is_safe_to_call_on_a_schedule() -> None:
    twin_id = client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]
    client.post(f"/v1/twins/{twin_id}/tick")
    second = client.post(f"/v1/twins/{twin_id}/tick").json()
    assert second["spoke"] is None, "it just spoke; it has nothing to add"
    assert second["reason"]


def test_tick_on_an_unknown_twin_is_a_404() -> None:
    assert client.post("/v1/twins/twin_nope/tick").status_code == 404


@pytest.mark.parametrize("skipped", [True, False])
def test_tick_works_whether_or_not_they_filled_the_third_screen(skipped: bool) -> None:
    payload = {k: v for k, v in REGISTRATION.items()
               if not (skipped and k == "current_thing")}
    twin_id = client.post("/v1/twins", json=payload).json()["twin_id"]
    assert client.post(f"/v1/twins/{twin_id}/tick").json()["spoke"] is not None
