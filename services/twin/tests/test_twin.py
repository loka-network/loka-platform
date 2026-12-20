"""What has to be true for this service to be worth deploying.

Four things, and the rest is detail:

  * the two identities really are the two identities (checked against published vectors, not
    against our own implementation);
  * editing a role changes what the model is asked — otherwise the ontology is decoration;
  * calibration actually corrects an overconfident model, measured by ECE falling;
  * no commitment ever comes due without a mark against it, which is the one property the
    platform's grader says it cannot check for itself.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator

import pytest
from pathlib import Path
from fastapi.testclient import TestClient
from loka_twin import composer, growth, identity, incoming, judge, profile, settler, speaker
from loka_twin.app import app
from loka_twin.store import MemoryStore, SealViolation
from loka_twin.text import t

client = TestClient(app)


# ═══════════════════════════════════════ identity ════════════════════════════════════════


def test_keccak_matches_published_vectors() -> None:
    assert identity.keccak256(b"").hex() == (
        "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"
    )
    assert identity.keccak256(b"abc").hex() == (
        "4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45"
    )


def test_eip55_matches_the_spec_examples() -> None:
    for address in (
        "0x5aAeb6053F3E94C9b9A09f33669435E7Ef1BeAed",
        "0xfB6916095ca1df60bB79Ce92cE3Ea74c37c5d359",
        "0xdbF03B407c01E7cD3CBea99509d93f8DDDC8C6FB",
        "0xD1220A0cf47c7B9Be7A2E6BA89F429762e7b9aDb",
    ):
        assert identity.eip55(bytes.fromhex(address[2:])) == address


def test_npub_matches_nip19_vector() -> None:
    raw = bytes.fromhex("3bf0c63fcb93463407af97a5e5ee64fa883d107ef9e558472c4eb9aaaefa459d")
    assert identity.bech32_encode("npub", raw) == (
        "npub180cvv07tjdrrgpa0j7j7tmnyl2yr6yr7l8j4s3evf6u64th6gkwsyjh6w6"
    )


def test_one_key_yields_both_identities() -> None:
    ident = identity.derive(1)
    assert ident.nostr_pubkey == (
        "79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798"
    )
    assert ident.eth_address.lower() == "0x7e5f4552091a69125d5dfcb7b8c2659029395bdf"
    assert ident.npub.startswith("npub1")


# ═══════════════════════════════════════ composer ════════════════════════════════════════


ONTOLOGY = {
    "roles": [
        {"id": "explorer", "label": "想试新东西的", "stance": "还有希望"},
        {"id": "executor", "label": "想跑完手上的", "stance": "不想承认白费"},
    ],
    "rules": [
        {"id": "r1", "text": "投入超过两周，怀疑者的声音必须被放大",
         "check": {"question": "这件事投入超过两周了吗？"}, "then": "raise_role:skeptic"},
    ],
    "permissions": {},
}


def test_role_options_come_from_the_ontology() -> None:
    questions = composer.compose(ONTOLOGY, {})
    why = next(q for q in questions if q["id"] == "why")
    assert why["options"][:2] == [r["stance"] for r in ONTOLOGY["roles"][:2]]
    assert why["from_"] == "roles:explorer,executor"


def test_editing_a_role_changes_what_is_asked() -> None:
    """The whole claim that the ontology does anything rests on this one assertion."""
    before = next(q for q in composer.compose(ONTOLOGY, {}) if q["id"] == "why")
    edited = {
        **ONTOLOGY,
        "roles": [*ONTOLOGY["roles"], {"id": "afraid", "stance": "怕承认自己错了"}],
    }
    after = next(q for q in composer.compose(edited, {}) if q["id"] == "why")
    assert "怕承认自己错了" in after["options"]
    assert "怕承认自己错了" not in before["options"]


def test_every_closed_question_can_abstain() -> None:
    for question in composer.compose(ONTOLOGY, {"edits_today": 0}):
        if question.get("options"):
            assert question["options"][-1] == composer.ABSTAIN


def test_a_rule_becomes_a_question_carrying_its_own_id() -> None:
    questions = composer.compose(ONTOLOGY, {})
    rule_q = next(q for q in questions if q["source"] == "rule")
    assert rule_q["text"] == t("registration.rule_bank")[0]["check"]["question"]
    assert rule_q["from_"] == "rule:r1"


def test_an_open_question_appears_only_when_there_is_enough_going_on() -> None:
    assert not any(q["source"] == "model" for q in composer.compose(ONTOLOGY, {"edits_today": 1}))
    assert any(q["source"] == "model" for q in composer.compose(ONTOLOGY, {"edits_today": 7}))


# ══════════════════════════════════════ calibration ══════════════════════════════════════


def test_isotonic_fit_is_monotone() -> None:
    pairs = [(0.9, False), (0.5, True), (0.7, True), (0.6, False), (0.95, True)]
    curve = judge.fit_isotonic(pairs)
    assert [b["y"] for b in curve] == sorted(b["y"] for b in curve)


def test_calibration_pulls_an_overconfident_model_down() -> None:
    """A model that says 0.9 and is right 60% of the time should stop saying 0.9."""
    pairs = [(0.9, i < 6) for i in range(10)] + [(0.5, i < 5) for i in range(10)]
    curve = judge.fit_isotonic(pairs)
    assert judge.apply_calibration(curve, 0.9) < 0.9


def test_calibration_lowers_ece() -> None:
    pairs = [(0.9, i < 6) for i in range(50)]
    before = judge.expected_calibration_error(pairs)
    curve = judge.fit_isotonic(pairs)
    after = judge.expected_calibration_error(
        [(judge.apply_calibration(curve, c), ok) for c, ok in pairs]
    )
    assert before is not None and after is not None
    assert after < before


def test_a_thin_record_cannot_move_a_probability_far() -> None:
    curve = judge.fit_isotonic([(0.9, False)] * 3)
    assert judge.apply_calibration(curve, 0.9) >= 0.9 - judge.MAX_CALIBRATION_SHIFT


# ═════════════════════════════════════════ seal ══════════════════════════════════════════


def test_a_seal_verifies_and_a_tampered_one_does_not() -> None:
    payload = {"judgment_id": "j_1", "conclusion": "这件事做完不会被用上", "confidence": 0.68}
    digest, salt = speaker.seal(payload)
    assert speaker.verify_seal(payload, salt, digest)
    assert not speaker.verify_seal({**payload, "confidence": 0.95}, salt, digest)


def test_the_store_refuses_to_reseal_a_judgment() -> None:
    store = MemoryStore()
    row = {"judgment_id": "j_1", "twin_id": "t", "created_at": datetime.now(timezone.utc),
           "spoke": False, "domain": "d", "confidence_raw": 0.5}
    store.add_judgment(row)
    with pytest.raises(SealViolation):
        store.add_judgment(row)


# ═════════════════════════════════════ tone / speech ═════════════════════════════════════


def test_a_twin_too_new_to_assert_still_speaks() -> None:
    """The replacement for a fortnight of enforced silence.

    A new twin is capped at a question, not muted. The old behaviour returned "silent" here,
    which gave a user who had just signed up an empty screen and threw away the period when
    every answer teaches it something.
    """
    tone, reason = speaker.decide_tone(
        0.99, can_assert=False, spoken_today=0, daily_cap=3, calibrated=True,
        worth_speaking=1.0,
    )
    assert tone == "ask" and reason == t("tone.too_new")


def test_the_daily_cap_is_a_threshold_not_a_timer() -> None:
    tone, reason = speaker.decide_tone(
        0.99, can_assert=True, spoken_today=3, daily_cap=3, calibrated=True,
        worth_speaking=1.0,
    )
    assert tone == "silent" and reason == t("tone.cap_reached", spoken=3)


def test_a_cap_of_zero_reads_back_as_the_users_own_setting() -> None:
    tone, reason = speaker.decide_tone(
        0.99, can_assert=True, spoken_today=0, daily_cap=0, calibrated=True,
        worth_speaking=1.0,
    )
    assert tone == "silent" and reason == t("tone.cap_zero")


def test_tone_tiers() -> None:
    common = dict(can_assert=True, spoken_today=0, daily_cap=3, calibrated=True,
                  worth_speaking=1.0)
    assert speaker.decide_tone(0.95, **common)[0] == "assert"
    assert speaker.decide_tone(0.70, **common)[0] == "ask"
    assert speaker.decide_tone(0.40, **common)[0] == "silent"


def test_an_uncalibrated_twin_holds_itself_to_a_higher_bar() -> None:
    common = dict(can_assert=True, spoken_today=0, daily_cap=3, worth_speaking=1.0)
    borderline = speaker.SPEAK_AS_QUESTION + speaker.LOCALE_MARGIN / 2
    assert speaker.decide_tone(borderline, calibrated=True, **common)[0] == "ask"
    assert speaker.decide_tone(borderline, calibrated=False, **common)[0] == "silent"


# ═══════════════════════════════════════ growth ══════════════════════════════════════════


def test_the_stage_comes_from_evidence_not_from_the_calendar() -> None:
    """Nothing here takes a date. Two users who signed up the same day are at different
    stages if one of them has been teaching it and the other has not."""
    assert growth.stage_of(0, None).level == 0
    assert growth.stage_of(4, None).level == 0
    assert growth.stage_of(5, None).level == 1
    assert growth.stage_of(100, None).level == 1    # no curve fitted yet: cannot claim more
    assert growth.stage_of(40, 0.10).level == 2
    assert growth.stage_of(40, 0.30).level == 1     # badly calibrated: held back
    assert growth.stage_of(60, 0.05).level == 3


def test_only_the_top_stage_may_be_quoted_to_someone_else() -> None:
    assert growth.stage_of(0, None).can_assert is False
    assert growth.stage_of(5, None).can_assert is True
    assert [growth.stage_of(n, e).can_advise_others
            for n, e in ((5, None), (40, 0.10), (60, 0.05))] == [False, False, True]


def test_the_worst_domain_sets_the_pace() -> None:
    """Sharp about one thing and overconfident about another is not 'averagely calibrated'."""
    stats = [{"domain": "a", "settled": 30}, {"domain": "b", "settled": 30}]
    calibrations = {"a": {"ece": 0.02, "curve": [1]}, "b": {"ece": 0.40, "curve": [1]}}
    assert growth.worst_ece(stats, calibrations) == 0.40
    assert growth.settled_total(stats) == 60


#: Sample content for the sentence tests. Chinese because the twin under test speaks it; the
#: assertions compare against the locale bundle, so they hold for whatever locale is loaded.
CONCLUSION = "这组实验你跑完不会用"
BASIS = "前 40 组里这样开头的 9 组，8 组没进论文"


def test_an_utterance_names_the_rule_and_the_date() -> None:
    """Three things earn their place in the sentence: the user's own rule, so they hear
    themselves and not the system; the basis, so the claim is checkable; and the date, because
    a guess without a settlement day cannot ever be wrong out loud."""
    due = datetime(2026, 12, 4, tzinfo=timezone.utc)
    rule = ONTOLOGY["rules"][0]["text"]
    spoken = speaker.utterance(
        tone="ask", conclusion=CONCLUSION, confidence=0.7, rule_text=rule,
        basis=BASIS, due_at=due, calibrated=True,
    )
    assert t("utterance.by_your_own_rule", rule=rule) in spoken
    assert t("utterance.basis", basis=BASIS) in spoken
    assert due.strftime(t("utterance.date_format")) in spoken


# ═══════════════════════════════════ the whole pipeline ══════════════════════════════════


STATE = (
    "老张，ML 研究员。14:30 起了第 41 组实验。configs/train.yaml 今天改了 7 次，全是超参。"
    "model.py 和 assumption 注释没动。项目已投入 21 天。前 40 组里有 9 组同样开头，"
    "其中 8 组最终没进论文。"
)
FEATURES = {
    "edits_today": 7, "all_hyperparam": True, "days_invested": 21,
    "basis": "前 40 组里这样开头的 9 组，8 组没进论文",
    "no_intervention": "他会继续跑到第 50 组",
}


#: What the four registration screens would send for the worked example: someone three months
#: into an architecture rewrite they cannot decide whether to ship or scrap.
REGISTRATION = {
    "display_name": "小张",
    "about": "搞大模型推理优化，在一家 AI 创业公司",
    "years_in_field": "3-8年",
    "age_band": "30s",
    "background": "计算机 / 硕士",
    "dilemmas": {
        "ship_vs_polish": "ship",
        "finish_vs_stop": "finish",
        "hold_vs_explore": "hold",
        "self_vs_others": "self",
    },
    "current_thing": "这个架构已经改了三个月，不知道该上线还是推倒重来",
}


@contextmanager
def _capture_context_text() -> Iterator[list[str]]:
    """Record the X handed to the model, leaving what it answers untouched."""
    # importlib, not ``from loka_twin import app``: the package exports the FastAPI instance
    # under that name, so the plain import hands back the object rather than the module.
    import importlib

    app_module = importlib.import_module("loka_twin.app")
    seen: list[str] = []
    backend = app_module._backend
    original = backend.judge

    def spy(state_text: str, questions: list[dict[str, Any]]) -> dict[str, Any]:
        seen.append(state_text)
        return original(state_text, questions)

    backend.judge = spy          # type: ignore[method-assign]
    try:
        yield seen
    finally:
        backend.judge = original  # type: ignore[method-assign]


def _store_for_tests() -> Any:
    """The service's own store. Used only to plant the counts a promotion needs, which would
    otherwise take five judgments the model happened to answer the same way."""
    import importlib

    return importlib.import_module("loka_twin.app")._store


def _open_asks(twin_id: str) -> list[dict[str, Any]]:
    """Everything the twin is waiting on an answer for, read off the thread.

    There is no separate endpoint for this any more and that is the point: anything it wants
    from the person is an ask, asks live in the conversation, and one endpoint answers them.
    """
    return [
        m for m in client.get(f"/v1/twins/{twin_id}/messages").json()["messages"]
        if m["kind"] == "asked_by_twin" and not m["answer"]
    ]


@contextmanager
def _quiet_all_day() -> Iterator[None]:
    """A model that reads the sentence as "never, at any hour"."""
    import importlib

    app_module = importlib.import_module("loka_twin.app")
    backend = app_module._backend
    original = backend.complete

    def complete(system: str, user: str) -> tuple[str, int, int] | None:
        if "22:00" in user:          # the quiet-hours prompt carries this example
            return ('[{"from": "00:01", "to": "00:00", "days": [1,2,3,4,5,6,7]}]', 10, 10)
        return original(system, user)

    backend.complete = complete     # type: ignore[method-assign]
    try:
        yield
    finally:
        backend.complete = original  # type: ignore[method-assign]


@contextmanager
def _abstaining_backend() -> Iterator[None]:
    """A model that answers 说不清 to the roles question, as a real one sometimes does."""
    import importlib

    app_module = importlib.import_module("loka_twin.app")
    backend = app_module._backend
    original = backend.judge

    def judge(state_text: str, questions: list[dict[str, Any]]) -> dict[str, Any]:
        out = original(state_text, questions)
        for question in questions:
            if question.get("source") == "roles":
                out["results"][question["id"]]["selected"] = composer.ABSTAIN
        return out

    backend.judge = judge     # type: ignore[method-assign]
    try:
        yield
    finally:
        backend.judge = original  # type: ignore[method-assign]


def _make_twin(daily_speak_cap: int = 3, **overrides: object) -> str:
    response = client.post(
        "/v1/twins",
        json={**REGISTRATION, "seed": "test", "daily_speak_cap": daily_speak_cap, **overrides},
    )
    assert response.status_code == 201
    return response.json()["twin_id"]


def test_a_new_twin_gets_keys_and_an_ontology_built_from_what_it_was_told() -> None:
    body = client.post("/v1/twins", json=REGISTRATION).json()
    assert body["identity"]["npub"].startswith("npub1")
    assert body["identity"]["eth_address"].startswith("0x")
    assert body["identity"]["key_custody"] == "managed"
    assert body["identity"]["wallet_state"] == "created"
    assert body["stage"]["level"] == 0           # knows nothing about this person's record yet

    onto = client.get(f"/v1/twins/{body['twin_id']}/ontology").json()
    # No model is configured under test, so the rule path ran — and said so rather than
    # presenting itself as having read anything.
    assert onto["source"] == "rules_from_registration"
    assert len(onto["roles"]) == 4
    assert onto["core"]["question"] and onto["core"]["domain"]


def test_the_voice_that_says_stop_is_in_every_ontology() -> None:
    """Assembled only from the sides someone already leans to, a twin agrees with them on
    every call. The product exists to say the sentence its user cannot say to themselves, so
    the stopping voice is present whichever way they answered — and when they answered
    "先做完再说" it is marked as the one they override."""
    leaning_to_finish = profile.roles_from_dilemmas(REGISTRATION)
    skeptic = next(r for r in leaning_to_finish if r["id"] == "skeptic")
    assert skeptic.get("suppressed") is True

    leaning_to_stop = profile.roles_from_dilemmas(
        {"dilemmas": {**REGISTRATION["dilemmas"], "finish_vs_stop": "stop"}}
    )
    assert any(r["id"] == "skeptic" for r in leaning_to_stop)


def test_a_rule_is_only_kept_when_the_role_it_raises_exists() -> None:
    roles = profile.roles_from_dilemmas(REGISTRATION)
    rules = profile.rules_for(roles)
    have = {r["id"] for r in roles}
    assert rules, "the skeptic rule should always survive"
    for rule in rules:
        assert str(rule["then"]).removeprefix("raise_role:") in have


def test_who_they_are_reaches_the_model_on_every_judgment() -> None:
    """Fifteen years in, three months of sunk effort is ordinary; six months in it is a trap.
    The observer's few hundred words cannot carry that, so the profile is prepended to X."""
    twin_id = _make_twin()
    with _capture_context_text() as seen:
        client.post("/v1/contexts",
                    json={"twin_id": twin_id, "state_text": STATE, "features": FEATURES})
    assert seen, "the backend was not called"
    assert "大模型推理优化" in seen[0]
    assert "3-8年" in seen[0]
    assert STATE in seen[0]


def test_a_judgment_is_sealed_whether_or_not_it_is_spoken() -> None:
    twin_id = _make_twin(daily_speak_cap=0)      # "record everything, say nothing"
    body = client.post(
        "/v1/contexts", json={"twin_id": twin_id, "state_text": STATE, "features": FEATURES}
    ).json()
    assert body["spoke"] is False
    assert body["silence_reason"]
    assert len(body["seal_hash"]) == 64          # sealed all the same
    assert body["confidence_state"] == "provisional"


def test_the_seal_can_be_verified_by_anyone_given_the_salt() -> None:
    twin_id = _make_twin()
    judgment_id = client.post(
        "/v1/contexts", json={"twin_id": twin_id, "state_text": STATE, "features": FEATURES}
    ).json()["judgment_id"]

    revealed = client.get(f"/v1/judgments/{judgment_id}?reveal=true").json()
    assert speaker.verify_seal(
        revealed["sealed_payload"], revealed["seal_salt"], revealed["seal_hash"]
    )
    tampered = {**revealed["sealed_payload"], "confidence": 0.99}
    assert not speaker.verify_seal(tampered, revealed["seal_salt"], revealed["seal_hash"])


def test_questions_carry_the_ontology_row_that_produced_them() -> None:
    twin_id = _make_twin()
    body = client.post(
        "/v1/contexts", json={"twin_id": twin_id, "state_text": STATE, "features": FEATURES}
    ).json()
    sources = {q["from"] for q in body["questions"]}
    assert any(s.startswith("roles:") for s in sources)
    assert any(s.startswith("rule:") for s in sources)
    assert "bank" in sources


def test_the_thread_shows_what_was_held_back() -> None:
    twin_id = _make_twin(daily_speak_cap=0)
    for _ in range(3):
        client.post(
            "/v1/contexts", json={"twin_id": twin_id, "state_text": STATE, "features": FEATURES}
        )
    body = client.get(f"/v1/twins/{twin_id}/messages").json()
    assert [m for m in body["messages"] if m["kind"] == "said_by_twin"] == []
    assert body["held_today"] == 3

    thoughts = client.get(f"/v1/twins/{twin_id}/thoughts").json()
    assert thoughts["count"] == 3
    assert all(t["held_because"] for t in thoughts["thoughts"])


def test_settling_a_judgment_updates_the_record() -> None:
    twin_id = _make_twin()
    judgment_id = client.post(
        "/v1/contexts", json={"twin_id": twin_id, "state_text": STATE, "features": FEATURES}
    ).json()["judgment_id"]

    settled = client.post(
        f"/v1/judgments/{judgment_id}/settle",
        json={"correct": True, "evidence": "30 天后没有出现在论文里"},
    )
    assert settled.status_code == 200
    assert client.post(
        f"/v1/judgments/{judgment_id}/settle", json={"correct": True, "evidence": "x"}
    ).status_code == 409                          # settled once, never twice

    record = client.get(f"/v1/twins/{twin_id}/record").json()
    domain = record["domains"][0]
    assert domain["settled"] == 1 and domain["correct"] == 1
    assert domain["qualified_to_advise"] is False  # one settlement is not a standing
    assert domain["threshold"] == {"min_settled": 50, "max_ece": 0.08}


def test_a_new_twin_asks_on_day_one_and_grows_out_of_it() -> None:
    """The whole of what replaced the fortnight of silence.

    It asks, the answer marks the guess it had already committed to, and enough answers move
    it to a stage where it stops only asking. If this stops working a new user is back to an
    empty screen for two weeks.
    """
    twin_id = _make_twin()
    first = client.post(
        "/v1/contexts", json={"twin_id": twin_id, "state_text": STATE, "features": FEATURES}
    ).json()
    assert first["stage"]["level"] == 0
    assert first["stage"]["can_assert"] is False
    ask = first["learning_ask"]
    assert ask, "a twin too new to assert must still start a conversation"
    assert ask["options"], "it offers this person their own positions back"
    # Addressed to them, not about them. The model is told about someone in the third person;
    # putting that same sentence on screen is the system talking past the person it is about.
    assert ask["question"] == t("roles_question.asked_as")
    assert ask["question"] != t("roles_question.text")

    # One context, one row in the thread. Two judgments were sealed — the prediction and the
    # guess behind the ask — and the learning one must not also be counted as something it
    # held back, or "today I thought 47 times" counts the same moment twice.
    thread = client.get(f"/v1/twins/{twin_id}/messages").json()
    assert len(_open_asks(twin_id)) == 1
    said = [m for m in thread["messages"] if m["kind"] == "said_by_twin"]
    assert len(said) + thread["held_today"] == 1

    answered = client.post(f"/v1/asks/{ask['ask_id']}/answer", json={"answer": ask["options"][0]})
    body = answered.json()
    if ask["settles"]:
        assert body["settlement"] is not None, "an answer marks the guess it was asked against"
        assert body["settlement"]["correct"] in (True, False)
    else:
        # The model abstained, so there was no guess to mark. It must still have asked.
        assert body["settlement"] is None


def test_it_still_asks_when_it_has_no_guess_at_all() -> None:
    """Not knowing is when asking is worth most, and an earlier version went quiet exactly
    then. What it must not do is invent a commitment: an abstained ask settles nothing, so a
    model that cannot tell does not graduate for having asked politely."""
    twin_id = _make_twin()
    with _abstaining_backend():
        body = client.post(
            "/v1/contexts", json={"twin_id": twin_id, "state_text": STATE, "features": FEATURES}
        ).json()

    ask = body["learning_ask"]
    assert ask, "abstaining is not a reason to say nothing"
    assert ask["settles"] is False
    assert ask["judgment_id"] is None, "no sealed guess was made, so none may be recorded"
    assert ask["reason"] == t("learning_ask.reason_abstained")

    answered = client.post(
        f"/v1/asks/{ask['ask_id']}/answer", json={"answer": ask["options"][0]}
    ).json()
    assert answered["settlement"] is None
    assert answered["stage"]["level"] == 0          # asking alone does not advance it


def test_enough_answers_move_it_off_stage_zero() -> None:
    twin_id = _make_twin()
    for _ in range(growth.ENOUGH_TO_SPEAK + 1):
        body = client.post(
            "/v1/contexts", json={"twin_id": twin_id, "state_text": STATE, "features": FEATURES}
        ).json()
        ask = body.get("learning_ask")
        if ask and ask["settles"]:
            client.post(f"/v1/asks/{ask['ask_id']}/answer", json={"answer": ask["options"][0]})
        else:
            # Either the daily ask cap, or the model abstained and so committed to nothing.
            # Settle the prediction instead, which is the slow path this design exists to
            # supplement rather than replace.
            client.post(f"/v1/judgments/{body['judgment_id']}/settle",
                        json={"correct": True, "evidence": "x"})

    assert client.get(f"/v1/twins/{twin_id}").json()["stage"]["level"] >= 1


def test_being_right_while_saying_nothing_is_counted() -> None:
    """Without this the only measured outcome is of what the twin chose to say, and a twin
    graded on that alone learns that silence is never wrong."""
    twin_id = _make_twin(daily_speak_cap=0)
    judgment_id = client.post(
        "/v1/contexts", json={"twin_id": twin_id, "state_text": STATE, "features": FEATURES}
    ).json()["judgment_id"]
    client.post(f"/v1/judgments/{judgment_id}/settle",
                json={"correct": True, "evidence": "后来确实没被用上"})

    domain = next(
        d for d in client.get(f"/v1/twins/{twin_id}/record").json()["domains"]
        if d["domain"] != "读懂他当下的状态"
    )
    assert domain["spoke"]["settled"] == 0           # it never opened its mouth
    assert domain["held_back"]["count"] == 1
    assert domain["held_back"]["right_anyway"] == 1  # and it was right


def test_no_commitment_comes_due_without_a_mark_against_it() -> None:
    """The property grade.py says an ontology alone cannot establish."""
    store = MemoryStore()
    now = datetime.now(timezone.utc)
    store.create_twin({"twin_id": "t1", "display_name": "x", "nostr_pubkey": "a", "npub": "b",
                       "eth_address": "c", "cold_start_until": now, "daily_speak_cap": 3})
    store.add_judgment(
        {
            "judgment_id": "j_old", "twin_id": "t1", "domain": "d", "conclusion": "c",
            "confidence_raw": 0.7, "confidence": 0.7, "spoke": True,
            "due_at": now - timedelta(days=settler.GRACE_DAYS + 1),
            "verify_by": "v", "created_at": now - timedelta(days=40),
        }
    )
    assert store.overdue_unsettled(now) == 1

    report = settler.run(store, now=now)
    assert report["marked_needs_evidence"] == 1
    assert report["overdue_unsettled"] == 0        # the invariant holds after the pass

    # ...and an unevaluable check never becomes a miss.
    assert store.get_settlement("j_old")["correct"] is None


def test_a_due_judgment_inside_grace_asks_the_person() -> None:
    store = MemoryStore()
    now = datetime.now(timezone.utc)
    store.create_twin({"twin_id": "t1", "display_name": "x", "nostr_pubkey": "a", "npub": "b",
                       "eth_address": "c", "cold_start_until": now, "daily_speak_cap": 3})
    store.add_judgment(
        {
            "judgment_id": "j_due", "twin_id": "t1", "domain": "d",
            "conclusion": "这件事做完不会被用上", "confidence_raw": 0.7, "confidence": 0.7,
            "spoke": True, "due_at": now - timedelta(days=1), "verify_by": "v",
            "created_at": now - timedelta(days=31),
        }
    )
    report = settler.run(store, now=now)
    assert report["asked"] == 1
    asks = store.open_asks("t1")
    assert asks[0]["options"] == t("settlement.ask_options")
    assert settler.run(store, now=now)["asked"] == 0   # idempotent: it does not nag


def test_answering_a_settlement_ask_settles_it() -> None:
    twin_id = _make_twin()
    judgment_id = client.post(
        "/v1/contexts", json={"twin_id": twin_id, "state_text": STATE, "features": FEATURES}
    ).json()["judgment_id"]
    ask_id = f"ask_{judgment_id}"
    from loka_twin.app import _store

    _store.add_ask({"ask_id": ask_id, "twin_id": twin_id, "judgment_id": judgment_id,
                    "question": "我猜对了吗？", "options": ["你猜对了", "你猜错了", "还说不好"],
                    "reason": "到期对账", "created_at": datetime.now(timezone.utc)})

    body = client.post(f"/v1/asks/{ask_id}/answer", json={"answer": "你猜错了"}).json()
    assert body["settlement"]["correct"] is False
    assert body["settlement"]["settled_by"] == "user"


def test_granting_is_separate_from_registering() -> None:
    twin_id = _make_twin()
    assert client.get(f"/v1/twins/{twin_id}/grants").json()["grants"] == []
    client.post(f"/v1/twins/{twin_id}/grants", json={"scope": "work_dir", "granted": True})
    grants = client.get(f"/v1/twins/{twin_id}/grants").json()["grants"]
    assert [g["scope"] for g in grants] == ["work_dir"]


def test_a_role_the_model_keeps_inventing_can_be_written_into_the_ontology() -> None:
    """The only interaction in this product that edits an ontology, and the person experiences
    it as agreeing with a sentence. It arrives as an ask in the thread like everything else the
    twin wants, and the one answer endpoint resolves it."""
    twin_id = _make_twin()
    before = len(client.get(f"/v1/twins/{twin_id}/ontology").json()["roles"])

    option = "怕承认自己错了"
    for _ in range(settler.PROMOTE_AFTER):
        _store_for_tests().bump_emergent(twin_id, option)
    client.post(f"/v1/twins/{twin_id}/tick")

    ask = next(a for a in _open_asks(twin_id) if option in a["text"])
    answered = client.post(f"/v1/asks/{ask['ask_id']}/answer",
                           json={"answer": "记下来吧"}).json()

    after = client.get(f"/v1/twins/{twin_id}/ontology").json()
    assert answered["ontology_version"] == after["version"]
    assert len(after["roles"]) == before + 1
    assert any(r["label"] == option for r in after["roles"])

    # ...and the next question composed for this person has it in.
    judged = client.post(
        "/v1/contexts", json={"twin_id": twin_id, "state_text": STATE, "features": FEATURES}
    ).json()
    why = next(q for q in judged["questions"] if q["id"] == "why")
    assert option in why["options"]


def test_declining_a_role_stops_it_being_offered_again() -> None:
    twin_id = _make_twin()
    option = "怕承认自己错了"
    for _ in range(settler.PROMOTE_AFTER):
        _store_for_tests().bump_emergent(twin_id, option)
    client.post(f"/v1/twins/{twin_id}/tick")

    ask = next(a for a in _open_asks(twin_id) if option in a["text"])
    client.post(f"/v1/asks/{ask['ask_id']}/answer", json={"answer": "不是我"})

    assert client.post(f"/v1/twins/{twin_id}/tick") is not None
    assert not any(option in a["text"] for a in _open_asks(twin_id))

def test_every_call_is_metered() -> None:
    twin_id = _make_twin()
    client.post("/v1/contexts",
                json={"twin_id": twin_id, "state_text": STATE, "features": FEATURES})
    usage = client.get(f"/v1/twins/{twin_id}/usage").json()
    assert usage["calls"] == 1
    assert usage["tokens_in"] > 0


def test_the_schema_ships_with_the_package() -> None:
    """The file the service reads on startup must travel with the installed package.

    It once sat beside the package instead of inside it, which an editable install hides and a
    container finds immediately: uvicorn died importing the app, before serving a single request.
    Reading the file here rather than only checking the path means a wheel that carries an empty
    or truncated schema fails too.
    """
    from loka_twin import store as store_module

    paths = store_module.migration_paths()
    assert len(paths) >= 2, "002 onwards must be discovered, not only 001"
    ddl = "".join(open(p, encoding="utf-8").read() for p in paths)
    assert "CREATE TABLE IF NOT EXISTS judgments" in ddl
    assert "judgments_no_update" in ddl  # the trigger the whole ledger rests on
    assert "ADD COLUMN IF NOT EXISTS profile" in ddl

    # Living inside the package is only half of it: setuptools still has to be told to carry
    # non-Python files. Under `pip install -e` the two assertions above pass whether or not it
    # was told, because an editable install reads the source tree — so the declaration itself
    # is checked here, where deleting it fails a test instead of a deployment.
    import os

    pyproject = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "pyproject.toml")
    if os.path.exists(pyproject):  # absent when the tests run against an installed wheel
        with open(pyproject, encoding="utf-8") as fh:
            assert "migrations/*.sql" in fh.read()


def test_health_reports_which_backend_answered() -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["judge_backend"] in {"stub", "chat"}
    assert "overdue_unsettled" in body


# ════════════════════════════════════ quiet hours ════════════════════════════════════════

QUIET_NIGHT = [{"from": "22:00", "to": "09:00"}]


@pytest.mark.parametrize(
    "hour, minute, quiet",
    [
        (21, 59, False),
        (22, 0, True),    # "from ten at night" includes ten o'clock
        (22, 30, True),
        (23, 0, True),
        (2, 0, True),
        (8, 59, True),
        (9, 0, False),    # the other boundary
        (9, 1, False),
        (14, 0, False),
    ],
)
def test_a_window_that_wraps_past_midnight(hour: int, minute: int, quiet: bool) -> None:
    """Almost every real do-not-disturb window wraps, so this is the normal case and not an
    edge one."""
    moment = datetime(2026, 11, 6, hour, minute, tzinfo=timezone.utc)
    assert speaker.in_quiet_hours(QUIET_NIGHT, "UTC", moment) is quiet


def test_the_window_is_read_in_the_users_clock_not_the_servers() -> None:
    """02:00 UTC is 10:00 in Shanghai — awake — and 21:00 in Los Angeles — not yet night.
    Reading these as server time would shift everyone's night by their offset, which shows up
    only as users quietly turning the thing off."""
    moment = datetime(2026, 11, 6, 2, 0, tzinfo=timezone.utc)
    assert speaker.in_quiet_hours(QUIET_NIGHT, "UTC", moment) is True
    assert speaker.in_quiet_hours(QUIET_NIGHT, "Asia/Shanghai", moment) is False
    assert speaker.in_quiet_hours(QUIET_NIGHT, "America/Los_Angeles", moment) is False


def test_a_daytime_window_does_not_wrap() -> None:
    meeting = [{"from": "09:00", "to": "12:00"}]
    at = lambda h: datetime(2026, 11, 6, h, 30, tzinfo=timezone.utc)  # noqa: E731
    assert speaker.in_quiet_hours(meeting, "UTC", at(10)) is True
    assert speaker.in_quiet_hours(meeting, "UTC", datetime(
        2026, 11, 6, 9, 0, tzinfo=timezone.utc)) is True       # start inclusive
    assert speaker.in_quiet_hours(meeting, "UTC", datetime(
        2026, 11, 6, 12, 0, tzinfo=timezone.utc)) is False     # end exclusive
    assert speaker.in_quiet_hours(meeting, "UTC", at(13)) is False
    assert speaker.in_quiet_hours(meeting, "UTC", at(3)) is False


def test_a_broken_window_is_ignored_rather_than_fatal() -> None:
    """A bad value in one window must not silence the twin for ever, nor crash a judgment."""
    moment = datetime(2026, 11, 6, 23, 0, tzinfo=timezone.utc)
    assert speaker.in_quiet_hours([{"from": "oops", "to": "09:00"}], "UTC", moment) is False
    assert speaker.in_quiet_hours([{"from": "25:00", "to": "09:00"}], "UTC", moment) is False
    assert speaker.in_quiet_hours([{"nope": "x"}], "UTC", moment) is False
    assert speaker.in_quiet_hours([], "UTC", moment) is False
    # ...and an unknown zone falls back rather than raising: a misread window costs one badly
    # timed sentence, raising costs the judgment entirely.
    assert speaker.in_quiet_hours(QUIET_NIGHT, "Mars/Olympus", moment) is True


def test_quiet_hours_beat_even_a_certain_judgment() -> None:
    """The one gate here that is the user's decision rather than the twin's."""
    tone, reason = speaker.decide_tone(
        0.99, can_assert=True, spoken_today=0, daily_cap=3, calibrated=True,
        worth_speaking=1.0, quiet=True,
    )
    assert tone == "silent" and reason == t("tone.quiet_hours")


def test_what_it_swallowed_overnight_waits_on_the_screen() -> None:
    """Held, not dropped, and not pushed at the window's end either: someone who set quiet
    hours and is then woken at nine has not been given quiet hours."""
    with _quiet_all_day():
        twin_id = _make_twin(quiet_text="随时都别烦我", timezone="UTC")
    for _ in range(2):
        body = client.post(
            "/v1/contexts", json={"twin_id": twin_id, "state_text": STATE, "features": FEATURES}
        ).json()
        assert body["spoke"] is False
        assert body["silence_reason"] == t("tone.quiet_hours")
        assert len(body["seal_hash"]) == 64      # sealed all the same

    thread = client.get(f"/v1/twins/{twin_id}/messages").json()
    assert [m for m in thread["messages"] if m["kind"] == "said_by_twin"] == []
    away = thread["while_you_were_away"]
    assert away and away["count"] == 2
    assert away["judgment_id"] and away["conclusion"]


def test_registration_grants_nothing() -> None:
    """The whitepaper's line, asserted: logging in, granting data and signing are three acts,
    and finishing the first opens neither of the others."""
    body = client.post("/v1/twins", json=REGISTRATION).json()
    onto = client.get(f"/v1/twins/{body['twin_id']}/ontology").json()
    assert onto["permissions"]["granted"] == []
    assert onto["permissions"]["may_request"]        # it can ask, later, one at a time
    assert onto["permissions"]["never"]
    assert client.get(f"/v1/twins/{body['twin_id']}/grants").json()["grants"] == []




def test_a_window_limited_to_certain_weekdays() -> None:
    """2026-11-04 is a Wednesday."""
    wednesday_pm = [{"from": "14:00", "to": "18:00", "days": [3]}]
    at = lambda day, hour: datetime(2026, 11, day, hour, tzinfo=timezone.utc)  # noqa: E731
    assert speaker.in_quiet_hours(wednesday_pm, "UTC", at(4, 15)) is True
    assert speaker.in_quiet_hours(wednesday_pm, "UTC", at(5, 15)) is False  # Thursday
    assert speaker.in_quiet_hours(wednesday_pm, "UTC", at(4, 10)) is False  # morning


def test_a_wrapping_window_belongs_to_the_day_it_started() -> None:
    """01:00 on Thursday is still Wednesday's night. Reading it as Thursday would let the
    twin talk at one in the morning to someone who said "not on Wednesday nights"."""
    wednesday_night = [{"from": "22:00", "to": "09:00", "days": [3]}]
    at = lambda day, hour: datetime(2026, 11, day, hour, tzinfo=timezone.utc)  # noqa: E731
    assert speaker.in_quiet_hours(wednesday_night, "UTC", at(4, 23)) is True   # Wed 23:00
    assert speaker.in_quiet_hours(wednesday_night, "UTC", at(5, 1)) is True    # Thu 01:00
    assert speaker.in_quiet_hours(wednesday_night, "UTC", at(6, 1)) is False   # Fri 01:00


def test_a_conclusion_that_ends_in_a_full_stop_does_not_collide_with_the_template() -> None:
    """The model writes the conclusion, so it decides whether there is a stop at the end; every
    template continues that sentence rather than following it. Without trimming, the screen
    reads "…别急着认输。，是吗？" — which is the kind of seam that makes the whole thing look
    machine-made, and it only appears against a live model."""
    due = datetime(2026, 12, 15, tzinfo=timezone.utc)
    kwargs: dict[str, Any] = dict(
        tone="ask", confidence=0.7, rule_text=None, basis=None, due_at=due, calibrated=True
    )
    with_stop = speaker.utterance(conclusion="没到 90 分别急着认输。", **kwargs)
    without = speaker.utterance(conclusion="没到 90 分别急着认输", **kwargs)
    assert "。，" not in with_stop
    assert with_stop == without


# ═════════════════════════════════════════ access ════════════════════════════════════════


@contextmanager
def _token(value: str | None) -> Iterator[None]:
    import os

    previous = os.environ.get("LOKA_TWIN_TOKEN")
    if value is None:
        os.environ.pop("LOKA_TWIN_TOKEN", None)
    else:
        os.environ["LOKA_TWIN_TOKEN"] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("LOKA_TWIN_TOKEN", None)
        else:
            os.environ["LOKA_TWIN_TOKEN"] = previous


def test_without_a_token_configured_everything_answers() -> None:
    """The default is open so that a test run and a laptop need no setup. The cost is that
    forgetting the variable in production is silent, which is why /health names the mode."""
    with _token(None):
        assert client.get("/v1/registration/form").status_code == 200
        assert client.get("/health").json()["auth"] == "open"


def test_with_a_token_configured_only_the_right_one_gets_in() -> None:
    with _token("s3cret"):
        assert client.get("/v1/registration/form").status_code == 401
        assert client.get(
            "/v1/registration/form", headers={"Authorization": "Bearer wrong"}
        ).status_code == 401
        assert client.get(
            "/v1/registration/form", headers={"Authorization": "Bearer s3cret"}
        ).status_code == 200


def test_health_answers_without_a_token_so_a_probe_can_reach_it() -> None:
    """A load balancer holds no credential of ours, and a service that cannot be probed is
    reported as down."""
    with _token("s3cret"):
        body = client.get("/health").json()
        assert body["status"] == "ok"
        assert body["auth"] == "token"


def test_health_separates_a_configured_endpoint_from_a_working_one() -> None:
    """Reporting the chat backend says only that a variable was set. For most of a deployment
    day those two facts looked identical from outside while a firewall dropped every packet,
    and the visible result was a twin with generic roles and no quiet hours -- both of which
    are the honest fallbacks, and neither of which says why it fell back."""
    assert judge.StubBackend().reachable() is None      # nothing to reach, so not "down"

    unreachable = judge.ChatBackend("http://127.0.0.1:9/v1", None, "m", timeout=1.0)
    assert unreachable.reachable() is False

    body = client.get("/health").json()
    assert "judge_reachable" in body
    if body["judge_backend"] == "stub":
        assert body["judge_reachable"] is None


# ═══════════════════════════════════ what came in ════════════════════════════════════


def test_an_acknowledgement_is_not_a_situation() -> None:
    """Sealing a guess about two words of assent puts a row in the ledger that no date can
    ever settle, and answers with a stake and a deadline about nothing that was said."""
    for text in ("好", "嗯", "开始吧", "ok", "收到"):
        assert incoming.classify(text) == "acknowledgement", text


def test_a_path_or_a_link_is_not_a_situation_either() -> None:
    """The failure worth more than the rest put together: handed a path, it judged the string,
    which told the person it had looked. It has no observer and cannot open anything."""
    assert incoming.classify("/Users/someone/go/src/github/project") == "path"
    assert incoming.classify("~/work/repo/main.go") == "path"
    assert incoming.classify("C:\\Users\\someone\\project") == "path"
    assert incoming.classify("https://github.com/someone/project") == "link"
    # A sentence that mentions one is still a sentence.
    assert incoming.classify("我在 /srv/app 那个目录下卡了两天了") == "judgeable"


def test_telling_it_something_unjudgeable_seals_nothing() -> None:
    twin_id = client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]
    before = len(client.get(f"/v1/twins/{twin_id}/messages").json()["messages"])

    body = client.post(f"/v1/twins/{twin_id}/tell", json={"text": "开始吧"}).json()
    assert body["judged"] is False
    assert body["why_not"] == "acknowledgement"
    assert body["reply"]
    assert "judgment_id" not in body

    # A path it cannot read is answered with the reason it cannot. It used to be a blanket
    # "that is on your machine", which was the twin refusing the exact thing it had just
    # asked for; now it tries to read it and only says so when there is nothing there.
    path = client.post(
        f"/v1/twins/{twin_id}/tell", json={"text": "/Users/someone/repo/x"}
    ).json()
    assert path["judged"] is False and path["why_not"] == "cannot_read"
    assert path["reply"] == t("git_observer.no_such_dir")

    # Still in the thread -- it is evidence of what was said, just not a commitment.
    after = client.get(f"/v1/twins/{twin_id}/messages").json()["messages"]
    assert len(after) > before
    assert not any(m.get("judgment_id") for m in after if m["kind"] == "said_by_twin")


def test_the_fixed_parts_of_the_sentence_are_said_once() -> None:
    """Three replies in a row shared sixty of their eighty characters, and the part that was
    actually different -- the claim -- was the part nobody could find."""
    due = datetime(2026, 12, 15, tzinfo=timezone.utc)
    common: dict[str, Any] = dict(
        tone="ask", confidence=0.6, rule_text="投入超过两周，怀疑的声音必须被放大",
        basis="你刚跟我说的", due_at=due, calibrated=False,
    )
    first = speaker.utterance(conclusion="这一版来不及在月底上线", **common)
    second = speaker.utterance(
        conclusion="换 PoUW 之后节点数会掉", said_recently=(first,), **common
    )

    for part in (t("utterance.uncalibrated"), t("utterance.basis", basis="你刚跟我说的")):
        assert part in first and part not in second
    assert t("utterance.by_your_own_rule", rule=common["rule_text"]) not in second
    # What makes it a judgment stays in both.
    assert "换 PoUW 之后节点数会掉" in second
    assert t("utterance.stake", tenths="六") in second
    assert "12 月 15 日" in second


def test_it_keeps_quiet_rather_than_saying_something_unsettleable() -> None:
    """The last gate, and the one about the sentence rather than the moment.

    When the model proposes nothing falsifiable the claim abstains, and the fallback is the
    core sentence -- which the extraction writes as advice, because that is what someone asks
    for when they ask what their twin would say. Said out loud it books a judgment that can
    never come due, never be scored and never move the calibration, while reading on screen
    exactly like one that will."""
    extracted = "别硬撑，先等客户反馈再定"      # what the extraction actually writes
    assert judge.claims_only([extracted]) == []   # ...and so the gate closes on it

    # The gate is the same filter the ballot uses, on purpose: one rule for what counts as
    # something this twin can be held to, applied wherever a sentence is about to become one.
    assert judge.claims_only(["这版结算层月底出不来"]) != []


def test_handing_it_a_repository_is_something_it_can_actually_take() -> None:
    """It asked for a repository, and then: a path got 「这是你机器上的路径，我现在还进不去」
    and a link got 「这是个链接，我现在还打不开」. A request nobody can satisfy by any route,
    dressed as an invitation, is worse than never asking."""
    twin_id = client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]
    # This repository, which is a repository and is on this machine.
    here = str(Path(__file__).resolve().parents[3])

    body = client.post(f"/v1/twins/{twin_id}/material", json={"source": here}).json()
    # Taken at once and read in the background, the way a colleague takes a folder.
    assert body["queued"] is True and body["reply"]
    source = client.get(f"/v1/twins/{twin_id}/sources").json()["sources"][0]
    assert source["kind"] == "git" and source["facts"]["commits"] > 0

    # Handing it over is opening the scope. The authorisation screen agreeing with what the
    # twin can plainly see is the point: it already has this.
    grants = {s["id"]: s["granted"] for s in
              client.get(f"/v1/twins/{twin_id}/grants").json()["may_request"]}
    assert grants["git"] is True
    # And it is material, so it stops asking for some.
    assert "material_ask" not in client.post(f"/v1/twins/{twin_id}/tick").json()


def test_what_it_cannot_read_is_refused_with_the_reason() -> None:
    twin_id = client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]
    missing = client.post(f"/v1/twins/{twin_id}/material", json={"source": "/no/such/place"})
    assert missing.status_code == 422          # nothing is broken; it is just not there
    assert missing.json()["detail"] == t("git_observer.no_such_dir")

    not_a_repo = client.post(f"/v1/twins/{twin_id}/material", json={"source": "/tmp"})
    assert not_a_repo.json()["detail"] == t("git_observer.not_a_repo")


def test_a_question_put_to_the_twin_is_answered_not_bet_on() -> None:
    """「我需要给你提供一些材料吗？」 came back as a sealed judgment staking seven tenths on
    「你提供的信息下周让共识算法跑通」. It read as not having understood the sentence, because
    it had not: a question about the twin is not a situation to take a side on."""
    assert incoming.classify("我需要给你提供一些材料吗？") == "asked_us"
    assert incoming.classify("我发给你一份日志行吗") == "asked_us"
    # A question about their own work is still something it has to take a side on.
    assert incoming.classify("你觉得这版还要不要改？") == "judgeable"
    assert incoming.classify("这版结算层要不要推倒重来") == "judgeable"

    twin_id = client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]
    said = client.post(
        f"/v1/twins/{twin_id}/tell", json={"text": "我需要给你提供一些材料吗？"}
    ).json()
    assert said["judged"] is False and said["why_not"] == "asked_us"
    assert "judgment_id" not in said
    # Answered with what it wants rather than with a yes: naming the thing is the only answer
    # that moves the conversation.
    assert said["reply"] == t("asked_us.reply")


def test_it_asks_for_material_because_a_sentence_is_not_material() -> None:
    """It never once asked for anything, and the reason was one line: the sentence they typed
    at registration counted as material, so the branch that asks was unreachable from the
    twin's first minute. A description of the work is not the work."""
    twin_id = client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]
    asked = client.post(f"/v1/twins/{twin_id}/tick").json()
    assert asked.get("material_ask"), "a fresh twin has nothing of theirs and must say so"
    assert asked["spoke"] is None          # asking is not a judgment and is never sealed

    # Opening a scope is material. Asked once, then left alone -- a twin that asks for your
    # files every morning is not eager, it is a nag.
    client.post(f"/v1/twins/{twin_id}/grants", json={"scope": "git", "granted": True})
    assert "material_ask" not in client.post(f"/v1/twins/{twin_id}/tick").json()


def test_four_claims_on_four_lines_are_still_four_claims() -> None:
    """Asked for one array of four, this model regularly answers with four one-element arrays.
    The span parse saw one malformed document and returned nothing, the turn abstained, and a
    formatting slip reached the person as silence about something it had four opinions on."""
    assert judge._parse_list('["这版出不来"]\n["卡点不在工时"]') == ["这版出不来", "卡点不在工时"]
    # The ordinary case still takes the span, so prose around the array is still tolerated.
    assert judge._parse_list('好的：["甲", "乙"] 以上。') == ["甲", "乙"]
    # The same sentence twice would split the probability it should have carried once.
    assert judge._parse_list('["甲"]\n["甲"]\n["乙"]') == ["甲", "乙"]
    assert judge._parse_list("没有 JSON") == []


def test_advice_never_reaches_the_ballot() -> None:
    """The prompt forbids advice and the model writes it anyway. It matters because advice
    cannot be settled: nothing that happens in a month makes 「别自建结算层」 true or false,
    so a twin that says it has staked nothing and can never be scored."""
    mixed = ["别自建结算层，先砍节点", "这版结算层月底出不来", "你应该先休息",
             "客户下个月不会给反馈"]
    assert judge.claims_only(mixed) == ["这版结算层月底出不来", "客户下个月不会给反馈"]

    # 「你应该…」 is the same instruction as 「应该…」 now that claims are written to the
    # person, so the address is stripped before matching.
    assert judge.claims_only(["你应该先休息"]) == []
    # ...but matched as a prefix only. 「区别」 contains 「别」 and is not advice.
    assert judge.claims_only(["这两版的区别月底才看得出来"]) == ["这两版的区别月底才看得出来"]

    # When every proposal was advice, nothing survives -- and that is the point. Falling back
    # to the unfiltered list was the first attempt and it defeated the filter exactly when it
    # was needed: a model that writes one instruction usually writes four. ABSTAIN is appended
    # to every ballot, so this is a twin with nothing to stand behind, not a mute one.
    assert judge.claims_only(["别干了", "建议你先放一放"]) == []


def test_a_grant_screen_is_told_what_actually_reads_each_scope() -> None:
    """Four switches, three of which feed nothing, is asking for trust there is no use for.
    The screen has to be able to say which is which, so the service reports it."""
    twin_id = client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]
    body = client.get(f"/v1/twins/{twin_id}/grants").json()

    assert [s["granted"] for s in body["may_request"]] == [False] * len(body["may_request"])
    by_id = {s["id"]: s for s in body["may_request"]}
    assert by_id["git"]["observer"] == "github"            # these connect for real
    assert by_id["calendar"]["observer"] == "ical"
    assert by_id["reading"]["observer"] is None            # and this one is not, yet
    assert all(s["connection"] is None for s in body["may_request"])
    # Labels, not bare ids: nobody can consent to "git".
    assert all(s["label"] and s["why"] for s in body["may_request"])
    assert {s["id"] for s in body["never"]} == {"reply_messages", "take_orders", "move_money"}


def test_a_scope_it_promised_never_to_take_cannot_be_granted() -> None:
    """`never` is a statement on the registration screen. If naming the scope were enough to
    open it, it would be a suggestion."""
    twin_id = client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]
    assert client.post(
        f"/v1/twins/{twin_id}/grants", json={"scope": "move_money", "granted": True}
    ).status_code == 400

    granted = client.post(
        f"/v1/twins/{twin_id}/grants", json={"scope": "git", "granted": True}
    ).json()
    assert {s["id"]: s["granted"] for s in granted["may_request"]}["git"] is True

    revoked = client.post(
        f"/v1/twins/{twin_id}/grants", json={"scope": "git", "granted": False}
    ).json()
    assert {s["id"]: s["granted"] for s in revoked["may_request"]}["git"] is False
    # Revoking does not erase that it was open for a while.
    assert revoked["grants"][0]["granted_at"] and revoked["grants"][0]["revoked_at"]


def test_a_whole_conversation_lands_in_one_ledger() -> None:
    """Four things said produced four domains of one judgment each, and calibration needs
    fifty settled in a domain -- so the twin could judge all day and never leave stage 0.

    Two causes, both fixed here: the domain used to depend on which questions this turn
    happened to compose, and each re-reading of the person wrote whatever new wording of the
    domain the model came up with. The question may be re-read; the ledger is fixed."""
    twin_id = client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]
    for text in ("这版架构还要不要接着改", "这周又加了两天班", "要不要把节点数砍一半",
                 "客户说下个月才能给反馈"):
        client.post(f"/v1/twins/{twin_id}/tell", json={"text": text})

    mine = composer.domain_of(client.get(f"/v1/twins/{twin_id}/ontology").json())
    domains = client.get(f"/v1/twins/{twin_id}/record").json()["domains"]
    judged = {d["domain"]: d["judged"] for d in domains if d["judged"]}
    # Every judgment about them is in their one ledger. The twin's reading of their state is
    # its own count on purpose -- being right about a mood is not being right about the work.
    assert set(judged) <= {mine, t("learning_ask.domain")}
    assert judged[mine] == 4


def test_rereading_someone_does_not_open_a_new_ledger() -> None:
    """The model writes the domain in free text and writes it differently every time, so a
    rewrite that kept its own domain silently started the count over."""
    twin_id = client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]
    core = {"domain": "判断一笔仓位该不该砍", "question": "这笔还拿得住吗",
            "yes": "拿得住", "no": "拿不住", "conclusion": "砍"}
    base = {"roles": [{"id": "r1", "label": "别停", "stance": "接着做", "loud_when": ""}],
            "rules": [], "source": "user_edited"}
    # The first core written names the ledger.
    client.put(f"/v1/twins/{twin_id}/ontology", json={**base, "core": core})
    # A re-reading, with the model's new wording of everything including the domain.
    client.put(
        f"/v1/twins/{twin_id}/ontology",
        json={**base, "core": {**core, "domain": "交易里的取舍", "question": "值得吗"}},
    )

    after = client.get(f"/v1/twins/{twin_id}/ontology").json()
    assert after["core"]["question"] == "值得吗"              # the question did change
    assert after["core"]["domain"] == "判断一笔仓位该不该砍"   # the ledger did not


def test_a_reply_with_nothing_sealed_still_stays_in_the_thread() -> None:
    """It answered, the person read it, and then the thread reloaded and the answer was gone:
    twin lines are built from judgments, and this reply is deliberately not one. It lives on
    the context instead, because that is the only row it has."""
    twin_id = client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]
    said = client.post(f"/v1/twins/{twin_id}/tell", json={"text": "开始吧"}).json()

    thread = client.get(f"/v1/twins/{twin_id}/messages").json()["messages"]
    replies = [m for m in thread if m["kind"] == "replied_by_twin"]
    assert [m["text"] for m in replies] == [said["reply"]]
    assert replies[0]["why_not"] == "acknowledgement"
    # It is a remark, not a commitment: nothing here can come due.
    assert "seal_hash" not in replies[0] and "due_at" not in replies[0]
    # And it reads after the thing it answers.
    kinds = [m["kind"] for m in thread]
    assert kinds.index("said_by_user") < kinds.index("replied_by_twin")


def test_agent_turns_keep_arrival_order_when_second_answer_finishes_first(monkeypatch):
    import asyncio
    import importlib

    api = importlib.import_module("loka_twin.app")
    twin_id = client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]

    def reply(tid, prompt, **kwargs):
        yield api.agent_runtime._sse("answer", {"text": "reply " + prompt})

    monkeypatch.setattr(api.agent_runtime, "stream_agent_run", reply)
    monkeypatch.setattr(api, "_remember_safely", lambda *args, **kwargs: None)
    first, second = [
        api.run_twin_agent_sse(twin_id, api.AgentRunBody(prompt=prompt, session_id="side"))
        for prompt in ("A", "B")
    ]

    async def drain(response):
        async for _ in response.body_iterator:
            pass

    asyncio.run(drain(second))
    asyncio.run(drain(first))
    thread = client.get(f"/v1/twins/{twin_id}/messages?session=side").json()["messages"]
    assert [row["text"] for row in thread] == ["A", "reply A", "B", "reply B"]


def test_brief_publication_is_atomic_and_refresh_replaces_the_same_day(monkeypatch):
    import importlib
    from concurrent.futures import ThreadPoolExecutor

    api = importlib.import_module("loka_twin.app")
    monkeypatch.setattr(api, "_store", MemoryStore())
    brief = {"date": "2026-12-17", "kind": "morning", "body": "first"}
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: api._save_brief("t", brief, refresh=False), range(8)))
    assert sum(results) == 1
    assert not api._save_brief("t", brief, refresh=True)
    changed = dict(brief, body="updated")
    assert api._save_brief("t", changed, refresh=True)
    assert not api._save_brief("t", brief, refresh=False)
    assert api._save_brief("t", dict(brief, kind="evening"), refresh=False)
    assert api._save_brief("t", dict(brief, date="2026-12-18"), refresh=False)
    assert api._save_brief("other", brief, refresh=False)
    assert [item["text"] for item in api._thread_items("t")] == ["updated", "first", "first"]


def test_old_duplicate_briefs_are_collapsed_without_hiding_other_notes(monkeypatch):
    import importlib

    api = importlib.import_module("loka_twin.app")
    monkeypatch.setattr(api, "_store", MemoryStore())
    brief = api.proactive_engine.BRIEF_PREFIXES["morning"] + "12/15"
    for text in [brief, brief, "reminder", "reminder"]:
        api._note("t", text)
    assert [row["text"] for row in api._thread_items("t")] == [brief, "reminder", "reminder"]
    assert len(api._store.list_contexts("t")) == 4
