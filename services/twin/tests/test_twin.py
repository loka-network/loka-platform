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

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from loka_twin import composer, identity, judge, speaker, settler
from loka_twin.app import app
from loka_twin.store import MemoryStore, SealViolation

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
    assert why["options"][:2] == ["还有希望", "不想承认白费"]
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
    assert rule_q["text"] == "这件事投入超过两周了吗？"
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


def test_cold_start_silences_everything() -> None:
    tone, reason = speaker.decide_tone(
        0.99, in_cold_start=True, spoken_today=0, daily_cap=3, calibrated=True,
        worth_speaking=1.0,
    )
    assert tone == "silent" and "还在看" in reason


def test_the_daily_cap_is_a_threshold_not_a_timer() -> None:
    tone, reason = speaker.decide_tone(
        0.99, in_cold_start=False, spoken_today=3, daily_cap=3, calibrated=True,
        worth_speaking=1.0,
    )
    assert tone == "silent" and "打扰" in reason


def test_tone_tiers() -> None:
    common = dict(in_cold_start=False, spoken_today=0, daily_cap=3, calibrated=True,
                  worth_speaking=1.0)
    assert speaker.decide_tone(0.95, **common)[0] == "assert"
    assert speaker.decide_tone(0.70, **common)[0] == "ask"
    assert speaker.decide_tone(0.40, **common)[0] == "silent"


def test_an_uncalibrated_twin_holds_itself_to_a_higher_bar() -> None:
    common = dict(in_cold_start=False, spoken_today=0, daily_cap=3, worth_speaking=1.0)
    borderline = speaker.SPEAK_AS_QUESTION + speaker.LOCALE_MARGIN / 2
    assert speaker.decide_tone(borderline, calibrated=True, **common)[0] == "ask"
    assert speaker.decide_tone(borderline, calibrated=False, **common)[0] == "silent"


def test_an_utterance_names_the_rule_and_the_date() -> None:
    due = datetime(2026, 12, 4, tzinfo=timezone.utc)
    text = speaker.utterance(
        tone="ask", conclusion="这组实验你跑完不会用", confidence=0.7,
        rule_text="投入超过两周，怀疑者的声音必须被放大",
        basis="前 40 组里这样开头的 9 组，8 组没进论文", due_at=due, calibrated=True,
    )
    assert "按你自己定的规矩" in text
    assert "七成" in text
    assert "12 月 04 日" in text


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


def _make_twin(cold_start_days: int = 0) -> str:
    response = client.post(
        "/v1/twins",
        json={"display_name": "小张", "seed": "test", "cold_start_days": cold_start_days},
    )
    assert response.status_code == 201
    return response.json()["twin_id"]


def test_a_new_twin_gets_keys_and_a_guessed_ontology() -> None:
    body = client.post("/v1/twins", json={"display_name": "小张"}).json()
    assert body["identity"]["npub"].startswith("npub1")
    assert body["identity"]["eth_address"].startswith("0x")
    assert body["identity"]["key_custody"] == "managed"
    assert body["identity"]["wallet_state"] == "created"

    onto = client.get(f"/v1/twins/{body['twin_id']}/ontology").json()
    assert onto["source"] == "guessed"          # a guess to correct, never a form to fill
    assert len(onto["roles"]) == 4


def test_a_judgment_is_sealed_whether_or_not_it_is_spoken() -> None:
    twin_id = _make_twin(cold_start_days=30)     # deliberately silent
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


def test_today_shows_what_was_held_back() -> None:
    twin_id = _make_twin(cold_start_days=30)
    for _ in range(3):
        client.post(
            "/v1/contexts", json={"twin_id": twin_id, "state_text": STATE, "features": FEATURES}
        )
    body = client.get(f"/v1/twins/{twin_id}/today").json()
    assert body["said"] == []
    assert body["thought_but_held"] == 3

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
    assert asks[0]["options"] == ["你猜对了", "你猜错了", "还说不好"]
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
    twin_id = _make_twin()
    before = len(client.get(f"/v1/twins/{twin_id}/ontology").json()["roles"])
    body = client.post(
        f"/v1/twins/{twin_id}/roles/resolve",
        json={"option_text": "怕承认自己错了", "role_id": "afraid"},
    ).json()
    after = client.get(f"/v1/twins/{twin_id}/ontology").json()
    assert after["version"] == body["ontology_version"]
    assert len(after["roles"]) == before + 1
    assert after["source"] == "user_edited"

    # ...and the next question composed for this person now offers it.
    judged = client.post(
        "/v1/contexts", json={"twin_id": twin_id, "state_text": STATE, "features": FEATURES}
    ).json()
    why = next(q for q in judged["questions"] if q["id"] == "why")
    assert "怕承认自己错了" in why["options"]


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

    path = store_module.migration_path()
    with open(path, encoding="utf-8") as fh:
        ddl = fh.read()
    assert "CREATE TABLE IF NOT EXISTS judgments" in ddl
    assert "judgments_no_update" in ddl  # the trigger the whole ledger rests on

    # Living inside the package is only half of it: setuptools still has to be told to carry
    # non-Python files. Under `pip install -e` the two assertions above pass whether or not it
    # was told, because an editable install reads the source tree — so the declaration itself
    # is checked here, where deleting it fails a test instead of a deployment.
    import os

    pyproject = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "pyproject.toml")
    if os.path.exists(pyproject):  # absent when the tests run against an installed wheel
        with open(pyproject, encoding="utf-8") as fh:
            assert 'loka_twin = ["migrations/*.sql"]' in fh.read()


def test_health_reports_which_backend_answered() -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["judge_backend"] in {"stub", "chat"}
    assert "overdue_unsettled" in body
