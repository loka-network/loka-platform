"""Acceptance tests for the drafting half — a model that invents, and a contract that does not.

The fakes here deliberately produce the failures ttr.md names, because that is the claim being
tested. A stub that drafts correctly would prove nothing: the whole point is that a fluent,
plausible, entirely invented output is refused by name.
"""

from __future__ import annotations

import json

import pytest
from loka_api import agents
from loka_api.world import build_scientist_world


@pytest.fixture(scope="module")
def engine():
    return build_scientist_world().engine


def _replies(*bodies: object):
    """A completer that returns these replies in order, then repeats the last."""
    queue = [b if isinstance(b, str) else json.dumps(b) for b in bodies]
    seen: list[tuple[str, str]] = []

    def complete(system: str, user: str) -> str:
        seen.append((system, user))
        return queue[min(len(seen) - 1, len(queue) - 1)]

    complete.seen = seen  # type: ignore[attr-defined]
    return complete


GOOD = {
    "output_id": "j-1",
    "role": "target_scientist",
    "mode": "consultation",
    "calibration_version": "cal-a",
    "finding": "the supplied material supports ATP-competitive scaffold dominance and no more",
    "falsified_if": "if a size-matched subset shows no gap, this reading is wrong",
    "basis": "passages p4 and p9",
    "claims_are_anchored": 1,
    "measurement_rows": 0,
}


# ── the prompt comes from the ontology ──────────────────────────────────────────────────

def test_the_prompt_is_generated_from_the_contract(engine) -> None:
    """Not written in this module. Changing Ω changes what the agent is told, so the instruction
    cannot drift from the enforcement — a drift that would itself raise nothing.
    """
    prompt = agents.build_prompt(engine, "chemist", calibration_version="cal-a")
    system = prompt["system"]

    # Acts read off the authority matrix, in both directions.
    assert "judge_synthesizability" in system
    assert "define_real_contact" in system and "belongs to TargetScientist" in system
    # Norms quoted with their own rationale, not paraphrased here.
    assert "JudgmentCarriesNoMeasurementRecords" in system
    assert "EveryClaimHangsBackOnAPassage" in system
    # Required fields read off the entity.
    for field in ("falsified_if", "basis", "claims_are_anchored"):
        assert field in system


def test_the_role_contract_lists_what_the_role_may_not_do(engine) -> None:
    """ttr.md §一 B 档: 手里有化学工具的人最容易顺手对接触指标发表意见——那不是化学家的判据.

    A model asked to be helpful does exactly that unless the prompt says otherwise, and what
    says otherwise is the set of acts this role has no signature for.
    """
    contract = agents.role_contract(engine, "chemist")
    may = {a["act"] for a in contract["may"]}
    may_not = {a["act"] for a in contract["may_not"]}
    assert "judge_synthesizability" in may
    assert "screen_molecule" in may
    assert "define_real_contact" in may_not
    assert "measure_metric" in may_not


def test_an_unknown_role_is_rejected(engine) -> None:
    with pytest.raises(ValueError):
        agents.role_contract(engine, "biologist")   # the roles-v1 name, no longer a role


def test_material_identifiers_are_the_only_ones_offered(engine) -> None:
    prompt = agents.build_prompt(
        engine, "target_scientist",
        material=[{"passage_id": "doi:10.1/x#p4", "text": "GSK3B is expressed in ..."}],
    )
    assert "doi:10.1/x#p4" in prompt["user"]
    assert "the only ones you may cite" in prompt["user"]


def test_no_material_is_stated_as_a_valid_answer(engine) -> None:
    """整份文档最反复的一条:声明为 ❌ 或写 unknown 都是合格产出;编一句不是."""
    prompt = agents.build_prompt(engine, "target_scientist", material=[])
    assert "unknown" in prompt["user"] and "valid answer" in prompt["user"]


# ── the model invents; the contract refuses ─────────────────────────────────────────────

def test_a_number_invented_in_prose_is_refused(engine) -> None:
    """The demonstration. The draft is fluent, carries a source, and would read as fine — and it
    puts a measurement inside a judgment output, which ttr.md calls cross-class mixing outright.
    """
    inventing = dict(GOOD)
    inventing["measurements"] = [{
        "measurement_id": "m-1", "value": 66.4, "n": 1200, "ruler": "crystal_stats",
        "statistic": "per_molecule_mean", "calibration": "size_matched",
        "evidence_class": "ours_measured", "source": "the literature",
        "tool_version": "1.0", "reproducible_by_client": 1, "rows_are_per_molecule": 1,
    }]
    out = agents.draft_and_check(
        engine, "target_scientist", mode="consultation", calibration_version="cal-a",
        complete=_replies(inventing), max_attempts=1,
    )
    assert out["drafted"] is True
    assert out["admissible"] is False
    assert "JudgmentCarriesNoMeasurementRecords" in out["check"]["blocking"]


def test_an_unanchored_claim_is_refused(engine) -> None:
    """编一句「未见专利障碍」读起来毫无破绽,而它既不可回溯也不可证伪."""
    out = agents.draft_and_check(
        engine, "target_scientist", calibration_version="cal-a",
        complete=_replies({**GOOD, "mode": "material_review", "claims_are_anchored": 0}),
        max_attempts=1,
    )
    assert out["admissible"] is False
    assert "EveryClaimHangsBackOnAPassage" in out["check"]["blocking"]


def test_an_opinion_without_a_falsifier_is_refused(engine) -> None:
    """少一个就不是意见,是伪装成意见的结论."""
    without = {k: v for k, v in GOOD.items() if k != "falsified_if"}
    out = agents.draft_and_check(
        engine, "target_scientist", mode="consultation", calibration_version="cal-a",
        complete=_replies(without), max_attempts=1,
    )
    assert out["admissible"] is False
    assert "missing:falsified_if" in out["check"]["blocking"]


def test_a_quoted_number_claimed_as_ours_is_refused(engine) -> None:
    """It is not invented, it is retrieved — which is why it passes traceability and still is
    not a measurement.
    """
    out = agents.draft_and_check(
        engine, "target_scientist", calibration_version="cal-a",
        complete=_replies({
            **GOOD, "quoted_numbers": [
                {"quote_id": "q-1", "value": 63.0, "passage_id": "p4",
                 "evidence_class": "ours_measured"},
            ],
        }),
        max_attempts=1,
    )
    assert out["admissible"] is False
    assert "AQuotationIsNotAMeasurement" in out["check"]["blocking"]


# ── the loop ────────────────────────────────────────────────────────────────────────────

def test_a_clean_draft_passes_on_the_first_attempt(engine) -> None:
    out = agents.draft_and_check(
        engine, "target_scientist", mode="consultation", calibration_version="cal-a",
        complete=_replies(GOOD), max_attempts=3,
    )
    assert out["admissible"] is True
    assert out["attempts_used"] == 1


def test_the_failure_is_handed_back_in_the_contracts_own_words(engine) -> None:
    """The retry names the rule and quotes its rationale from Ω. It does not say which value
    would pass — a checker that hints at the answer has started writing what it is checking.
    """
    without = {k: v for k, v in GOOD.items() if k != "basis"}
    complete = _replies(without, GOOD)
    out = agents.draft_and_check(
        engine, "target_scientist", mode="consultation", calibration_version="cal-a",
        complete=complete, max_attempts=3,
    )
    assert out["admissible"] is True
    assert out["attempts_used"] == 2

    second_prompt = complete.seen[1][1]  # type: ignore[attr-defined]
    assert "refused" in second_prompt
    assert "required field 'basis' was absent" in second_prompt
    assert "unknown" in second_prompt      # the accepted escape is offered
    assert "inventing a value is not" in second_prompt


def test_a_draft_that_never_passes_is_returned_as_failing(engine) -> None:
    """The one outcome this module must never produce is a tidy-looking pass. A loop that edits
    its own output to clear the check is the failure the whole contract is written against.
    """
    never = {k: v for k, v in GOOD.items() if k != "basis"}
    out = agents.draft_and_check(
        engine, "target_scientist", mode="consultation", calibration_version="cal-a",
        complete=_replies(never), max_attempts=3,
    )
    assert out["drafted"] is True
    assert out["admissible"] is False
    assert out["attempts_used"] == 3
    assert "missing:basis" in out["check"]["blocking"]
    assert "still failed the contract" in out["reason"]
    # The draft is handed over as it stands — no field was filled to make it pass.
    assert "basis" not in out["draft"]


def test_an_unreadable_reply_is_reported_not_salvaged(engine) -> None:
    """Reaching into prose for fields would produce an output whose provenance nobody could
    state, and it would look exactly like a clean one.
    """
    out = agents.draft_and_check(
        engine, "target_scientist", calibration_version="cal-a",
        complete=_replies("I think the target looks promising, roughly 30% success."),
        max_attempts=2,
    )
    assert out["admissible"] is False
    assert all("parse_error" in a for a in out["attempts"])


def test_a_wrong_calibration_echo_is_caught(engine) -> None:
    """口径一旦有了第二份拷贝,实际生效的就不再是给你的那份,而这种漂移不报错."""
    out = agents.draft_and_check(
        engine, "target_scientist", mode="consultation", calibration_version="cal-a",
        complete=_replies({**GOOD, "calibration_version": "cal-b"}), max_attempts=1,
    )
    assert out["admissible"] is False
    # A judgment output, so it is the judgment-side rule that fires. That rule did not exist
    # until this test was written: EchoTheCalibrationVersion governed publish_measurement alone,
    # and a judgment carrying the wrong protocol string passed — JudgmentOutput declares the
    # field required, so a wrong echo still looked complete.
    assert "EchoTheCalibrationVersionInJudgmentToo" in out["check"]["blocking"]


# ── no model configured ─────────────────────────────────────────────────────────────────

def test_without_a_model_nothing_is_drafted(engine, monkeypatch) -> None:
    """Refuses rather than pretends. There is no offline fallback that writes something
    plausible — that would be the invention this module exists to prevent, with our name on it.
    """
    monkeypatch.delenv("LOKA_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LOKA_LLM_API_KEY", raising=False)
    monkeypatch.setattr(agents, "llm_client_installed", lambda: True)
    out = agents.draft_and_check(engine, "chemist")
    assert out["drafted"] is False
    assert out["code"] == "no_model_configured"


def test_configured_but_uninstalled_is_its_own_answer(engine, monkeypatch) -> None:
    """The state the deployment actually hit: the container omits the client on purpose — that
    absence is what makes it unable to call out — while the environment variables were set.

    It used to raise ModuleNotFoundError out of the endpoint as a 500, which reads as "the
    service is broken" when the truth is "this image cannot draft, and that was the point".
    """
    monkeypatch.setenv("LOKA_LLM_BASE_URL", "https://api.example.com")
    monkeypatch.setenv("LOKA_LLM_API_KEY", "k")
    monkeypatch.setattr(agents, "llm_client_installed", lambda: False)

    out = agents.draft_and_check(engine, "chemist")
    assert out["drafted"] is False
    assert out["code"] == "no_llm_client_installed"
    # Says the configuration is fine, so the reader looks at the build and not at the env.
    assert out["configured"] is True
    assert "--build-arg LLM=1" in out["reason"]


def test_building_the_client_failing_is_not_a_crash(engine, monkeypatch) -> None:
    """Anything else going wrong while constructing the client is an answer too, not a 500."""
    monkeypatch.setenv("LOKA_LLM_BASE_URL", "https://api.example.com")
    monkeypatch.setattr(agents, "llm_client_installed", lambda: True)

    def boom():
        raise RuntimeError("bad base_url")

    monkeypatch.setattr(agents, "_default_completer", boom)
    out = agents.draft_and_check(engine, "chemist")
    assert out["code"] == "llm_client_unavailable"
    assert "bad base_url" in out["reason"]


def test_a_model_failure_is_reported_as_one(engine) -> None:
    def boom(system: str, user: str) -> str:
        raise ConnectionError("endpoint unreachable")

    out = agents.draft_and_check(engine, "chemist", complete=boom)
    assert out["drafted"] is False
    assert out["code"] == "model_call_failed"
    assert "ConnectionError" in out["reason"]
