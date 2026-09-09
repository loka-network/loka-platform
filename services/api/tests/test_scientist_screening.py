"""Acceptance tests for narrowing a candidate set — the ✅ half of ttr.md §十.

    收敛候选集(如把一批分子按门收到 top-N)  ✅ 是
    收敛到结论(判处置 / 算可行集)          ❌ 不是

What keeps the two apart is not the size of the answer but where the cut came from, so most of
these tests are about the threshold's provenance rather than about the arithmetic.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from loka_api.app import create_app


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app())


def _gate(**over: object) -> dict[str, object]:
    base = {
        "gate_id": "sa",
        "metric": "sa_score",
        "op": "at_most",
        "threshold": 4.5,
        "threshold_source": "frozen protocol §3, synthesizability screen",
        "from_frozen_protocol": True,
    }
    base.update(over)
    return base


MOLECULES = [
    {"molecule_id": "m-1", "sa_score": 3.1, "heavy_atoms": 22},   # 过门,在尺寸区间
    {"molecule_id": "m-2", "sa_score": 4.9, "heavy_atoms": 21},   # 卡在门上
    {"molecule_id": "m-3", "sa_score": 2.0, "heavy_atoms": 31},   # 过门,超出尺寸区间
    {"molecule_id": "m-4", "heavy_atoms": 23},                    # 没带 sa_score
]


def _screen(client: TestClient, **over: object) -> dict:
    body = {"molecules": MOLECULES, "gates": [_gate()]}
    body.update(over)  # type: ignore[arg-type]
    r = client.post("/scientist/screen", json=body)
    assert r.status_code == 200, r.text
    return r.json()


# ── the threshold's provenance ──────────────────────────────────────────────────────────

def test_a_gate_we_chose_does_not_run(client: TestClient) -> None:
    """ttr.md §十 puts fixing the frozen protocol outside every role and calls it the whole
    entrance to picking a protocol after the fact. A cut we supplied would decide which
    molecules survive, quietly and every time, and would raise nothing.
    """
    body = _screen(client, gates=[_gate(from_frozen_protocol=False)])
    assert body["screened"] is False
    problems = body["gates"][0]["problems"]
    assert any(p["code"] == "threshold_not_frozen" for p in problems)
    assert any(p.get("norm") == "TheThresholdIsNotOursToChoose" for p in problems)


def test_a_gate_with_no_threshold_is_refused_not_guessed(client: TestClient) -> None:
    body = _screen(client, gates=[_gate(threshold=None)])
    assert body["screened"] is False
    assert any(p["code"] == "no_threshold" for p in body["gates"][0]["problems"])


def test_claiming_the_protocol_without_saying_where_is_refused(client: TestClient) -> None:
    """"From the frozen protocol" with no location is not checkable, and the point of the field
    is that the client can check it against their own document."""
    body = _screen(client, gates=[_gate(threshold_source="")])
    assert body["screened"] is False
    assert any(p["code"] == "no_threshold_source" for p in body["gates"][0]["problems"])


def test_one_bad_gate_refuses_the_whole_screen(client: TestClient) -> None:
    """Running the valid gates and skipping the rest would produce something that looks like a
    screened set and is not — narrowed on a rule nobody stated.
    """
    body = _screen(client, gates=[_gate(), _gate(gate_id="ring", from_frozen_protocol=False)])
    assert body["screened"] is False
    assert body["molecules"] == []  # nothing is reported as kept or excluded


def test_no_gates_is_not_an_empty_screen(client: TestClient) -> None:
    body = _screen(client, gates=[])
    assert body["screened"] is False
    assert body["reason"] == "no gates were supplied"


# ── what comes back ─────────────────────────────────────────────────────────────────────

def test_every_molecule_is_accounted_for(client: TestClient) -> None:
    """不达标的分子只标注、不删除 —— their own workflow document's rule, for their own reason:
    你能看到被筛掉的是什么、为什么,而不是拿到一份已经被悄悄裁剪过的名单.
    """
    body = _screen(client)
    assert body["screened"] is True
    assert len(body["molecules"]) == len(MOLECULES)
    arm = body["arm"]
    assert arm["n_in"] == 4
    assert arm["n_kept"] + arm["n_excluded"] + arm["n_undecided"] == 4


def test_an_exclusion_names_the_gate_and_both_numbers(client: TestClient) -> None:
    """A count says how many were removed; only the cut says whether removing them was right.

    This is what a score cannot give: 4.9 is not checkable, "sa_score=4.9 at_most 4.5" is.
    """
    body = _screen(client)
    m2 = next(m for m in body["molecules"] if m["molecule_id"] == "m-2")
    assert m2["verdict"] == "excluded"
    assert m2["blocked_by"][0]["gate_id"] == "sa"
    assert m2["blocked_by"][0]["detail"] == "sa_score=4.9 at_most 4.5"


def test_a_missing_metric_is_undecided_not_kept(client: TestClient) -> None:
    """m-4 carries no sa_score. Counting it as passed would be this code deciding on a number it
    was never given — and it would raise nothing.
    """
    body = _screen(client)
    m4 = next(m for m in body["molecules"] if m["molecule_id"] == "m-4")
    assert m4["verdict"] == "undecided"
    assert m4["molecule_id"] not in body["arm"]["kept"]
    assert m4["molecule_id"] not in body["arm"]["excluded"]
    assert m4["molecule_id"] in body["arm"]["undecided"]


def test_the_size_matched_subset_is_computed_here(client: TestClient) -> None:
    """The one interval ttr.md fixes itself — heavy ∈ [20, 24], from the crystal ligands' median
    of 22 ± 2 — and the one capability the per-molecule level adds over checking. m-1 is in it,
    m-3 at 31 heavy atoms is not.
    """
    body = _screen(client)
    subset = body["arm"]["size_matched_subset"]
    assert subset["interval"] == [20, 24]
    assert subset["molecule_ids"] == ["m-1"]
    assert subset["n"] == 1
    m3 = next(m for m in body["molecules"] if m["molecule_id"] == "m-3")
    assert m3["verdict"] == "kept"          # it cleared the gate
    assert m3["size_matched"]["in_subset"] is False   # and is still outside the subset


def test_the_arm_says_it_is_not_a_recommendation(client: TestClient) -> None:
    """收敛候选集 is a role's work; 收敛到结论 is nobody's. The difference has to survive into
    the output, or a reader takes "kept" for "recommended".
    """
    body = _screen(client)
    assert body["arm"]["changed_main_result"] == 0
    assert body["arm"]["exclusions_named"] == 1
    note = body["note"].lower()
    for word in ("not a disposition", "not a ranking"):
        assert word in note


def test_an_unknown_operator_is_reported(client: TestClient) -> None:
    body = _screen(client, gates=[_gate(op="less_than_maybe")])
    assert body["screened"] is False
    problem = next(p for p in body["gates"][0]["problems"] if p["code"] == "unknown_op")
    assert "at_most" in problem["allowed"]


# ── the ontology carries these rules, not this module ───────────────────────────────────

def test_the_screening_norms_are_declared_in_the_contract(client: TestClient) -> None:
    """The refusal above cites TheThresholdIsNotOursToChoose, and the contract must actually
    declare it — otherwise the endpoint is quoting a rule that exists only in its own code.
    """
    body = client.get("/scientist/contract").json()
    declared = {n["name"] for a in body["acts"] for n in a["norms"]}
    for name in (
        "TheThresholdIsNotOursToChoose",
        "ExcludedMoleculesAreNamedNotDropped",
        "TheScreenIsAParallelArm",
    ):
        assert name in declared, name


def test_only_the_chemist_screens(client: TestClient) -> None:
    """ttr.md §六 makes the synthesizability screen the chemist's and calls it a parallel arm."""
    def ask(role: str) -> dict:
        r = client.post("/act", json={
            "role": role, "verb": "screen_molecule", "kb_id": "scientist",
        })
        assert r.status_code == 200, r.text
        return r.json()

    assert ask("Chemist")["permitted"] is True
    assert ask("AIExpert")["permitted"] is False
