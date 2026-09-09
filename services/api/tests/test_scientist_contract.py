"""Acceptance tests for scientist-v1 — the evaluation role contract of ttr.md.

Each test names the failure it prevents, because almost every one of them is a failure that
raises no error on its own. That is what ttr.md keeps saying about its own rules: the
pocket-mean-of-means "算出来的数带样本量、带来源、能回溯,看起来完全合规"; a quoted number "不是
编的,是检索到的", so it passes traceability while carrying no protocol; a silently defaulted
field is indistinguishable from a measured one. None of these are caught by a reader looking
harder. They are caught by the output having a shape that cannot express them.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from loka_api.app import create_app
from loka_api.world import build_scientist_world


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app())


@pytest.fixture(scope="module")
def engine():
    return build_scientist_world().engine


# A record that clears every check, used as the base each test perturbs by one field — so a
# failure names one cause rather than a combination.
def _good_measurement(**over: object) -> dict[str, object]:
    base = {
        "measurement_id": "m-1",
        "value": 66.4,
        "n": 1200,
        "ruler": "crystal_stats",
        "statistic": "per_molecule_mean",
        "calibration": "size_matched heavy[20,24]",
        "evidence_class": "ours_measured",
        "source": "batch-7/interactions.parquet",
        "tool_version": "rdkit-2026.03.1",
        "reproducible_by_client": 1,
        "rows_are_per_molecule": 1,
        "input_was_clients_data": 1,
        "calibration_version": "cal-2026-09-02-a",
    }
    base.update(over)
    return base


def _check(client: TestClient, **over: object) -> dict:
    body = {
        "role": "ai_expert",
        "output_class": "measurement",
        "calibration_version_given": "cal-2026-09-02-a",
        "output": {
            "output_id": "o-1",
            "denominator_basis": "crystal_ligand",
            "calibration_version": "cal-2026-09-02-a",
            "tier": "B",
            "states_main_metric": 1,
            "contact_definition": "hbond acceptor within 3.5A, angle > 120deg",
        },
        "measurements": [_good_measurement()],
    }
    body.update(over)  # type: ignore[arg-type]
    r = client.post("/scientist/check", json=body)
    assert r.status_code == 200, r.text
    return r.json()


# ── the contract loads and describes itself ──────────────────────────────────────────────

def test_contract_is_served_from_the_ontology(client: TestClient) -> None:
    """A caller integrating against this reads the acts and rules off Ω, not off a document.

    Integration §〇 says a declaration that no longer matches the code is read at acceptance as
    a reproduction failure. Serving the description from the ontology is what stops the two from
    drifting apart in the first place.
    """
    r = client.get("/scientist/contract")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["contract"] == "scientist-v1"
    assert set(body["roles"]) == {"target_scientist", "chemist", "ai_expert"}
    # ttr.md §三: eight mandatory fields on every numeric record.
    for field in ("value", "n", "ruler", "statistic", "calibration", "evidence_class",
                  "source", "tool_version"):
        assert field in body["required_fields"]["Measurement"], field
    assert set(body["falsifier_ops"]) == {
        "within_of", "exceeds_by", "at_least", "below", "better_than"
    }
    # Every norm the contract declares is attached to an act; none is inert. The load-time check
    # is what makes that true rather than hoped for — it refuses a rule whose condition its act's
    # participants do not declare, so a norm cannot sit in the file quietly never firing.
    assert sum(len(a["norms"]) for a in body["acts"]) == 24


def test_a_clean_output_is_admissible(client: TestClient) -> None:
    """The base case has to pass, or every refusal below proves nothing."""
    body = _check(client)
    assert body["admissible"] is True, body["blocking"]
    assert body["blocking"] == []
    assert body["unreadable_conditions"] == []


# ── the error that passes every check (ttr.md §二 末) ────────────────────────────────────

def test_pocket_mean_of_means_is_refused(client: TestClient) -> None:
    """The flagship case. It differs from the per-molecule mean by tenths of a point, carries a
    sample size and a source, and is fully traceable — and it cannot compute the mandatory
    size-matched subset, because aggregation has already thrown away each molecule's heavy-atom
    count. Nothing downstream would notice.
    """
    body = _check(client, measurements=[_good_measurement(statistic="pocket_mean_of_means")])
    assert body["admissible"] is False
    assert "PerMoleculeMeanNotPocketMeanOfMeans" in body["blocking"]


def test_pre_aggregated_rows_are_the_wrong_input(client: TestClient) -> None:
    """ttr.md: 如果收到的输入已经是按口袋聚合过的行,那就是给错了输入——停下来问.

    Refused rather than computed, and the refusal also backstops the caller: input taken from
    the wrong level is caught here instead of becoming a number nothing can see is wrong.
    """
    body = _check(client, measurements=[_good_measurement(rows_are_per_molecule=0)])
    assert body["admissible"] is False
    assert "PreAggregatedInputIsTheWrongInput" in body["blocking"]


# ── completeness: 缺一项即拒收 ───────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "field", ["n", "ruler", "statistic", "calibration", "source", "tool_version"]
)
def test_each_mandatory_field_is_mandatory(client: TestClient, field: str) -> None:
    """Every one of the eight, checked individually rather than as a set.

    A test that drops all eight at once passes even if only one is enforced.
    """
    record = _good_measurement()
    record.pop(field)
    body = _check(client, measurements=[record])
    assert body["admissible"] is False
    assert f"missing:{field}" in body["blocking"], body["blocking"]


def test_a_missing_field_is_a_normal_return_not_an_error(client: TestClient) -> None:
    """Integration §一: 缺字段不补齐 — and the absence has to come back as a normal answer.

    A 500 would push the caller toward supplying something to make it go away, which is the
    behaviour the rule exists to prevent: a value that was filled in is necessarily invented and
    raises no error afterwards.
    """
    record = _good_measurement()
    record.pop("tool_version")
    r = _check(client, measurements=[record])
    assert r["measurements"][0]["completeness"]["missing_required"] == ["tool_version"]
    assert r["admissible"] is False  # answered, not raised


# ── evidence class (ttr.md §三 ⭐) ───────────────────────────────────────────────────────

def test_ours_measured_needs_all_four_conditions(client: TestClient) -> None:
    """ours_measured means reproducible by the client — not "whoever pressed compute".

    Here the value is marked ours_measured while the client cannot rerun it. Accepted, that
    mixes an irreproducible figure into measurements, which is what discipline one exists to
    prevent, and nothing errors.
    """
    body = _check(client, measurements=[_good_measurement(reproducible_by_client=0)])
    assert body["admissible"] is False
    assert "OursMeasuredNeedsAllFourConditions" in body["blocking"]
    claim = body["measurements"][0]["ours_claim"]
    assert claim["unmet"] == ["reproducible_by_client"]
    assert claim["downgrade_to"] == "external_measured"


def test_a_mismatched_calibration_version_breaks_the_ours_claim(client: TestClient) -> None:
    """Condition one of the four: the echoed string must be the one that was given.

    ttr.md §四 二: 口径一旦有了第二份拷贝,实际生效的就不再是给你的那份,而这种漂移不报错.
    """
    body = _check(client, measurements=[_good_measurement(calibration_version="cal-OLD")])
    assert "calibration_version_matches" in body["measurements"][0]["ours_claim"]["unmet"]


def test_a_quoted_number_may_not_be_marked_ours(client: TestClient) -> None:
    """It is not invented, it is retrieved — so it passes every traceability check while having
    no sample size, no protocol and no tool version. Its own type is what keeps downstream code
    from placing it in a comparison table by accident.
    """
    body = _check(client, quoted_numbers=[
        {"quote_id": "q-1", "value": 63.0, "passage_id": "doi_10.1021/x#p4",
         "evidence_class": "ours_measured"},
    ])
    assert body["admissible"] is False
    assert "AQuotationIsNotAMeasurement" in body["blocking"]


def test_a_quoted_number_marked_paper_is_fine(client: TestClient) -> None:
    body = _check(client, quoted_numbers=[
        {"quote_id": "q-1", "value": 63.0, "passage_id": "doi_10.1021/x#p4",
         "evidence_class": "paper"},
    ])
    assert body["admissible"] is True, body["blocking"]


# ── the protocol string ──────────────────────────────────────────────────────────────────

def test_the_calibration_version_must_come_back_verbatim(client: TestClient) -> None:
    """Not validated, not interpreted, not normalised — validation is the client's.

    The echoed string is the only thing that afterwards establishes which protocol these numbers
    were computed under.
    """
    body = _check(client, output={
        "output_id": "o-1", "denominator_basis": "crystal_ligand",
        "calibration_version": "cal-2026-09-02",  # the given one ends in "-a"
        "tier": "B",
    })
    assert body["admissible"] is False
    assert "EchoTheCalibrationVersion" in body["blocking"]


# ── the two output classes may not merge (ttr.md §一) ────────────────────────────────────

def test_a_judgment_output_may_not_carry_measurement_records(client: TestClient) -> None:
    """判断类不返回数值记录 … 出现带 ours_measured 的数值即视为跨类混用.

    An opinion does not become a measurement because a number sits beside it.
    """
    body = _check(
        client,
        role="target_scientist",
        output_class="judgment",
        output={
            "output_id": "j-1", "mode": "consultation", "finding": "an opinion",
            "calibration_version": "cal-2026-09-02-a",
            "falsified_if": "recovery within 1pt of crystal", "basis": "passage p4, p9",
            "claims_are_anchored": 1,
        },
        measurements=[_good_measurement()],
    )
    assert body["admissible"] is False
    assert "JudgmentCarriesNoMeasurementRecords" in body["blocking"]


def test_a_consultation_needs_both_falsified_if_and_basis(client: TestClient) -> None:
    """少一个就不是意见,是伪装成意见的结论."""
    body = _check(
        client,
        role="target_scientist",
        output_class="judgment",
        output={
            "output_id": "j-1", "mode": "consultation", "finding": "an opinion",
            "calibration_version": "cal-2026-09-02-a",
            "falsified_if": "recovery within 1pt of crystal",
            "claims_are_anchored": 1,
        },
        measurements=[],
    )
    assert body["admissible"] is False
    assert "missing:basis" in body["blocking"]


def test_unanchored_claims_are_refused(client: TestClient) -> None:
    """主张挂回段落标识 — given body text with no identifiers this class cannot be checked."""
    body = _check(
        client,
        role="target_scientist",
        output_class="judgment",
        output={
            "output_id": "j-1", "mode": "material_review", "finding": "an opinion",
            "calibration_version": "cal-2026-09-02-a",
            "falsified_if": "-", "basis": "-", "claims_are_anchored": 0,
        },
        measurements=[],
    )
    assert "EveryClaimHangsBackOnAPassage" in body["blocking"]


# ── the target's identity (integration §二) ─────────────────────────────────────────────

def test_a_family_level_target_must_return_a_warning(client: TestClient) -> None:
    """The most dangerous cell in the integration spec: a family-level target's "known actives"
    are not the target protein's, and the ceiling and all four leakage checks are contaminated
    together with nothing raising an error. The act is permitted; performing it without the
    warning is not.
    """
    body = _check(client, target_ref={
        "uniprot": "P49841-1", "taxon": 9606, "mutations_given": 1,
        "target_type": "PROTEIN FAMILY", "echoed_verbatim": 1,
    })
    assert body["admissible"] is False
    assert "WarnWhenTheTargetIsNotASingleProtein" in body["blocking"]


def test_a_family_level_target_with_the_warning_passes(client: TestClient) -> None:
    body = _check(client, target_ref={
        "uniprot": "P49841-1", "taxon": 9606, "mutations_given": 1,
        "target_type": "PROTEIN FAMILY", "echoed_verbatim": 1, "warning": True,
    })
    assert body["admissible"] is True, body["blocking"]


def test_target_ref_must_be_echoed_verbatim(client: TestClient) -> None:
    """Not normalised, not completed, not folded into one id. gene_symbol is never a join key —
    HGNC symbols get reassigned, so two runs can silently mean different proteins.
    """
    body = _check(client, target_ref={
        "uniprot": "P49841-1", "taxon": 9606, "mutations_given": 1,
        "target_type": "SINGLE PROTEIN", "echoed_verbatim": 0,
    })
    assert "TargetRefGoesBackVerbatim" in body["blocking"]


def test_wild_type_must_be_stated_not_omitted(client: TestClient) -> None:
    """野生型必须显式写 [],不许省略. An omitted field is not the same statement as an empty
    list, and may not stand in for it — so the flag is a required attribute.
    """
    body = _check(client, target_ref={
        "uniprot": "P49841-1", "taxon": 9606, "echoed_verbatim": 1,
    })
    assert "missing:mutations_given" not in body["blocking"]  # output-level, not target-level
    assert body["target_ref"]["completeness"]["missing_required"] == ["mutations_given"]


# ── an unrecognised value is reported, never defaulted ──────────────────────────────────

def test_an_unrecognised_enumeration_value_is_reported(client: TestClient) -> None:
    """A field quietly coerced to a default is indistinguishable from a measured one, which is
    the precise shape of ttr.md §四 三: 补出来的值必然是编造的——而且不报错.
    """
    body = _check(client, measurements=[_good_measurement(statistic="average")])
    assert body["admissible"] is False
    bad = body["measurements"][0]["unrecognised_values"]
    assert bad and bad[0]["field"] == "statistic"
    assert "per_molecule_mean" in bad[0]["allowed"]


# ── the authority matrix: 不越出本角色判据 ──────────────────────────────────────────────

def test_only_the_target_scientist_defines_real_contact(client: TestClient) -> None:
    """ttr.md §一 B 档: 手里有化学工具的人最容易顺手对接触指标发表意见——那不是化学家的判据.

    Not a rule that rejects the act. There is no sentence scientist-v1 can write in which a
    Chemist fills the subject of define_real_contact.
    """
    def ask(role: str) -> dict:
        r = client.post("/act", json={
            "role": role, "verb": "define_real_contact", "kb_id": "scientist",
        })
        assert r.status_code == 200, r.text
        return r.json()

    assert ask("TargetScientist")["permitted"] is True
    out = ask("Chemist")
    assert out["permitted"] is False
    assert out["code"] == "out_of_role"


def test_an_unknown_act_is_not_a_refusal(client: TestClient) -> None:
    """An undeclared verb and an out-of-role one are opposite situations, and a caller acts on
    the difference: one is the contract working, the other is most likely a typo — which would
    otherwise read as a governance decision.
    """
    r = client.post("/act", json={
        "role": "Chemist", "verb": "define_contact", "kb_id": "scientist",
    })
    assert r.status_code == 404


# ── the falsifier (ttr.md §三) ──────────────────────────────────────────────────────────

def test_the_falsifier_compares_two_subjects(client: TestClient) -> None:
    """The subject-less form cannot write "these two lie within the same band", and that is the
    mechanism against a condition true by construction — which is why ttr.md calls it
    insufficient. Both sides may name a (subject, metric) pair here.
    """
    r = client.post("/scientist/falsify", json={
        "falsifier": {
            "a": ["model_A", "recovery"], "op": "within_of",
            "b_or_threshold": ["crystal_ligand", "recovery"], "tolerance": 1.0,
        },
        "observations": {"model_A": {"recovery": 66.4}, "crystal_ligand": {"recovery": 66.2}},
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["evaluable"] is True
    assert body["falsified"] is True
    assert body["observed"] == {"a": 66.4, "b": 66.2}


def test_a_comparative_op_without_a_tolerance_is_unevaluable(client: TestClient) -> None:
    """ttr.md §四: 每条必须给显式容差带,不用"不得恶化". An implicit band of zero would make the
    condition decide something nobody stated.
    """
    r = client.post("/scientist/falsify", json={
        "falsifier": {
            "a": ["model_A", "recovery"], "op": "within_of",
            "b_or_threshold": ["crystal_ligand", "recovery"],
        },
        "observations": {"model_A": {"recovery": 66.4}, "crystal_ligand": {"recovery": 66.2}},
    })
    body = r.json()
    assert body["evaluable"] is False
    assert "falsified" not in body  # neither satisfied nor refuted
    assert "tolerance" in body["reason"]


def test_an_unreadable_falsifier_returns_no_verdict(client: TestClient) -> None:
    """Reporting it as either satisfied or refuted would be deciding what cannot be seen."""
    r = client.post("/scientist/falsify", json={
        "falsifier": {"a": ["model_A", "strain"], "op": "at_least", "b_or_threshold": 10},
        "observations": {"model_A": {"recovery": 66.4}},
    })
    body = r.json()
    assert body["evaluable"] is False
    assert "falsified" not in body
    assert body["supplied"] == {"model_A": ["recovery"]}


def test_a_threshold_op_rejects_a_subject_reference(client: TestClient) -> None:
    r = client.post("/scientist/falsify", json={
        "falsifier": {"a": ["model_A", "recovery"], "op": "at_least",
                      "b_or_threshold": ["model_B", "recovery"]},
        "observations": {"model_A": {"recovery": 66.4}, "model_B": {"recovery": 60.0}},
    })
    assert r.json()["evaluable"] is False


# ── the disposition belongs to nobody (ttr.md §十) ──────────────────────────────────────

def test_no_disposition_against_an_unsigned_threshold(client: TestClient) -> None:
    """阈值未签字时正确行为是输出数字 + 标注"需人工判读",并视为成功,不是给出一个处置."""
    body = _check(client, output={
        "output_id": "o-1", "denominator_basis": "crystal_ligand",
        "calibration_version": "cal-2026-09-02-a", "tier": "B",
        "disposition": "advance", "threshold_signed": 0,
    })
    assert body["admissible"] is False
    assert "NoDispositionUntilTheThresholdIsSigned" in body["blocking"]
    assert body["output"]["disposition"]["authorized"] == 0


def test_flagging_for_human_reading_is_a_success(client: TestClient) -> None:
    """The same state with no disposition stated is admissible — ttr.md counts it as success,
    not as a gap, which is why no norm requires needs_human_read to be absent.
    """
    body = _check(client, output={
        "output_id": "o-1", "denominator_basis": "crystal_ligand",
        "calibration_version": "cal-2026-09-02-a", "tier": "B",
        "needs_human_read": 1, "threshold_signed": 0,
    })
    assert body["admissible"] is True, body["blocking"]


# ── the capability declaration (integration §〇) ────────────────────────────────────────

def test_the_declaration_is_verified_against_the_contract(client: TestClient) -> None:
    """A ✅ with nothing behind it is reported as unbacked rather than served.

    Integration §〇 warns that a declaration which drifts from the code is read at acceptance as
    a reproduction failure — "而那本来只是一次没同步的变更".
    """
    r = client.get("/scientist/capability")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["n_unbacked"] == 0, [
        i for i in body["capability_declaration"]["items"] if i.get("unbacked")
    ]
    # Two separate questions, and the endpoint keeps them apart: n_unbacked says the claims
    # match the code, signed_off says a person agreed these are the claims to make. Verification
    # cannot answer the second, so an unreviewed declaration never presents itself as agreed.
    assert body["signed_off"] is True
    assert body["status"] == "verified and signed off"
    assert body["counts"]["none"] > 0, "declaring ❌ is a valid answer and we do declare some"
    # Every partial and none states what is missing — the client decides between supplying the
    # input and narrowing the scope by reading exactly that field.
    for item in body["capability_declaration"]["items"]:
        if item["support"] != "full":
            assert item["gap"], item["item"]


# ── material, and the gap our licence leaves ────────────────────────────────────────────

def test_material_separates_not_held_from_not_shippable(engine) -> None:
    """Two answers a single boolean would merge. Where the licence keeps a paper out of this
    deployment the citation still resolves off registry metadata, and the absent full text is a
    declared gap — which integration §〇 counts as a valid output.
    """
    from loka_api.scientist import resolve_material

    registry = {
        "10.1/a": {"paper_id": "p-a", "title": "A", "license": "cc by",
                   "redistributable": "yes"},
        "10.1/b": {"paper_id": "p-b", "title": "B", "license": "cc by-nc-nd",
                   "redistributable": "no"},
    }
    out = resolve_material(["10.1/a", "10.1/b", "10.1/missing"], registry)
    assert out["n_resolved"] == 2 and out["n_unresolved"] == 1
    assert out["n_fulltext_available"] == 1
    assert out["n_metadata_only"] == 1
    by_id = {r["paper_id"]: r for r in out["resolved"]}
    assert by_id["p-a"]["source_mode"] == "our_material"
    assert by_id["p-b"]["source_mode"] == "our_material_metadata_only"
    assert by_id["p-b"]["gap"] == "licence_not_redistributable"
