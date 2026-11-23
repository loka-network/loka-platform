"""One organisation, one ontology: departments edit their own sections of it."""

from __future__ import annotations

from pathlib import Path

import pytest
from loka_ontology import (
    OntologyLoadError,
    check_edit,
    load_ontology,
    load_ontology_str,
    role_contract,
    sections,
)
from loka_ontology.verb_syntax import to_verb_syntax

ACME = Path(__file__).resolve().parents[1] / "examples" / "org_acme.yaml"


def _acme_text() -> str:
    return ACME.read_text(encoding="utf-8")


def _edit(text: str, old: str, new: str) -> str:
    assert old in text, old
    return text.replace(old, new, 1)


def test_the_example_organisation_loads_with_its_sections() -> None:
    onto = load_ontology(ACME)
    assert set(onto.departments) == {"sales", "rnd", "marketing"}
    assert onto.departments["sales"].head == "SalesManager"
    assert onto.entities["Contract"].owner == "sales"
    assert "Contract" in sections(onto)["sales"]["entities"]
    assert "Customer" in sections(onto)["org"]["entities"]


def test_owners_survive_a_round_trip_through_the_serializer() -> None:
    onto = load_ontology(ACME)
    again = load_ontology_str(to_verb_syntax(onto))
    assert again.departments == onto.departments
    assert again.entities == onto.entities
    assert again.actions == onto.actions
    assert again.norms == onto.norms


def test_once_departments_are_declared_every_part_must_name_an_owner() -> None:
    text = _edit(_acme_text(), "  Project:\n    owner: rnd\n", "  Project:\n")
    with pytest.raises(OntologyLoadError, match="entity Project"):
        load_ontology_str(text)


def test_an_owner_must_be_a_declared_department() -> None:
    text = _edit(_acme_text(), "  Project:\n    owner: rnd\n", "  Project:\n    owner: finance\n")
    with pytest.raises(OntologyLoadError, match="not a declared department"):
        load_ontology_str(text)


def test_org_is_not_a_department_code() -> None:
    text = _edit(_acme_text(), "departments:\n", "departments:\n  org: {name: x}\n")
    with pytest.raises(OntologyLoadError, match="reserved"):
        load_ontology_str(text)


def test_an_ontology_without_departments_still_loads_without_owners() -> None:
    onto = load_ontology_str(
        "version: v1\nentities:\n  A:\n    has:\n      a_id: {type: string}\n"
    )
    assert onto.departments == {}
    assert onto.entities["A"].owner is None


def test_a_department_head_may_change_their_own_section() -> None:
    old = load_ontology(ACME)
    new = load_ontology_str(_edit(_acme_text(), '"discount_pct <= 15"', '"discount_pct <= 10"'))
    assert check_edit(old, new, "sales") == []


def test_a_department_head_may_add_to_their_own_section() -> None:
    old = load_ontology(ACME)
    text = _edit(
        _acme_text(),
        "  # ── rnd：研发部 ──\n",
        "  Quote:\n    owner: sales\n    has:\n      quote_id: {type: string, required: true}\n\n"
        "  # ── rnd：研发部 ──\n",
    )
    assert check_edit(old, load_ontology_str(text), "sales") == []


def test_a_department_head_may_not_change_another_section() -> None:
    old = load_ontology(ACME)
    new = load_ontology_str(_edit(_acme_text(), '"priority >= 3"', '"priority >= 1"'))
    refusals = check_edit(old, new, "sales")
    assert refusals and "ScheduleRequest" in refusals[0] and "department rnd" in refusals[0]
    assert check_edit(old, new, "rnd") == []


def test_a_department_head_may_not_touch_what_the_organisation_owns() -> None:
    old = load_ontology(ACME)
    new = load_ontology_str(_edit(_acme_text(), "credit_score < 60", "credit_score < 40"))
    refusals = check_edit(old, new, "sales")
    assert any("NoContractWithPoorCredit" in r and "organisation" in r for r in refusals)
    assert check_edit(old, new, "org") == []


def test_changing_who_may_act_is_an_edit_to_that_action() -> None:
    old = load_ontology(ACME)
    new = load_ontology_str(
        _edit(
            _acme_text(),
            "submit_request(subject: SalesRep, object: FeatureRequest)",
            "submit_request(subject: Marketer, object: FeatureRequest)",
        )
    )
    refusals = check_edit(old, new, "marketing")
    assert any("SubmitRequest" in r for r in refusals)


def test_a_department_may_not_give_its_part_away() -> None:
    old = load_ontology(ACME)
    new = load_ontology_str(
        _edit(_acme_text(), "  Contract:\n    owner: sales\n", "  Contract:\n    owner: org\n")
    )
    assert any("would belong to the organisation" in r for r in check_edit(old, new, "sales"))


def test_reformatting_is_not_an_edit() -> None:
    old = load_ontology(ACME)
    new = load_ontology_str(to_verb_syntax(old))
    assert check_edit(old, new, "sales") == []


def test_a_department_may_add_a_red_line_to_another_sections_action_but_not_a_permission() -> None:
    old = load_ontology(ACME)
    forbid = _acme_text() + (
        '\n  - rule:  "Forbidden(submit_request(s, r)) when priority <= 1"\n'
        "    owner: sales\n    name:  NoTrivialRequests\n"
    )
    assert check_edit(old, load_ontology_str(forbid), "sales") == []

    permit = _acme_text() + (
        '\n  - rule:  "May(ship_release(t, p))"\n    owner: sales\n    name:  SalesMayShip\n'
    )
    refusals = check_edit(old, load_ontology_str(permit), "sales")
    assert any("SalesMayShip" in r and "Forbidden or Must" in r for r in refusals)


def test_role_contract_lists_what_a_role_may_and_may_not_do() -> None:
    onto = load_ontology(ACME)
    rep = role_contract(onto, "SalesRep")
    may = {a["action"] for a in rep["may_do"]}
    assert may == {"ConvertLead", "OfferDiscount", "SubmitRequest"}
    assert "SignContract" in {a["action"] for a in rep["may_not_do"]}
    assert rep["department"] == "sales"

    manager = role_contract(onto, "SalesManager")
    assert any(n["name"] == "NoContractWithPoorCredit" for n in manager["norms"])


_SHARED = """
departments:
  sales:
    name: "销售"
    head: Salesperson
    roles:
      Salesperson: "销售"
entities:
  Role:
    owner: org
    has:
      role_id: {type: string}
  Salesperson:
    owner: sales
    is: Role
  Message:
    owner: org
    has:
      message_id: {type: string}
verbs:
  - sig: "draft_message(subject: Role, object: Message)"
    owner: org
    act: communicative
  - sig: "send_message(subject: Role, object: Message)"
    owner: org
    act: communicative
norms:
  - rule: "Forbidden(send_message(s, o))"
    name: AskBeforeSending
    owner: org
    why: "要先问你"
"""


def test_an_action_given_to_every_role_is_allowed_to_each_role() -> None:
    from loka_ontology import check_action

    onto = load_ontology_str(_SHARED)
    assert check_action(onto, "Salesperson", "draft_message", {})["verdict"] == "allowed"


def test_an_action_always_forbidden_is_a_red_line_not_something_the_role_may_do() -> None:
    card = role_contract(load_ontology_str(_SHARED), "Salesperson")
    assert [a["action"] for a in card["may_do"]] == ["DraftMessage"]
    assert [(n["name"], n["action"]) for n in card["red_lines"]] == [
        ("AskBeforeSending", "SendMessage")]


def test_a_rule_says_who_takes_it_shared_or_not_and_whether_it_can_be_handed_over() -> None:
    text = _SHARED.replace('why: "要先问你"', 'why: "不能直接发出去，要先问你（可放权）"')
    [line] = role_contract(load_ontology_str(text), "Salesperson")["red_lines"]
    assert (line["shared"], line["handling"], line["delegable"]) == (True, "ask_first", True)


def test_a_department_description_survives_a_round_trip() -> None:
    text = _SHARED.replace('    head: Salesperson\n',
                           '    head: Salesperson\n    description: "销售岗找客户"\n')
    again = load_ontology_str(to_verb_syntax(load_ontology_str(text)))
    assert role_contract(again, "Salesperson")["description"] == "销售岗找客户"
