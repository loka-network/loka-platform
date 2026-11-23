"""The whole flow: generate -> department heads fill in their sections -> publish -> agents read."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from loka_org.app import create_app
from loka_org.store import MemoryStore

ACME = Path(__file__).resolve().parents[2] / "ontology" / "examples" / "org_acme.yaml"

DEPARTMENTS = [
    {"code": "sales", "name": "销售部",
     "roles": [{"code": "SalesManager", "name": "销售经理", "head": True},
               {"code": "SalesRep", "name": "销售代表"}]},
    {"code": "rnd", "name": "研发部",
     "roles": [{"code": "TechLead", "name": "技术负责人", "head": True},
               {"code": "Engineer", "name": "工程师"}]},
]


def _client(complete: Any = None) -> TestClient:
    return TestClient(create_app(MemoryStore(), (complete, "test-model" if complete else None)))


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _org(client: TestClient) -> tuple[str, str]:
    r = client.post("/v1/orgs", json={"name": "Acme", "org_id": "acme"})
    assert r.status_code == 201, r.text
    return r.json()["org_id"], r.json()["admin_token"]


def _member(client: TestClient, org: str, admin: str, dept: str) -> str:
    r = client.post(f"/v1/orgs/{org}/members", json={"department": dept, "label": dept + "-head"},
                    headers=_auth(admin))
    assert r.status_code == 201, r.text
    return str(r.json()["token"])


def _generated(client: TestClient) -> tuple[str, str, dict[str, Any]]:
    org, admin = _org(client)
    r = client.post(f"/v1/orgs/{org}/ontology/generate", json={"departments": DEPARTMENTS},
                    headers=_auth(admin))
    assert r.status_code == 201, r.text
    return org, admin, r.json()


def test_generate_builds_departments_roles_and_owners() -> None:
    client = _client()
    _, _, draft = _generated(client)
    assert draft["state"] == "draft" and draft["revision"] == 1
    assert draft["departments"]["sales"]["head"] == "SalesManager"
    assert draft["departments"]["rnd"]["roles"] == {"TechLead": "技术负责人", "Engineer": "工程师"}
    assert "SalesRep" in draft["sections"]["sales"]["entities"]
    assert "Employee" in draft["sections"]["org"]["entities"]


def test_generate_from_one_sentence_goes_through_the_model() -> None:
    seen: dict[str, str] = {}

    def complete(system: str, user: str) -> str:
        seen["user"] = user
        return "```json\n" + json.dumps({"departments": DEPARTMENTS}, ensure_ascii=False) + "\n```"

    client = _client(complete)
    org, admin = _org(client)
    r = client.post(f"/v1/orgs/{org}/ontology/generate",
                    json={"description": "我们公司有销售部和研发部"}, headers=_auth(admin))
    assert r.status_code == 201, r.text
    assert seen["user"] == "我们公司有销售部和研发部"
    assert r.json()["provenance"]["departments_from"] == "model"
    assert set(r.json()["departments"]) == {"sales", "rnd"}


def test_without_a_model_a_sentence_is_refused_not_guessed() -> None:
    client = _client()
    org, admin = _org(client)
    r = client.post(f"/v1/orgs/{org}/ontology/generate",
                    json={"description": "我们公司有销售部"}, headers=_auth(admin))
    assert r.status_code == 503
    assert "departments" in r.json()["detail"]


def test_a_model_answer_that_breaks_the_rules_is_refused() -> None:
    client = _client(lambda s, u: '{"departments": [{"code": "Sales Dept", "roles": []}]}')
    org, admin = _org(client)
    r = client.post(f"/v1/orgs/{org}/ontology/generate", json={"description": "x"},
                    headers=_auth(admin))
    assert r.status_code == 502


def test_tables_add_types_owned_by_the_organisation() -> None:
    client = _client()
    org, admin = _org(client)
    tables = {
        "Customer": [{"customer_id": "c1", "industry": "retail"},
                     {"customer_id": "c2", "industry": "bank"}],
        "Contract": [{"contract_id": "k1", "customer_id": "c1", "amount": 10.5},
                     {"contract_id": "k2", "customer_id": "c2", "amount": 3.0}],
    }
    r = client.post(f"/v1/orgs/{org}/ontology/generate",
                    json={"departments": DEPARTMENTS, "tables": tables}, headers=_auth(admin))
    assert r.status_code == 201, r.text
    assert {"Customer", "Contract"} <= set(r.json()["sections"]["org"]["entities"])


def test_one_draft_per_organisation_unless_replaced() -> None:
    client = _client()
    org, admin, _ = _generated(client)
    body = {"departments": DEPARTMENTS}
    assert client.post(f"/v1/orgs/{org}/ontology/generate", json=body,
                       headers=_auth(admin)).status_code == 409
    assert client.post(f"/v1/orgs/{org}/ontology/generate", json={**body, "replace": True},
                       headers=_auth(admin)).status_code == 201


def _load_acme(client: TestClient) -> tuple[str, str, dict[str, Any]]:
    """An organisation whose draft is the Acme example, put there by the administrator."""
    org, admin = _org(client)
    depts = [
        {"code": "sales", "name": "销售部", "roles": [{"code": "SalesManager", "head": True}]},
        {"code": "rnd", "name": "研发部", "roles": [{"code": "TechLead", "head": True}]},
        {"code": "marketing", "name": "市场部",
         "roles": [{"code": "MarketingManager", "head": True}]},
    ]
    r = client.post(f"/v1/orgs/{org}/ontology/generate", json={"departments": depts},
                    headers=_auth(admin))
    assert r.status_code == 201, r.text
    r = client.put(f"/v1/orgs/{org}/ontology/draft",
                   json={"ontology_yaml": ACME.read_text(encoding="utf-8"), "base_revision": 1},
                   headers=_auth(admin))
    assert r.status_code == 200, r.text
    return org, admin, r.json()


def test_a_department_head_edits_their_own_section() -> None:
    client = _client()
    org, admin, draft = _load_acme(client)
    sales = _member(client, org, admin, "sales")
    yaml = draft["ontology_yaml"].replace('"discount_pct <= 15"', '"discount_pct <= 10"')
    r = client.put(f"/v1/orgs/{org}/ontology/draft",
                   json={"ontology_yaml": yaml, "base_revision": draft["revision"]},
                   headers=_auth(sales))
    assert r.status_code == 200, r.text
    assert r.json()["changes"] == [{"kind": "action", "name": "OfferDiscount",
                                    "change": "modified", "owner_before": "sales",
                                    "owner_after": "sales"}]
    assert "sales-head (sales): modified action OfferDiscount" in r.json()["history"][-1]


def test_a_department_head_is_refused_another_section_with_reasons() -> None:
    client = _client()
    org, admin, draft = _load_acme(client)
    sales = _member(client, org, admin, "sales")
    yaml = draft["ontology_yaml"].replace('"priority >= 3"', '"priority >= 1"')
    r = client.put(f"/v1/orgs/{org}/ontology/draft",
                   json={"ontology_yaml": yaml, "base_revision": draft["revision"]},
                   headers=_auth(sales))
    assert r.status_code == 403
    assert any("ScheduleRequest" in x for x in r.json()["detail"]["refusals"])


def test_a_stale_edit_is_refused_rather_than_overwriting_someone_else() -> None:
    client = _client()
    org, admin, draft = _load_acme(client)
    sales = _member(client, org, admin, "sales")
    rnd = _member(client, org, admin, "rnd")
    base = draft["revision"]
    yaml_sales = draft["ontology_yaml"].replace('"discount_pct <= 15"', '"discount_pct <= 10"')
    yaml_rnd = draft["ontology_yaml"].replace('"priority >= 3"', '"priority >= 4"')
    assert client.put(f"/v1/orgs/{org}/ontology/draft",
                      json={"ontology_yaml": yaml_sales, "base_revision": base},
                      headers=_auth(sales)).status_code == 200
    r = client.put(f"/v1/orgs/{org}/ontology/draft",
                   json={"ontology_yaml": yaml_rnd, "base_revision": base}, headers=_auth(rnd))
    assert r.status_code == 409


def test_only_the_administrator_publishes_and_a_version_is_frozen() -> None:
    client = _client()
    org, admin, draft = _load_acme(client)
    sales = _member(client, org, admin, "sales")
    assert client.post(f"/v1/orgs/{org}/ontology/publish", json={"version": "v1"},
                       headers=_auth(sales)).status_code == 403
    r = client.post(f"/v1/orgs/{org}/ontology/publish", json={"version": "v1"},
                    headers=_auth(admin))
    assert r.status_code == 200, r.text
    assert r.json()["state"] == "published"
    assert "\nversion: v1\n" in r.json()["ontology_yaml"]

    # the draft is gone; editing now needs a new version
    assert client.get(f"/v1/orgs/{org}/ontology/draft", headers=_auth(sales)).status_code == 404
    current = client.get(f"/v1/orgs/{org}/ontology", headers=_auth(sales)).json()
    assert current["version"] == "v1"

    nxt = client.post(f"/v1/orgs/{org}/ontology/draft", headers=_auth(admin))
    assert nxt.status_code == 201
    assert client.post(f"/v1/orgs/{org}/ontology/publish", json={"version": "v1"},
                       headers=_auth(admin)).status_code == 409
    assert client.post(f"/v1/orgs/{org}/ontology/publish", json={"version": "v2"},
                       headers=_auth(admin)).status_code == 200
    versions = client.get(f"/v1/orgs/{org}/ontology/versions", headers=_auth(admin)).json()
    assert [v["version"] for v in versions["versions"]] == ["v1", "v2"]


def test_an_agent_reads_a_role_contract_only_from_a_published_version() -> None:
    client = _client()
    org, admin, _ = _load_acme(client)
    url = f"/v1/orgs/{org}/ontology/roles/SalesRep"
    assert client.get(url, headers=_auth(admin)).status_code == 404  # draft only so far
    client.post(f"/v1/orgs/{org}/ontology/publish", json={"version": "v1"}, headers=_auth(admin))
    r = client.get(url, headers=_auth(admin))
    assert r.status_code == 200
    assert {a["action"] for a in r.json()["may_do"]} == {"ConvertLead", "OfferDiscount",
                                                         "SubmitRequest"}
    assert r.json()["version"] == "v1"


def test_tokens_are_scoped_to_their_organisation() -> None:
    client = _client()
    _, admin = _org(client)
    client.post("/v1/orgs", json={"name": "Other", "org_id": "other"})
    assert client.get("/v1/orgs/other/me", headers=_auth(admin)).status_code == 401
    assert client.get("/v1/orgs/acme/me").status_code == 401
    assert client.get("/v1/orgs/acme/me", headers=_auth(admin)).json()["department"] == "org"


def test_a_member_must_belong_to_a_declared_department() -> None:
    client = _client()
    org, admin, _ = _generated(client)
    r = client.post(f"/v1/orgs/{org}/members", json={"department": "finance"},
                    headers=_auth(admin))
    assert r.status_code == 400


@pytest.mark.parametrize("bad", ["v 1", "../v1"])
def test_version_names_are_checked(bad: str) -> None:
    client = _client()
    org, admin, _ = _generated(client)
    assert client.post(f"/v1/orgs/{org}/ontology/publish", json={"version": bad},
                       headers=_auth(admin)).status_code == 400


def _published_acme(client: TestClient) -> tuple[str, str]:
    org, admin, _ = _load_acme(client)
    client.post(f"/v1/orgs/{org}/ontology/publish", json={"version": "v1"}, headers=_auth(admin))
    return org, admin


def _check(client: TestClient, org: str, token: str, **body: Any) -> dict[str, Any]:
    r = client.post(f"/v1/orgs/{org}/ontology/check", json=body, headers=_auth(token))
    assert r.status_code == 200, r.text
    return r.json()


def test_a_discount_within_the_limit_is_allowed() -> None:
    client = _client()
    org, admin = _published_acme(client)
    out = _check(client, org, admin, role="SalesRep", action="offer_discount",
                 values={"discount_pct": 10})
    assert out["verdict"] == "allowed" and out["version"] == "v1"


def test_a_discount_over_the_limit_is_refused_and_points_to_the_manager() -> None:
    client = _client()
    org, admin = _published_acme(client)
    out = _check(client, org, admin, role="SalesRep", action="OfferDiscount",
                 values={"discount_pct": 20})
    assert out["verdict"] == "refused"
    assert out["reasons"][0]["kind"] == "guard"
    assert [(a["action"], a["may_be_done_by"]) for a in out["alternatives"]] == [
        ("ApproveDiscount", ["SalesManager"])
    ]


def test_another_roles_action_is_refused_with_who_may_do_it() -> None:
    client = _client()
    org, admin = _published_acme(client)
    out = _check(client, org, admin, role="SalesRep", action="sign_contract",
                 values={"credit_score": 80})
    assert out["verdict"] == "refused"
    assert out["reasons"][0] == {**out["reasons"][0], "kind": "not_your_action",
                                 "may_be_done_by": ["SalesManager"]}


def test_a_red_line_refuses_with_its_reason() -> None:
    client = _client()
    org, admin = _published_acme(client)
    out = _check(client, org, admin, role="SalesManager", action="sign_contract",
                 values={"credit_score": 40})
    assert out["verdict"] == "refused"
    assert out["reasons"][0]["name"] == "NoContractWithPoorCredit"
    assert "60" in out["reasons"][0]["why"]


def test_an_unread_value_makes_it_incomplete_not_allowed() -> None:
    client = _client()
    org, admin = _published_acme(client)
    out = _check(client, org, admin, role="SalesManager", action="sign_contract")
    assert out["verdict"] == "incomplete" and out["needs"] == ["credit_score"]
    assert out["allowed"] is False


def test_check_reads_only_published_versions() -> None:
    client = _client()
    org, admin, _ = _load_acme(client)
    r = client.post(f"/v1/orgs/{org}/ontology/check",
                    json={"role": "SalesRep", "action": "offer_discount"}, headers=_auth(admin))
    assert r.status_code == 404
    client.post(f"/v1/orgs/{org}/ontology/publish", json={"version": "v1"}, headers=_auth(admin))
    r = client.post(f"/v1/orgs/{org}/ontology/check",
                    json={"role": "SalesRep", "action": "fly_to_moon"}, headers=_auth(admin))
    assert r.status_code == 404


def test_an_agent_token_reads_and_checks_but_sees_no_draft() -> None:
    client = _client()
    org, admin = _published_acme(client)
    agent = client.post(f"/v1/orgs/{org}/members", json={"department": "agent"},
                        headers=_auth(admin)).json()["token"]
    assert _check(client, org, agent, role="SalesRep", action="offer_discount",
                  values={"discount_pct": 10})["verdict"] == "allowed"
    assert client.get(f"/v1/orgs/{org}/ontology/roles/SalesRep",
                      headers=_auth(agent)).status_code == 200
    client.post(f"/v1/orgs/{org}/ontology/draft", headers=_auth(admin))
    draft = client.get(f"/v1/orgs/{org}/ontology/draft", headers=_auth(admin)).json()
    assert client.get(f"/v1/orgs/{org}/ontology/draft", headers=_auth(agent)).status_code == 403
    r = client.put(f"/v1/orgs/{org}/ontology/draft", headers=_auth(agent),
                   json={"ontology_yaml": draft["ontology_yaml"],
                         "base_revision": draft["revision"]})
    assert r.status_code == 403
    assert client.post(f"/v1/orgs/{org}/ontology/publish", json={"version": "v2"},
                       headers=_auth(agent)).status_code == 403


def test_agent_is_not_a_department_code() -> None:
    client = _client()
    _, admin = _org(client)
    r = client.post("/v1/orgs/acme/ontology/generate", headers=_auth(admin), json={
        "departments": [{"code": "agent", "roles": [{"code": "Bot"}]}]})
    assert r.status_code == 400


def test_publish_numbers_versions_when_none_is_given() -> None:
    client = _client()
    org, admin, _ = _generated(client)
    r = client.post(f"/v1/orgs/{org}/ontology/publish", json={}, headers=_auth(admin))
    assert r.json()["version"] == "v1"
    client.post(f"/v1/orgs/{org}/ontology/draft", headers=_auth(admin))
    r = client.post(f"/v1/orgs/{org}/ontology/publish", json={}, headers=_auth(admin))
    assert r.json()["version"] == "v2"


def test_a_department_has_one_head_until_the_administrator_replaces_them() -> None:
    client = _client()
    org, admin, _ = _generated(client)
    first = client.post(f"/v1/orgs/{org}/members", json={"department": "sales", "label": "张三"},
                        headers=_auth(admin)).json()["token"]
    r = client.post(f"/v1/orgs/{org}/members", json={"department": "sales", "label": "李四"},
                    headers=_auth(admin))
    assert r.status_code == 409 and "张三" in r.json()["detail"]
    draft = client.get(f"/v1/orgs/{org}/ontology/draft", headers=_auth(admin)).json()
    assert draft["departments"]["sales"]["head_person"] == "张三"
    r = client.post(f"/v1/orgs/{org}/members",
                    json={"department": "sales", "label": "李四", "replace": True},
                    headers=_auth(admin))
    assert r.status_code == 201 and r.json()["revoked"] == 1
    assert client.get(f"/v1/orgs/{org}/me", headers=_auth(first)).status_code == 401


# ── a department's permissions from a sentence ─────────────────────────────────────────────

ROLES_ORG = {"departments": [
    {"code": "sales", "name": "销售", "roles": [{"code": "Sales", "name": "销售", "head": True}]},
    {"code": "recruiting", "name": "招聘",
     "roles": [{"code": "Recruiter", "name": "招聘", "head": True}]},
]}

SALES_ANSWER = {
    "objects": [{"name": "Quote", "attributes": [
        {"name": "quote_id", "type": "string", "doc": "报价单号"},
        {"name": "discount_pct", "type": "double", "doc": "折扣"},
        {"name": "credit_score", "type": "integer", "doc": "客户信用分"}]}],
    "actions": [{"name": "offer_quote", "role": "Sales", "object": "Quote",
                 "act": "communicative", "condition": "discount_pct <= 15",
                 "effect": "向客户发出报价"}],
    "rules": [{"name": "NoQuoteForPoorCredit", "action": "offer_quote", "kind": "forbidden",
               "when": "credit_score < 60", "why": "信用分低于 60 的客户不报价"}],
}


def _roles_org(answers: list[Any]) -> tuple[TestClient, str, str, list[str]]:
    seen: list[str] = []

    def complete(system: str, user: str) -> str:
        seen.append(user)
        a = answers.pop(0)
        return a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)

    client = _client(complete)
    org, admin = _org(client)
    client.post(f"/v1/orgs/{org}/ontology/generate", json=ROLES_ORG, headers=_auth(admin))
    return client, org, admin, seen


def test_a_head_proposes_confirms_and_the_administrator_publishes() -> None:
    client, org, admin, seen = _roles_org([SALES_ANSWER])
    head = _member(client, org, admin, "sales")
    r = client.post(f"/v1/orgs/{org}/ontology/sections/Sales/propose", headers=_auth(head),
                    json={"description": "销售可以报价，折扣不超过 15%，信用差的客户不报价",
                          "documents": [{"name": "岗位说明.txt", "text": "负责报价"}]})
    assert r.status_code == 200, r.text
    p = r.json()
    assert p["department"] == "sales" and "负责报价" in seen[0]
    assert {c["name"] for c in p["changes"]} == {"Quote", "OfferQuote", "NoQuoteForPoorCredit"}
    # nothing saved until confirmed
    draft = client.get(f"/v1/orgs/{org}/ontology/draft", headers=_auth(head)).json()
    assert draft["revision"] == p["base_revision"] and "Quote" not in draft["ontology_yaml"]
    r = client.put(f"/v1/orgs/{org}/ontology/draft", headers=_auth(head),
                   json={"ontology_yaml": p["proposal_yaml"], "base_revision": p["base_revision"]})
    assert r.status_code == 200, r.text
    assert client.post(f"/v1/orgs/{org}/ontology/publish", json={},
                       headers=_auth(admin)).json()["version"] == "v1"
    out = _check(client, org, admin, role="Sales", action="offer_quote",
                 values={"discount_pct": 10, "credit_score": 40})
    assert out["verdict"] == "refused" and out["reasons"][0]["name"] == "NoQuoteForPoorCredit"


def test_a_rejected_answer_is_sent_back_with_the_error() -> None:
    bad = {**SALES_ANSWER, "actions": [{**SALES_ANSWER["actions"][0],
                                        "condition": "discount_pct <= 15 and amount > 0"}]}
    client, org, admin, seen = _roles_org(["not json at all", bad, SALES_ANSWER])
    r = client.post(f"/v1/orgs/{org}/ontology/sections/sales/propose", headers=_auth(admin),
                    json={"description": "销售报价"})
    assert r.status_code == 200 and r.json()["attempts"] == 3
    assert "one numeric comparison" in seen[2]


def test_a_head_may_not_propose_for_another_department() -> None:
    client, org, admin, _ = _roles_org([SALES_ANSWER])
    head = _member(client, org, admin, "recruiting")
    r = client.post(f"/v1/orgs/{org}/ontology/sections/sales/propose", headers=_auth(head),
                    json={"description": "x"})
    assert r.status_code == 403


def test_the_model_may_not_write_another_departments_role() -> None:
    wrong = {**SALES_ANSWER, "actions": [{**SALES_ANSWER["actions"][0], "role": "Recruiter"}],
             "rules": []}
    client, org, admin, _ = _roles_org([wrong, wrong, wrong])
    r = client.post(f"/v1/orgs/{org}/ontology/sections/sales/propose", headers=_auth(admin),
                    json={"description": "x"})
    assert r.status_code == 502 and "not one of" in r.json()["detail"]


def test_proposing_after_publication_starts_the_next_draft() -> None:
    client, org, admin, _ = _roles_org([SALES_ANSWER])
    client.post(f"/v1/orgs/{org}/ontology/publish", json={}, headers=_auth(admin))
    r = client.post(f"/v1/orgs/{org}/ontology/sections/sales/propose", headers=_auth(admin),
                    json={"description": "销售报价"})
    assert r.status_code == 200, r.text
    assert client.get(f"/v1/orgs/{org}/ontology/draft", headers=_auth(admin)).status_code == 200


def test_replace_rewrites_the_section_and_keeps_its_roles() -> None:
    other = {"objects": [{"name": "Lead", "attributes": [{"name": "lead_id", "type": "string"}]}],
             "actions": [{"name": "call_lead", "role": "Sales", "object": "Lead",
                          "act": "communicative", "condition": "", "effect": "打电话"}],
             "rules": []}
    client, org, admin, _ = _roles_org([SALES_ANSWER, other])
    p = client.post(f"/v1/orgs/{org}/ontology/sections/sales/propose", headers=_auth(admin),
                    json={"description": "x"}).json()
    client.put(f"/v1/orgs/{org}/ontology/draft", headers=_auth(admin),
               json={"ontology_yaml": p["proposal_yaml"], "base_revision": p["base_revision"]})
    r = client.post(f"/v1/orgs/{org}/ontology/sections/sales/propose", headers=_auth(admin),
                    json={"description": "y", "mode": "replace"})
    assert r.status_code == 200, r.text
    y = r.json()["proposal_yaml"]
    assert "Lead:" in y and "Quote:" not in y and "Sales:" in y


def test_a_role_card_carries_names_head_objects_and_its_changes() -> None:
    client, org, admin, _ = _roles_org([SALES_ANSWER])
    head = client.post(f"/v1/orgs/{org}/members", json={"department": "sales", "label": "张三"},
                       headers=_auth(admin)).json()["token"]
    p = client.post(f"/v1/orgs/{org}/ontology/sections/sales/propose", headers=_auth(head),
                    json={"description": "x"}).json()
    client.put(f"/v1/orgs/{org}/ontology/draft", headers=_auth(head),
               json={"ontology_yaml": p["proposal_yaml"], "base_revision": p["base_revision"]})
    client.post(f"/v1/orgs/{org}/ontology/publish", json={}, headers=_auth(admin))
    card = client.get(f"/v1/orgs/{org}/ontology/roles/Sales", headers=_auth(admin)).json()
    assert (card["role_name"], card["department_name"], card["head_person"]) == \
        ("销售", "销售", "张三")
    assert card["may_do"][0]["act_label"] == "沟通"
    assert card["red_lines"][0]["name"] == "NoQuoteForPoorCredit" and card["obligations"] == []
    quote = next(o for o in card["objects"] if o["name"] == "Quote")
    assert {a["name"]: a["doc"] for a in quote["attributes"]}["discount_pct"] == "折扣"
    assert card["published_at"] and any("张三" in h for h in card["changes"])


def test_a_browser_on_another_origin_may_call_it() -> None:
    client = _client()
    r = client.options("/v1/orgs/acme/ontology/roles/Sales", headers={
        "Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET",
        "Access-Control-Request-Headers": "authorization"})
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] in ("*",
                                                                                 "http://localhost:5173")


def test_a_front_end_starts_from_the_organisation_and_its_roles() -> None:
    client, org, admin, _ = _roles_org([])
    client.post(f"/v1/orgs/{org}/ontology/publish", json={}, headers=_auth(admin))
    agent = _member(client, org, admin, "agent")
    o = client.get(f"/v1/orgs/{org}", headers=_auth(agent)).json()
    assert o["version"] == "v1" and o["pending_changes"] is False
    assert [(r["role"], r["role_name"], r["head_person"]) for r in o["roles"]] == [
        ("Sales", "销售", None), ("Recruiter", "招聘", None)]


def test_a_head_is_registered_from_the_front_end_once() -> None:
    client, org, admin, _ = _roles_org([])
    client.post(f"/v1/orgs/{org}/ontology/publish", json={}, headers=_auth(admin))
    agent = _member(client, org, admin, "agent")
    r = client.post(f"/v1/orgs/{org}/departments/Sales/head", json={"name": "张三"},
                    headers=_auth(agent))
    assert r.status_code == 201 and r.json()["department"] == "sales"
    head = r.json()["token"]
    assert client.get(f"/v1/orgs/{org}/me", headers=_auth(head)).json()["department"] == "sales"
    again = client.post(f"/v1/orgs/{org}/departments/sales/head", json={"name": "李四"},
                        headers=_auth(agent))
    assert again.status_code == 409 and "张三" in again.json()["detail"]
    assert client.post(f"/v1/orgs/{org}/departments/recruiting/head", json={"name": "王五"},
                       headers=_auth(head)).status_code == 403
    o = client.get(f"/v1/orgs/{org}", headers=_auth(agent)).json()
    assert o["roles"][0]["head_person"] == "张三"


def test_the_organisation_lists_each_roles_rules_not_just_counts() -> None:
    client, org, admin, _ = _roles_org([SALES_ANSWER])
    p = client.post(f"/v1/orgs/{org}/ontology/sections/sales/propose", headers=_auth(admin),
                    json={"description": "x"}).json()
    client.put(f"/v1/orgs/{org}/ontology/draft", headers=_auth(admin),
               json={"ontology_yaml": p["proposal_yaml"], "base_revision": p["base_revision"]})
    client.post(f"/v1/orgs/{org}/ontology/publish", json={}, headers=_auth(admin))
    sales = client.get(f"/v1/orgs/{org}", headers=_auth(admin)).json()["roles"][0]
    assert sales["may_do"] == [{"action": "OfferQuote", "act_label": "沟通",
                                "guard": "discount_pct <= 15", "effect": "向客户发出报价",
                                "shared": False}]
    assert sales["red_lines"][0]["why"] == "信用分低于 60 的客户不报价"
    assert (sales["red_lines"][0]["handling"], sales["red_lines"][0]["shared"]) == (
        "never", False)
    assert "description" in sales
