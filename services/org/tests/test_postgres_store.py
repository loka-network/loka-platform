"""The same flow on the Postgres backend. Runs only when LOKA_ORG_TEST_DSN points at a database.

    export LOKA_ORG_TEST_DSN="postgresql://loka:loka@localhost:5433/loka"

The database should be a scratch one: the test creates an organisation with a random id and
leaves its rows behind (published versions are frozen by a trigger and cannot be deleted).
"""

from __future__ import annotations

import os
import uuid

import pytest
from fastapi.testclient import TestClient

DSN = os.getenv("LOKA_ORG_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="LOKA_ORG_TEST_DSN not set")


def test_generate_edit_publish_on_postgres() -> None:
    from loka_org.app import MIGRATIONS, create_app
    from loka_org.store import PostgresStore

    assert DSN
    store = PostgresStore(DSN)
    store.migrate(str(MIGRATIONS / "001_init.sql"))
    store.migrate(str(MIGRATIONS / "001_init.sql"))  # idempotent: runs on every start
    client = TestClient(create_app(store, (None, None)))

    org_id = "t-" + uuid.uuid4().hex[:10]
    admin = client.post("/v1/orgs", json={"name": "T", "org_id": org_id}).json()["admin_token"]
    h = {"Authorization": f"Bearer {admin}"}
    depts = [{"code": "sales", "name": "销售部",
              "roles": [{"code": "SalesManager", "head": True}, {"code": "SalesRep"}]}]
    r = client.post(f"/v1/orgs/{org_id}/ontology/generate", json={"departments": depts}, headers=h)
    assert r.status_code == 201, r.text
    draft = r.json()

    sales = client.post(f"/v1/orgs/{org_id}/members", json={"department": "sales"},
                        headers=h).json()["token"]
    hs = {"Authorization": f"Bearer {sales}"}
    assert "\nverbs:" in draft["ontology_yaml"]
    yaml = draft["ontology_yaml"].replace(
        "\nverbs:",
        "\n  Quote:\n    owner: sales\n    has:\n      quote_id: {type: string}\n\nverbs:",
        1,
    )
    r = client.put(f"/v1/orgs/{org_id}/ontology/draft",
                   json={"ontology_yaml": yaml, "base_revision": 1}, headers=hs)
    assert r.status_code == 200, r.text
    assert r.json()["revision"] == 2
    stale = client.put(f"/v1/orgs/{org_id}/ontology/draft",
                       json={"ontology_yaml": yaml, "base_revision": 1}, headers=hs)
    assert stale.status_code == 409

    r = client.post(f"/v1/orgs/{org_id}/ontology/publish", json={"version": "v1"}, headers=h)
    assert r.status_code == 200, r.text
    assert client.get(f"/v1/orgs/{org_id}/ontology", headers=hs).json()["version"] == "v1"
    assert client.post(f"/v1/orgs/{org_id}/ontology/draft", headers=h).status_code == 201
    assert client.post(f"/v1/orgs/{org_id}/ontology/publish", json={"version": "v1"},
                       headers=h).status_code == 409
