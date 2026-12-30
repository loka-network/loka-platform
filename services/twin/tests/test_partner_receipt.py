"""Delegated observations must never be extracted as owner statements."""
import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from importlib import import_module

api = import_module("loka_twin.app")


def test_partner_receipt(monkeypatch):
    def grant(request, scope):
        assert scope == "twin:events:write"
        return {"twin_id": "trusted", "client_id": "world"}

    def ingest(twin_id, text, **kwargs):
        assert twin_id == "trusted"
        assert kwargs == {"speaker": "partner", "channel": "oauth_event"}
        assert "world" in text
        return {"record_id": "saved"}

    monkeypatch.setattr(api, "_open_grant_or_401", grant)
    monkeypatch.setattr(api, "_memory", SimpleNamespace(ingest=ingest))
    body = api.OpenEventBody(title="Run", summary="Outcome", metadata={"twin_id": "other"})
    result = asyncio.run(api.open_twin_events(None, body))
    assert result["record_id"] == "saved"
    assert result["twin_id"] == "trusted"
    monkeypatch.setattr(api, "_memory", SimpleNamespace(ingest=lambda *a, **kw: 1 / 0))
    with pytest.raises(HTTPException) as error:
        asyncio.run(api.open_twin_events(None, body))
    assert error.value.status_code == 503


def test_recent_reports_require_owner_and_filter_private_rows(monkeypatch):
    request = SimpleNamespace(state=SimpleNamespace(twin_subject=None))
    with pytest.raises(HTTPException) as error:
        asyncio.run(api.open_oauth_reports(request))
    assert error.value.status_code == 401
    request.state.twin_subject = "owner"

    def twins(*, owner_subject):
        assert owner_subject == "owner"
        return [{"twin_id": "mine"}]

    def records(tid, limit):
        assert tid == "mine" and limit == 200
        report = dict(twin_id=tid, speaker="partner", channel="world_report", text="result",
                      record_id="r", said_at="now", meta={"private": True})
        return [report, dict(report, twin_id="other"), dict(report, channel="chat"), dict(report, speaker="owner")]

    monkeypatch.setattr(api._store, "list_twins", twins)
    monkeypatch.setattr(api._memory.store, "list_records", records)
    assert asyncio.run(api.open_oauth_reports(request)) == {
        "twin_id": "mine", "reports": [{"record_id": "r", "text": "result", "created_at": "now"}]}
