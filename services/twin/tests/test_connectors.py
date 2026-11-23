"""Connecting a source so the twin fetches from it itself.

No network here: GitHub and the calendar are stubbed at the connector boundary, so what is
tested is the service's handling -- the credential checked at once and never echoed, the scope
opened, the fetch queued and landing as material, disconnect forgetting the credential.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from loka_twin import connectors
from loka_twin.app import app

client = TestClient(app)

REGISTRATION = {"display_name": "阿哲", "about": "做审计的", "timezone": "Asia/Shanghai"}


def _twin() -> str:
    return client.post("/v1/twins", json=REGISTRATION).json()["twin_id"]


def _scope(body: dict, scope: str) -> dict:
    return next(s for s in body["may_request"] if s["id"] == scope)


def test_a_bad_token_is_refused_at_once_and_nothing_is_held(monkeypatch) -> None:
    def bad(token: str) -> str:
        raise connectors.ConnectError("bad token")

    monkeypatch.setattr(connectors, "github_check", bad)
    twin_id = _twin()
    r = client.post(f"/v1/twins/{twin_id}/connect", json={"scope": "git", "token": "nope"})
    assert r.status_code == 422
    assert connectors.held(twin_id, "git") is None
    assert _scope(client.get(f"/v1/twins/{twin_id}/grants").json(), "git")["granted"] is False


def test_connecting_github_opens_the_scope_fetches_and_never_echoes_the_token(monkeypatch) -> None:
    monkeypatch.setattr(connectors, "github_check", lambda token: "azhe")
    monkeypatch.setattr(connectors, "github_fetch", lambda token: {
        "scope": "git", "kind": "git", "title": "GitHub · azhe", "meta": "2 个仓库",
        "excerpt": "## azhe/ledger（Python）\n对账脚本\n- 2026-11-20 fix rounding",
        "state_text": "他的 GitHub", "features": {"repos": 2, "commits": 1}, "account": "azhe",
    })
    twin_id = _twin()
    r = client.post(f"/v1/twins/{twin_id}/connect",
                    json={"scope": "git", "token": "ghp_secret_value"})
    assert r.status_code == 200
    assert "ghp_secret_value" not in r.text
    git = _scope(r.json(), "git")
    assert git["granted"] is True
    assert git["connection"]["account"] == "GitHub · azhe"

    # The fetch ran (TestClient runs background tasks before returning) and left material.
    after = client.get(f"/v1/twins/{twin_id}/grants").json()
    assert _scope(after, "git")["connection"]["items"] == 2
    assert "ghp_secret_value" not in client.get(f"/v1/twins/{twin_id}/grants").text

    gone = client.delete(f"/v1/twins/{twin_id}/connect/git").json()
    assert _scope(gone, "git")["granted"] is False
    assert _scope(gone, "git")["connection"] is None
    assert client.post(f"/v1/twins/{twin_id}/connect/git/sync").status_code == 409


def test_a_folder_the_browser_read_becomes_one_document() -> None:
    twin_id = _twin()
    r = client.post(f"/v1/twins/{twin_id}/upload", json={
        "scope": "docs", "name": "notes",
        "files": [{"name": "plan.md", "text": "# 本周计划\n先查账再下结论"},
                  {"name": "todo.txt", "text": "约王磊周五对一下底稿"},
                  {"name": "photo.png", "text": "binary"}],
    })
    assert r.status_code == 200
    assert _scope(r.json(), "docs")["granted"] is True


def test_an_upload_with_nothing_readable_is_said_at_once() -> None:
    twin_id = _twin()
    r = client.post(f"/v1/twins/{twin_id}/upload", json={
        "scope": "docs", "name": "pics", "files": [{"name": "a.png", "text": "x"}]})
    assert r.status_code == 422


def test_calendar_events_are_parsed_and_folded_lines_joined() -> None:
    ics = ("BEGIN:VCALENDAR\r\nBEGIN:VEVENT\r\nDTSTART:20261125T020000Z\r\n"
           "SUMMARY:季度审计\r\n  复盘\r\nLOCATION:会议室 A\r\nEND:VEVENT\r\n"
           "BEGIN:VEVENT\r\nDTSTART;VALUE=DATE:20261201\r\nSUMMARY:周会\r\n"
           "RRULE:FREQ=WEEKLY\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n")
    events = connectors._events(ics)
    assert events[0]["SUMMARY"] == "季度审计 复盘"
    assert events[0]["LOCATION"] == "会议室 A"
    assert events[1]["RRULE"] == "FREQ=WEEKLY"


def test_a_calendar_link_to_a_private_address_is_refused() -> None:
    try:
        connectors._ics_url("http://127.0.0.1/cal.ics")
    except connectors.ConnectError:
        return
    raise AssertionError("a loopback calendar link was accepted")


def test_a_custom_imap_host_on_a_private_address_is_refused() -> None:
    try:
        connectors._imap_host("other", "127.0.0.1")
    except connectors.ConnectError:
        return
    raise AssertionError("a loopback IMAP host was accepted")
