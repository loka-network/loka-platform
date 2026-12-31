"""The Twin's side of the Loka Exchange connection."""
from __future__ import annotations

from typing import Any

import httpx
import pytest

from loka_twin import agent_runtime, exchange, open_oauth

CLIENT = {"client_id": "loka-exchange-test", "client_secret": "s" * 40, "redirect_uri": "https://exchange.test/cb"}
SCOPES = ["twin:profile", "twin:events:write", exchange.READ_SCOPE, exchange.ORDER_SCOPE]


@pytest.fixture
def oauth(monkeypatch: pytest.MonkeyPatch) -> open_oauth.OpenOAuthStore:
    monkeypatch.setenv("LOKA_OPEN_CLIENTS_JSON", open_oauth.json.dumps([{
        "client_id": CLIENT["client_id"], "client_secret": CLIENT["client_secret"], "name": "Loka Exchange",
        "redirect_uris": [CLIENT["redirect_uri"]], "allowed_scopes": SCOPES,
    }]))
    monkeypatch.setenv("LOKA_EXCHANGE_CLIENT_ID", CLIENT["client_id"])
    monkeypatch.setenv("LOKA_EXCHANGE_URL", "https://exchange.test")
    monkeypatch.setenv("LOKA_EXCHANGE_SERVICE_KEY", "k" * 40)
    return open_oauth.OpenOAuthStore(database_url="")


def _connect(oauth: open_oauth.OpenOAuthStore, twin_id: str = "tw_a", scopes: list[str] | None = None) -> dict[str, Any]:
    code = oauth.issue_code(client_id=CLIENT["client_id"], owner_id="owner", twin_id=twin_id,
                            scopes=scopes or SCOPES, redirect_uri=CLIENT["redirect_uri"])
    return oauth.exchange_code(code=code, **CLIENT)


class _Answers:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, *answers: Any) -> None:
        self.sent: list[dict[str, Any]] = []
        self._answers = list(answers)
        monkeypatch.setattr(exchange.httpx, "request", self._request)

    def _request(self, method: str, url: str, **kwargs: Any) -> Any:
        self.sent.append({"method": method, "url": url, **kwargs})
        answer = self._answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        status, body = answer
        return type("Response", (), {"status_code": status, "json": lambda _self: body})()


def _pending(status: str = "pending") -> dict[str, Any]:
    return {"request": {"status": status, "asset_name": "Pingo", "side": "buy", "face_cents": 200000,
                        "limit_e4": 9416, "hold_reason": "confirm_mode", "error": None}}


ORDER = {"asset_id": "pingo.ai", "side": "buy", "face_usd": 2000, "reason": "asked"}


def test_other_apps_do_not_get_trading_scopes() -> None:
    clients = open_oauth.load_clients()
    for name in ("lokaworld", "lokalab"):
        assert not {exchange.READ_SCOPE, exchange.ORDER_SCOPE} & set(clients[name]["allowed_scopes"])


def test_acts_only_under_this_twins_live_grant(oauth: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    other = _connect(oauth, "tw_b")
    account = exchange.Exchange(oauth, "tw_a")
    assert account.order(ORDER)["error"] == "NOT_CONNECTED"
    mine = _connect(oauth)
    answers = _Answers(monkeypatch, (200, _pending()))
    assert account.order(ORDER)["status"] == "pending"
    assert answers.sent[0]["headers"]["X-Loka-Grant"] == mine["grant_id"] != other["grant_id"]
    oauth.revoke_owner_grant("owner", mine["grant_id"])
    assert account.order(ORDER)["error"] == "NOT_CONNECTED"


def test_reading_permission_is_not_permission_to_order(oauth: Any) -> None:
    _connect(oauth, scopes=["twin:profile", "twin:events:write", exchange.READ_SCOPE])
    assert exchange.Exchange(oauth, "tw_a").order(ORDER)["error"] == "NOT_CONNECTED"


def test_a_lost_answer_is_repeated_with_the_same_request_id(oauth: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _connect(oauth)
    answers = _Answers(monkeypatch, httpx.ConnectError("lost"), (200, _pending("submitted")))
    assert exchange.Exchange(oauth, "tw_a").order(ORDER)["status"] == "submitted"
    assert answers.sent[0]["json"]["request_id"] == answers.sent[1]["json"]["request_id"]


def test_part_dollars_are_refused_rather_than_rounded(oauth: Any) -> None:
    _connect(oauth)
    assert exchange.Exchange(oauth, "tw_a").order({**ORDER, "face_usd": 10.5})["error"] == "INVALID_AMOUNT"


def test_a_pending_order_shows_the_confirm_button(oauth: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _connect(oauth)
    _Answers(monkeypatch, (200, _pending()))
    result, workspace, status = agent_runtime._execute_tool(
        "exchange_order", ORDER, twin_id="tw_a", people_store=None, memory_recall_fn=None, imap_config=None,
        exchange_account=exchange.Exchange(oauth, "tw_a"))
    assert (workspace, status) == (None, "done")
    assert result["action"]["url"] == "https://exchange.test/match?twin=requests"
    assert "Not ordered yet" in result["meaning"]


def test_events_are_kept_once_per_twin(oauth: Any) -> None:
    event = {"client_id": CLIENT["client_id"], "event_id": "order:1:open", "title": "Buy Pingo: open"}
    assert oauth.record_event(twin_id="tw_a", **event) is True
    assert oauth.record_event(twin_id="tw_a", **event) is False
    assert oauth.record_event(twin_id="tw_b", **event) is True
    assert oauth.recent_events("tw_a", CLIENT["client_id"], 5) == ["Buy Pingo: open"]


def test_a_code_works_once(oauth: Any) -> None:
    code = oauth.issue_code(client_id=CLIENT["client_id"], owner_id="owner", twin_id="tw_a", scopes=SCOPES,
                            redirect_uri=CLIENT["redirect_uri"])
    oauth.exchange_code(code=code, **CLIENT)
    with pytest.raises(ValueError, match="invalid_grant"):
        oauth.exchange_code(code=code, **CLIENT)
