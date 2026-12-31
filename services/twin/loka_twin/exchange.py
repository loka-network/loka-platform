"""Server-to-server calls to the Loka Exchange, for owners who connected this Twin there.

The owner connects on the exchange page, through the same OAuth screen as any other app. That
grant is what the Twin acts under: this service proves itself with a shared key, names the
grant, and the exchange works out which account it belongs to. The exchange alone decides
whether an order waits for the owner or goes through on its own. Nothing here can change that.
"""
from __future__ import annotations

import os
import uuid
from typing import Any

import httpx

from . import open_oauth

READ_SCOPE = "twin:trade:read"
ORDER_SCOPE = "twin:trade:order"


def client_id() -> str:
    return (os.getenv("LOKA_EXCHANGE_CLIENT_ID") or "").strip()


def _settings() -> tuple[str, str] | None:
    url = (os.getenv("LOKA_EXCHANGE_URL") or "").strip().rstrip("/")
    key = (os.getenv("LOKA_EXCHANGE_SERVICE_KEY") or "").strip()
    return (url, key) if url and key and client_id() else None


def _refused(code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "error": code, "message": message}


class Exchange:
    """The exchange as one Twin sees it."""

    def __init__(self, oauth: open_oauth.OpenOAuthStore, twin_id: str) -> None:
        self._oauth = oauth
        self._twin_id = twin_id

    def _grant(self, scope: str) -> str | None:
        return self._oauth.active_grant(self._twin_id, client_id(), scope) if client_id() else None

    def describe(self) -> str:
        """One line for the prompt: is it connected, and what happened there lately."""
        if _settings() is None:
            return "NOT AVAILABLE"
        if not self._grant(READ_SCOPE):
            return f"NOT CONNECTED (the user connects it on the exchange page: {self.connect_url()})"
        recent = self._oauth.recent_events(self._twin_id, client_id(), 5)
        return "CONNECTED, simulated funds" + (". Latest: " + " | ".join(recent) if recent else "")

    @staticmethod
    def connect_url() -> str:
        settings = _settings()
        return f"{settings[0]}/match?twin=settings" if settings else ""

    def _call(self, method: str, path: str, scope: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        settings = _settings()
        if settings is None:
            return _refused("NOT_AVAILABLE", "The exchange is not set up on this server.")
        grant = self._grant(scope)
        if not grant:
            return _refused("NOT_CONNECTED", "The user has not connected this Twin on the exchange page yet.")
        url, key = settings
        # A lost answer is asked for again with the same request_id, which can never order twice.
        for attempt in range(2):
            try:
                response = httpx.request(
                    method, f"{url}/api/trade/twin/{path}", json=body, timeout=30.0,
                    headers={"Authorization": f"Bearer {key}", "X-Loka-Grant": grant},
                )
                data = response.json()
            except (httpx.HTTPError, ValueError):
                if attempt == 0:
                    continue
                return _refused("NO_ANSWER", "The exchange did not answer. The user should check their orders there before asking again.")
            if response.status_code == 200:
                return {"ok": True, **data}
            return _refused(str(data.get("code") or response.status_code), str(data.get("error") or "Refused."))
        raise AssertionError("unreachable")

    def portfolio(self) -> dict[str, Any]:
        data = self._call("GET", "portfolio", READ_SCOPE)
        if not data["ok"]:
            return data
        return {
            "ok": True, "simulated_funds": True, "order_mode": data.get("mode"), "automatic_limits": data.get("limits"),
            "companies": [
                {
                    "asset_id": m["asset_id"], "name": m["name"], "status": m["status"],
                    "buy_price_per_1000": _per_1000(m.get("ask_e4")), "sell_price_per_1000": _per_1000(m.get("bid_e4")),
                    "available_cash_usd": m["available_cash_cents"] / 100, "holding_face_usd": m["face_cents"] / 100,
                }
                for m in data.get("markets") or []
            ],
            "orders": [
                {
                    "company": o["asset_name"], "side": o["side"], "status": o["status"], "face_usd": o["face_cents"] / 100,
                    "filled_face_usd": o["filled_cents"] / 100, "limit_per_1000": _per_1000(o["limit_e4"]), "at": o["created_at"],
                }
                for o in (data.get("orders") or [])[:12]
            ],
            "waiting_for_user": [
                {"company": r["asset_name"], "side": r["side"], "face_usd": r["face_cents"] / 100}
                for r in data.get("requests") or [] if r["status"] == "pending"
            ],
        }

    def order(self, args: dict[str, Any]) -> dict[str, Any]:
        try:
            face = float(args.get("face_usd"))
            limit = None if args.get("limit_per_1000") in (None, "") else float(args["limit_per_1000"])
        except (TypeError, ValueError):
            return _refused("INVALID_AMOUNT", "face_usd and limit_per_1000 must be numbers.")
        if not face.is_integer():
            return _refused("INVALID_AMOUNT", "face_usd must be a whole number of dollars.")
        data = self._call("POST", "orders", ORDER_SCOPE, {
            "request_id": uuid.uuid4().hex, "asset_id": str(args.get("asset_id") or ""), "side": str(args.get("side") or ""),
            "face_usd": int(face), "limit_per_1000": limit, "reason": str(args.get("reason") or "")[:500],
        })
        if not data["ok"]:
            return data
        request = data["request"]
        meaning = {
            "pending": "Not ordered yet. The user must confirm it on the exchange page.",
            "submitted": "Submitted. It waits for the daily auction and is not filled yet.",
            "submitting": "The exchange has not confirmed it yet. Do not order again.",
            "failed": "The exchange refused it. Nothing was ordered.",
        }.get(request["status"], "This request is closed. Nothing new was ordered.")
        return {
            "ok": request["status"] in ("pending", "submitted", "submitting"), "status": request["status"], "meaning": meaning,
            "why_user_must_confirm": request.get("hold_reason"), "error": request.get("error"),
            "company": request["asset_name"], "side": request["side"], "face_usd": request["face_cents"] / 100,
            "limit_per_1000": _per_1000(request["limit_e4"]), "simulated_funds": True,
        }

    def confirm_url(self) -> str:
        settings = _settings()
        return f"{settings[0]}/match?twin=requests" if settings else ""


def _per_1000(price_e4: int | None) -> float | None:
    return None if price_e4 is None else price_e4 / 10
