"""Tests for cloud push hub: VAPID keys, Web Push subscriptions, WebSocket fan-out, and wakeups."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
import sys


def _load_push_hub():
    path = Path(__file__).resolve().parents[1] / "loka_twin" / "push_hub.py"
    spec = importlib.util.spec_from_file_location("loka_twin_push_hub_test", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeWebSocket:
    def __init__(self) -> None:
        self.accepted = False
        self.sent: list[dict] = []

    async def accept(self) -> None:
        self.accepted = True

    async def send_json(self, data: dict) -> None:
        self.sent.append(data)


def test_vapid_and_subscription_lifecycle():
    mod = _load_push_hub()
    hub = mod.CloudPushHub()

    info = hub.vapid_public_info()
    assert isinstance(info["public_key"], str) and len(info["public_key"]) >= 40
    assert info["configured_from_env"] is False

    sub = hub.subscribe(
        "twin_1",
        "https://fcm.googleapis.com/fcm/send/demo-endpoint",
        {"p256dh": "k1", "auth": "k2"},
        device_label="chrome-mac",
    )
    assert sub["subscribed"] is True
    assert sub["total_subscriptions"] == 1
    assert len(hub.list_subscriptions("twin_1")) == 1

    removed = hub.unsubscribe("twin_1", "https://fcm.googleapis.com/fcm/send/demo-endpoint")
    assert removed["removed"] is True
    assert removed["total_subscriptions"] == 0


def test_realtime_websocket_and_scheduled_wakeup():
    mod = _load_push_hub()
    hub = mod.CloudPushHub()
    ws = _FakeWebSocket()

    async def _run() -> None:
        await hub.connect("twin_ws", ws)
        assert ws.accepted is True
        assert ws.sent[0]["type"] == "connected"

        res = await hub.deliver(
            "twin_ws",
            source="loka-round-exchange",
            event_type="proposal",
            title="Pipeline #14 bid ready",
            body="Propose 350 USDC bid inside your 500 USDC cap",
            url="/twin?section=apps",
        )
        assert res["ws_sent"] == 1
        assert ws.sent[-1]["title"] == "Pipeline #14 bid ready"
        assert len(hub.list_events("twin_ws")) == 1

        wake = hub.schedule_wakeup(
            "twin_ws",
            delay_seconds=0.06,
            source="twin-reminder",
            title="Release check",
            body="Friday release window starts now",
        )
        assert wake["status"] == "scheduled"
        await asyncio.sleep(0.15)
        assert any(m.get("event_type") == "scheduled_wakeup" for m in ws.sent)

        hub.disconnect("twin_ws", ws)
        assert hub.active_socket_count("twin_ws") == 0

    asyncio.run(_run())
