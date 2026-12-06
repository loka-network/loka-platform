"""Cloud-resident event ingress, real-time WebSocket push, and offline Web Push (VAPID).

This module provides the cloud delivery backbone for Loka Digital Twin:
1. Webhook / external event ingress (e.g. Loka Round Exchange, Personal Agents, Other Twins)
2. Semantic delayed wakeups (asyncio-managed cloud timer, no user-configured cron)
3. Real-time WebSocket fan-out to all active tabs / desktop clients of a twin
4. Offline Browser Web Push (RFC 8291 / VAPID) so notifications arrive even when the tab is closed
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
from typing import Any
import uuid

try:
    from pywebpush import WebPushException, webpush  # type: ignore[import-untyped]
except Exception:  # pragma: no cover - optional dependency in minimal local venvs
    webpush = None  # type: ignore[assignment]
    WebPushException = Exception  # type: ignore[assignment,misc]

log = logging.getLogger("loka_twin.push_hub")


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _generate_ephemeral_vapid() -> tuple[str, str]:
    """Generate a P-256 VAPID keypair as (public_b64url, private_raw_b64url)."""
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ec

        private_key = ec.generate_private_key(ec.SECP256R1())
        public_bytes = private_key.public_key().public_bytes(
            encoding=serialization.Encoding.X962,
            format=serialization.PublicFormat.UncompressedPoint,
        )
        private_bytes = private_key.private_numbers().private_value.to_bytes(32, "big")
        return _b64url(public_bytes), _b64url(private_bytes)
    except Exception:
        # Minimal fallback when cryptography is absent in lightweight local unit-test venvs.
        return _b64url(os.urandom(65)), ""


@dataclass
class PushSubscriptionRecord:
    endpoint: str
    keys: dict[str, str]
    device_label: str = "web"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def as_webpush_dict(self) -> dict[str, Any]:
        return {"endpoint": self.endpoint, "keys": self.keys}


class CloudPushHub:
    """In-process cloud notification router for WebSockets, Web Push, and delayed wakeups."""

    def __init__(self) -> None:
        self._sockets: dict[str, set[Any]] = {}
        self._subscriptions: dict[str, dict[str, PushSubscriptionRecord]] = {}
        self._events: dict[str, list[dict[str, Any]]] = {}
        self._scheduled: dict[str, asyncio.Task[Any]] = {}
        self._ephemeral_vapid: tuple[str, str] | None = None

    # ── VAPID keys ──

    def vapid_keys(self) -> tuple[str, str, str, bool]:
        """Return (public_key_b64url, private_key_pem_or_b64, subject, from_env)."""
        pub = (os.getenv("LOKA_PUSH_VAPID_PUBLIC_KEY") or "").strip()
        priv = (os.getenv("LOKA_PUSH_VAPID_PRIVATE_KEY") or "").strip().replace("\\n", "\n")
        subject = (os.getenv("LOKA_PUSH_VAPID_SUBJECT") or "mailto:twin@loka.network").strip()
        if pub and priv:
            return pub, priv, subject, True
        if self._ephemeral_vapid is None:
            self._ephemeral_vapid = _generate_ephemeral_vapid()
        return self._ephemeral_vapid[0], self._ephemeral_vapid[1], subject, False

    def vapid_public_info(self) -> dict[str, Any]:
        pub, _, _, from_env = self.vapid_keys()
        return {
            "public_key": pub,
            "configured_from_env": from_env,
            "webpush_available": webpush is not None,
        }

    # ── WebSocket connections ──

    async def connect(self, twin_id: str, websocket: Any) -> None:
        await websocket.accept()
        self._sockets.setdefault(twin_id, set()).add(websocket)
        await websocket.send_json({
            "type": "connected",
            "twin_id": twin_id,
            "at": datetime.now(timezone.utc).isoformat(),
            "active_connections": len(self._sockets.get(twin_id, ())),
        })

    def disconnect(self, twin_id: str, websocket: Any) -> None:
        bucket = self._sockets.get(twin_id)
        if not bucket:
            return
        bucket.discard(websocket)
        if not bucket:
            self._sockets.pop(twin_id, None)

    def active_socket_count(self, twin_id: str) -> int:
        return len(self._sockets.get(twin_id, ()))

    # ── Browser Web Push subscriptions ──

    def subscribe(
        self,
        twin_id: str,
        endpoint: str,
        keys: dict[str, str],
        device_label: str = "web",
    ) -> dict[str, Any]:
        rec = PushSubscriptionRecord(endpoint=endpoint, keys=dict(keys), device_label=device_label)
        self._subscriptions.setdefault(twin_id, {})[endpoint] = rec
        return {
            "subscribed": True,
            "endpoint": endpoint,
            "device_label": device_label,
            "total_subscriptions": len(self._subscriptions[twin_id]),
        }

    def unsubscribe(self, twin_id: str, endpoint: str) -> dict[str, Any]:
        bucket = self._subscriptions.get(twin_id, {})
        removed = bucket.pop(endpoint, None) is not None
        return {
            "removed": removed,
            "total_subscriptions": len(bucket),
        }

    def list_subscriptions(self, twin_id: str) -> list[dict[str, Any]]:
        return [
            {
                "endpoint": rec.endpoint,
                "device_label": rec.device_label,
                "created_at": rec.created_at,
            }
            for rec in self._subscriptions.get(twin_id, {}).values()
        ]

    # ── Event log & unified delivery ──

    def list_events(self, twin_id: str, limit: int = 30) -> list[dict[str, Any]]:
        return list(self._events.get(twin_id, [])[: max(1, min(limit, 100))])

    async def deliver(
        self,
        twin_id: str,
        *,
        source: str,
        event_type: str,
        title: str,
        body: str,
        url: str = "/twin",
        urgency: str = "normal",
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        event = {
            "id": f"evt_{uuid.uuid4().hex[:12]}",
            "type": "twin_notification",
            "twin_id": twin_id,
            "source": source,
            "event_type": event_type,
            "title": title,
            "body": body,
            "url": url,
            "urgency": urgency,
            "payload": payload or {},
            "at": datetime.now(timezone.utc).isoformat(),
        }
        bucket = self._events.setdefault(twin_id, [])
        bucket.insert(0, event)
        if len(bucket) > 100:
            del bucket[100:]

        # 1. Real-time WebSocket push to all active tabs / desktop clients
        ws_sent = 0
        dead: list[Any] = []
        for ws in list(self._sockets.get(twin_id, ())):
            try:
                await ws.send_json(event)
                ws_sent += 1
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(twin_id, ws)

        # 2. Offline Browser Web Push (runs in background thread if pywebpush is installed)
        push_sent = 0
        push_errors: list[str] = []
        subs = list(self._subscriptions.get(twin_id, {}).values())
        if subs and webpush is not None:
            _, priv, subject, _ = self.vapid_keys()
            push_payload = json.dumps({
                "id": event["id"],
                "title": title,
                "body": body,
                "url": url,
                "source": source,
                "event_type": event_type,
                "urgency": urgency,
            }, ensure_ascii=False)
            for rec in subs:
                try:
                    await asyncio.to_thread(
                        webpush,
                        subscription_info=rec.as_webpush_dict(),
                        data=push_payload,
                        vapid_private_key=priv,
                        vapid_claims={"sub": subject},
                        ttl=3600,
                    )
                    push_sent += 1
                except WebPushException as exc:  # pragma: no cover
                    status = getattr(getattr(exc, "response", None), "status_code", None)
                    if status in (404, 410):
                        self.unsubscribe(twin_id, rec.endpoint)
                    else:
                        push_errors.append(str(exc))
                        log.warning("Web Push failed for %s: %s", twin_id, exc)
                except Exception as exc:  # pragma: no cover
                    push_errors.append(str(exc))
                    log.warning("Web Push error for %s: %s", twin_id, exc)

        return {
            "event": event,
            "ws_sent": ws_sent,
            "push_sent": push_sent,
            "subscriptions": len(subs),
            "push_errors": push_errors,
        }

    # ── Semantic delayed wakeup (cloud-managed, zero user cron) ──

    def schedule_wakeup(
        self,
        twin_id: str,
        *,
        delay_seconds: float,
        source: str,
        title: str,
        body: str,
        url: str = "/twin",
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        job_id = f"wake_{uuid.uuid4().hex[:10]}"
        delay = max(0.05, min(float(delay_seconds), 86400.0 * 7))

        async def _runner() -> None:
            try:
                await asyncio.sleep(delay)
                await self.deliver(
                    twin_id,
                    source=source,
                    event_type="scheduled_wakeup",
                    title=title,
                    body=body,
                    url=url,
                    urgency="normal",
                    payload={"wakeup_id": job_id, **(payload or {})},
                )
            except asyncio.CancelledError:
                return
            finally:
                self._scheduled.pop(job_id, None)

        task = asyncio.create_task(_runner())
        self._scheduled[job_id] = task
        return {
            "wakeup_id": job_id,
            "twin_id": twin_id,
            "delay_seconds": delay,
            "status": "scheduled",
        }

    def reset_for_tests(self) -> None:
        for task in list(self._scheduled.values()):
            task.cancel()
        self._scheduled.clear()
        self._sockets.clear()
        self._subscriptions.clear()
        self._events.clear()


push_hub = CloudPushHub()
