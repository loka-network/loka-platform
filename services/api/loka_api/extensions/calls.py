"""Real-time incoming call signaling ("有人拉我") with SSE broadcast.

State machine:
    ringing -> accepted | declined | cancelled | ended
    accepted -> ended

Default ring TTL is 45 seconds. Active SSE subscribers receive immediate
``call.incoming``, ``call.accepted``, ``call.declined``, ``call.cancelled``,
and ``call.ended`` events over ``text/event-stream`` with 15s keepalive pings.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .storage import ExtensionStore

router = APIRouter(prefix="/api/v1/calls", tags=["calls"])

HEARTBEAT_INTERVAL_SECONDS = 15.0

ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    "ringing": {"accepted", "declined", "cancelled", "ended"},
    "accepted": {"ended"},
    "declined": set(),
    "cancelled": set(),
    "ended": set(),
}


class CallInviteRequest(BaseModel):
    """Payload for inviting a user to a live room / call (supports flexible aliases)."""

    caller_key: str = ""
    caller_name: str = Field(..., min_length=1)
    caller_role: str = ""
    caller_org: str = ""
    avatar_url: str = ""
    caller_avatar: str = ""
    callee_id: str = ""
    callee_user_id: str = ""
    idea_id: str | None = None
    topic: str = ""
    idea_title: str = ""
    room_id: str | None = None
    ttl_seconds: int = Field(default=45, ge=5, le=3600)

    def resolved_caller_key(self) -> str:
        if self.caller_key.strip():
            return self.caller_key.strip()
        slug = "".join(ch if ch.isalnum() else "-" for ch in self.caller_name.lower()).strip("-")
        return f"caller:{slug or 'guest'}"

    def resolved_callee_id(self) -> str:
        return (self.callee_id or self.callee_user_id or "me").strip()

    def resolved_topic(self) -> str:
        return (self.topic or self.idea_title or "Live Encrypted Roundtable").strip()

    def resolved_avatar(self) -> str:
        return (self.avatar_url or self.caller_avatar or "").strip()


class CallSignalRequest(BaseModel):
    """WebRTC SDP offer/answer or ICE candidate signal exchanged via SQLite + SSE."""

    sender_id: str = Field(..., min_length=1)
    target_id: str | None = None
    signal_type: Literal["offer", "answer", "ice"]
    payload: dict[str, Any] = Field(default_factory=dict)


class CallBroker:
    """In-process pub/sub fan-out broker backed by per-subscriber asyncio.Queue."""

    def __init__(self) -> None:
        self._subscribers: dict[str, set[asyncio.Queue[tuple[str, dict[str, Any]]]]] = {}

    def subscribe(self, user_id: str) -> asyncio.Queue[tuple[str, dict[str, Any]]]:
        queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue(maxsize=128)
        self._subscribers.setdefault(user_id, set()).add(queue)
        return queue

    def unsubscribe(
        self,
        user_id: str,
        queue: asyncio.Queue[tuple[str, dict[str, Any]]],
    ) -> None:
        bucket = self._subscribers.get(user_id)
        if bucket is None:
            return
        bucket.discard(queue)
        if not bucket:
            self._subscribers.pop(user_id, None)

    def publish(self, user_id: str, event_name: str, payload: dict[str, Any]) -> int:
        """Broadcast ``(event_name, payload)`` to all active subscribers of ``user_id``."""
        bucket = list(self._subscribers.get(user_id, ()))
        delivered = 0
        for queue in bucket:
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait((event_name, payload))
                delivered += 1
            except asyncio.QueueFull:
                pass
        return delivered

    def subscriber_count(self, user_id: str) -> int:
        return len(self._subscribers.get(user_id, ()))


def _get_store(request: Request) -> ExtensionStore:
    store: ExtensionStore = request.app.state.ext_store
    return store


def _get_broker(request: Request) -> CallBroker:
    broker: CallBroker = request.app.state.call_broker
    return broker


def _format_sse(event_name: str, data: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _transition_call(
    request: Request,
    call_id: str,
    target_status: str,
    event_name: str,
) -> dict[str, Any]:
    store = _get_store(request)
    broker = _get_broker(request)

    existing = store.get_call(call_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"call '{call_id}' not found")

    current_status = str(existing.get("status", ""))
    allowed = ALLOWED_TRANSITIONS.get(current_status, set())
    if target_status not in allowed:
        raise HTTPException(
            status_code=409,
            detail=(
                f"cannot transition call '{call_id}' "
                f"from '{current_status}' to '{target_status}'"
            ),
        )

    now_iso = datetime.now(UTC).isoformat()
    updated = store.update_call(call_id, status=target_status, updated_at=now_iso)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"call '{call_id}' not found")

    callee_id = str(updated.get("callee_id", ""))
    caller_key = str(updated.get("caller_key", ""))
    if callee_id:
        broker.publish(callee_id, event_name, updated)
    if caller_key and caller_key != callee_id:
        broker.publish(caller_key, event_name, updated)

    return {
        "ok": True,
        "call_id": call_id,
        "status": target_status,
        "call": updated,
    }


@router.post("")
@router.post("/invite")
async def invite_call(req: CallInviteRequest, request: Request) -> dict[str, Any]:
    """Create a ringing call session and immediately broadcast ``call.incoming``."""
    store = _get_store(request)
    broker = _get_broker(request)

    now = datetime.now(UTC)
    expires = now + timedelta(seconds=req.ttl_seconds)
    call_id = f"call_{uuid.uuid4().hex[:12]}"
    room_id = req.room_id or f"room_{uuid.uuid4().hex[:10]}"

    caller_key = req.resolved_caller_key()
    callee_id = req.resolved_callee_id()
    topic = req.resolved_topic()
    avatar_url = req.resolved_avatar()

    record: dict[str, Any] = {
        "call_id": call_id,
        "caller_key": caller_key,
        "caller_name": req.caller_name,
        "caller_role": req.caller_role,
        "caller_org": req.caller_org,
        "avatar_url": avatar_url,
        "callee_id": callee_id,
        "idea_id": req.idea_id,
        "topic": topic,
        "room_id": room_id,
        "status": "ringing",
        "ttl_seconds": req.ttl_seconds,
        "created_at": now.isoformat(),
        "expires_at": expires.isoformat(),
        "updated_at": now.isoformat(),
    }

    stored = store.create_call(record)
    delivered = broker.publish(callee_id, "call.incoming", stored)

    return {
        "ok": True,
        "call_id": call_id,
        "status": "ringing",
        "delivered_subscribers": delivered,
        "call": stored,
    }


@router.post("/{call_id}/accept")
async def accept_call(call_id: str, request: Request) -> dict[str, Any]:
    """Accept a ringing call and broadcast ``call.accepted``."""
    return _transition_call(request, call_id, "accepted", "call.accepted")


@router.post("/{call_id}/decline")
async def decline_call(call_id: str, request: Request) -> dict[str, Any]:
    """Decline a ringing call and broadcast ``call.declined``."""
    return _transition_call(request, call_id, "declined", "call.declined")


@router.post("/{call_id}/cancel")
async def cancel_call(call_id: str, request: Request) -> dict[str, Any]:
    """Cancel a ringing call and broadcast ``call.cancelled``."""
    return _transition_call(request, call_id, "cancelled", "call.cancelled")


@router.post("/{call_id}/end")
async def end_call(call_id: str, request: Request) -> dict[str, Any]:
    """End a ringing or active call and broadcast ``call.ended``."""
    return _transition_call(request, call_id, "ended", "call.ended")


@router.post("/{call_id}/signal")
async def post_call_signal(
    call_id: str,
    req: CallSignalRequest,
    request: Request,
) -> dict[str, Any]:
    """Persist a WebRTC SDP/ICE signal and broadcast ``call.signal`` to the peer via SSE."""
    store = _get_store(request)
    broker = _get_broker(request)

    call = store.get_call(call_id)
    if call is None:
        raise HTTPException(status_code=404, detail=f"call '{call_id}' not found")

    sender_id = req.sender_id.strip()
    callee_id = str(call.get("callee_id") or "")
    caller_key = str(call.get("caller_key") or "")
    target_id = (
        req.target_id.strip()
        if req.target_id and req.target_id.strip()
        else (caller_key if sender_id == callee_id else callee_id)
    )

    stored = store.add_call_signal(
        {
            "signal_id": f"sig_{uuid.uuid4().hex[:12]}",
            "call_id": call_id,
            "sender_id": sender_id,
            "target_id": target_id,
            "signal_type": req.signal_type,
            "payload": req.payload,
            "created_at": datetime.now(UTC).isoformat(),
        }
    )
    event_payload = dict(stored)
    event_payload["target_id"] = target_id

    delivered = broker.publish(target_id, "call.signal", event_payload) if target_id else 0
    return {
        "ok": True,
        "signal": event_payload,
        "delivered_subscribers": delivered,
    }


@router.get("/{call_id}/signals")
async def get_call_signals(
    call_id: str,
    request: Request,
    after_seq: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """Return persisted WebRTC SDP/ICE signals for ``call_id`` in sequence order."""
    store = _get_store(request)
    call = store.get_call(call_id)
    if call is None:
        raise HTTPException(status_code=404, detail=f"call '{call_id}' not found")
    signals = store.list_call_signals(call_id, after_seq=after_seq)
    return {
        "ok": True,
        "call_id": call_id,
        "count": len(signals),
        "signals": signals,
    }


@router.get("/pending")
def get_pending_calls(
    request: Request,
    user_id: str = Query(default="me"),
) -> dict[str, Any]:
    """List currently ringing calls for ``user_id`` (reconnect fallback)."""
    store = _get_store(request)
    calls = store.list_pending_calls(user_id)
    return {
        "user_id": user_id,
        "count": len(calls),
        "calls": calls,
    }


@router.get("/stream/{user_id}")
async def stream_calls(user_id: str, request: Request) -> StreamingResponse:
    """Server-Sent Events stream delivering real-time incoming call notifications."""
    broker = _get_broker(request)
    queue = broker.subscribe(user_id)

    async def event_generator() -> AsyncIterator[str]:
        try:
            yield _format_sse(
                "connected",
                {
                    "user_id": user_id,
                    "connected_at": datetime.now(UTC).isoformat(),
                },
            )
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event_name, payload = await asyncio.wait_for(
                        queue.get(),
                        timeout=HEARTBEAT_INTERVAL_SECONDS,
                    )
                    yield _format_sse(event_name, payload)
                except TimeoutError:
                    yield ": ping\n\n"
        except asyncio.CancelledError:
            raise
        finally:
            broker.unsubscribe(user_id, queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
