"""Persistent voice/text discussion rooms backed by the native W(q, t) world compiler."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import threading
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, model_validator

from ..ontology_compile import compile_wqt_from_ontology
from .storage import ExtensionStore, utc_now_iso

router = APIRouter(prefix="/api/v1/rooms", tags=["rooms"])

ROOM_HEARTBEAT_INTERVAL_SECONDS = 15.0


def _safe_enqueue(
    queue: asyncio.Queue[tuple[str, dict[str, Any]]],
    item: tuple[str, dict[str, Any]],
) -> None:
    if queue.full():
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        queue.put_nowait(item)
    except asyncio.QueueFull:
        pass


class RoomEventBroker:
    """Thread-safe and event-loop-safe pub/sub SSE fan-out broker keyed by ``room_id``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: dict[
            str,
            set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[tuple[str, dict[str, Any]]]]],
        ] = {}

    def subscribe(self, room_id: str) -> asyncio.Queue[tuple[str, dict[str, Any]]]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue(maxsize=256)
        with self._lock:
            self._subscribers.setdefault(room_id, set()).add((loop, queue))
        return queue

    def unsubscribe(
        self,
        room_id: str,
        queue: asyncio.Queue[tuple[str, dict[str, Any]]],
    ) -> None:
        with self._lock:
            bucket = self._subscribers.get(room_id)
            if bucket is None:
                return
            to_remove = [entry for entry in bucket if entry[1] is queue]
            for entry in to_remove:
                bucket.discard(entry)
            if not bucket:
                self._subscribers.pop(room_id, None)

    def publish(self, room_id: str, event_name: str, payload: dict[str, Any]) -> int:
        """Broadcast ``(event_name, payload)`` safely across threads and event loops."""
        with self._lock:
            bucket = list(self._subscribers.get(room_id, ()))
        delivered = 0
        for loop, queue in bucket:
            if loop.is_closed():
                continue
            try:
                loop.call_soon_threadsafe(_safe_enqueue, queue, (event_name, payload))
                delivered += 1
            except RuntimeError:
                continue
        return delivered

    def subscriber_count(self, room_id: str) -> int:
        with self._lock:
            return len(self._subscribers.get(room_id, ()))


def get_room_broker(request: Request) -> RoomEventBroker:
    broker = getattr(request.app.state, "room_broker", None)
    if not isinstance(broker, RoomEventBroker):
        broker = RoomEventBroker()
        request.app.state.room_broker = broker
    return broker


def _format_room_sse(event_name: str, data: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class RoomMessageIn(BaseModel):
    speaker_name: str | None = None
    sender_name: str | None = None
    text: str | None = None
    content: str | None = None
    speaker_role: str | None = None
    role: str | None = None
    sender_role: str | None = None
    participant_id: str | None = None
    sender_key: str | None = None
    provider: str = ""
    model: str = ""
    nostr_event_id: str = ""

    @model_validator(mode="after")
    def validate_required_aliases(self) -> RoomMessageIn:
        if not self.resolved_speaker_name():
            raise ValueError("speaker_name or sender_name is required")
        if not self.resolved_content():
            raise ValueError("text or content is required")
        return self

    def resolved_speaker_name(self) -> str:
        return (self.speaker_name or self.sender_name or "").strip()

    def resolved_content(self) -> str:
        return (self.text or self.content or "").strip()

    def resolved_role(self) -> str:
        raw = (self.role or self.speaker_role or self.sender_role or "human").strip()
        return raw or "human"

    def resolved_sender_key(self) -> str:
        return (
            (self.sender_key or "").strip()
            or (self.participant_id or "").strip()
            or self.resolved_speaker_name()
        )


class RoomParticipantIn(BaseModel):
    key: str = ""
    name: str = Field(..., min_length=1)
    role: str = ""
    org: str = ""
    category: str = ""
    bio: str = ""
    kind: str = "person"


class CreateRoomRequest(BaseModel):
    account_id: str = "me"
    idea_id: str | None = None
    topic: str = Field(..., min_length=1)
    twin_name: str = "Nora"
    user_name: str = "Founder"
    participants: list[RoomParticipantIn] = Field(default_factory=list)
    room_id: str | None = None


def _get_store(request: Request) -> ExtensionStore:
    store: ExtensionStore = request.app.state.ext_store
    return store


def _safe_entity_name(raw: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]+", "_", raw.strip()).strip("_")
    return (cleaned[:48] if cleaned else fallback) or fallback


def build_room_world_model(
    *,
    room_id: str,
    topic: str,
    twin_name: str,
    user_name: str,
    participants: list[dict[str, Any]],
) -> tuple[dict[str, Any], str]:
    """Compile room topic, twin, and peers into a real Scenario World Model W(q, t)."""
    topic_entity = _safe_entity_name(f"Topic_{topic[:28]}", "DiscussionTopic")
    twin_entity = _safe_entity_name(f"Twin_{twin_name}", "UserTwin")
    if twin_entity == topic_entity:
        twin_entity = f"{twin_entity}_Agent"

    entities: list[dict[str, Any]] = [
        {
            "name": twin_entity,
            "properties": {
                "owner": user_name,
                "role": "1:1 Personal Twin",
                "room_id": room_id,
            },
        },
        {
            "name": topic_entity,
            "properties": {
                "topic": topic,
                "status": "active",
            },
        },
    ]
    relations: list[dict[str, Any]] = [
        {
            "source": twin_entity,
            "target": topic_entity,
            "type": "drives_outcome",
        }
    ]

    seen_names: set[str] = {twin_entity, topic_entity}
    for idx, p in enumerate(participants):
        base = _safe_entity_name(str(p.get("name") or f"Peer{idx + 1}"), f"Peer{idx + 1}")
        ent_name = base
        suffix = 2
        while ent_name in seen_names:
            ent_name = f"{base}_{suffix}"
            suffix += 1
        seen_names.add(ent_name)

        entities.append(
            {
                "name": ent_name,
                "properties": {
                    "role": str(p.get("role") or "Peer"),
                    "org": str(p.get("org") or ""),
                    "kind": str(p.get("kind") or "person"),
                },
            }
        )
        relations.append(
            {
                "source": ent_name,
                "target": topic_entity,
                "type": "impacts_topic",
            }
        )
        relations.append(
            {
                "source": ent_name,
                "target": twin_entity,
                "type": "informs_twin",
            }
        )

    compiled = compile_wqt_from_ontology(
        entities,
        relations,
        ontology_id=room_id,
        ontology_name=f"room-{room_id[:12]}",
    )
    canonical = json.dumps(compiled, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    manifest_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return compiled, manifest_hash


def summarize_world_model(world_model: dict[str, Any], manifest_hash: str) -> dict[str, Any]:
    """Extract compact, readable summary fields from a compiled W(q, t) payload."""
    derived = world_model.get("derived") if isinstance(world_model, dict) else None
    wqt = world_model.get("wqt") if isinstance(world_model, dict) else None
    derived_d = derived if isinstance(derived, dict) else {}
    wqt_d = wqt if isinstance(wqt, dict) else {}
    raw_manifest = wqt_d.get("manifest")
    manifest: dict[str, Any] = raw_manifest if isinstance(raw_manifest, dict) else {}
    return {
        "scenario_id": wqt_d.get("scenario_id", ""),
        "query_id": wqt_d.get("query_id", ""),
        "task_type": wqt_d.get("task_type", ""),
        "targets": wqt_d.get("targets", []),
        "entity_count": derived_d.get("entity_count", 0),
        "relation_count": derived_d.get("relation_count", 0),
        "entities": derived_d.get("entities", []),
        "causal_slice": wqt_d.get("causal_slice", []),
        "omega_version": manifest.get("omega_version", ""),
        "state_snapshot_hash": manifest.get("state_snapshot_hash", ""),
        "world_manifest_hash": manifest_hash,
    }


@router.post("")
def create_room(payload: CreateRoomRequest, request: Request) -> dict[str, Any]:
    """Create a persistent room and compile its real Scenario World Model W(q, t)."""
    room_id = (
        payload.room_id.strip()
        if payload.room_id and payload.room_id.strip()
        else f"room_{uuid.uuid4().hex[:12]}"
    )
    participants = [p.model_dump() for p in payload.participants]
    world_model, manifest_hash = build_room_world_model(
        room_id=room_id,
        topic=payload.topic.strip(),
        twin_name=payload.twin_name.strip() or "Nora",
        user_name=payload.user_name.strip() or "Founder",
        participants=participants,
    )

    record: dict[str, Any] = {
        "room_id": room_id,
        "account_id": payload.account_id.strip() or "me",
        "idea_id": payload.idea_id,
        "topic": payload.topic.strip(),
        "participants": participants,
        "world_model": world_model,
        "world_manifest_hash": manifest_hash,
        "status": "active",
        "created_at": utc_now_iso(),
        "ended_at": None,
    }
    store = _get_store(request)
    stored = store.create_voice_room(record)
    summary = summarize_world_model(stored["world_model"], stored["world_manifest_hash"])
    return {
        "ok": True,
        "room": stored,
        "world_model_summary": summary,
    }


@router.get("")
def list_rooms(
    request: Request,
    account_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    """List persisted discussion rooms with compiled world-model summaries."""
    store = _get_store(request)
    rooms = store.list_voice_rooms(account_id=account_id, limit=limit)
    enriched: list[dict[str, Any]] = []
    for room in rooms:
        item = dict(room)
        item["world_model_summary"] = summarize_world_model(
            room["world_model"], room["world_manifest_hash"]
        )
        item["message_count"] = store.count_room_messages(room["room_id"])
        enriched.append(item)
    return {
        "ok": True,
        "count": len(enriched),
        "rooms": enriched,
    }


@router.get("/{room_id}")
def get_room(room_id: str, request: Request) -> dict[str, Any]:
    """Fetch a persisted room, its real W(q, t) compilation summary, and full message log."""
    store = _get_store(request)
    room = store.get_voice_room(room_id)
    if room is None:
        raise HTTPException(status_code=404, detail=f"room '{room_id}' not found")
    messages = store.list_room_messages(room_id)
    summary = summarize_world_model(room["world_model"], room["world_manifest_hash"])
    return {
        "ok": True,
        "room": room,
        "world_model": room["world_model"],
        "world_model_summary": summary,
        "messages": messages,
    }


@router.post("/{room_id}/end")
def end_room(room_id: str, request: Request) -> dict[str, Any]:
    """Mark a discussion room ended and persist ``ended_at`` in SQLite."""
    store = _get_store(request)
    updated = store.end_voice_room(room_id)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"room '{room_id}' not found")
    return {
        "ok": True,
        "room": updated,
    }


@router.post("/{room_id}/messages")
async def post_room_message(
    room_id: str,
    payload: RoomMessageIn,
    request: Request,
) -> dict[str, Any]:
    """Persist a human or participant message in SQLite and broadcast ``room.message`` via SSE."""
    store = _get_store(request)
    room = store.get_voice_room(room_id)
    if room is None:
        raise HTTPException(status_code=404, detail=f"room '{room_id}' not found")

    saved = store.add_room_message(
        {
            "message_id": f"msg_{uuid.uuid4().hex[:12]}",
            "room_id": room_id,
            "sender_key": payload.resolved_sender_key(),
            "sender_name": payload.resolved_speaker_name(),
            "role": payload.resolved_role(),
            "content": payload.resolved_content(),
            "provider": payload.provider.strip(),
            "model": payload.model.strip(),
            "nostr_event_id": payload.nostr_event_id.strip(),
            "created_at": utc_now_iso(),
        }
    )
    broker = get_room_broker(request)
    delivered = broker.publish(room_id, "room.message", saved)
    return {
        "ok": True,
        "message": saved,
        "delivered_subscribers": delivered,
    }


@router.get("/{room_id}/stream")
async def stream_room_events(room_id: str, request: Request) -> StreamingResponse:
    """Server-Sent Events stream delivering real-time ``room.message`` broadcasts."""
    store = _get_store(request)
    if store.get_voice_room(room_id) is None:
        raise HTTPException(status_code=404, detail="Room not found")

    broker = get_room_broker(request)
    queue = broker.subscribe(room_id)

    async def event_generator() -> AsyncIterator[str]:
        try:
            yield _format_room_sse(
                "connected",
                {
                    "room_id": room_id,
                    "connected_at": datetime.now(UTC).isoformat(),
                },
            )
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event_name, data = await asyncio.wait_for(
                        queue.get(),
                        timeout=ROOM_HEARTBEAT_INTERVAL_SECONDS,
                    )
                    yield _format_room_sse(event_name, data)
                except TimeoutError:
                    yield ": keepalive\n\n"
        except asyncio.CancelledError:
            raise
        finally:
            broker.unsubscribe(room_id, queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
