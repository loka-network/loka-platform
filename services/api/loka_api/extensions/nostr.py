"""Nostr NIP-01 encrypted event receipt & query endpoints.

Server-side strictly verifies the NIP-01 SHA-256 event id digest and persists
the opaque ciphertext envelope without ever parsing, decrypting, or touching
any plaintext payload.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field

from .storage import ExtensionStore, utc_now_iso

router = APIRouter(prefix="/api/v1/nostr", tags=["nostr"])


class NostrEventIn(BaseModel):
    """Standard NIP-01 event payload with optional non-normative metadata."""

    id: str = Field(..., min_length=1)
    pubkey: str = Field(..., min_length=1)
    created_at: int
    kind: int
    tags: list[list[str]] = Field(default_factory=list)
    content: str
    sig: str = ""
    meta: dict[str, Any] = Field(default_factory=dict)
    room_id: str | None = None
    sender_name: str | None = None
    cipher: str | None = None


def compute_nip01_event_id(
    pubkey: str,
    created_at: int,
    kind: int,
    tags: list[list[str]],
    content: str,
) -> str:
    """Compute canonical NIP-01 SHA-256 event id digest."""
    serialized = json.dumps(
        [0, pubkey, created_at, kind, tags, content],
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _get_store(request: Request) -> ExtensionStore:
    store: ExtensionStore = request.app.state.ext_store
    return store


@router.post("/events")
def ingest_nostr_event(event: NostrEventIn, request: Request) -> dict[str, Any]:
    """Verify NIP-01 SHA-256 event id and deduplicate-store the encrypted event envelope."""
    computed_id = compute_nip01_event_id(
        pubkey=event.pubkey,
        created_at=event.created_at,
        kind=event.kind,
        tags=event.tags,
        content=event.content,
    )
    id_verified = computed_id == event.id.lower()
    stored_at = utc_now_iso()

    merged_meta: dict[str, Any] = dict(event.meta)
    for field_name in ("room_id", "sender_name", "cipher"):
        raw_val = getattr(event, field_name)
        if raw_val is not None:
            cleaned_val = raw_val.strip()
            if cleaned_val and not merged_meta.get(field_name):
                merged_meta[field_name] = cleaned_val

    record: dict[str, Any] = {
        "id": event.id,
        "pubkey": event.pubkey,
        "created_at": event.created_at,
        "kind": event.kind,
        "tags": event.tags,
        "content": event.content,  # Stored verbatim; never parsed or decrypted.
        "sig": event.sig,
        "meta": merged_meta,
        "id_verified": id_verified,
        "stored_at": stored_at,
    }

    store = _get_store(request)
    stored, _created, total_stored = store.upsert_nostr_event(record)
    return {
        "ok": True,
        "event_id": stored["id"],
        "id_verified": bool(stored["id_verified"]),
        "stored_at": stored["stored_at"],
        "total_stored": total_stored,
    }


@router.get("/events")
def list_nostr_events(
    request: Request,
    room_id: str | None = Query(default=None),
    pubkey: str | None = Query(default=None),
    kind: int | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
) -> dict[str, Any]:
    """Query stored Nostr events in reverse chronological order."""
    store = _get_store(request)
    events = store.list_nostr_events(
        room_id=room_id,
        pubkey=pubkey,
        kind=kind,
        limit=limit,
    )
    return {
        "count": len(events),
        "events": events,
    }


@router.delete("/events")
def clear_nostr_events(request: Request) -> dict[str, Any]:
    """Clear locally stored Nostr events for the active dev/test session."""
    store = _get_store(request)
    deleted = store.clear_nostr_events()
    return {
        "ok": True,
        "deleted": deleted,
    }
