"""Twin training library endpoints for capturing user and twin/agent conclusions."""

from __future__ import annotations

import hashlib
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from .storage import ExtensionStore, utc_now_iso

router = APIRouter(prefix="/api/v1/twin", tags=["training"])


class TrainingEntryIn(BaseModel):
    source: Literal["user", "twin", "agent"]
    speaker: str = Field(..., min_length=1)
    conclusion: str = Field(..., min_length=1)
    raw_text: str | None = None


class TwinTrainingRequest(BaseModel):
    user_id: str = Field(default="me", min_length=1)
    twin_name: str = Field(default="Nora", min_length=1)
    room_id: str = Field(..., min_length=1)
    topic: str = Field(..., min_length=1)
    mode: str = Field(default="builders", min_length=1)
    entries: list[TrainingEntryIn] = Field(default_factory=list)


def _get_store(request: Request) -> ExtensionStore:
    store: ExtensionStore = request.app.state.ext_store
    return store


def _compute_memory_id(
    *,
    user_id: str,
    room_id: str,
    source: str,
    speaker: str,
    conclusion: str,
) -> str:
    canonical = "|".join(
        [
            user_id.strip(),
            room_id.strip(),
            source.strip().lower(),
            speaker.strip().lower(),
            " ".join(conclusion.strip().lower().split()),
        ]
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"mem_{digest}"


@router.post("/training")
def ingest_twin_training(payload: TwinTrainingRequest, request: Request) -> dict[str, Any]:
    """Deduplicate and persist user + twin/agent conclusions in reverse chronological order."""
    user_id = payload.user_id.strip()
    twin_name = payload.twin_name.strip()
    room_id = payload.room_id.strip()
    topic = payload.topic.strip()
    mode = payload.mode.strip()

    records: list[dict[str, Any]] = []
    for item in payload.entries:
        conclusion = item.conclusion.strip()
        speaker = item.speaker.strip()
        if not conclusion or not speaker:
            continue
        memory_id = _compute_memory_id(
            user_id=user_id,
            room_id=room_id,
            source=item.source,
            speaker=speaker,
            conclusion=conclusion,
        )
        records.append(
            {
                "memory_id": memory_id,
                "user_id": user_id,
                "twin_name": twin_name,
                "room_id": room_id,
                "topic": topic,
                "mode": mode,
                "source": item.source,
                "speaker": speaker,
                "conclusion": conclusion,
                "raw_text": item.raw_text,
                "created_at": utc_now_iso(),
            }
        )

    store = _get_store(request)
    added, total_memories, entries = store.add_twin_training_entries(
        user_id=user_id,
        records=records,
    )
    return {
        "ok": True,
        "added": added,
        "total_memories": total_memories,
        "entries": entries,
    }


@router.get("/training")
def get_twin_training(
    request: Request,
    user_id: str = Query(default="me", min_length=1),
    limit: int = Query(default=50, ge=1, le=500),
) -> dict[str, Any]:
    """Fetch twin training memories and conclusion counts for ``user_id``."""
    store = _get_store(request)
    total_memories, user_conclusions, twin_conclusions, entries = (
        store.list_twin_training_entries(
            user_id=user_id.strip(),
            limit=limit,
        )
    )
    return {
        "ok": True,
        "total_memories": total_memories,
        "user_conclusions": user_conclusions,
        "twin_conclusions": twin_conclusions,
        "entries": entries,
    }


@router.delete("/training/{entry_id}")
def delete_twin_training_entry(entry_id: str, request: Request) -> dict[str, Any]:
    """Delete a twin training memory entry by id; returns 404 if absent."""
    store = _get_store(request)
    deleted = store.delete_twin_training(entry_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=f"Twin training entry '{entry_id}' not found.",
        )
    return {
        "ok": True,
        "deleted_id": entry_id,
    }
