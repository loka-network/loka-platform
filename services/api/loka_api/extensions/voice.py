"""Live neural Text-to-Speech gateway (OpenAI TTS & ElevenLabs; honest 503 when unconfigured)."""

from __future__ import annotations

import os

import httpx
from fastapi import APIRouter
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/v1/voice", tags=["voice"])

DEFAULT_OPENAI_BASE = "https://api.openai.com/v1"
DEFAULT_OPENAI_TTS_MODEL = "tts-1"
DEFAULT_ELEVENLABS_VOICE = "21m00Tcm4TlvDq8ikWAM"  # Rachel


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4096)
    voice: str = "alloy"
    provider: str | None = None
    api_key: str | None = None
    model: str | None = None


@router.post("/tts", response_model=None)
async def synthesize_speech(payload: TTSRequest) -> Response:
    """Call OpenAI or ElevenLabs TTS and stream real ``audio/mpeg``, or return honest 503."""
    req_provider = (payload.provider or "").strip().lower()
    req_key = (payload.api_key or "").strip()

    env_openai = os.environ.get("OPENAI_API_KEY", "").strip()
    openai_key = (
        req_key
        if (req_provider == "openai" or not req_provider) and req_key
        else env_openai
    )
    eleven_key = (
        req_key
        if req_provider == "elevenlabs" and req_key
        else os.environ.get("ELEVENLABS_API_KEY", "").strip()
    )

    chosen: str | None = None
    if req_provider == "elevenlabs":
        chosen = "elevenlabs" if eleven_key else None
    elif req_provider == "openai":
        chosen = "openai" if openai_key else None
    else:
        if openai_key:
            chosen = "openai"
        elif eleven_key:
            chosen = "elevenlabs"

    if chosen is None:
        return JSONResponse(
            status_code=503,
            content={
                "ok": False,
                "code": "TTS_NOT_CONFIGURED",
                "detail": (
                    "No live TTS provider configured. "
                    "Set OPENAI_API_KEY or ELEVENLABS_API_KEY (or supply a BYOK key)."
                ),
            },
        )

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            if chosen == "openai":
                base_url = (
                    os.environ.get("OPENAI_BASE_URL", "").strip().rstrip("/")
                    or DEFAULT_OPENAI_BASE
                )
                resp = await client.post(
                    f"{base_url}/audio/speech",
                    headers={
                        "Authorization": f"Bearer {openai_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": payload.model or DEFAULT_OPENAI_TTS_MODEL,
                        "voice": payload.voice.strip() or "alloy",
                        "input": payload.text.strip(),
                        "response_format": "mp3",
                    },
                )
                resp.raise_for_status()
                return Response(content=resp.content, media_type="audio/mpeg")

            voice_id = (
                payload.voice.strip()
                if payload.voice.strip() and payload.voice.strip() != "alloy"
                else DEFAULT_ELEVENLABS_VOICE
            )
            resp = await client.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
                headers={
                    "xi-api-key": eleven_key,
                    "Accept": "audio/mpeg",
                    "Content-Type": "application/json",
                },
                json={
                    "text": payload.text.strip(),
                    "model_id": payload.model or "eleven_multilingual_v2",
                },
            )
            resp.raise_for_status()
            return Response(content=resp.content, media_type="audio/mpeg")
    except Exception as exc:
        safe = str(exc)
        for secret in (openai_key, eleven_key):
            if secret:
                safe = safe.replace(secret, "[REDACTED]")
        return JSONResponse(
            status_code=502,
            content={
                "ok": False,
                "code": "TTS_UPSTREAM_ERROR",
                "provider": chosen,
                "detail": f"Upstream TTS request failed: {safe}",
            },
        )
