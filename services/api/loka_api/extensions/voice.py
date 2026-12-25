"""Live neural TTS, Whisper STT proxy, and OpenAI Realtime WebRTC session token gateway."""

from __future__ import annotations

import email.parser
import email.policy
import os
from typing import Any

import httpx
from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/v1/voice", tags=["voice"])

DEFAULT_OPENAI_BASE = "https://api.openai.com/v1"
DEFAULT_OPENAI_TTS_MODEL = "tts-1"
DEFAULT_REALTIME_MODEL = "gpt-4o-realtime-preview-2024-12-17"
DEFAULT_ELEVENLABS_VOICE = "21m00Tcm4TlvDq8ikWAM"  # Rachel
MAX_STT_UPLOAD_BYTES = 25 * 1024 * 1024

_AUDIO_EXT_MIME: dict[str, str] = {
    ".m4a": "audio/m4a",
    ".mp3": "audio/mpeg",
    ".webm": "audio/webm",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
}


def _openai_base_url() -> str:
    return (os.environ.get("OPENAI_BASE_URL", "").strip() or DEFAULT_OPENAI_BASE).rstrip("/")


def _infer_audio_mime(filename: str, part_mime: str) -> str:
    clean_mime = part_mime.strip().lower()
    if clean_mime and clean_mime != "text/plain":
        return clean_mime
    lower_name = filename.strip().lower()
    for ext, mime in _AUDIO_EXT_MIME.items():
        if lower_name.endswith(ext):
            return mime
    return "application/octet-stream"


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4096)
    voice: str = "alloy"
    provider: str | None = None
    api_key: str | None = None
    model: str | None = None


class RealtimeSessionRequest(BaseModel):
    model: str = DEFAULT_REALTIME_MODEL
    voice: str = "alloy"
    instructions: str | None = None
    api_key: str | None = None


def _parse_multipart_audio(
    content_type: str,
    raw_body: bytes,
) -> tuple[str, bytes, str, str | None, str]:
    """Parse ``multipart/form-data`` using stdlib email parser (zero third-party dependency).

    Returns ``(filename, audio_bytes, audio_mime, language, model)``.
    """
    if not content_type.lower().startswith("multipart/form-data"):
        raise HTTPException(
            status_code=400,
            detail="Content-Type must be multipart/form-data with an audio 'file' field",
        )
    try:
        header_block = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode(
            "latin-1"
        )
    except UnicodeEncodeError as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid non-ASCII characters in Content-Type header",
        ) from exc
    message = email.parser.BytesParser(policy=email.policy.default).parsebytes(
        header_block + raw_body
    )
    if not message.is_multipart():
        raise HTTPException(status_code=400, detail="Invalid multipart/form-data payload")

    filename = "audio.webm"
    audio_bytes = b""
    audio_mime = "audio/webm"
    language: str | None = None
    model = "whisper-1"

    for part in message.iter_parts():
        field_name = part.get_param("name", header="content-disposition")
        if not isinstance(field_name, str):
            continue
        payload = part.get_payload(decode=True)
        raw_bytes = payload if isinstance(payload, bytes) else b""
        if field_name == "file":
            audio_bytes = raw_bytes
            part_filename = part.get_filename()
            if isinstance(part_filename, str) and part_filename.strip():
                filename = part_filename.strip()
            part_mime = part.get_content_type()
            audio_mime = _infer_audio_mime(
                filename, part_mime if isinstance(part_mime, str) else ""
            )
        elif field_name == "language":
            val = raw_bytes.decode("utf-8", errors="ignore").strip()
            language = val or None
        elif field_name == "model":
            val = raw_bytes.decode("utf-8", errors="ignore").strip()
            if val:
                model = val

    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Missing non-empty 'file' audio upload")

    return filename, audio_bytes, audio_mime, language, model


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


@router.post("/stt", response_model=None)
async def transcribe_audio(
    request: Request,
    x_openai_api_key: str | None = Header(default=None, alias="X-OpenAI-API-Key"),
) -> dict[str, Any] | JSONResponse:
    """Proxy uploaded audio bytes to OpenAI Whisper STT, or return honest 503 if unconfigured."""
    content_length_raw = request.headers.get("content-length", "").strip()
    if content_length_raw.isdigit() and int(content_length_raw) > MAX_STT_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded audio exceeds 25MB limit")

    api_key = (x_openai_api_key or "").strip() or os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return JSONResponse(
            status_code=503,
            content={
                "ok": False,
                "code": "STT_NOT_CONFIGURED",
                "message": (
                    "Configure OPENAI_API_KEY (or pass X-OpenAI-API-Key) "
                    "to enable Whisper speech-to-text."
                ),
            },
        )

    raw_body = await request.body()
    if len(raw_body) > MAX_STT_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded audio exceeds 25MB limit")

    content_type = request.headers.get("content-type", "")
    filename, audio_bytes, audio_mime, language, model = _parse_multipart_audio(
        content_type, raw_body
    )

    stt_url = (
        os.environ.get("STT_API_URL", "").strip()
        or f"{_openai_base_url()}/audio/transcriptions"
    )
    form_data: dict[str, str] = {"model": model}
    if language:
        form_data["language"] = language

    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(
                stt_url,
                headers={"Authorization": f"Bearer {api_key}"},
                data=form_data,
                files={"file": (filename, audio_bytes, audio_mime)},
            )
            resp.raise_for_status()
            data = resp.json()
            text = str(data.get("text", "")).strip() if isinstance(data, dict) else ""
    except Exception as exc:
        safe = str(exc).replace(api_key, "[REDACTED]")
        return JSONResponse(
            status_code=502,
            content={
                "ok": False,
                "code": "STT_UPSTREAM_ERROR",
                "message": f"Upstream Whisper STT request failed: {safe}",
            },
        )

    return {
        "ok": True,
        "text": text,
        "model": model,
        "provider": "openai_whisper",
    }


@router.post("/realtime-session", response_model=None)
async def create_realtime_session(
    payload: RealtimeSessionRequest,
    x_openai_api_key: str | None = Header(default=None, alias="X-OpenAI-API-Key"),
) -> dict[str, Any] | JSONResponse:
    """Mint an ephemeral OpenAI Realtime WebRTC session token, or return honest 503."""
    api_key = (
        (payload.api_key or "").strip()
        or (x_openai_api_key or "").strip()
        or os.environ.get("OPENAI_API_KEY", "").strip()
    )
    if not api_key:
        return JSONResponse(
            status_code=503,
            content={
                "ok": False,
                "code": "REALTIME_NOT_CONFIGURED",
                "message": (
                    "Configure OPENAI_API_KEY (or provide an OpenAI key in Models) "
                    "to launch low-latency WebRTC Realtime Voice."
                ),
            },
        )

    body: dict[str, Any] = {
        "model": payload.model.strip() or DEFAULT_REALTIME_MODEL,
        "voice": payload.voice.strip() or "alloy",
    }
    if payload.instructions and payload.instructions.strip():
        body["instructions"] = payload.instructions.strip()

    realtime_url = f"{_openai_base_url()}/realtime/sessions"
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                realtime_url,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=body,
            )
            resp.raise_for_status()
            session_data: dict[str, Any] = resp.json()
            return session_data
    except Exception as exc:
        safe = str(exc).replace(api_key, "[REDACTED]")
        return JSONResponse(
            status_code=502,
            content={
                "ok": False,
                "code": "REALTIME_UPSTREAM_ERROR",
                "message": f"Upstream OpenAI Realtime session request failed: {safe}",
            },
        )
