"""Browser speech adapter for AivyOS engines. Conversation stays in the twin."""

from __future__ import annotations

import io
import logging
import os
import shutil
import subprocess
import wave
from collections.abc import Callable
from functools import lru_cache
from threading import Semaphore
from time import perf_counter
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

Language = Literal["zh", "en"]
FORMATS = {"audio/webm": "matroska", "audio/ogg": "ogg", "audio/mp4": "mov",
           "audio/wav": "wav", "audio/x-wav": "wav"}
MAX_BYTES = 5_000_000
SAMPLE_RATE = 16_000
MAX_SECONDS = 30
TTS_BACKENDS = ("cosyvoice", "doubao", "edge-tts")
_asr_slot = Semaphore(1)
_tts_slot = Semaphore(1)
log = logging.getLogger(__name__)


class SpeechUnavailable(RuntimeError):
    pass


class InvalidAudio(ValueError):
    pass


class Speak(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    language: Language = "zh"


def _enabled() -> bool:
    return os.getenv("LOKA_TWIN_SPEECH") == "1"


def _tts_backend() -> str:
    return os.getenv("LOKA_TWIN_TTS", "").lower()


def _ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise SpeechUnavailable("ffmpeg is unavailable")
    return path


def _pcm(data: bytes, demuxer: str) -> bytes:
    try:
        decoded = subprocess.run(
            [_ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "1",
             "-protocol_whitelist", "pipe", "-f", demuxer, "-i", "pipe:0",
             "-map", "0:a:0", "-t", str(MAX_SECONDS + 1), "-ac", "1", "-ar", str(SAMPLE_RATE),
             "-c:a", "pcm_s16le", "-f", "s16le", "pipe:1"],
            input=data, capture_output=True, timeout=15, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise InvalidAudio("Audio could not be decoded") from exc
    max_pcm_bytes = SAMPLE_RATE * 2 * MAX_SECONDS
    if decoded.returncode or not decoded.stdout or len(decoded.stdout) > max_pcm_bytes:
        raise InvalidAudio("Audio is unreadable or longer than 30 seconds")
    return decoded.stdout


@lru_cache(maxsize=2)
def _asr(lang: Language) -> Any:
    from aivyos_core.asr.funasr_backend import FunASRBackend

    return FunASRBackend(model=os.getenv("LOKA_TWIN_ASR_MODEL", "sensevoice-small"),
                         language=lang, device=os.getenv("LOKA_TWIN_ASR_DEVICE", "cpu"))


@lru_cache(maxsize=6)
def _tts(backend: str, lang: Language) -> Any:
    from aivyos_core.tts.manager import create_tts

    cfg = {"backend": backend}
    voice = os.getenv(f"LOKA_TWIN_TTS_VOICE_{lang.upper()}")
    if voice:
        cfg["voice"] = voice
    elif backend == "edge-tts" and lang == "en":
        cfg["voice"] = "en-US-JennyNeural"
    model = os.getenv("LOKA_TWIN_TTS_MODEL")
    if model:
        cfg["model"] = model
    engine = create_tts(cfg)
    if "mock" in engine.name:
        raise SpeechUnavailable("Configured speech engine is unavailable")
    return engine


def transcribe(data: bytes, mime: str, lang: Language) -> dict[str, Any]:
    pcm = _pcm(data, FORMATS[mime])
    start = perf_counter()
    result = _asr(lang).transcribe(pcm, sample_rate=SAMPLE_RATE)
    return {"text": result.text.strip(), "asr_ms": round((perf_counter() - start) * 1000)}


def synthesize(text: str, lang: Language, backend: str) -> tuple[bytes, int]:
    start = perf_counter()
    result = _tts(backend, lang).synthesize(text)
    if (not result.pcm or result.sample_rate <= 0 or "mock" in result.backend
            or (result.meta or {}).get("fallback")):
        raise SpeechUnavailable("No usable speech was synthesized")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(result.sample_rate)
        audio.writeframes(result.pcm)
    return buffer.getvalue(), round((perf_counter() - start) * 1000)


async def _limited(slot: Semaphore, fn: Callable[..., Any], *args: Any) -> Any:
    if not slot.acquire(blocking=False):
        raise HTTPException(429, "Speech service is busy")
    try:
        return await run_in_threadpool(fn, *args)
    except InvalidAudio as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        log.warning("Speech operation failed (%s)", type(exc).__name__)
        raise HTTPException(503, "Speech engine unavailable") from exc
    finally:
        slot.release()


def router(twin_or_404: Callable[[str], Any]) -> APIRouter:
    routes = APIRouter(prefix="/v1/twins/{twin_id}/speech", tags=["speech"])

    @routes.get("")
    def capabilities(twin_id: str) -> dict[str, bool]:
        twin_or_404(twin_id)
        return {"transcribe": _enabled(), "speak": _enabled() and _tts_backend() in TTS_BACKENDS}

    @routes.post("/transcribe")
    async def recognize(
        twin_id: str, request: Request, language: Language = "zh",
    ) -> dict[str, Any]:
        twin_or_404(twin_id)
        if not _enabled():
            raise HTTPException(503, "Speech recognition is disabled")
        mime = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if mime not in FORMATS:
            raise HTTPException(415, "Unsupported audio format")
        audio = bytearray()
        async for chunk in request.stream():
            if len(audio) + len(chunk) > MAX_BYTES:
                raise HTTPException(413, "Audio is too large")
            audio.extend(chunk)
        if not audio:
            raise HTTPException(422, "Audio is empty")
        return await _limited(_asr_slot, transcribe, bytes(audio), mime, language)

    @routes.post("/speak")
    async def speak(twin_id: str, body: Speak) -> Response:
        twin_or_404(twin_id)
        backend = _tts_backend()
        if not _enabled() or backend not in TTS_BACKENDS:
            raise HTTPException(503, "Speech playback is disabled")
        text = body.text.strip()
        if not text:
            raise HTTPException(422, "Text is empty")
        audio, duration = await _limited(_tts_slot, synthesize, text, body.language, backend)
        return Response(audio, media_type="audio/wav", headers={
            "Server-Timing": f"tts;dur={duration}", "Cache-Control": "no-store",
        })

    return routes
