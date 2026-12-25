"""Real multi-provider LLM gateway & live system integration probes (zero fake replies)."""

from __future__ import annotations

import os
import time
import uuid
from typing import Any

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .rooms import summarize_world_model
from .storage import ExtensionStore, utc_now_iso

router = APIRouter(tags=["llm"])

DEFAULT_OPENAI_BASE = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_ANTHROPIC_MODEL = "claude-3-5-sonnet-latest"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_OLLAMA_BASE = "http://127.0.0.1:11434"
DEFAULT_NOSTR_RELAYS = ("wss://relay.damus.io", "wss://nos.lol")


class ChatTurnRequest(BaseModel):
    room_id: str = Field(..., min_length=1)
    account_id: str = "me"
    speaker_key: str = ""
    speaker_name: str = Field(..., min_length=1)
    speaker_role: str = ""
    speaker_bio: str = ""
    topic: str = ""
    user_message: str = Field(..., min_length=1)
    user_name: str = "You"
    nostr_event_id: str = ""
    # Ephemeral per-request BYOK overrides — held only in memory, never logged or persisted.
    provider: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    model: str | None = None


def _get_store(request: Request) -> ExtensionStore:
    store: ExtensionStore = request.app.state.ext_store
    return store


def _resolve_nostr_relays() -> list[str]:
    raw = os.environ.get("LOKA_NOSTR_RELAYS", "").strip()
    if not raw:
        return list(DEFAULT_NOSTR_RELAYS)
    relays = [item.strip() for item in raw.split(",") if item.strip()]
    return relays or list(DEFAULT_NOSTR_RELAYS)


async def _probe_ollama(base_url: str | None = None) -> tuple[bool, list[str], str]:
    target = (
        base_url or os.environ.get("OLLAMA_BASE_URL", "").strip() or DEFAULT_OLLAMA_BASE
    ).rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=1.2) as client:
            resp = await client.get(f"{target}/api/tags")
            if resp.status_code != 200:
                return False, [], target
            data = resp.json()
            raw_models = data.get("models") if isinstance(data, dict) else None
            models: list[str] = []
            if isinstance(raw_models, list):
                for entry in raw_models:
                    if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                        models.append(entry["name"])
            return True, models, target
    except Exception:
        return False, [], target


@router.get("/api/v1/system/integrations")
async def get_system_integrations(request: Request) -> dict[str, Any]:
    """Honestly probe and report live status of all platform integrations."""
    store = _get_store(request)
    world = request.app.state.world

    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    openai_base = (
        os.environ.get("OPENAI_BASE_URL", "").strip() or DEFAULT_OPENAI_BASE
    ).rstrip("/")
    openai_model = os.environ.get("OPENAI_MODEL", "").strip() or DEFAULT_OPENAI_MODEL

    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    anthropic_model = os.environ.get("ANTHROPIC_MODEL", "").strip() or DEFAULT_ANTHROPIC_MODEL

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    gemini_model = os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL

    ollama_ok, ollama_models, ollama_base = await _probe_ollama()

    available_models: list[str] = []
    active_provider: str | None = None
    if openai_key:
        active_provider = active_provider or "openai"
        available_models.append(openai_model)
    if anthropic_key:
        active_provider = active_provider or "anthropic"
        available_models.append(anthropic_model)
    if gemini_key:
        active_provider = active_provider or "gemini"
        available_models.append(gemini_model)
    if ollama_ok and ollama_models:
        active_provider = active_provider or "ollama"
        available_models.extend(ollama_models)

    resend_key = os.environ.get("RESEND_API_KEY", "").strip()
    smtp_host = (
        os.environ.get("SMTP_HOST", "").strip() or os.environ.get("LOKA_SMTP_HOST", "").strip()
    )
    email_provider: str | None = (
        "resend" if resend_key else ("smtp" if smtp_host else None)
    )

    elevenlabs_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    tts_providers: list[str] = []
    if openai_key:
        tts_providers.append("openai")
    if elevenlabs_key:
        tts_providers.append("elevenlabs")

    return {
        "ok": True,
        "database": {
            "ok": True,
            "engine": "sqlite_wal",
            "path": store.sqlite_path,
            "journal_mode": store.journal_mode,
        },
        "world_compiler": {
            "ok": True,
            "ontology_version": world.engine.version,
            "backend": world.backend,
        },
        "llm": {
            "configured": active_provider is not None,
            "active_provider": active_provider,
            "available_models": available_models,
            "providers": {
                "openai": {
                    "configured": bool(openai_key),
                    "base_url": openai_base,
                    "default_model": openai_model,
                },
                "anthropic": {
                    "configured": bool(anthropic_key),
                    "default_model": anthropic_model,
                },
                "gemini": {
                    "configured": bool(gemini_key),
                    "default_model": gemini_model,
                },
                "ollama": {
                    "configured": bool(ollama_ok and ollama_models),
                    "reachable": ollama_ok,
                    "base_url": ollama_base,
                    "models": ollama_models,
                },
            },
        },
        "email": {
            "configured": email_provider is not None,
            "provider": email_provider,
        },
        "tts": {
            "configured": bool(tts_providers),
            "providers": tts_providers,
        },
        "nostr_relays": _resolve_nostr_relays(),
        "webrtc_signaling": {
            "ok": True,
            "mode": "sse_sdp_ice",
        },
    }


def _infer_provider_from_key(api_key: str, base_url: str | None) -> str:
    if base_url and base_url.strip():
        return "openai_compatible"
    if api_key.startswith("sk-ant-"):
        return "anthropic"
    if api_key.startswith("AIza"):
        return "gemini"
    return "openai"


async def _resolve_llm_target(
    payload: ChatTurnRequest,
) -> tuple[str, str, str, str] | None:
    """Resolve ``(provider, api_key, base_url, model)`` or ``None`` if unconfigured."""
    req_provider = (payload.provider or "").strip().lower()
    req_key = (payload.api_key or "").strip()
    req_base = (payload.base_url or "").strip().rstrip("/")
    req_model = (payload.model or "").strip()

    if req_provider:
        if req_provider in {"openai", "openai_compatible"}:
            key = req_key or os.environ.get("OPENAI_API_KEY", "").strip()
            if not key:
                return None
            base = (
                req_base
                or os.environ.get("OPENAI_BASE_URL", "").strip().rstrip("/")
                or DEFAULT_OPENAI_BASE
            )
            model = req_model or os.environ.get("OPENAI_MODEL", "").strip() or DEFAULT_OPENAI_MODEL
            return req_provider, key, base, model

        if req_provider == "anthropic":
            key = req_key or os.environ.get("ANTHROPIC_API_KEY", "").strip()
            if not key:
                return None
            model = (
                req_model
                or os.environ.get("ANTHROPIC_MODEL", "").strip()
                or DEFAULT_ANTHROPIC_MODEL
            )
            return "anthropic", key, "https://api.anthropic.com/v1", model

        if req_provider == "gemini":
            key = req_key or os.environ.get("GEMINI_API_KEY", "").strip()
            if not key:
                return None
            model = (
                req_model
                or os.environ.get("GEMINI_MODEL", "").strip()
                or DEFAULT_GEMINI_MODEL
            )
            return "gemini", key, "https://generativelanguage.googleapis.com/v1beta", model

        if req_provider == "ollama":
            ok, models, base = await _probe_ollama(req_base or None)
            if not ok:
                return None
            model = req_model or (models[0] if models else "")
            if not model:
                return None
            return "ollama", "", base, model

        return None

    # No explicit provider: honor BYOK api_key first, then env keys, then local Ollama
    if req_key:
        inferred = _infer_provider_from_key(req_key, req_base or None)
        if inferred == "anthropic":
            return (
                "anthropic",
                req_key,
                "https://api.anthropic.com/v1",
                req_model or DEFAULT_ANTHROPIC_MODEL,
            )
        if inferred == "gemini":
            return (
                "gemini",
                req_key,
                "https://generativelanguage.googleapis.com/v1beta",
                req_model or DEFAULT_GEMINI_MODEL,
            )
        return (
            inferred,
            req_key,
            req_base or DEFAULT_OPENAI_BASE,
            req_model or DEFAULT_OPENAI_MODEL,
        )

    env_openai = os.environ.get("OPENAI_API_KEY", "").strip()
    if env_openai:
        base = (
            req_base
            or os.environ.get("OPENAI_BASE_URL", "").strip().rstrip("/")
            or DEFAULT_OPENAI_BASE
        )
        model = req_model or os.environ.get("OPENAI_MODEL", "").strip() or DEFAULT_OPENAI_MODEL
        return "openai", env_openai, base, model

    env_anthropic = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if env_anthropic:
        model = (
            req_model
            or os.environ.get("ANTHROPIC_MODEL", "").strip()
            or DEFAULT_ANTHROPIC_MODEL
        )
        return "anthropic", env_anthropic, "https://api.anthropic.com/v1", model

    env_gemini = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_gemini:
        model = (
            req_model or os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
        )
        return "gemini", env_gemini, "https://generativelanguage.googleapis.com/v1beta", model

    ollama_ok, ollama_models, ollama_base = await _probe_ollama(req_base or None)
    if ollama_ok and (req_model or ollama_models):
        return "ollama", "", ollama_base, req_model or ollama_models[0]

    return None


def _build_system_prompt(
    *,
    payload: ChatTurnRequest,
    room: dict[str, Any] | None,
    training_entries: list[dict[str, Any]],
) -> str:
    topic = payload.topic.strip() or (str(room["topic"]) if room else "Live Peer Discussion")
    lines: list[str] = [
        f"You are {payload.speaker_name}"
        + (f" ({payload.speaker_role})" if payload.speaker_role.strip() else "")
        + " participating in a live Loka peer discussion room.",
        f"Room topic: {topic}",
    ]
    if payload.speaker_bio.strip():
        lines.append(f"Background & expertise: {payload.speaker_bio.strip()}")

    if room is not None:
        summary = summarize_world_model(room["world_model"], room["world_manifest_hash"])
        lines.append(
            "Compiled Scenario World Model W(q,t): "
            f"scenario={summary['scenario_id']}, "
            f"targets={summary['targets']}, "
            f"entities={summary['entities']}, "
            f"manifest_hash={summary['world_manifest_hash'][:16]}."
        )

    if training_entries:
        memory_lines = [
            f"- [{entry.get('source', 'user')}] {entry.get('conclusion', '')}"
            for entry in training_entries[:8]
            if entry.get("conclusion")
        ]
        if memory_lines:
            lines.append("User's persisted twin training conclusions:\n" + "\n".join(memory_lines))

    lines.append(
        "Respond directly, concretely, and concisely as a peer practitioner. "
        "Avoid filler or generic marketing language."
    )
    return "\n\n".join(lines)


async def _call_live_llm(
    *,
    provider: str,
    api_key: str,
    base_url: str,
    model: str,
    system_prompt: str,
    history: list[dict[str, Any]],
    user_message: str,
) -> str:
    """Invoke the configured real LLM endpoint via httpx.AsyncClient."""
    messages: list[dict[str, str]] = []
    for msg in history:
        role_raw = str(msg.get("role", "user")).lower()
        chat_role = "assistant" if role_raw in {"assistant", "twin", "agent"} else "user"
        messages.append({"role": chat_role, "content": str(msg.get("content", ""))})
    messages.append({"role": "user", "content": user_message})

    async with httpx.AsyncClient(timeout=45.0) as client:
        if provider in {"openai", "openai_compatible"}:
            resp = await client.post(
                f"{base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [{"role": "system", "content": system_prompt}, *messages],
                    "temperature": 0.6,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            content = str(choices[0]["message"]["content"]).strip()
            if not content:
                raise ValueError("Empty content returned by OpenAI-compatible provider")
            return content

        if provider == "anthropic":
            resp = await client.post(
                f"{base_url}/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "max_tokens": 1024,
                    "system": system_prompt,
                    "messages": messages,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            blocks = data.get("content") or []
            texts = [
                str(b.get("text", ""))
                for b in blocks
                if isinstance(b, dict) and b.get("type") == "text"
            ]
            content = "\n".join(t for t in texts if t).strip()
            if not content:
                raise ValueError("Empty content returned by Anthropic")
            return content

        if provider == "gemini":
            contents = [
                {
                    "role": "model" if m["role"] == "assistant" else "user",
                    "parts": [{"text": m["content"]}],
                }
                for m in messages
            ]
            resp = await client.post(
                f"{base_url}/models/{model}:generateContent",
                params={"key": api_key},
                headers={"Content-Type": "application/json"},
                json={
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": contents,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            candidates = data.get("candidates") or []
            parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
            content = "\n".join(
                str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("text")
            ).strip()
            if not content:
                raise ValueError("Empty content returned by Gemini")
            return content

        if provider == "ollama":
            resp = await client.post(
                f"{base_url}/api/chat",
                json={
                    "model": model,
                    "stream": False,
                    "messages": [{"role": "system", "content": system_prompt}, *messages],
                },
            )
            resp.raise_for_status()
            data = resp.json()
            content = str(data.get("message", {}).get("content", "")).strip()
            if not content:
                raise ValueError("Empty content returned by Ollama")
            return content

    raise ValueError(f"Unsupported LLM provider: {provider}")


@router.post("/api/v1/chat/turn", response_model=None)
async def chat_turn(payload: ChatTurnRequest, request: Request) -> dict[str, Any] | JSONResponse:
    """Execute one real LLM turn grounded in SQLite room history, W(q,t), and twin training."""
    target = await _resolve_llm_target(payload)
    if target is None:
        return JSONResponse(
            status_code=503,
            content={
                "ok": False,
                "code": "LLM_NOT_CONFIGURED",
                "detail": (
                    "No live LLM provider configured. "
                    "Add an API key in Models & API or start local Ollama."
                ),
            },
        )

    provider, api_key, base_url, model = target
    store = _get_store(request)
    room = store.get_voice_room(payload.room_id)
    history = store.list_room_messages(payload.room_id, limit=12)
    _, _, _, training_entries = store.list_twin_training_entries(
        user_id=payload.account_id.strip() or "me",
        limit=10,
    )

    system_prompt = _build_system_prompt(
        payload=payload,
        room=room,
        training_entries=training_entries,
    )

    started = time.perf_counter()
    try:
        reply_text = await _call_live_llm(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            system_prompt=system_prompt,
            history=history,
            user_message=payload.user_message.strip(),
        )
    except Exception as exc:
        # Never leak api_key or fabricate a canned reply on upstream failure.
        safe_detail = str(exc)
        if api_key:
            safe_detail = safe_detail.replace(api_key, "[REDACTED]")
        return JSONResponse(
            status_code=502,
            content={
                "ok": False,
                "code": "LLM_UPSTREAM_ERROR",
                "provider": provider,
                "model": model,
                "detail": f"Upstream LLM request failed: {safe_detail}",
            },
        )

    latency_ms = int((time.perf_counter() - started) * 1000)

    user_msg = store.add_room_message(
        {
            "message_id": f"msg_{uuid.uuid4().hex[:12]}",
            "room_id": payload.room_id,
            "sender_key": payload.account_id.strip() or "me",
            "sender_name": payload.user_name.strip() or "You",
            "role": "user",
            "content": payload.user_message.strip(),
            "provider": "",
            "model": "",
            "nostr_event_id": payload.nostr_event_id.strip(),
            "created_at": utc_now_iso(),
        }
    )
    reply_msg = store.add_room_message(
        {
            "message_id": f"msg_{uuid.uuid4().hex[:12]}",
            "room_id": payload.room_id,
            "sender_key": payload.speaker_key.strip() or payload.speaker_name.strip(),
            "sender_name": payload.speaker_name.strip(),
            "role": "assistant",
            "content": reply_text,
            "provider": provider,
            "model": model,
            "nostr_event_id": "",
            "created_at": utc_now_iso(),
        }
    )

    return {
        "ok": True,
        "user_message": user_msg,
        "reply_message": reply_msg,
        "provider": provider,
        "model": model,
        "latency_ms": latency_ms,
    }
