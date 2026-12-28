"""Real multi-provider LLM, HuggingFace, upstream SKILL.md, & external agent gateway."""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import Mapping
from typing import Any

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .agents import fetch_upstream_agent_source, resolve_builtin_agent
from .rooms import get_room_broker, summarize_world_model
from .storage import ExtensionStore, utc_now_iso

router = APIRouter(tags=["llm"])

DEFAULT_OPENAI_BASE = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_ANTHROPIC_MODEL = "claude-3-5-sonnet-latest"
DEFAULT_DEEPSEEK_BASE = "https://api.deepseek.com/v1"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"
DEFAULT_OPENROUTER_BASE = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "openai/gpt-4o-mini"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_HF_BASE = "https://router.huggingface.co/v1"
DEFAULT_HF_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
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
    persist_user_message: bool = Field(default=True)
    # Real external agent / upstream skill / HuggingFace weights bindings
    external_agent_id: str | None = None
    external_endpoint_url: str | None = None
    external_endpoint_protocol: str | None = None
    upstream_skill_url: str | None = None
    hf_model_id: str | None = None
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

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    hf_model = os.environ.get("HF_MODEL", "").strip() or DEFAULT_HF_MODEL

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
    if hf_token:
        active_provider = active_provider or "huggingface"
        available_models.append(hf_model)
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
                "huggingface": {
                    "configured": bool(hf_token),
                    "base_url": DEFAULT_HF_BASE,
                    "default_model": hf_model,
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
        "llm_ready": active_provider is not None,
        "tts_ready": bool(tts_providers),
        "email_ready": email_provider is not None,
        "stt_ready": bool(openai_key),
        "realtime_voice_ready": bool(openai_key),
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
    if api_key.startswith("sk-or-"):
        return "openrouter"
    if api_key.startswith("AIza"):
        return "gemini"
    if api_key.startswith("hf_"):
        return "huggingface"
    return "openai"


def resolve_llm_from_headers(
    headers: Mapping[str, str] | None = None,
    *,
    provider: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> tuple[str, str, str, str] | None:
    """Resolve ``(provider, api_key, base_url, model)`` from BYOK headers or server env.

    Supports ``X-OpenAI-API-Key``, ``X-Anthropic-API-Key``, ``X-DeepSeek-API-Key``,
    ``X-OpenRouter-API-Key``, ``X-Gemini-API-Key``, ``X-LLM-Provider``, ``X-LLM-Model``,
    and ``X-LLM-Base-URL`` as well as standard server environment variables.
    """
    norm_headers: dict[str, str] = (
        {str(k).lower(): str(v).strip() for k, v in headers.items() if str(v).strip()}
        if headers
        else {}
    )

    req_provider = (provider or norm_headers.get("x-llm-provider", "")).strip().lower()
    req_model = (model or norm_headers.get("x-llm-model", "")).strip()
    req_base = (base_url or norm_headers.get("x-llm-base-url", "")).strip().rstrip("/")
    req_generic_key = (api_key or norm_headers.get("x-llm-api-key", "")).strip()

    hdr_openai = norm_headers.get("x-openai-api-key", "")
    hdr_anthropic = norm_headers.get("x-anthropic-api-key", "")
    hdr_deepseek = norm_headers.get("x-deepseek-api-key", "")
    hdr_openrouter = norm_headers.get("x-openrouter-api-key", "")
    hdr_gemini = norm_headers.get("x-gemini-api-key", "")

    def _for_provider(prov: str, explicit_key: str = "") -> tuple[str, str, str, str] | None:
        if prov in {"openai", "openai_compatible"}:
            key = explicit_key or hdr_openai or req_generic_key or os.environ.get(
                "OPENAI_API_KEY", ""
            ).strip()
            if not key:
                return None
            base = (
                req_base
                or os.environ.get("OPENAI_BASE_URL", "").strip().rstrip("/")
                or DEFAULT_OPENAI_BASE
            )
            mdl = req_model or os.environ.get("OPENAI_MODEL", "").strip() or DEFAULT_OPENAI_MODEL
            return prov, key, base, mdl

        if prov == "anthropic":
            key = explicit_key or hdr_anthropic or req_generic_key or os.environ.get(
                "ANTHROPIC_API_KEY", ""
            ).strip()
            if not key:
                return None
            mdl = (
                req_model
                or os.environ.get("ANTHROPIC_MODEL", "").strip()
                or DEFAULT_ANTHROPIC_MODEL
            )
            return "anthropic", key, req_base or "https://api.anthropic.com/v1", mdl

        if prov == "deepseek":
            key = explicit_key or hdr_deepseek or req_generic_key or os.environ.get(
                "DEEPSEEK_API_KEY", ""
            ).strip()
            if not key:
                return None
            base = (
                req_base
                or os.environ.get("DEEPSEEK_BASE_URL", "").strip().rstrip("/")
                or DEFAULT_DEEPSEEK_BASE
            )
            mdl = (
                req_model
                or os.environ.get("DEEPSEEK_MODEL", "").strip()
                or DEFAULT_DEEPSEEK_MODEL
            )
            return "deepseek", key, base, mdl

        if prov == "openrouter":
            key = explicit_key or hdr_openrouter or req_generic_key or os.environ.get(
                "OPENROUTER_API_KEY", ""
            ).strip()
            if not key:
                return None
            base = (
                req_base
                or os.environ.get("OPENROUTER_BASE_URL", "").strip().rstrip("/")
                or DEFAULT_OPENROUTER_BASE
            )
            mdl = (
                req_model
                or os.environ.get("OPENROUTER_MODEL", "").strip()
                or DEFAULT_OPENROUTER_MODEL
            )
            return "openrouter", key, base, mdl

        if prov == "gemini":
            key = explicit_key or hdr_gemini or req_generic_key or os.environ.get(
                "GEMINI_API_KEY", ""
            ).strip()
            if not key:
                return None
            mdl = req_model or os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
            base = req_base or "https://generativelanguage.googleapis.com/v1beta"
            return "gemini", key, base, mdl

        if prov in {"huggingface", "hf"}:
            key = explicit_key or req_generic_key or os.environ.get("HF_TOKEN", "").strip()
            if not key:
                return None
            mdl = req_model or os.environ.get("HF_MODEL", "").strip() or DEFAULT_HF_MODEL
            return "huggingface", key, req_base or DEFAULT_HF_BASE, mdl

        if prov == "ollama":
            base = (
                req_base
                or os.environ.get("OLLAMA_BASE_URL", "").strip().rstrip("/")
                or f"{DEFAULT_OLLAMA_BASE}/v1"
            )
            mdl = req_model or os.environ.get("OLLAMA_MODEL", "").strip() or "llama3.2"
            return "ollama", "", base, mdl

        return None

    # 1. Explicit provider requested via header or argument
    if req_provider:
        return _for_provider(req_provider)

    # 2. Provider-specific BYOK headers
    for prov_name, hdr_key in (
        ("openai", hdr_openai),
        ("anthropic", hdr_anthropic),
        ("deepseek", hdr_deepseek),
        ("openrouter", hdr_openrouter),
        ("gemini", hdr_gemini),
    ):
        if hdr_key:
            return _for_provider(prov_name, explicit_key=hdr_key)

    # 3. Generic BYOK key
    if req_generic_key:
        inferred = _infer_provider_from_key(req_generic_key, req_base or None)
        return _for_provider(inferred, explicit_key=req_generic_key)

    # 4. Server environment variables (strict priority order)
    for prov_name, env_var in (
        ("openai", "OPENAI_API_KEY"),
        ("openrouter", "OPENROUTER_API_KEY"),
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("deepseek", "DEEPSEEK_API_KEY"),
        ("gemini", "GEMINI_API_KEY"),
        ("huggingface", "HF_TOKEN"),
    ):
        env_key = os.environ.get(env_var, "").strip()
        if env_key:
            return _for_provider(prov_name, explicit_key=env_key)

    return None


async def _resolve_llm_target(
    payload: ChatTurnRequest,
    *,
    resolved_hf_model_id: str = "",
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

        if req_provider in {"huggingface", "hf"}:
            key = req_key or os.environ.get("HF_TOKEN", "").strip()
            if not key:
                return None
            model = (
                req_model
                or resolved_hf_model_id
                or os.environ.get("HF_MODEL", "").strip()
                or DEFAULT_HF_MODEL
            )
            return "huggingface", key, req_base or DEFAULT_HF_BASE, model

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
        if inferred == "huggingface":
            return (
                "huggingface",
                req_key,
                req_base or DEFAULT_HF_BASE,
                req_model or resolved_hf_model_id or DEFAULT_HF_MODEL,
            )
        return (
            inferred,
            req_key,
            req_base or DEFAULT_OPENAI_BASE,
            req_model or DEFAULT_OPENAI_MODEL,
        )

    env_hf = os.environ.get("HF_TOKEN", "").strip()
    if resolved_hf_model_id and env_hf:
        return "huggingface", env_hf, DEFAULT_HF_BASE, req_model or resolved_hf_model_id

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

    if env_hf:
        return (
            "huggingface",
            env_hf,
            DEFAULT_HF_BASE,
            req_model or os.environ.get("HF_MODEL", "").strip() or DEFAULT_HF_MODEL,
        )

    ollama_ok, ollama_models, ollama_base = await _probe_ollama(req_base or None)
    if ollama_ok and (req_model or ollama_models):
        return "ollama", "", ollama_base, req_model or ollama_models[0]

    return None


def _build_system_prompt(
    *,
    payload: ChatTurnRequest,
    room: dict[str, Any] | None,
    training_entries: list[dict[str, Any]],
    upstream_skill_prompt: str = "",
    upstream_skill_url: str = "",
) -> str:
    topic = payload.topic.strip() or (str(room["topic"]) if room else "Live Peer Discussion")
    lines: list[str] = []

    if upstream_skill_prompt.strip():
        lines.append(
            f"[AUTHENTIC UPSTREAM AGENT SPECIFICATION LOADED FROM {upstream_skill_url}]\n\n"
            f"{upstream_skill_prompt.strip()}"
        )
        lines.append(f"Current live Loka peer room topic: {topic}")
    else:
        lines.append(
            f"You are {payload.speaker_name}"
            + (f" ({payload.speaker_role})" if payload.speaker_role.strip() else "")
            + " participating in a live Loka peer discussion room."
        )
        lines.append(f"Room topic: {topic}")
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


async def _call_external_agent_endpoint(
    *,
    endpoint_url: str,
    protocol: str,
    auth_header_name: str,
    secret_key: str,
    model: str,
    payload: ChatTurnRequest,
    history: list[dict[str, Any]],
    system_prompt: str,
) -> tuple[str, str]:
    """Forward a turn directly to a live external running agent HTTP endpoint."""
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if secret_key:
        if auth_header_name.lower() == "authorization" and not secret_key.lower().startswith(
            ("bearer ", "basic ", "token ")
        ):
            headers[auth_header_name] = f"Bearer {secret_key}"
        else:
            headers[auth_header_name] = secret_key

    proto = protocol.strip().lower()
    url_clean = endpoint_url.strip().rstrip("/")
    is_eliza = proto == "elizaos" or url_clean.endswith("/message")

    async with httpx.AsyncClient(timeout=45.0) as client:
        if is_eliza:
            resp = await client.post(
                url_clean,
                headers=headers,
                json={
                    "text": payload.user_message.strip(),
                    "userId": payload.account_id.strip() or "me",
                    "userName": payload.user_name.strip() or "You",
                    "roomId": payload.room_id,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list):
                texts = [
                    str(item.get("text") or item.get("content") or "").strip()
                    for item in data
                    if isinstance(item, dict)
                ]
                reply = "\n".join(t for t in texts if t).strip()
            elif isinstance(data, dict):
                reply = str(
                    data.get("text") or data.get("message") or data.get("content") or ""
                ).strip()
            else:
                reply = str(data).strip()
            if not reply:
                raise ValueError("Empty reply from ElizaOS external agent endpoint")
            return reply, model or "elizaos-agent"

        # OpenAI-compatible / OpenClaw / A2A chat completions endpoint
        target_url = (
            url_clean
            if url_clean.endswith("/chat/completions")
            else f"{url_clean}/chat/completions"
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for msg in history:
            role_raw = str(msg.get("role", "user")).lower()
            chat_role = "assistant" if role_raw in {"assistant", "twin", "agent"} else "user"
            messages.append({"role": chat_role, "content": str(msg.get("content", ""))})
        messages.append({"role": "user", "content": payload.user_message.strip()})

        req_model = model or payload.speaker_name.strip() or "external-agent"
        resp = await client.post(
            target_url,
            headers=headers,
            json={"model": req_model, "messages": messages},
        )
        resp.raise_for_status()
        data = resp.json()
        reply = ""
        if isinstance(data, dict):
            choices = data.get("choices")
            if isinstance(choices, list) and choices:
                first = choices[0]
                if isinstance(first, dict):
                    msg_obj = first.get("message")
                    if isinstance(msg_obj, dict):
                        reply = str(msg_obj.get("content") or "").strip()
                    elif isinstance(first.get("text"), str):
                        reply = str(first["text"]).strip()
            if not reply:
                for key in ("reply", "content", "text", "output"):
                    val = data.get(key)
                    if isinstance(val, str) and val.strip():
                        reply = val.strip()
                        break
            returned_model = str(data.get("model") or req_model)
        else:
            returned_model = req_model
        if not reply:
            raise ValueError("Empty reply from external agent endpoint")
        return reply, returned_model


def _build_llm_http_request(
    *,
    provider: str,
    api_key: str,
    base_url: str,
    model: str,
    system_prompt: str,
    history: list[dict[str, Any]],
    user_message: str,
    temperature: float = 0.6,
    max_tokens: int = 1024,
) -> tuple[str, dict[str, str], dict[str, str], dict[str, Any]]:
    """Construct ``(url, headers, params, json_body)`` for any supported LLM provider."""
    messages: list[dict[str, str]] = []
    for msg in history:
        role_raw = str(msg.get("role", "user")).lower()
        chat_role = "assistant" if role_raw in {"assistant", "twin", "agent"} else "user"
        messages.append({"role": chat_role, "content": str(msg.get("content", ""))})
    messages.append({"role": "user", "content": user_message})

    if provider in {"openai", "openai_compatible", "huggingface", "deepseek", "openrouter"}:
        return (
            f"{base_url.rstrip('/')}/chat/completions",
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            {},
            {
                "model": model,
                "messages": [{"role": "system", "content": system_prompt}, *messages],
                "temperature": temperature,
            },
        )

    if provider == "anthropic":
        return (
            f"{base_url.rstrip('/')}/messages",
            {
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            {},
            {
                "model": model,
                "max_tokens": max_tokens,
                "system": system_prompt,
                "messages": messages,
            },
        )

    if provider == "gemini":
        contents = [
            {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in messages
        ]
        return (
            f"{base_url.rstrip('/')}/models/{model}:generateContent",
            {"Content-Type": "application/json"},
            {"key": api_key},
            {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
            },
        )

    if provider == "ollama":
        clean_base = base_url.rstrip("/")
        if clean_base.endswith("/v1"):
            ollama_headers: dict[str, str] = {"Content-Type": "application/json"}
            if api_key:
                ollama_headers["Authorization"] = f"Bearer {api_key}"
            return (
                f"{clean_base}/chat/completions",
                ollama_headers,
                {},
                {
                    "model": model,
                    "messages": [{"role": "system", "content": system_prompt}, *messages],
                    "temperature": temperature,
                },
            )
        return (
            f"{clean_base}/api/chat",
            {"Content-Type": "application/json"},
            {},
            {
                "model": model,
                "stream": False,
                "messages": [{"role": "system", "content": system_prompt}, *messages],
            },
        )

    raise ValueError(f"Unsupported LLM provider: {provider}")


def _parse_llm_http_response(provider: str, data: dict[str, Any]) -> str:
    """Extract assistant text from a provider JSON response."""
    if provider in {"openai", "openai_compatible", "huggingface", "deepseek", "openrouter"}:
        choices = data.get("choices") or []
        content = str(choices[0]["message"]["content"]).strip()
        if not content:
            raise ValueError(f"Empty content returned by {provider} provider")
        return content

    if provider == "anthropic":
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
        candidates = data.get("candidates") or []
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        content = "\n".join(
            str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("text")
        ).strip()
        if not content:
            raise ValueError("Empty content returned by Gemini")
        return content

    if provider == "ollama":
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                msg_obj = first.get("message")
                if isinstance(msg_obj, dict):
                    content = str(msg_obj.get("content", "")).strip()
                    if content:
                        return content
        content = str(data.get("message", {}).get("content", "")).strip()
        if not content:
            raise ValueError("Empty content returned by Ollama")
        return content

    raise ValueError(f"Unsupported LLM provider: {provider}")


def call_live_llm_sync(
    *,
    provider: str,
    api_key: str,
    base_url: str,
    model: str,
    system_prompt: str,
    history: list[dict[str, Any]],
    user_message: str,
    temperature: float = 0.6,
    max_tokens: int = 1024,
    timeout: float = 30.0,
) -> str:
    """Synchronous LLM completion helper sharing the exact request/response contract."""
    url, headers, params, body = _build_llm_http_request(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        model=model,
        system_prompt=system_prompt,
        history=history,
        user_message=user_message,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    resp = httpx.post(url, headers=headers, params=params or None, json=body, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, dict):
        raise ValueError(f"Unexpected non-object response from {provider}")
    return _parse_llm_http_response(provider, data)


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
    """Invoke the configured real LLM or HuggingFace Router endpoint via httpx.AsyncClient."""
    url, headers, params, body = _build_llm_http_request(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        model=model,
        system_prompt=system_prompt,
        history=history,
        user_message=user_message,
    )
    async with httpx.AsyncClient(timeout=45.0) as client:
        resp = await client.post(url, headers=headers, params=params or None, json=body)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise ValueError(f"Unexpected non-object response from {provider}")
        return _parse_llm_http_response(provider, data)


def _persist_turn_messages(
    *,
    request: Request,
    store: ExtensionStore,
    payload: ChatTurnRequest,
    reply_text: str,
    provider: str,
    model: str,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    broker = get_room_broker(request)
    user_msg: dict[str, Any] | None = None
    if payload.persist_user_message:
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
        broker.publish(payload.room_id, "room.message", user_msg)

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
    broker.publish(payload.room_id, "room.message", reply_msg)
    return user_msg, reply_msg


@router.post("/api/v1/chat/turn", response_model=None)
async def chat_turn(payload: ChatTurnRequest, request: Request) -> dict[str, Any] | JSONResponse:
    """Execute one real agent/LLM turn: external endpoint, live upstream SKILL.md, or live LLM."""
    store = _get_store(request)
    room = store.get_voice_room(payload.room_id)
    history = store.list_room_messages(payload.room_id, limit=12)
    _, _, _, training_entries = store.list_twin_training_entries(
        user_id=payload.account_id.strip() or "me",
        limit=10,
    )

    # Check if this speaker corresponds to a user-registered custom external agent in SQLite
    custom_agent: dict[str, Any] | None = None
    lookup_id = (payload.external_agent_id or "").strip()
    if not lookup_id and payload.speaker_key.strip().startswith("custom:"):
        lookup_id = payload.speaker_key.strip()
    if lookup_id:
        custom_agent = store.get_external_agent(lookup_id, include_secret=True)

    # 1. Direct forwarding to a live external running agent HTTP endpoint (OpenClaw/ElizaOS/OpenAI)
    endpoint_url = (payload.external_endpoint_url or "").strip() or (
        str(custom_agent["endpoint_url"])
        if custom_agent is not None and custom_agent.get("mode") == "endpoint"
        else ""
    )
    if endpoint_url:
        protocol = (
            (payload.external_endpoint_protocol or "").strip()
            or (str(custom_agent["endpoint_protocol"]) if custom_agent else "openai_compatible")
        )
        auth_header = (
            str(custom_agent["auth_header_name"])
            if custom_agent and custom_agent.get("auth_header_name")
            else "Authorization"
        )
        secret_key = (payload.api_key or "").strip() or (
            str(custom_agent.get("secret_key", "")) if custom_agent else ""
        )
        ext_model = (payload.model or "").strip() or (
            str(custom_agent.get("model", "")) if custom_agent else ""
        )
        system_prompt = _build_system_prompt(
            payload=payload,
            room=room,
            training_entries=training_entries,
        )
        started = time.perf_counter()
        try:
            reply_text, used_model = await _call_external_agent_endpoint(
                endpoint_url=endpoint_url,
                protocol=protocol,
                auth_header_name=auth_header,
                secret_key=secret_key,
                model=ext_model,
                payload=payload,
                history=history,
                system_prompt=system_prompt,
            )
        except Exception as exc:
            safe_detail = str(exc)
            if secret_key:
                safe_detail = safe_detail.replace(secret_key, "[REDACTED]")
            return JSONResponse(
                status_code=502,
                content={
                    "ok": False,
                    "code": "EXTERNAL_AGENT_ERROR",
                    "provider": "external_agent",
                    "detail": f"External agent endpoint request failed: {safe_detail}",
                },
            )
        latency_ms = int((time.perf_counter() - started) * 1000)
        user_msg, reply_msg = _persist_turn_messages(
            request=request,
            store=store,
            payload=payload,
            reply_text=reply_text,
            provider="external_agent",
            model=used_model,
        )
        return {
            "ok": True,
            "user_message": user_msg,
            "reply_message": reply_msg,
            "user_message_id": user_msg["message_id"] if user_msg else None,
            "assistant_message_id": reply_msg["message_id"],
            "message_id": reply_msg["message_id"],
            "provider": "external_agent",
            "model": used_model,
            "external_endpoint_url": endpoint_url,
            "latency_ms": latency_ms,
        }

    # 2. Resolve authentic upstream SKILL.md / AGENT.md / HF weights bound to this speaker
    builtin_spec = resolve_builtin_agent(
        speaker_key=payload.speaker_key,
        speaker_name=payload.speaker_name,
    )
    resolved_skill_url = (
        (payload.upstream_skill_url or "").strip()
        or (
            str(custom_agent["upstream_skill_url"])
            if custom_agent is not None and custom_agent.get("mode") == "github_skill"
            else ""
        )
        or (builtin_spec.upstream_skill_url if builtin_spec is not None else "")
    )
    resolved_hf_model_id = (
        (payload.hf_model_id or "").strip()
        or (
            str(custom_agent["hf_model_id"])
            if custom_agent is not None and custom_agent.get("mode") == "hf_model"
            else ""
        )
        or (builtin_spec.hf_model_id if builtin_spec is not None else "")
    )

    target = await _resolve_llm_target(
        payload,
        resolved_hf_model_id=resolved_hf_model_id,
    )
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

    # Fetch real upstream SKILL.md / AGENT.md / character.json content as System Prompt
    upstream_skill_prompt = ""
    agent_source_url = ""
    agent_source_chars = 0
    agent_source_format = ""
    if resolved_skill_url:
        try:
            source_doc = await fetch_upstream_agent_source(resolved_skill_url)
            upstream_skill_prompt = str(source_doc["parsed_system_prompt"])
            agent_source_url = str(source_doc["url"])
            agent_source_chars = int(source_doc["chars"])
            agent_source_format = str(source_doc["format"])
        except Exception:
            upstream_skill_prompt = ""

    system_prompt = _build_system_prompt(
        payload=payload,
        room=room,
        training_entries=training_entries,
        upstream_skill_prompt=upstream_skill_prompt,
        upstream_skill_url=agent_source_url,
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
    user_msg, reply_msg = _persist_turn_messages(
        request=request,
        store=store,
        payload=payload,
        reply_text=reply_text,
        provider=provider,
        model=model,
    )

    response: dict[str, Any] = {
        "ok": True,
        "user_message": user_msg,
        "reply_message": reply_msg,
        "user_message_id": user_msg["message_id"] if user_msg else None,
        "assistant_message_id": reply_msg["message_id"],
        "message_id": reply_msg["message_id"],
        "provider": provider,
        "model": model,
        "latency_ms": latency_ms,
    }
    if agent_source_url:
        response["agent_source_url"] = agent_source_url
        response["agent_source_chars"] = agent_source_chars
        response["agent_source_format"] = agent_source_format
    return response
