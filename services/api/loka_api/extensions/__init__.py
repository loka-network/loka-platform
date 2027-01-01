"""Non-invasive extension routers and SQLite WAL state wiring for Loka Platform API."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .agents import router as agents_router
from .auth import account_compat_router, permissions_router
from .auth import router as auth_router
from .boardy_routes import router as boardy_router
from .calls import CallBroker
from .calls import router as calls_router
from .channel_gateway import router as channel_gateway_router
from .intent_engine import router as intent_engine_router
from .invites import router as invites_router
from .llm_gateway import router as llm_router
from .matchmaker import router as matchmaker_router
from .mcp_server import router as mcp_router
from .nostr import router as nostr_router
from .passport import router as passport_router
from .people import router as people_router
from .reception import router as reception_router
from .rooms import RoomEventBroker
from .rooms import router as rooms_router
from .storage import ExtensionStore
from .training import router as training_router
from .voice import router as voice_router

DEFAULT_CORS_ORIGINS: list[str] = [
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:8081",
    "http://localhost:8081",
    "http://127.0.0.1:19006",
    "http://localhost:19006",
    "*",
]


def load_dotenv_file(env_path: Path | None = None) -> None:
    """Populate unset ``os.environ`` keys from ``.env`` in CWD or repo root when present."""
    candidates: list[Path] = []
    if env_path is not None:
        candidates.append(env_path)
    else:
        candidates.append(Path.cwd() / ".env")
        parents = Path(__file__).resolve().parents
        if len(parents) > 4:
            candidates.append(parents[4] / ".env")
    for path in candidates:
        if not path.is_file():
            continue
        try:
            for raw_line in path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and val and key not in os.environ:
                    os.environ[key] = val
        except OSError:
            continue
        break


def resolve_cors_origins() -> list[str]:
    """Read comma-separated ``LOKA_CORS_ORIGINS`` env var or return defaults."""
    raw = os.environ.get("LOKA_CORS_ORIGINS", "").strip()
    if not raw:
        return list(DEFAULT_CORS_ORIGINS)
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or list(DEFAULT_CORS_ORIGINS)


def register_extensions(app: FastAPI) -> None:
    """Attach CORS, SQLite WAL extension store, CallBroker, and all extension routers."""
    load_dotenv_file()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolve_cors_origins(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.ext_store = ExtensionStore()
    app.state.call_broker = CallBroker()
    app.state.room_broker = RoomEventBroker()
    app.include_router(people_router)
    app.include_router(nostr_router)
    app.include_router(calls_router)
    app.include_router(auth_router)
    app.include_router(permissions_router)
    app.include_router(account_compat_router)
    app.include_router(invites_router)
    app.include_router(training_router)
    app.include_router(agents_router)
    app.include_router(rooms_router)
    app.include_router(llm_router)
    app.include_router(matchmaker_router)
    app.include_router(voice_router)
    app.include_router(passport_router)
    app.include_router(intent_engine_router)
    app.include_router(reception_router)
    app.include_router(mcp_router)
    app.include_router(channel_gateway_router)
    app.include_router(boardy_router)

    package_data_dir = Path(__file__).resolve().parent.parent / "data"
    env_corpus = os.environ.get("LOKA_CORPUS_DIR", "").strip()
    portrait_candidates: list[Path] = []
    if env_corpus:
        portrait_candidates.append(Path(env_corpus) / "portraits")
    portrait_candidates.append(package_data_dir / "portraits")
    portrait_candidates.append(
        Path("/Users/apple/.gemini/antigravity/scratch/lokachat-twin-demo/portraits")
    )
    for portraits_dir in portrait_candidates:
        if portraits_dir.is_dir():
            app.mount("/portraits", StaticFiles(directory=str(portraits_dir)), name="portraits")
            break

    env_legends = os.environ.get("LOKA_LEGENDS_DIR", "").strip()
    legends_candidates: list[Path] = []
    if env_legends:
        legends_candidates.append(Path(env_legends))
    legends_candidates.append(package_data_dir / "legends")
    legends_candidates.append(
        Path("/Users/apple/.gemini/antigravity/scratch/lokachat-frontend/public/legends")
    )
    for legends_dir in legends_candidates:
        if legends_dir.is_dir():
            app.mount("/legends", StaticFiles(directory=str(legends_dir)), name="legends")
            break


__all__ = [
    "CallBroker",
    "DEFAULT_CORS_ORIGINS",
    "ExtensionStore",
    "RoomEventBroker",
    "account_compat_router",
    "agents_router",
    "auth_router",
    "boardy_router",
    "calls_router",
    "channel_gateway_router",
    "intent_engine_router",
    "invites_router",
    "llm_router",
    "load_dotenv_file",
    "matchmaker_router",
    "mcp_router",
    "nostr_router",
    "passport_router",
    "people_router",
    "permissions_router",
    "reception_router",
    "register_extensions",
    "resolve_cors_origins",
    "rooms_router",
    "training_router",
    "voice_router",
]
