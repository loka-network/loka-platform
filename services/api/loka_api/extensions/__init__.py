"""Non-invasive extension routers and state wiring for Loka Platform API."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .agents import router as agents_router
from .auth import router as auth_router
from .calls import CallBroker
from .calls import router as calls_router
from .invites import router as invites_router
from .nostr import router as nostr_router
from .people import router as people_router
from .storage import ExtensionStore
from .training import router as training_router

DEFAULT_CORS_ORIGINS: list[str] = [
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:8081",
    "http://localhost:8081",
    "http://127.0.0.1:19006",
    "http://localhost:19006",
    "*",
]


def resolve_cors_origins() -> list[str]:
    """Read comma-separated ``LOKA_CORS_ORIGINS`` env var or return defaults."""
    raw = os.environ.get("LOKA_CORS_ORIGINS", "").strip()
    if not raw:
        return list(DEFAULT_CORS_ORIGINS)
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or list(DEFAULT_CORS_ORIGINS)


def register_extensions(app: FastAPI) -> None:
    """Attach CORS, isolated extension storage/broker state, and extension routers."""
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolve_cors_origins(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.ext_store = ExtensionStore()
    app.state.call_broker = CallBroker()
    app.include_router(people_router)
    app.include_router(nostr_router)
    app.include_router(calls_router)
    app.include_router(auth_router)
    app.include_router(invites_router)
    app.include_router(training_router)
    app.include_router(agents_router)

    corpus_dir = Path(
        os.environ.get(
            "LOKA_CORPUS_DIR",
            "/Users/apple/.gemini/antigravity/scratch/lokachat-twin-demo",
        )
    )
    portraits_dir = corpus_dir / "portraits"
    if portraits_dir.is_dir():
        app.mount("/portraits", StaticFiles(directory=str(portraits_dir)), name="portraits")


__all__ = [
    "CallBroker",
    "DEFAULT_CORS_ORIGINS",
    "ExtensionStore",
    "agents_router",
    "auth_router",
    "calls_router",
    "invites_router",
    "nostr_router",
    "people_router",
    "register_extensions",
    "resolve_cors_origins",
    "training_router",
]
