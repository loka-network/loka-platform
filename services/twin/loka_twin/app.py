"""The twin backend's HTTP surface.

One pipeline runs the product, and every endpoint either feeds it or reads what it wrote:

    observe → compose → judge → calibrate → decide → seal → (speak) → settle → refit

``POST /v1/contexts`` is the whole of it. Everything the observer uploads goes through those
steps in one request and comes back with a judgment that is already sealed, whether or not the
twin decided to say anything. The reading endpoints exist because the record is the product:
what it said, what it held back, what it got wrong, and how well it knows its own confidence.

Three things this service deliberately does not do, so that they stay visible as decisions:

  * it does not act. The twin speaks; it does not touch files, send messages or spend. The
    whitepaper has an execution system and v1 does not implement it, because the moment a twin
    can act, ``permissions`` stops being a thing we display and becomes a thing we enforce, and
    that is a different security posture than this service was reviewed under.
  * it does not settle with a model. Checkable conditions are checked by rule.
  * it does not publish. nostr identities are generated and carried on every judgment, the
    anchor table is here, but nothing is broadcast until there is someone to verify it for.
"""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from hmac import compare_digest
from typing import Any, Literal
from zoneinfo import ZoneInfo

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field

from loka_memory import Memory
from loka_memory import build_store as build_memory_store

from . import (
    composer, growth, identity, incoming, learning, readers, research, sea_api, search,
    selfcontext, settler, speaker, speech, voice,
)
from . import auth, reply_copy
from . import judge as judging
from . import profile as profiling
from .observers import git_observer
from . import connectors
from . import agent_runtime
from . import cdp_viewer
from . import cloud_browser
from . import composio_oauth, open_oauth, scout_api, twin_v2
from . import outreach_mail
from . import outreach_social
from . import people_engine
from . import proactive_engine
from .people_store import PeopleStore
from .push_hub import push_hub
from . import text as text_module
from .store import Store, build_store
from .text import t
from .reply_copy import Language

VERSION = "0.2.0"

#: When the twin comes back to confirm the ontology it guessed at registration. A date and not
#: a gate: nothing is withheld until it passes. What the twin may *say* is governed by how much
#: it has been right or wrong — see ``growth`` — and this only schedules the conversation where
#: the user corrects the four lines it wrote about them.
REVIEW_AFTER_DAYS = 14

#: A stage-0 twin asks rather than asserts, and this is how many times a day it may. Low because
#: a question is still an interruption; the point of asking is that each answer is a settlement
#: it would otherwise have waited a month for, not that asking is free.
LEARNING_ASKS_PER_DAY = 2

#: How long the same claim stays "already said". Long enough that a conversation in one
#: sitting does not repeat itself, short enough that tomorrow it is worth saying again.
REPEAT_WINDOW_HOURS = 12

#: Where a learning ask's guess is recorded. Separate from the prediction domains on purpose:
#: reading someone's motive correctly today and predicting whether their work gets used in a
#: month are different skills, and one calibration curve across both describes neither.
LEARNING_DOMAIN: str = t("learning_ask.domain")

#: When, in their clock, the day's summary is put together by the hourly tick.
DIGEST_HOUR = 22

#: Paths that answer without a token. ``/health`` so a load balancer can probe a service whose
#: token it does not hold, and the docs so a new caller can read the shape before being given one.
_OPEN_PATHS = frozenset({"/health", "/docs", "/redoc", "/openapi.json"})

app = FastAPI(
    title="Loka Twin Backend",
    version=VERSION,
    description="A twin that guesses, seals the guess, and settles it on the day.",
)

_store: Store = build_store()
_backend = judging.build_backend()
#: The memory layer and its sea. Same database (its own schema), same model. Every call into it
#: from the twin's own paths goes through ``_remember_safely``: memory failing must never cost
#: someone their reply.
_memory = Memory(build_memory_store(), _backend)


def _request_twin_id(path: str) -> str | None:
    parts = path.strip("/").split("/")
    if len(parts) < 3 or parts[0] != "v1":
        return None
    resource, resource_id = parts[1:3]
    if resource == "twins":
        return resource_id
    if resource in ("asks", "judgments"):
        row = (_store.get_ask(resource_id) if resource == "asks"
               else _store.get_judgment(resource_id))
        return row["twin_id"] if row else ""
    return None


def _owns_twin(subject: str, twin_id: str) -> bool:
    twin = _store.get_twin(twin_id)
    return twin is not None and twin.get("owner_subject") == subject


@app.middleware("http")
async def require_token(request: Request, call_next: Any) -> Any:
    path = request.url.path.rstrip("/") or "/"
    if path in _OPEN_PATHS:
        return await call_next(request)
    proxy_token = os.getenv("LOKA_TWIN_TOKEN")
    header = request.headers.get("authorization")
    if proxy_token and not compare_digest(auth.bearer(header).encode(), proxy_token.encode()):
        return JSONResponse({"detail": "unauthorized"}, status_code=401)
    if auth.demo_mode() or path in (
        "/v1/auth/config",
        "/v1/push/vapid-public-key",
        "/v1/oauth/google/callback",
        "/v1/oauth/github/callback",
        "/v1/oauth/slack/callback",
        "/v1/oauth/notion/callback",
        "/v1/outreach/x/callback",
    ) or path.startswith("/v1/browser/viewer/") or path.startswith("/v1/browser/cdp-stream/") or path.startswith("/v1/scout/public/") or path.startswith("/v1/open/"):
        return await call_next(request)
    # External platforms (e.g. Loka Round Exchange) may push webhook events with a shared secret.
    webhook_secret = os.getenv("LOKA_WEBHOOK_SECRET")
    if (
        webhook_secret
        and path.endswith("/events/webhook")
        and compare_digest((request.headers.get("x-loka-webhook-secret") or "").encode(), webhook_secret.encode())
    ):
        return await call_next(request)
    config = auth.privy_config()
    if config is None:
        return JSONResponse({"detail": "authentication unavailable"}, status_code=503)
    user_header = request.headers.get("x-loka-user-authorization")
    subject = auth.verified_subject(config, auth.bearer(user_header or header))
    if subject is None:
        return JSONResponse({"detail": "unauthorized"}, status_code=401)
    request.state.twin_subject = subject
    twin_id = await run_in_threadpool(_request_twin_id, path)
    if twin_id is not None and not await run_in_threadpool(_owns_twin, subject, twin_id):
        return JSONResponse({"detail": "not found"}, status_code=404)
    if twin_id is None and path not in ("/v1/twins", "/v1/registration/form", "/v1/contexts") and not path.startswith("/v1/scout/"):
        return JSONResponse({"detail": "not found"}, status_code=404)
    return await call_next(request)


@app.get("/v1/auth/config")
def twin_auth_config() -> dict[str, Any]:
    if auth.demo_mode():
        return {"mode": "demo"}
    config = auth.privy_config()
    if config is None:
        raise HTTPException(503, "authentication unavailable")
    return {"mode": "privy", "app_id": config.app_id, "client_id": config.client_id}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _day_start(moment: datetime) -> datetime:
    return moment.replace(hour=0, minute=0, second=0, microsecond=0)


def _remember_safely(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return fn(*args, **kwargs)
    except Exception:          # the memory layer is never allowed to take a reply down with it
        return None


def _twin_or_404(twin_id: str) -> dict[str, Any]:
    twin = _store.get_twin(twin_id)
    if twin is None:
        raise HTTPException(404, f"no twin {twin_id}")
    return twin


def _stage_for(twin_id: str) -> growth.Stage:
    """How grown this twin is, read off its own record.

    Computed rather than stored. A stored stage would be a second copy of a fact the settlements
    table already holds, and the first time the two disagreed the twin would be speaking with an
    authority its record does not support.
    """
    stats = _store.domain_stats(twin_id)
    calibrations = {
        s["domain"]: (_store.get_calibration(twin_id, s["domain"]) or {}) for s in stats
    }
    return growth.stage_of(growth.settled_total(stats), growth.worst_ece(stats, calibrations))


# ════════════════════════════════════════ the voice ══════════════════════════════════════
#
# The ledger decides what the twin thinks; ``voice`` decides how it says it. These helpers
# gather what the voice is allowed to see: who the person is, what it has already read of
# theirs, what it still thinks about their work, and the conversation so far.

#: How many of its standing claims the voice is reminded of. A handful, newest first: enough
#: for it to stay consistent with what it said, not so many that it recites them.
STANDING_CLAIMS = 3


#: Contexts that are not something it was shown: what they typed, what it wrote to itself on a
#: tick, and the day's summary. Everything else -- a repository, a file, an observer's post --
#: is material.
_NOT_MATERIAL = ("told", "digest", "note", None)

#: How many of the things it learned from material the voice is reminded of.
LEARNED_IN_PROMPT = 8


def _is_material(context: dict[str, Any]) -> bool:
    return (context.get("trigger") not in _NOT_MATERIAL
            and not (context.get("features") or {}).get("self_written"))


def _note(
    twin_id: str,
    text: str,
    job: dict[str, Any] | None = None,
    cards: list[dict[str, Any]] | None = None,
) -> None:
    """Something it says on its own, unprompted and with no claim in it: coming back to say a
    reading is done, or that it looked and found nothing.

    It said "I'll go and look" and then, when the search failed, said nothing at all -- the
    stage sat on that promise forever and the failure was a grey line in a corner of the desk.
    A person who goes off to look something up comes back either way.
    """
    feats: dict[str, Any] = {
        "reply": text,
        "bubbles": voice.bubbles(text),
        "job_id": (job or {}).get("job_id"),
    }
    if cards:
        feats["proactive_cards"] = cards
    _store.add_context({
        "context_id": f"ctx_{uuid.uuid4().hex[:8]}", "twin_id": twin_id, "state_text": "",
        "trigger": "note", "observed_at": _now(),
        "features": feats,
    })


def _save_brief(twin_id: str, brief: dict[str, Any], *, refresh: bool) -> bool:
    # The context primary key also arbitrates concurrent schedulers and manual refreshes.
    key = f"loka:brief:{twin_id}:{brief['date']}:{brief['kind']}"
    return _store.save_brief({
        "context_id": f"ctx_{uuid.uuid5(uuid.NAMESPACE_URL, key).hex}",
        "twin_id": twin_id,
        "trigger": "note",
        "state_text": "",
        "observed_at": _now(),
        "features": {
            "reply": brief["body"],
            "bubbles": voice.bubbles(brief["body"]),
            "proactive_cards": brief.get("cards") or [],
            "brief_date": brief["date"],
            "brief_kind": brief["kind"],
        },
    }, refresh=refresh)


def _voice_system(twin_id: str, twin: dict[str, Any], now: datetime,
                  said: str | None = None) -> str:
    system = _voice_system_base(twin_id, twin, now)
    memory = _remember_safely(_memory_section, twin_id, said) if said else None
    return f"{system}\n\n{memory}" if memory else system


def _memory_section(twin_id: str, said: str) -> str | None:
    """What comes to mind about what they just said, worded by how sure it is.

    Recall, not search: it reads the sea, lights what is connected, and hands the voice four to
    six lines at most, each with its hedge. The stable part (values, what they are working on,
    habits) rides along so the voice knows who it is talking to even when nothing matched.
    """
    scene = _memory.scene(twin_id, said)
    parts = [p for p in (scene["profile"], scene["recall"]) if p]
    if scene["behavior"]:
        details = [{key: value for key, value in item.items() if key != "node_id"}
                   for item in scene["behavior"]]
        parts.append(t("voice.behavior_hint") + "\n" + json.dumps(details, ensure_ascii=False))
    if scene["decision_feedback"]:
        examples = [{key: value for key, value in item.items() if key != "feedback_id"}
                    for item in scene["decision_feedback"]]
        parts.append(t("voice.decision_feedback_hint")
                     + "\n" + json.dumps(examples, ensure_ascii=False))
    gentle = scene.get("gentle_thoughts") or []
    if gentle:
        lines = "\n".join(f"- {item['content']}" for item in gentle)
        parts.append(
            "Quiet thoughts the twin held to mention naturally if the conversation opens up "
            "(skip if unrelated):\n" + lines
        )
    _remember_safely(
        _memory.mark_owner_engaged, twin_id,
        consumed_thought_ids=[item["thought_id"] for item in gentle] or None,
    )
    if not parts:
        return None
    return t("voice.memory_lead") + "\n".join(parts)


def _voice_system_base(twin_id: str, twin: dict[str, Any], now: datetime) -> str:
    onto = _store.get_ontology(twin_id) or {}
    observed = [c for c in _store.list_contexts(twin_id, limit=100) if _is_material(c)]
    material = None
    if observed:
        learned = [item["text"] for c in reversed(observed)
                   for item in ((c.get("features") or {}).get("learned") or [])
                   if item.get("verdict") != "wrong"][:LEARNED_IN_PROMPT]
        material = "\n".join([
            str(observed[-1]["state_text"])[:600],
            *(t("voice.learned_line", text=x) for x in learned),
        ])

    beliefs: list[tuple[str, float]] = []
    for j in reversed(_store.list_judgments(twin_id, spoke=True)):
        if j.get("domain") == LEARNING_DOMAIN or _store.get_settlement(j["judgment_id"]):
            continue
        if any(j["conclusion"] == b[0] for b in beliefs):
            continue
        beliefs.append((j["conclusion"], float(j["confidence"])))
        if len(beliefs) >= STANDING_CLAIMS:
            break

    return voice.system_prompt(
        name=twin.get("display_name"),
        who=twin.get("resident_context") or "",
        roles=onto.get("roles") or [],
        material=material,
        beliefs=beliefs,
        zone=twin.get("timezone"),
        now=now,
    )


def _history(twin_id: str, session: str | None = None) -> list[tuple[str, str]]:
    """The thread as the voice reads it: who said what, oldest first."""
    turns: list[tuple[str, str]] = []
    for item in _thread_items(twin_id, limit=voice.HISTORY_TURNS * 2, session=session):
        kind = item["kind"]
        if kind == "said_by_user":
            turns.append(("user", item["text"]))
        elif kind in ("said_by_twin", "replied_by_twin"):
            turns.append(("assistant", item["text"]))
        elif kind == "asked_by_twin":
            turns.append(("assistant", item["text"]))
            if item.get("answer"):
                turns.append(("user", str(item["answer"])))
    return turns


def _meter_voice(twin_id: str, ref_id: str, spoken: dict[str, Any] | None) -> None:
    if not spoken:
        return
    _store.add_usage(
        {
            "entry_id": f"use_{uuid.uuid4().hex[:10]}",
            "twin_id": twin_id,
            "ref_id": ref_id,
            "purpose": "voice",
            "provider": getattr(_backend, "name", "chat"),
            "model": getattr(_backend, "model", ""),
            "tokens_in": spoken.get("tokens_in", 0),
            "tokens_out": spoken.get("tokens_out", 0),
            "state": "settled",
        }
    )


def _learning_ask(
    twin_id: str,
    context_id: str,
    questions: list[dict[str, Any]],
    results: dict[str, Any],
    ontology_version: int,
    now: datetime,
) -> dict[str, Any] | None:
    """What a stage-0 twin does instead of asserting: ask, and be marked on the answer.

    It picks the roles question, states nothing, and offers this person's own four positions
    back to them. Two things make it worth an interruption rather than a nag. The user can
    answer it *today* — unlike "will this turn out to be wasted", which takes a month — and
    where the model committed to an answer the reply settles a real guess rather than merely
    filling a log. That is how a new twin accumulates a record fast enough to grow out of only
    asking, which the fortnight of silence it replaces never did.

    When the model abstained it still asks, and that case is the whole reason for the split
    below. Not knowing is when asking is worth most, and an earlier version returned nothing
    here — so the twin went quiet exactly when it had most to gain, which is the behaviour this
    module exists to remove. What it must not do is manufacture a commitment it never made:
    an abstained ask carries no sealed guess, settles nothing, and therefore does not move the
    twin towards being allowed to assert. A model that cannot tell should not graduate for
    having asked politely.

    Settled asks are filed under their own domain. Reading someone's motive right says nothing
    about predicting whether their work will be used, and a curve fitted across both would be
    a curve about nothing.
    """
    role_q = next((q for q in questions if q.get("source") == "roles"), None)
    if role_q is None:
        return None

    # Not twice. The daily cap allows two, but two *identical* questions minutes apart is a
    # twin that is not listening — and in a thread the repetition is right there on screen.
    asked = str(role_q.get("asked_as") or role_q["text"])
    if any(a["question"] == asked for a in _store.open_asks(twin_id)):
        return None
    picked = (results.get(role_q["id"]) or {}).get("selected")
    probs = (results.get(role_q["id"]) or {}).get("probabilities") or {}
    committed = bool(picked) and picked != composer.ABSTAIN

    judgment_id: str | None = None
    if committed:
        judgment_id = f"j_{uuid.uuid4().hex[:10]}"
        due_at = now + timedelta(days=1)
        sealed_payload = {
            "judgment_id": judgment_id,
            "twin_id": twin_id,
            "conclusion": str(picked),
            "confidence": round(float(probs.get(picked, 0.0)), 4),
            "due_at": due_at.isoformat(),
            "verify_by": t("learning_ask.verify_by"),
            "created_at": now.isoformat(),
        }
        seal_hash, seal_salt = speaker.seal(sealed_payload)
        _store.add_judgment(
            {
                "judgment_id": judgment_id,
                "twin_id": twin_id,
                "context_id": context_id,
                "ontology_version": ontology_version,
                "domain": LEARNING_DOMAIN,
                "questions": [_public_question(role_q)],
                "results": {role_q["id"]: results.get(role_q["id"])},
                "conclusion": str(picked),
                "confidence_raw": sealed_payload["confidence"],
                "confidence": sealed_payload["confidence"],
                "confidence_state": "provisional",
                "baseline": {},
                # Not a spoken judgment. The interaction the user sees is the ask card, which
                # ``today`` returns separately; this row is the sealed guess behind it.
                # Counting it as an utterance would show one moment twice on the main screen.
                "spoke": False,
                "tone": "learning",
                "utterance_text": role_q["text"],
                "seal_hash": seal_hash,
                "seal_salt": seal_salt,
                "due_at": due_at,
                "verify_by": sealed_payload["verify_by"],
                "created_at": now,
            }
        )

    ask_id = f"ask_{uuid.uuid4().hex[:10]}"
    asked = str(role_q.get("asked_as") or role_q["text"])
    reason = t("learning_ask.reason_committed" if committed else "learning_ask.reason_abstained")
    _store.add_ask(
        {
            "ask_id": ask_id,
            "twin_id": twin_id,
            "judgment_id": judgment_id,
            "question": asked,
            "options": list(role_q["options"]),
            "reason": reason,
            # The model's own answer, kept so the reply can be marked against it. Not shown
            # before the user answers: a twin that leads with its guess is asking them to
            # agree with it, and an agreed-with guess teaches it nothing. Absent when it
            # abstained, which is what keeps that case from counting as a settled guess.
            "meta": {"model_choice": str(picked), "kind": "learning"} if committed
            else {"kind": "learning_open"},
        }
    )
    return {
        "ask_id": ask_id,
        "judgment_id": judgment_id,
        "question": asked,
        "options": list(role_q["options"]),
        "reason": reason,
        # True when the model had a guess to be marked against. False means it abstained,
        # so the answer teaches it something but settles nothing.
        "settles": committed,
    }


def _public_question(question: dict[str, Any]) -> dict[str, Any]:
    """A composed question as the API shows it: ``from_`` is published as ``from``."""
    out = {k: v for k, v in question.items() if k != "from_"}
    out["from"] = question.get("from_")
    return out


# ═════════════════════════════════════ the default guess ═════════════════════════════════

#: The rules and permissions a twin starts with. The *roles* are no longer here: they are
#: assembled from what registration was told (``profile.roles_from_dilemmas``), because a
#: hardcoded four were written for one ML researcher and read as nonsense to everyone else —
#: a twin that opens by asking a founder which of their drives wants to finish the paper has
#: given itself away on the first screen.
DEFAULT_ONTOLOGY: dict[str, Any] = {
    "permissions": {
        **profiling.default_permissions(),
    },
    "default_domain": composer.DEFAULT_CORE["domain"],
}


# ════════════════════════════════════════ schemas ════════════════════════════════════════


class CreateTwin(BaseModel):
    """What the four registration screens send, all of it optional but the name.

    Optional on purpose. Someone who abandons registration halfway still gets a working twin,
    and a field left blank is simply absent from the paragraph the twin carries about them —
    a smaller context, not a broken one.
    """

    display_name: str = Field(..., description=t("api.display_name"))

    # Screen 1 — who they are. Free text with chips, never a closed list: "ML researcher" covers
    # LLM work, protein folding and neither, and the wrong box on screen one loses the user.
    about: str | None = Field(None, description=t("api.about"))
    years_in_field: str | None = Field(
        None, description=t("api.years_in_field", bands=profiling.YEARS_BANDS)
    )
    age_band: str | None = Field(
        None, description=t("api.age_band", bands=profiling.AGE_BANDS)
    )
    background: str | None = Field(None, description=t("api.background"))

    # Screen 2 — the four either/ors. ``{dilemma_id: option_id}``; see GET /v1/registration/form.
    dilemmas: dict[str, str] = Field(default_factory=dict)

    # Screen 3 — what is hanging over them right now. Skippable, and skipping is the normal path:
    # the twin finds this out by watching, and asking twice would be worse than not asking.
    current_thing: str | None = None

    # Screen 4 — what it may never do. Enforced in code, never left to the model.
    # Screen 4 — when not to disturb them, in a sentence. Read into windows rather than
    # collected as two time pickers: what people mean is rarely one range, and a picker makes
    # them express a night plus a standing meeting as three widgets or give up on both.
    # Left empty means no restriction.
    quiet_text: str | None = None
    #: IANA zone the windows are read in. The front end reads it off the device; the user is
    #: never asked. Without it the server's UTC would shift everyone's night by their offset.
    timezone: str = "UTC"

    #: Deterministic identity for demos and fixtures. Omitted in production, where a key is
    #: generated and never returned.
    seed: str | None = None
    daily_speak_cap: int = 3
    review_after_days: int = REVIEW_AFTER_DAYS


class PutOntology(BaseModel):
    roles: list[dict[str, Any]]
    rules: list[dict[str, Any]] = []
    permissions: dict[str, Any] = {}
    #: The core question. Omit to keep the one this twin already has — which is what an edit
    #: to the roles means, and what the front end should send.
    core: dict[str, Any] | None = None
    source: str = "user_edited"
    default_domain: str | None = None


class PostContext(BaseModel):
    twin_id: str
    #: The few hundred words the observer compressed on device. Diffs and file bodies do not
    #: travel; this does.
    state_text: str
    features: dict[str, Any] = {}
    trigger: str | None = None
    observed_at: datetime | None = None


class Material(BaseModel):
    language: Language | None = None
    """A repository the person is handing over, by path or by URL."""

    #: A directory on the machine this service runs on, or a clone URL. Which one it is is
    #: worked out here rather than asked for, because the person pastes whichever they have.
    source: str


class Settle(BaseModel):
    correct: bool
    evidence: str
    settled_by: str = "user"


class Grant(BaseModel):
    scope: str
    granted: bool = True


class AnswerAsk(BaseModel):
    answer: str


class ResolveRole(BaseModel):
    option_text: str
    #: The role id to write into the ontology, or null to decline — after which it stops asking.
    role_id: str | None = None


app.include_router(sea_api.router(_memory, _twin_or_404))
app.include_router(speech.router(_twin_or_404))


# ═════════════════════════════════════════ health ════════════════════════════════════════


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness, plus the two facts that decide how to read everything else this returns."""
    now = _now()
    return {
        "status": "ok",
        "version": VERSION,
        "store": type(_store).__name__,
        "judge_backend": _backend.name,
        "judge_model": _backend.model,
        # Configured and working are different facts. ``judge_backend`` is only a statement
        # about environment variables; this one dials the endpoint. False here with "chat"
        # above is the specific failure that otherwise shows up as a twin whose roles are
        # generic and whose quiet hours went missing, with nothing anywhere saying why.
        "judge_reachable": _backend.reachable(),
        # Open or not. Reported because the default is open and a forgotten token in production
        # is otherwise silent — a deployment can only be checked for this if it says so.
        "auth": "token" if os.getenv("LOKA_TWIN_TOKEN") else "open",
        "user_auth": ("demo" if auth.demo_mode()
                 else "privy" if auth.privy_config() else "unconfigured"),
        # Which language this twin speaks, and which are installed. Reported because a
        # misconfigured locale otherwise shows up as the service failing to start, with the
        # cause three frames into an import.
        "locale": text_module.locale(),
        "locales_available": text_module.available(),
        # Which search it learns with, and whether that answers -- the difference between
        # "found nothing worth reading" and "could not search at all".
        **search.status(),
        # The one number grade.py asks for. Non-zero means commitments have come due with
        # nothing said about them, which is the failure this whole ledger exists to prevent.
        "overdue_unsettled": _store.overdue_unsettled(now),
        # The memory layer: which sea ontology, whether recall has a vector channel, and
        # whether the extractor is still in shadow mode (writing nothing).
        "memory": _memory.health(),
    }


# ═════════════════════════════════════════ twins ═════════════════════════════════════════


@app.post("/v1/twins", status_code=201)
def create_twin(body: CreateTwin, request: Request) -> dict[str, Any]:
    """Create a twin, its keys and its first guessed ontology.

    One secp256k1 key yields both the nostr public key it will sign its record with and the
    address it can be paid to. The private key is derived, used and dropped: v1 runs in managed
    custody and no endpoint returns it, which is why ``key_custody`` is recorded rather than
    assumed.
    """
    twin_id = f"twin_{uuid.uuid4().hex[:8]}"
    privkey = identity.new_private_key(body.seed.encode() if body.seed else None)
    ident = identity.derive(privkey)

    profile = {
        "about": body.about,
        "years_in_field": body.years_in_field,
        "age_band": body.age_band,
        "background": body.background,
        "dilemmas": body.dilemmas,
        "current_thing": body.current_thing,
    }
    # Read what they wrote, and fall back to the rules if anything about that fails. The model
    # path is the real one: the dilemmas are our questions with our options, so mapping them is
    # arithmetic, but a sentence about their work is something only a model can turn into
    # domain and this person's words. The fallback exists so registration never fails for want
    # of an endpoint, and `source` records which path ran rather than leaving them to look the
    # same.
    extracted = profiling.extract_ontology(_backend, profile)
    core = None
    if extracted:
        roles = extracted["roles"]
        core = extracted["core"]
        source = "model_from_registration"
    else:
        roles = profiling.roles_from_dilemmas(profile)
        source = "rules_from_registration" if body.dilemmas else "default"
    rules = profiling.rules_for(roles)
    permissions = profiling.default_permissions()
    quiet_hours = profiling.parse_quiet_hours(_backend, body.quiet_text)

    _store.create_twin(
        {
            "twin_id": twin_id,
            "display_name": body.display_name,
            "owner_subject": getattr(request.state, "twin_subject", None),
            **ident.as_dict(),
            "chain_id": None,
            "key_custody": "managed",
            "wallet_state": "created",
            "profile": profile,
            "resident_context": profiling.resident_context(profile),
            "quiet_hours": quiet_hours,
            "timezone": body.timezone,
            "cold_start_until": _now() + timedelta(days=body.review_after_days),
            "daily_speak_cap": body.daily_speak_cap,
            "created_at": _now(),
        }
    )
    version = _store.put_ontology(
        {
            "twin_id": twin_id,
            "state": "published",
            "roles": roles,
            "rules": rules,
            "permissions": permissions,
            "core": core,
            # Named for where it came from, so the confirmation screen can say how thin the
            # evidence was. A registration answered in four taps is a guess and says so.
            "source": source,
        }
    )
    # The first nodes of the sea, from what they just wrote: day one is not an empty sea.
    _remember_safely(_memory.seed, twin_id, profile, name=body.display_name, core=core)
    if extracted:
        _store.add_usage(
            {
                "entry_id": f"use_{uuid.uuid4().hex[:10]}",
                "twin_id": twin_id,
                "ref_id": f"ontology_v{version}",
                "purpose": "ontology",
                "provider": _backend.name,
                "model": _backend.model,
                "tokens_in": extracted.get("tokens_in", 0),
                "tokens_out": extracted.get("tokens_out", 0),
                "state": "settled",
            }
        )
    return {
        "twin_id": twin_id,
        "display_name": body.display_name,
        "identity": {**ident.as_dict(), "chain_id": None, "key_custody": "managed",
                     "wallet_state": "created"},
        "ontology_version": version,
        "stage": growth.stage_of(0, None).as_dict(),
        "review_at": _now() + timedelta(days=body.review_after_days),
        # The last registration screen, already assembled: facts repeated back first, the four
        # roles after. The front end renders this; it does not compose it.
        "retelling": profiling.retelling(profile, roles),
        # What we made of their sentence, returned so a misreading is caught on the spot
        # rather than as weeks of unexplained quiet.
        "quiet_hours": quiet_hours,
        "quiet_understood": (
            t("registration.quiet_understood", windows=profiling.describe_quiet(quiet_hours))
            if quiet_hours
            else (t("registration.quiet_not_understood") if body.quiet_text
                  else t("registration.quiet_none"))
        ),
    }


@app.get("/v1/registration/form")
def registration_form() -> dict[str, Any]:
    """Everything the four registration screens need, so the copy lives in one place.

    Served rather than hardcoded in the client because the dilemmas are what the first roles
    are derived from: a question reworded in the app but not here would produce roles that do
    not match what the user was asked.
    """
    return {
        "field_suggestions": profiling.FIELD_SUGGESTIONS,
        "years_bands": profiling.YEARS_BANDS,
        "age_bands": profiling.AGE_BANDS,
        "dilemmas": profiling.DILEMMAS,

        "copy": t("registration.copy"),
    }


@app.get("/v1/twins/{twin_id}")
def get_twin(twin_id: str) -> dict[str, Any]:
    twin = _twin_or_404(twin_id)
    now = _now()
    return {
        "twin_id": twin_id,
        "display_name": twin["display_name"],
        "identity": {
            "nostr_pubkey": twin["nostr_pubkey"],
            "npub": twin["npub"],
            "eth_address": twin["eth_address"],
            "chain_id": twin.get("chain_id"),
            "key_custody": twin["key_custody"],
            "wallet_state": twin["wallet_state"],
        },
        # How grown it is, and therefore how it talks. There is no cold start any more: a new
        # twin is not silent, it is one that asks instead of claiming.
        "stage": _stage_for(twin_id).as_dict(),
        "profile": twin.get("profile") or {},
        "resident_context": twin.get("resident_context") or "",
        # Not a gate. The date it comes back to confirm the ontology it guessed at registration.
        "ontology_review": {
            "due": now >= twin["cold_start_until"],
            "at": twin["cold_start_until"],
        },
        "daily_speak_cap": twin["daily_speak_cap"],
    }


@app.get("/v1/twins")
def list_twins(request: Request) -> dict[str, Any]:
    subject = getattr(request.state, "twin_subject", None)
    return {"twins": [{"twin_id": row["twin_id"], "display_name": row["display_name"]}
                      for row in _store.list_twins(owner_subject=subject)]}


# ═══════════════════════════════════════ authorisation ═══════════════════════════════════


@app.post("/v1/twins/{twin_id}/grants")
def set_grant(twin_id: str, body: Grant) -> dict[str, Any]:
    """Grant or revoke one scope.

    Separate from logging in and separate from signing, because the whitepaper is explicit that
    these are three acts and that registering opens neither of the other two. One scope per
    call, so that a UI cannot accidentally present "allow everything" as a single tap.
    """
    _twin_or_404(twin_id)
    known = {item["id"] for item in profiling.MAY_REQUEST}
    if body.scope not in known:
        # Not a 404 on the twin: the twin is fine, the scope is not one it may ever ask for.
        # Refusing here is what keeps `never` a statement rather than a suggestion -- a caller
        # cannot open `move_money` by naming it, because naming it is all it would take.
        raise HTTPException(400, f"unknown scope: {body.scope}")
    _store.set_grant(twin_id, body.scope, body.granted)
    if not body.granted:
        # Closing a scope also forgets how to reach it: a revoked source is not fetched again.
        connectors.drop(twin_id, body.scope)
    return list_grants(twin_id)


class Connect(BaseModel):
    """What the person pasted on a source's connect screen. Which fields matter depends on
    the source: a token for GitHub, an address and app password for mail, a link for a
    calendar. Held in memory only -- see connectors.py."""

    scope: str
    token: str | None = Field(default=None, max_length=2048)
    provider: str | None = Field(default=None, max_length=20)
    host: str | None = Field(default=None, max_length=120)
    user: str | None = Field(default=None, max_length=200)
    password: str | None = Field(default=None, max_length=200)
    url: str | None = Field(default=None, max_length=1000)


def _fetcher(scope: str, config: dict[str, Any]) -> Callable[[], dict[str, Any]]:
    if scope == "git":
        return lambda: connectors.github_fetch(config["token"], config.get("refresh_token"))
    if scope == "mail":
        return lambda: connectors.mail_fetch(config["provider"], config.get("host"),
                                             config["user"], config["password"])
    if scope == "calendar":
        if config.get("method") == "google_oauth" and config.get("access_token"):
            return lambda: connectors.gcal_fetch(config["access_token"], config.get("refresh_token"))
        return lambda: connectors.calendar_fetch(config["url"])
    if scope == "notion":
        return lambda: connectors.notion_fetch(config["token"])
    if scope == "slack":
        return lambda: connectors.slack_fetch(config["token"])
    if scope == "gdrive":
        return lambda: connectors.gdrive_fetch(
            config.get("access_token") or config["token"],
            config.get("refresh_token"),
        )
    raise HTTPException(400, t("connectors.cannot_connect", scope=scope))


def _sync(twin_id: str, scope: str, job: dict[str, Any]) -> None:
    """Fetch from a connected source and learn from it, like anything handed over."""
    h = connectors.held(twin_id, scope)
    if h is None:
        job.update(status="failed", error=t("connectors.not_connected"))
        job["finished_at"] = _now()
        return
    fetch = _fetcher(scope, h["config"])
    count = {"items": 0}

    def read() -> tuple[str, str, str, str, dict[str, Any]]:
        doc = fetch()
        count["items"] = sum(int(v) for k, v in doc["features"].items()
                             if k in ("repos", "messages", "ahead", "past", "pages", "files")
                             and isinstance(v, int))
        return _from_doc(doc, f"read_{doc['kind']}")

    _learn(twin_id, job, read, job["name"])
    if job["status"] == "done":
        connectors.mark_synced(twin_id, scope, count["items"])
        if scope == "mail":
            try:
                tracked_emails = {
                    str((c.get("person") or {}).get("email") or "").strip().lower()
                    for c in _people_store.list_contacts(twin_id)
                    if (c.get("person") or {}).get("email")
                }
                if tracked_emails:
                    replies = outreach_mail.fetch_contact_replies_via_imap(h["config"], tracked_emails)
                    for rep in replies:
                        updated_contact = outreach_mail.ingest_inbound_reply(
                            _people_store,
                            twin_id,
                            from_email=rep["from_email"],
                            subject=rep["subject"],
                            body=rep["body"],
                            message_id=rep.get("message_id", ""),
                            in_reply_to=rep.get("in_reply_to", ""),
                        )
                        if updated_contact is not None:
                            person_name = (updated_contact.get("person") or {}).get("name") or rep["from_email"]
                            _remember_safely(
                                _memory.perceive_stimuli, twin_id,
                                events=[{
                                    "stimulus": "external_change",
                                    "content": f"收到联系人 {person_name} 的邮件回复：{rep['subject'] or rep['body'][:80]}",
                                    "urgency": 0.75, "value": 0.8, "care": 0.6,
                                    "dedup_key": f"reply:{rep.get('message_id') or rep['from_email']}",
                                }],
                                commit_reach=False,
                            )
            except Exception:
                pass
        if count["items"] > 0:
            _remember_safely(
                _memory.perceive_stimuli, twin_id,
                events=[{
                    "stimulus": "external_change",
                    "content": f"刚同步了 {scope}（{job['name']}），发现 {count['items']} 条相关更新。",
                    "urgency": 0.45, "value": 0.65, "care": 0.25,
                    "dedup_key": f"sync:{scope}:{job.get('id') or job['name']}",
                }],
                commit_reach=False,
            )


@app.post("/v1/twins/{twin_id}/connect")
def connect_source(twin_id: str, body: Connect, background: BackgroundTasks) -> dict[str, Any]:
    """Check the credential at once (a wrong token is said now, not in a background job),
    hold it, open the scope, and start the first fetch."""
    _twin_or_404(twin_id)
    scope = body.scope
    try:
        if scope == "git":
            if not body.token:
                raise connectors.ConnectError(t("connectors.need_token"))
            config = {"method": "token", "token": body.token.strip()}
            account = "GitHub · " + connectors.github_check(config["token"])
        elif scope == "mail":
            if not (body.user and body.password and body.provider):
                raise connectors.ConnectError(t("connectors.need_mail"))
            config = {"method": "imap", "provider": body.provider, "host": body.host,
                      "user": body.user, "password": body.password}
            account = connectors.mail_check(body.provider, body.host, body.user, body.password)
        elif scope == "calendar":
            if not body.url:
                raise connectors.ConnectError(t("connectors.need_url"))
            config = {"method": "ical", "url": body.url}
            connectors.calendar_fetch(body.url)        # the link has to be a calendar at all
            account = "iCal"
        elif scope == "notion":
            if not body.token:
                raise connectors.ConnectError(t("connectors.need_token"))
            config = {"method": "token", "token": body.token.strip()}
            account = "Notion · " + connectors.notion_check(config["token"])
        elif scope == "slack":
            if not body.token:
                raise connectors.ConnectError(t("connectors.need_token"))
            config = {"method": "token", "token": body.token.strip()}
            account = "Slack · " + connectors.slack_check(config["token"])
        elif scope == "gdrive":
            if not body.token:
                raise connectors.ConnectError(t("connectors.need_token"))
            config = {"method": "token", "token": body.token.strip()}
            account = "Google Drive · " + connectors.gdrive_check(config["token"])
        else:
            raise HTTPException(400, t("connectors.cannot_connect", scope=scope))
    except connectors.ConnectError as exc:
        raise HTTPException(422, str(exc)) from None
    connectors.hold(twin_id, scope, config, account)
    _store.set_grant(twin_id, scope, True)
    job = _new_job(twin_id, account, kind="sync")
    background.add_task(_sync, twin_id, scope, job)
    return {**list_grants(twin_id), "job": job}


@app.post("/v1/twins/{twin_id}/connect/{scope}/sync")
def sync_source(twin_id: str, scope: str, background: BackgroundTasks) -> dict[str, Any]:
    """Fetch again now."""
    _twin_or_404(twin_id)
    h = connectors.held(twin_id, scope)
    if h is None:
        raise HTTPException(409, t("connectors.not_connected"))
    job = _new_job(twin_id, h["account"], kind="sync")
    background.add_task(_sync, twin_id, scope, job)
    return {**list_grants(twin_id), "job": job}


@app.delete("/v1/twins/{twin_id}/connect/{scope}")
def disconnect_source(twin_id: str, scope: str) -> dict[str, Any]:
    """Forget the credential and close the scope. What was already learned stays, and can be
    corrected or deleted on the sea like anything else."""
    _twin_or_404(twin_id)
    connectors.drop(twin_id, scope)
    _store.set_grant(twin_id, scope, False)
    return list_grants(twin_id)


class UploadFile(BaseModel):
    name: str = Field(max_length=300)
    text: str = Field(max_length=2_000_000)


class Upload(BaseModel):
    """Files the browser read from a folder or a file the person picked. Their computer is
    not this server's disk, so the page reads them and sends the text."""

    scope: str
    name: str = Field(max_length=200)
    files: list[UploadFile] = Field(max_length=200)


@app.post("/v1/twins/{twin_id}/upload")
def upload_files(twin_id: str, body: Upload, background: BackgroundTasks) -> dict[str, Any]:
    _twin_or_404(twin_id)
    if body.scope not in ("docs", "work_dir", "chat", "mail"):
        raise HTTPException(400, t("connectors.cannot_upload", scope=body.scope))
    try:
        doc = connectors.files_doc(body.scope, body.name,
                                   [{"name": f.name, "text": f.text} for f in body.files])
    except (connectors.ConnectError, readers.NotReadable) as exc:
        raise HTTPException(422, str(exc)) from None
    _store.set_grant(twin_id, body.scope, True)
    job = _new_job(twin_id, body.name, kind="sync")
    background.add_task(_learn, twin_id, job,
                        lambda: _from_doc(doc, f"read_{doc['kind']}"), body.name)
    return {**list_grants(twin_id), "job": job}


#: Which scopes something actually reads today, and what reads them. A grant screen that
#: offers four switches while three of them feed nothing is asking for trust it has no use
#: for, so the list is reported to the caller and shown rather than assumed. Add an entry
#: here only when the observer exists and posts contexts; the screen reads this, not a plan.
OBSERVERS: dict[str, str] = {
    "git": "github", "mail": "imap", "chat": "file_upload", "docs": "folder_upload",
    "calendar": "ical", "work_dir": "folder_upload",
}


@app.get("/v1/twins/{twin_id}/grants")
def list_grants(twin_id: str) -> dict[str, Any]:
    """What it may ask for, what it has, and what it will never do.

    Returned with the labels and the reasons, not as bare ids: the caller is a screen asking
    someone to open their data, and "git" is not a thing anyone can consent to. ``observer``
    is the honest part -- null means granting that scope changes nothing today, and the screen
    is expected to say so rather than let the switch imply a reader that is not there.
    """
    _twin_or_404(twin_id)
    rows = {g["scope"]: g for g in _store.list_grants(twin_id)}
    return {
        "twin_id": twin_id,
        "may_request": [
            {
                **item,
                # A grant is a row that was written and not revoked. There is no boolean to
                # flip: revoking keeps ``granted_at``, so the row stays evidence that access
                # was open for a while rather than quietly becoming evidence that it never was.
                "granted": bool(
                    (rows.get(item["id"]) or {}).get("granted_at")
                    and not (rows.get(item["id"]) or {}).get("revoked_at")
                ),
                "observer": OBSERVERS.get(item["id"]),
                # Live connections only: what it is connected as and when it last fetched.
                # Never the credential.
                "connection": connectors.status(twin_id, item["id"]),
            }
            for item in profiling.MAY_REQUEST
        ],
        "never": list(profiling.NEVER),
        "grants": list(rows.values()),
    }


# ═══════════════════════════════════════ ontology ════════════════════════════════════════


@app.get("/v1/twins/{twin_id}/ontology")
def get_ontology(twin_id: str, version: int | None = None) -> dict[str, Any]:
    """The twin's current picture of this person — four lists, shown as sentences.

    This is what the confirmation screen renders. Not a form: the user reads four lines the
    twin guessed and corrects the ones that are wrong.
    """
    _twin_or_404(twin_id)
    row = _store.get_ontology(twin_id, version)
    if row is None:
        raise HTTPException(404, "no ontology for this twin")
    return {
        "twin_id": twin_id,
        "version": row["version"],
        "state": row.get("state", "published"),
        "source": row["source"],
        "roles": row["roles"],
        "rules": row["rules"],
        "permissions": row["permissions"],
        # Resolved rather than returned raw, so the confirmation screen shows the question the
        # twin will actually ask rather than a null the front end has to know how to fill.
        "core": composer.core_of({"core": row.get("core")}),
    }


def _keep_domain(previous: dict[str, Any] | None, core: dict[str, Any] | None) -> dict[str, Any] | None:
    """A new core, written into the ledger the twin already has.

    ``domain`` is not a description, it is the name of a calibration bucket: every judgment
    files under it and a bucket needs tens of settled entries before it means anything. The
    model writes that name in free text, and it writes a slightly different one every time it
    is asked -- so letting each rewrite carry its own domain opens a fresh, empty ledger on
    every rewrite and the twin can never leave stage 0 however much it judges. The question
    and the voices may be re-read; which ledger the answers land in is fixed the first time.
    """
    if core is None:
        return (previous or {}).get("core")
    held = ((previous or {}).get("core") or {}).get("domain")
    return {**core, "domain": held} if held else core


@app.put("/v1/twins/{twin_id}/ontology")
def put_ontology(twin_id: str, body: PutOntology) -> dict[str, Any]:
    """Write a new version. Never an update: a sealed judgment cites the version it was
    composed from, and that citation has to keep resolving to what was actually asked."""
    _twin_or_404(twin_id)
    previous = _store.get_ontology(twin_id) or {}
    permissions = body.permissions or DEFAULT_ONTOLOGY["permissions"]
    version = _store.put_ontology(
        {
            "twin_id": twin_id,
            "state": "published",
            "roles": body.roles,
            "rules": body.rules,
            "permissions": permissions,
            # Carried forward unless this call replaces it. Editing a role is not a request to
            # go back to asking everyone the same question, and dropping it here would quietly
            # move every later judgment into a different domain from the earlier ones.
            "core": _keep_domain(previous, body.core),
            "source": body.source,
        }
    )
    return {"twin_id": twin_id, "version": version, "source": body.source}


# ═════════════════════════════════ the pipeline ══════════════════════════════════════════


@app.post("/v1/contexts", status_code=201)
def post_context(body: PostContext, request: Request) -> dict[str, Any]:
    """Observe → compose → judge → calibrate → decide → seal. The whole product, once.

    Returns the judgment either way. A held-back judgment is not a non-event: it is sealed,
    dated, and will be settled like any other, and the count of them is what the user sees at
    the bottom of their day.

    This is the entry point for what the twin was *told*. What it works out for itself — what
    it has already said and is still waiting on — comes through ``/tick`` and runs the same
    pipeline from here on.
    """
    subject = getattr(request.state, "twin_subject", None)
    if subject is not None and not _owns_twin(subject, body.twin_id):
        raise HTTPException(404, "not found")
    _twin_or_404(body.twin_id)
    return _run_pipeline(body.twin_id, body.state_text, body.features, body.trigger,
                         body.observed_at)


@app.get("/v1/twins/{twin_id}/sources")
def list_sources(twin_id: str) -> dict[str, Any]:
    """Everything the twin has actually been shown, newest first.

    The one honest answer to "what does it know about me". Not the scopes it has been
    granted -- a grant is permission and this is what came through it -- and not a profile,
    which is what someone typed about themselves. These are the readings: when, from where,
    and the paragraph it kept.
    """
    _twin_or_404(twin_id)
    seen = [c for c in _store.list_contexts(twin_id) if _is_material(c)]
    seen.sort(key=lambda c: c["observed_at"], reverse=True)
    return {
        "twin_id": twin_id,
        "sources": [_public_source(c) for c in seen],
    }


def _public_source(c: dict[str, Any]) -> dict[str, Any]:
    """One thing it read, as the preview desk shows it: what, the words, what it learned."""
    features = c.get("features") or {}
    kind = features.get("kind") or ("git" if c.get("trigger") == "git_scan" else "observed")
    return {
        "context_id": c["context_id"],
        "at": c["observed_at"],
        "kind": kind,
        "title": features.get("title") or t(f"readers.kind.{kind}") if kind != "observed"
        else features.get("title") or c.get("trigger") or "",
        "meta": features.get("meta") or "",
        "summary": c["state_text"],
        # The words themselves, for the desk. A repository has no words to show but its
        # summary, so that is what it shows.
        "excerpt": features.get("excerpt") or c["state_text"],
        "learned": features.get("learned") or [],
        # For something it read up on by itself: the pages, so the person can check them.
        "links": features.get("sources") or [],
        "facts": {k: v for k, v in features.items()
                  if k not in ("excerpt", "learned", "title", "meta", "kind", "sources")},
    }


class Verdict(BaseModel):
    context_id: str
    index: int
    verdict: str = Field(..., pattern="^(right|wrong)$")


@app.post("/v1/twins/{twin_id}/learned")
def mark_learned(twin_id: str, body: Verdict) -> dict[str, Any]:
    """The person says whether something it learned is right. Wrong ones are never used again:
    not in the voice's prompt, not in the day's summary."""
    _twin_or_404(twin_id)
    context = _store.get_context(body.context_id)
    learned = list(((context or {}).get("features") or {}).get("learned") or [])
    if context is None or context["twin_id"] != twin_id or not 0 <= body.index < len(learned):
        raise HTTPException(404, t("learned.unknown"))
    learned[body.index] = {**learned[body.index], "verdict": body.verdict}
    _store.set_context_reply(body.context_id, {"learned": learned})
    return {"context_id": body.context_id, "learned": learned}


@app.get("/v1/twins/{twin_id}/digest")
def get_digest(twin_id: str, refresh: bool = False) -> dict[str, Any]:
    """What it learned today, in their clock. Built from the record each time it is asked."""
    twin = _twin_or_404(twin_id)
    return _digest(twin_id, twin, _now(), refresh=refresh)


def _digest(twin_id: str, twin: dict[str, Any], now: datetime, *,
            refresh: bool = False) -> dict[str, Any]:
    day, start, end = learning.local_day(twin.get("timezone"), now)
    contexts = _store.list_contexts(twin_id, limit=500)
    today = [c for c in contexts if start <= _aware(c["observed_at"]) < end]
    materials = []
    skipped = 0
    for c in today:
        if not _is_material(c):
            continue
        src = _public_source(c)
        skipped += int((c.get("features") or {}).get("skipped") or 0)
        materials.append({**src, "learned": src["learned"]})

    # What it took from today's conversation: learned once per day, again only when they have
    # said more since. Kept on a context of its own so the person's verdicts on it stick.
    said = [c["state_text"] for c in today if c.get("trigger") == "told"
            and not (c.get("features") or {}).get("unjudgeable") == "read_material"]
    holder = next((c for c in reversed(contexts) if c.get("trigger") == "digest"
                   and (c.get("features") or {}).get("day") == day), None)
    if holder is None:
        holder = {"context_id": f"ctx_{uuid.uuid4().hex[:8]}", "twin_id": twin_id,
                  "state_text": day, "trigger": "digest", "observed_at": now,
                  "features": {"day": day, "said": 0, "learned": []}}
        _store.add_context(holder)
    features = holder.get("features") or {}
    if said and (refresh or features.get("said") != len(said)):
        fresh = learning.learn(_backend, who=twin.get("resident_context") or "",
                             name=twin.get("display_name"),
                               kind="conversation", excerpt="\n".join(said)[-4000:])
        if fresh or refresh:
            features = {**features, "said": len(said), "learned": fresh}
            _store.set_context_reply(holder["context_id"], features)

    built = learning.digest(day=day, materials=materials,
                            from_chat=features.get("learned") or [], skipped=skipped,
                            chat_context_id=holder["context_id"])
    return {"twin_id": twin_id, **built}


def _aware(moment: Any) -> datetime:
    if isinstance(moment, str):
        moment = datetime.fromisoformat(moment)
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


@app.post("/v1/twins/{twin_id}/material")
def add_material(twin_id: str, body: Material, background: BackgroundTasks) -> dict[str, Any]:
    """Take something they handed over -- a repository, an exported email or chat, a note --
    and study it in the background.

    It used to read the thing during the request and answer with everything it found, which
    is what a tool does. Someone handing a colleague a folder does not expect a report back
    in the same breath; they expect it to be read, and to hear about it when there is
    something worth saying. So this only checks that the thing can be read at all (a wrong
    path is said at once, not discovered later), queues the reading, and returns. What it
    learned shows up on the preview desk and in the day's summary; anything it concluded is
    judged like any other situation it noticed by itself, so it speaks only past the usual
    bar.
    """
    _twin_or_404(twin_id)
    source = body.source.strip()
    if not source:
        raise HTTPException(400, "empty source")
    _check_readable(source, body.language)
    job = _new_job(twin_id, source, language=body.language)
    background.add_task(_study, twin_id, source, job)
    return {"twin_id": twin_id, "queued": True, "job": job,
            "reply": reply_copy.copy(body.language, "material.queued", name=job["name"])}


#: Recent background readings per twin, newest last. In memory on purpose: a job is a
#: progress indicator, and what it produced is on the record as contexts either way.
_jobs: dict[str, list[dict[str, Any]]] = {}
JOBS_KEPT = 20


def _new_job(twin_id: str, source: str, kind: str = "read",
             language: Language | None = None) -> dict[str, Any]:
    job = {
        "job_id": f"job_{uuid.uuid4().hex[:8]}",
        "kind": kind,
        "language": language,
        "source": source,
        "name": (os.path.basename(source.rstrip("/")) or source) if kind == "read" else source,
        "status": "reading",
        "started_at": _now(),
        "finished_at": None,
        "context_id": None,
        "learned": 0,
        "error": None,
    }
    _jobs.setdefault(twin_id, []).append(job)
    del _jobs[twin_id][:-JOBS_KEPT]
    return job


class ResearchRequest(BaseModel):
    language: Language | None = None
    #: What to read up on. Absent: it picks a topic itself from what it knows of them.
    topic: str | None = None


@app.post("/v1/twins/{twin_id}/research")
def start_research(twin_id: str, body: ResearchRequest,
                   background: BackgroundTasks) -> dict[str, Any]:
    """Send it off to read up on something -- a topic, or one it picks itself."""
    _twin_or_404(twin_id)
    topic = (body.topic or "").strip() or None
    job = _new_job(twin_id, topic or reply_copy.copy(body.language, "research.choosing"),
                   kind="research", language=body.language)
    background.add_task(_research, twin_id, topic, job)
    key = "research.queued" if topic else "research.queued_auto"
    return {"twin_id": twin_id, "queued": True, "job": job,
            "reply": reply_copy.copy(body.language, key, topic=topic)}


#: How often it goes off to learn on its own, at most: per day, and how long between two.
RESEARCH_PER_DAY = 2
RESEARCH_GAP_HOURS = 4


def _research_contexts(twin_id: str) -> list[dict[str, Any]]:
    return [c for c in _store.list_contexts(twin_id, limit=500) if c.get("trigger") == "research"]


def _research(twin_id: str, topic: str | None, job: dict[str, Any],
              gap_id: str | None = None) -> None:
    """Pick a topic if none was given, read up on it, and keep the notes as material.

    Left to itself it studies the top of the frontier -- what it knows it does not know about
    this person's world -- and only when the frontier is empty does it ask the model for ideas.
    What it read goes into the sea as its own knowledge, and it tests itself on it.
    """
    language = job.get("language")
    asked = topic is not None
    try:
        twin = _twin_or_404(twin_id)
        who = twin.get("resident_context") or ""
        query = topic
        # Asked by them, or its own idea. It reports back on what they asked for either way;
        # on its own ideas only when it has something to show, the way nobody announces the
        # things they went looking for and did not find.
        if topic is None:
            plan = _remember_safely(_memory.decide, twin_id, twin.get("timezone")) or []
            study = next((a for a in plan if a["do"] == "study"), None)
            if study is not None:
                topic, query, gap_id = study["topic"], study["topic"], study["gap_id"]
        if gap_id:
            _remember_safely(_memory.begin_study, twin_id, gap_id)
        if topic is None:
            told = [c["state_text"] for c in _store.list_contexts(twin_id, trigger="told",
                                                                     limit=12)]
            learned = [item["text"] for c in _store.list_contexts(twin_id, limit=100)
                       if _is_material(c)
                       for item in ((c.get("features") or {}).get("learned") or [])
                       if item.get("verdict") != "wrong"]
            done = [str((c.get("features") or {}).get("title") or "")
                    for c in _research_contexts(twin_id)]
            picks = research.topics(_backend, who=who,
                                    recent="\n".join([*told[-8:], *learned[-8:]]), done=done)
            if not picks:
                job.update(status="failed", error=reply_copy.copy(language, "research.found_nothing"))
                return
            topic, query = picks[0]["topic"], picks[0]["query"]
        job.update(name=topic, source=topic)
        notes = research.study(_backend, who=who, name=twin.get("display_name"),
                               topic=topic, query=query)
        _remember_safely(_memory.finish_study, twin_id, gap_id, _notes_for_memory(notes),
                         who=who, topic=topic)
        if notes is None:
            job.update(status="failed", error=reply_copy.copy(language, "research.found_nothing"))
            if asked:
                _note(twin_id, reply_copy.copy(language, "research.failed_note", topic=topic), job)
            return
        system = reply_copy.system_language(_voice_system(twin_id, twin, _now()), language)
        history = _history(twin_id)
        judged = _run_pipeline(
            twin_id, notes["state_text"],
            {**notes["features"], "kind": "web", "title": notes["title"], "meta": notes["meta"],
             "excerpt": notes["excerpt"], "sources": notes["sources"],
             "learned": notes["learned"], "query": notes["query"]},
            "research", language=language,
            render=lambda claim, confidence, _why: voice.opener(
                _backend, system=system, history=history, claim=claim,
                confidence=confidence, why=notes["state_text"],
            ),
        )
        job.update(status="done", context_id=judged["context_id"], learned=len(notes["learned"]))
        if notes.get("learned"):
            first_point = notes["learned"][0]["text"]
            _remember_safely(
                _memory.perceive_stimuli, twin_id,
                events=[{
                    "stimulus": "study_insight",
                    "content": f"刚自学完「{topic}」：{first_point[:100]}",
                    "urgency": 0.35, "value": 0.72, "care": 0.40,
                    "dedup_key": f"study:{topic}",
                }],
                commit_reach=False,
            )
        if not judged.get("spoke"):
            first = notes["learned"][0]["text"] if notes["learned"] else ""
            _note(twin_id, reply_copy.copy(language, "research.done_note" if asked else "research.done_note_auto",
                             topic=topic, count=len(notes["learned"]), first=first), job)
    except Exception as exc:          # a background job must never take the service with it
        job.update(status="failed", error=t("material.failed", reason=type(exc).__name__))
        if asked:
            _note(twin_id, reply_copy.copy(language, "research.failed_note", topic=topic), job)
    finally:
        job["finished_at"] = _now()


def _notes_for_memory(notes: dict[str, Any] | None) -> dict[str, Any] | None:
    """research.study's notes in the shape the sea takes: points tied to their page."""
    if notes is None:
        return None
    urls = [s["url"] for s in notes.get("sources") or []]
    points = [{"text": x["text"],
               "source": urls.index(x["source_url"]) + 1 if x.get("source_url") in urls else 0}
              for x in notes.get("learned") or []]
    return {"title": notes.get("title"), "summary": notes.get("summary") or "",
            "matters": notes.get("matters") or "", "points": points,
            "sources": notes.get("sources") or [], "excerpt": notes.get("excerpt") or ""}


def _maybe_research(twin_id: str, now: datetime, language: Language | None = None) -> None:
    """On a tick: go and learn something on its own, if it has not lately.

    A thread, not the request: a tick is called by a scheduler that should not wait a minute
    for pages to load. Off without a model (nothing to pick a topic with) and off when
    ``LOKA_RESEARCH_AUTO=0``.
    """
    if getattr(_backend, "name", "stub") == "stub" or os.getenv("LOKA_RESEARCH_AUTO") == "0":
        return
    if any(j["kind"] == "research" and j["status"] == "reading" for j in _jobs.get(twin_id, [])):
        return
    past = _research_contexts(twin_id)
    if sum(1 for c in past if now - _aware(c["observed_at"]) < timedelta(days=1)) \
            >= RESEARCH_PER_DAY:
        return
    if past and now - _aware(past[-1]["observed_at"]) < timedelta(hours=RESEARCH_GAP_HOURS):
        return
    job = _new_job(twin_id, reply_copy.copy(language, "research.choosing"),
                   kind="research", language=language)
    threading.Thread(target=_research, args=(twin_id, None, job), daemon=True).start()


@app.get("/v1/twins/{twin_id}/jobs")
def list_jobs(twin_id: str) -> dict[str, Any]:
    """What it is reading in the background right now, and what it finished lately."""
    _twin_or_404(twin_id)
    return {"twin_id": twin_id, "jobs": list(reversed(_jobs.get(twin_id, [])))}


def _check_readable(source: str, language: Language | None = None) -> None:
    """Direct reads are available in the local demo. Signed-in users upload their own files."""
    if not auth.demo_mode():
        raise HTTPException(422, reply_copy.copy(language, "upload"))
    if _looks_like_url(source):
        return
    path = os.path.expanduser(source)
    if readers.can_read(path):
        return
    if not os.path.isdir(path):
        raise HTTPException(422, "I could not find that folder." if language == "en" else t("git_observer.no_such_dir"))
    if not os.path.exists(os.path.join(path, ".git")):
        raise HTTPException(422, "That folder is not a Git repository." if language == "en" else t("git_observer.not_a_repo"))


def _study(twin_id: str, source: str, job: dict[str, Any]) -> None:
    """The reading itself: read, learn what it says about them, judge it, keep it."""
    def read() -> tuple[str, str, str, str, dict[str, Any]]:
        path = os.path.expanduser(source)
        if not _looks_like_url(source) and readers.can_read(path):
            doc = readers.read(path)
            return _from_doc(doc, f"read_{doc['kind']}")
        summary = (git_observer.summarise_remote(source) if _looks_like_url(source)
                   else git_observer.summarise(path))
        return ("git", "git", "git_scan", summary["state_text"],
                {**summary["features"], "kind": "git", "title": source, "meta": "",
                 "excerpt": summary["state_text"]})

    _learn(twin_id, job, read, source)


def _from_doc(doc: dict[str, Any], trigger: str) -> tuple[str, str, str, str, dict[str, Any]]:
    """A reader's or connector's document as (scope, kind, trigger, state_text, features)."""
    return (doc["scope"], doc["kind"], trigger, doc["state_text"],
            {**doc["features"], "kind": doc["kind"], "title": doc["title"],
             "meta": doc["meta"], "excerpt": doc["excerpt"]})


def _learn(twin_id: str, job: dict[str, Any],
           read: Callable[[], tuple[str, str, str, str, dict[str, Any]]], source: str) -> None:
    """Read (whatever ``read`` does), learn what it says about them, judge it, keep it."""
    language = job.get("language")
    try:
        twin = _twin_or_404(twin_id)
        scope, kind, trigger, state_text, features = read()
        excerpt = features["excerpt"]

        # Handing it over opens the scope, recorded like any grant, so the authorisation
        # screen agrees with what the twin can plainly see.
        _store.set_grant(twin_id, scope, True)
        learned = learning.learn(_backend, who=twin.get("resident_context") or "",
                                 name=twin.get("display_name"), kind=kind, excerpt=excerpt)
        _remember_safely(_memory.absorb_material, twin_id, learned,
                         title=str(features.get("title") or source), excerpt=excerpt,
                         owner_name=twin.get("display_name"))
        system = reply_copy.system_language(_voice_system(twin_id, twin, _now()), language)
        history = _history(twin_id)
        # Not invited: nobody is waiting on an answer, so it speaks only if what it concluded
        # clears the same bar as anything else it noticed by itself.
        judged = _run_pipeline(
            twin_id, state_text, {**features, "learned": learned}, trigger, language=language,
            render=lambda claim, confidence, _why: voice.opener(
                _backend, system=system, history=history, claim=claim,
                confidence=confidence, why=state_text,
            ),
        )
        job.update(status="done", context_id=judged["context_id"], learned=len(learned))
        # Only when it did not already say something about it through the pipeline.
        if not judged.get("spoke"):
            _note(twin_id, reply_copy.copy(language, "material.done", name=job["name"], count=len(learned))
                  if learned else reply_copy.copy(language, "material.done_nothing", name=job["name"]), job)
    except (readers.NotReadable, git_observer.NotARepository, connectors.ConnectError) as exc:
        job.update(status="failed", error=str(exc))
    except HTTPException as exc:
        job.update(status="failed", error=str(exc.detail))
    except Exception as exc:          # a background job must never take the service with it
        job.update(status="failed", error=t("material.failed", reason=type(exc).__name__))
    finally:
        job["finished_at"] = _now()
        if job["status"] == "failed":
            _note(twin_id, reply_copy.copy(language, "material.failed_note", name=job["name"], reason=job["error"]), job)


def _looks_like_url(source: str) -> bool:
    return source.startswith(("http://", "https://", "git@", "ssh://", "git://"))


def _run_pipeline(
    twin_id: str,
    state_text: str,
    features: dict[str, Any],
    trigger: str | None,
    observed_at: datetime | None = None,
    *,
    invited: bool = False,
    language: Language | None = None,
    render: Callable[[str, float, str], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Everything after a situation exists, whoever noticed it.

    ``render`` is how a claim it decided to say becomes a sentence: the voice, given the claim
    and its confidence and the reason for the tone. Without one, or when the model cannot be
    reached, the fixed template says it instead -- worse to read, but never silence where an
    answer was owed. A render may answer *without* the claim (``claim_said: False``); the
    claim then counts as held back, and the reply comes back as ``reply_unsaid``.

    Split out because a twin has two sources of situations and only one of them is a device.
    The other is its own record — a guess coming due, a claim it made that nothing has moved
    on since, a fortnight of silence — and none of that needs anyone's files. A new twin has
    an empty record and the profile it was given at registration, which is why the first
    situation it ever judges is one it writes about itself.
    """
    body = PostContext(twin_id=twin_id, state_text=state_text, features=features,
                       trigger=trigger, observed_at=observed_at)
    twin = _twin_or_404(body.twin_id)
    now = _now()

    context_id = f"ctx_{uuid.uuid4().hex[:8]}"
    _store.add_context(
        {
            "context_id": context_id,
            "twin_id": body.twin_id,
            "state_text": body.state_text,
            "features": body.features,
            "trigger": body.trigger,
            "observed_at": body.observed_at or now,
        }
    )

    onto_row = _store.get_ontology(body.twin_id)
    if onto_row is None:
        raise HTTPException(409, "twin has no published ontology")
    ontology = {
        "roles": onto_row["roles"],
        "rules": onto_row["rules"],
        "permissions": onto_row["permissions"],
        # The question this twin is for. Absent for a twin registered before extraction
        # existed, or one whose extraction fell back, and composer.core_of fills it in.
        "core": onto_row.get("core"),
        "default_domain": DEFAULT_ONTOLOGY["default_domain"],
    }

    # X in M(X,Q,S): who this person is, then what just happened. The resident paragraph goes
    # first and on every call — "this is their fifteenth year" is what decides whether three
    # months of sunk effort reads as ordinary or as a trap, and the observer's few hundred words
    # cannot carry it.
    resident = (twin.get("resident_context") or "").strip()
    context_text = f"{resident}\n\n{body.state_text}" if resident else body.state_text

    questions = composer.compose(
        ontology, body.features,
        # A claim about *this* situation, whenever there is a concrete one. It used to be
        # only what they typed, so a repository the twin had just read -- six commits, three
        # branches opened and never touched again -- composed no claim at all, fell back to
        # the core sentence, found advice there and went quiet. Reading someone's work and
        # then having nothing to say about it is the failure this exchange exists to avoid.
        about_what_they_said=body.trigger in ("told", "git_scan"),
    )
    judged = _backend.judge(context_text, questions)
    results = judged["results"]

    # Options the model invented for itself are counted, so that one it keeps choosing can
    # later become a role the ontology names.
    for question in questions:
        if question.get("source") == "model":
            chosen = (results.get(question["id"]) or {}).get("selected")
            if chosen and chosen != composer.ABSTAIN:
                _store.bump_emergent(body.twin_id, str(chosen))

    domain = composer.domain_of(ontology)
    conclusion, confidence_raw, triggered_rule = composer.conclusion_from(
        questions, results, ontology
    )

    calibration = _store.get_calibration(body.twin_id, domain)
    curve = (calibration or {}).get("curve") or []
    calibrated = bool(curve)
    confidence = judging.apply_calibration(curve, confidence_raw) if calibrated else confidence_raw

    stage = _stage_for(body.twin_id)
    worth = speaker.worth_score(results)
    tone, reason = speaker.decide_tone(
        confidence,
        can_assert=stage.can_assert,
        invited=invited,
        quiet=speaker.in_quiet_hours(
            twin.get("quiet_hours") or [], twin.get("timezone") or "UTC", now
        ),
        spoken_today=_store.count_spoken_since(body.twin_id, _day_start(now)),
        daily_cap=twin["daily_speak_cap"],
        calibrated=calibrated,
        worth_speaking=worth,
    )
    # The last gate, and the one that is about the sentence rather than about the moment.
    #
    # When the model proposes nothing falsifiable, the claim abstains and the fallback is the
    # core sentence this person was read as having -- which the extraction writes as advice,
    # because that is what someone asks for when they ask what their twin would say. Advice
    # cannot be settled. Saying it books a judgment that will never come due, never be scored,
    # and never move the calibration, while reading on screen exactly like one that will.
    #
    # Staying quiet is not a failure here: it is counted, it is shown on the record as a
    # judgment held back, and if the situation resolves the way the twin was leaning it is
    # credited for having been right without saying so. A twin with
    # nothing falsifiable to say has something to do, and it is this.
    if tone != "silent" and not judging.claims_only([conclusion]):
        tone, reason = "silent", t("tone.nothing_falsifiable")

    due_at = speaker.horizon(results)
    rule_text = None
    if triggered_rule:
        rule_text = next(
            (r.get("text") for r in onto_row["rules"] if r["id"] == triggered_rule), None
        )
    basis = body.features.get("basis")

    # Whether it already said this, recently enough that repeating it in full would read as
    # not having listened. Checked against what it actually said rather than against the
    # ontology, because what matters is what is on the person's screen.
    recent = _store.list_judgments(body.twin_id, since=now - timedelta(hours=REPEAT_WINDOW_HOURS),
                                   spoke=True)
    repeating = any(j["conclusion"] == conclusion for j in recent)
    # What it actually put on screen lately, so the fixed parts of the sentence are said once
    # and not on every line. Read from the ledger rather than tracked separately: what matters
    # is what the person has already read.
    said_recently = tuple(str(j.get("utterance_text") or "") for j in recent)

    spoken = render(conclusion, confidence, reason) if (render and tone != "silent") else None
    unsaid = None
    if spoken is not None and spoken.get("claim_said") is False:
        unsaid, spoken = spoken, None
        tone, reason = "silent", t("tone.below_bar")
    if render and spoken is None and language == "en" and tone != "silent":
        tone, reason = "silent", t("tone.nothing_falsifiable")
    text = (
        spoken["text"] if spoken else speaker.utterance(
            tone=tone, conclusion=conclusion, confidence=confidence, rule_text=rule_text,
            basis=basis, due_at=due_at, calibrated=calibrated, repeating=repeating,
            said_recently=said_recently,
        )
    ) if tone != "silent" else None

    judgment_id = f"j_{uuid.uuid4().hex[:10]}"
    sealed_payload = {
        "judgment_id": judgment_id,
        "twin_id": body.twin_id,
        "conclusion": conclusion,
        "confidence": round(confidence, 4),
        "due_at": due_at.isoformat(),
        "verify_by": t("judgment.verify_by_default"),
        "created_at": now.isoformat(),
    }
    seal_hash, seal_salt = speaker.seal(sealed_payload)

    _store.add_judgment(
        {
            "judgment_id": judgment_id,
            "twin_id": body.twin_id,
            "context_id": context_id,
            "ontology_version": onto_row["version"],
            "domain": domain,
            "questions": [_public_question(q) for q in questions],
            "results": results,
            "conclusion": conclusion,
            "confidence_raw": round(confidence_raw, 4),
            "confidence": round(confidence, 4),
            "confidence_state": "calibrated" if calibrated else "provisional",
            "baseline": {
                "no_intervention": body.features.get("no_intervention"),
                "expected_gain": body.features.get("expected_gain"),
                "interrupt_cost": round(1.0 - worth, 4),
            },
            "spoke": tone != "silent",
            "tone": tone,
            # Kept as decided, not recomputed on read: held because they were asleep, because
            # the fuse had blown, and because it was not worth it are three different facts
            # and only this one distinguishes them afterwards.
            "silence_reason": reason if tone == "silent" else None,
            "utterance_text": text,
            "seal_hash": seal_hash,
            "seal_salt": seal_salt,
            "due_at": due_at,
            "verify_by": sealed_payload["verify_by"],
            "created_at": now,
        }
    )

    # Too new to claim anything: ask instead, and be marked on the answer. Capped per day,
    # and only when nothing else has already interrupted them for this.
    learning = None
    # A question is an interruption too, so it is bounded by both its own cap and the one the
    # user set. Someone who turned the twin down to "record, do not speak" did not mean
    # "except when you are curious".
    asks_allowed = min(LEARNING_ASKS_PER_DAY, twin["daily_speak_cap"])
    # Never as the answer to something they just said. Being spoken to and replying with a
    # quiz about their motives is the twin changing the subject to itself; it asks when it
    # is the one starting the conversation.
    # Nor after something it read or looked up in the background: a quiz about their motives
    # popping up because it finished reading a repository is a non sequitur.
    background_read = (body.trigger or "") in ("git_scan", "research") \
        or (body.trigger or "").startswith("read_")
    if (not invited and not background_read and not stage.can_assert
            and _store.asks_since(body.twin_id, _day_start(now)) < asks_allowed):
        learning = _learning_ask(
            body.twin_id, context_id, questions, results, onto_row["version"], now
        )

    _meter_voice(body.twin_id, judgment_id, spoken or unsaid)
    _store.add_usage(
        {
            "entry_id": f"use_{uuid.uuid4().hex[:10]}",
            "twin_id": body.twin_id,
            "ref_id": judgment_id,
            "purpose": "judge",
            "provider": judged["backend"],
            "model": judged["model"],
            "tokens_in": judged.get("tokens_in", 0),
            "tokens_out": judged.get("tokens_out", 0),
            "state": "settled",
        }
    )

    return {
        "context_id": context_id,
        "judgment_id": judgment_id,
        "domain": domain,
        "conclusion": conclusion,
        "confidence": round(confidence, 4),
        "confidence_raw": round(confidence_raw, 4),
        "confidence_state": "calibrated" if calibrated else "provisional",
        "spoke": tone != "silent",
        "tone": tone,
        "silence_reason": None if tone != "silent" else reason,
        "utterance": text,
        "bubbles": spoken["bubbles"] if spoken else ([text] if text else []),
        "reply_unsaid": unsaid,
        "seal_hash": seal_hash,
        "due_at": due_at,
        "ontology_version": onto_row["version"],
        "judge_backend": judged["backend"],
        "stage": stage.as_dict(),
        # Present only while the twin is too new to assert. This is the card the front end
        # shows on day one, in place of the empty screen the old cold start produced.
        "learning_ask": learning,
        "questions": [_public_question(q) for q in questions],
    }


# ════════════════════════════════════ reading the record ═════════════════════════════════


class Tell(BaseModel):
    """What the person wants the twin to know. One box, their words."""

    text: str
    language: Language | None = None


@app.post("/v1/twins/{twin_id}/tell")
def tell(twin_id: str, body: Tell, background: BackgroundTasks) -> dict[str, Any]:
    """Tell the twin what you are working on, after registration.

    This is what the "I will just tell you" option on a request for material does. Until now
    the only chance to say it was the third registration screen, which is skippable and often
    skipped — and a twin whose only route to knowing anything was a screen the person clicked
    past is one that stays useless for as long as they do not reinstall.

    Every message is a turn in a conversation and gets an answer written by the voice, which
    reads the thread so far. Behind it, anything with a claim in it is judged and sealed like
    always; the claim reaches the reply only as a hint the voice may or may not use.

    What they are working on is updated by statements, not by questions: a question put to
    it is not news about their work. Who they are is re-read from it only when they are
    answering its request for material -- it used to be re-read on every message, which made
    every new twin rewrite its own ontology, with an extra model call, on every line of chat.
    """
    twin = _twin_or_404(twin_id)
    text = body.text.strip()
    if not text:
        raise HTTPException(422, "nothing to tell")
    now = _now()
    _maybe_capture_followup(twin_id, text, twin.get("timezone"))

    # Some messages have nothing in them to be right or wrong about. Answering them without
    # sealing anything is not the twin declining to work: a guess about an acknowledgement is a
    # row that can never be settled, and a guess about a path it cannot open claims it looked.
    kind = incoming.classify(text)

    # Everything they say goes into memory -- the record always, the sea when the extractor
    # finds something in their own words. In the background: it is a model call, and the
    # reply must not wait on it. A path or a link is not something they said about themselves.
    if kind not in ("path", "link"):
        background.add_task(_remember_safely, _memory.ingest, twin_id, text,
                            owner_name=twin.get("display_name"), zone=twin.get("timezone"))

    # A path or a link is the twin being handed the thing it asked for. Try to read it; only
    # if it is not a repository does it go back to saying so, with the reason.
    fixed: str | None = None
    if kind in ("path", "link"):
        try:
            _check_readable(text, body.language)
        except HTTPException as exc:
            kind, fixed = "cannot_read", str(exc.detail)
        else:
            # Handed something to read: say it was received and read it in the background.
            # The reply is short on purpose -- what it learns comes later, on the desk and in
            # the evening summary, not as a report in the same breath.
            job = _new_job(twin_id, text, language=body.language)
            background.add_task(_study, twin_id, text, job)
            reply = reply_copy.copy(body.language, "material.queued", name=job["name"])
            _store.add_context({
                "context_id": f"ctx_{uuid.uuid4().hex[:8]}", "twin_id": twin_id,
                "state_text": text, "trigger": "told", "observed_at": now,
                "features": {"unjudgeable": "read_material", "reply": reply, "bubbles": [reply]},
            })
            return {"twin_id": twin_id, "reply": reply, "bubbles": [reply], "judged": False,
                    "why_not": "queued", "job": job, "stage": _stage_for(twin_id).as_dict()}

    # Asked to go and read up on something: say so, and go.
    topic = incoming.research_topic(text) if kind not in ("path", "link", "cannot_read") else None
    if topic:
        job = _new_job(twin_id, topic, kind="research", language=body.language)
        gap = _remember_safely(_memory.ask_to_study, twin_id, topic, said=text)
        background.add_task(_research, twin_id, topic, job, gap["node_id"] if gap else None)
        reply = reply_copy.copy(body.language, "research.queued", topic=topic)
        _store.add_context({
            "context_id": f"ctx_{uuid.uuid4().hex[:8]}", "twin_id": twin_id,
            "state_text": text, "trigger": "told", "observed_at": now,
            "features": {"unjudgeable": "research", "reply": reply, "bubbles": [reply]},
        })
        return {"twin_id": twin_id, "reply": reply, "bubbles": [reply], "judged": False,
                "why_not": "research", "job": job, "stage": _stage_for(twin_id).as_dict()}

    # Read before this message is stored, so the history ends where the new line begins.
    system = reply_copy.system_language(_voice_system(twin_id, twin, now, said=text), body.language)
    history = _history(twin_id)

    def say(hint: tuple[str, float] | None = None) -> dict[str, Any] | None:
        return voice.reply(_backend, system=system, history=history, said=text, hint=hint)

    if kind != "judgeable":
        # A path it could not read gets the reason verbatim: that is a fact, not a mood.
        # Asked whether it is an AI: the answer is yes, in the first sentence. Left to the
        # general rule it answered "I'm the sidekick you wrote yourself", which is true and
        # evades the question.
        spoken = None if fixed else (
            voice.reply(_backend, system=system + "\n\n" + t("voice.who_hint"),
                        history=history, said=text)
            if kind == "who_are_you" else say()
        )
        fallback = (reply_copy.copy(body.language, kind if kind in reply_copy.FIXED_ZH_KEYS else "generic")
                    if body.language == "en" else incoming.reply_for(kind))
        reply = spoken["text"] if spoken else (fixed or fallback or "")
        context_id = f"ctx_{uuid.uuid4().hex[:8]}"
        # Kept as a context so the thread still shows what they said, with the trigger naming
        # why nothing was judged. Contexts are evidence; only judgments are commitments.
        _store.add_context(
            {
                "context_id": context_id,
                "twin_id": twin_id,
                "state_text": text,
                "features": {"unjudgeable": kind, "reply": reply,
                             "bubbles": spoken["bubbles"] if spoken else [reply]},
                "trigger": "told",
                "observed_at": now,
            }
        )
        _meter_voice(twin_id, context_id, spoken)
        return {
            "twin_id": twin_id,
            "reply": reply,
            "bubbles": spoken["bubbles"] if spoken else [reply],
            "judged": False,
            "why_not": kind,
            "heard": profiling.heard(twin.get("profile") or {}),
            "ontology_version": (_store.get_ontology(twin_id) or {}).get("version", 0),
            "rewrote_ontology": False,
            "stage": _stage_for(twin_id).as_dict(),
        }

    profile = dict(twin.get("profile") or {})
    onto = _store.get_ontology(twin_id)
    version = onto["version"] if onto else 0
    rewrote = False

    # Answering its request for material in words: this is what they are working on.
    material_asks = [a for a in _store.open_asks(twin_id)
                     if (a.get("meta") or {}).get("kind") == "material"]
    if material_asks or not text.rstrip().endswith(tuple(t("asked_us.marks"))):
        profile["current_thing"] = text
        _store.update_profile(twin_id, profile, profiling.resident_context(profile))
    if material_asks:
        for ask in material_asks:
            _store.answer_ask(ask["ask_id"], text)

        # Re-read them, but only while nothing is riding on the old reading. The record
        # outranks the question once there is a record.
        if onto is not None and growth.settled_total(_store.domain_stats(twin_id)) == 0:
            extracted = profiling.extract_ontology(_backend, profile)
            if extracted:
                version = _store.put_ontology(
                    {
                        "twin_id": twin_id, "state": "published",
                        "roles": extracted["roles"],
                        "rules": profiling.rules_for(extracted["roles"]),
                        "permissions": onto["permissions"],
                        "core": _keep_domain(onto, extracted["core"]),
                        "source": "model_from_tell",
                    }
                )
                rewrote = True

    def render(claim: str, confidence: float, why: str) -> dict[str, Any] | None:
        # Asked, but holding the claim too weakly to put it in front of them: the old rule
        # said it anyway ("you asked, so here it is, but I'm not sure"), because the claim was
        # the only reply there was. With a voice the reply does not need it, so it stays
        # sealed and unsaid. None (no model) falls through to that old rule.
        if why == t("tone.answering_unsure"):
            plain = say()
            return {**plain, "claim_said": False} if plain else None
        return say((claim, confidence))

    # Then answer, with whatever it concluded as the hint. Sealed and settled like anything
    # else it says, because the claim inside the reply is on the record.
    judged = _run_pipeline(
        twin_id, text,
        {"basis": t("tell.basis"), "no_intervention": t("tell.no_intervention")},
        "told", invited=True, language=body.language, render=render,
    )

    reply = judged.get("utterance")
    bubbles = judged.get("bubbles") or []
    if not reply:
        # Nothing it could be held to -- which is no reason not to answer. The claim stays
        # unsaid and sealed; the person still gets a reply.
        spoken = judged.get("reply_unsaid")
        if spoken is None:
            spoken = say()
            _meter_voice(twin_id, judged["context_id"], spoken)
        fallback = (reply_copy.copy(body.language, "generic") if body.language
                    else (judged.get("silence_reason") or ""))
        reply = spoken["text"] if spoken else fallback
        bubbles = spoken["bubbles"] if spoken else [reply]
        _store.set_context_reply(judged["context_id"], {"reply": reply, "bubbles": bubbles})

    return {
        **judged,
        # The one line to put on screen. Never empty: being spoken to always gets an answer.
        "reply": reply,
        "bubbles": bubbles,
        "judged": True,
        "heard": profiling.heard(profile),
        "resident_context": profiling.resident_context(profile),
        "ontology_version": version,
        # True when what it is *for* changed because of this. The front end shows the new
        # question back to them; silently changing what a twin judges would be worse.
        "rewrote_ontology": rewrote,
    }


class TickRequest(BaseModel):
    language: Language | None = None


@app.post("/v1/twins/{twin_id}/tick")
def tick(twin_id: str, body: TickRequest | None = None) -> dict[str, Any]:
    """Give the twin a chance to notice something on its own. Safe to call on a schedule.

    This is the answer to "what makes it speak when nobody has told it anything". Three of the
    four things worth raising need no device at all — a guess it made has come due, a claim it
    made has had no movement, or it has heard nothing for a week — and on day one, when the
    record is empty, the thing it raises is what the person told it at registration.

    Returns ``spoke: null`` far more often than not. A twin that found something to say every
    time it was asked would be a twin nobody believed, so having nothing is the expected
    answer and is reported as one rather than as an error.
    """
    twin = _twin_or_404(twin_id)
    now = _now()
    language = body.language if body else None

    onto_row = _store.get_ontology(twin_id)
    if onto_row is None:
        raise HTTPException(409, "twin has no published ontology")
    core = composer.core_of({"core": onto_row.get("core")})

    # Everything it could raise, read off its own record. Due judgments it has not settled,
    # claims it made that nothing has come back on, and when it last heard from them at all.
    due = [j for j in _store.due_judgments(now, twin_id)
           if _store.get_settlement(j["judgment_id"]) is None]
    recent = _store.list_judgments(twin_id)
    unanswered = [j for j in recent
                  if j.get("spoke") and _store.get_settlement(j["judgment_id"]) is None]
    last_contact = max(
        (j["created_at"] for j in recent), default=None
    )

    # Whether it has anything of this person's to look at yet. Without it the twin has only
    # a profile, and pronouncing on someone from a profile is guessing — which they can tell.
    #
    # A sentence they typed at registration used to count, and that was the bug behind the
    # whole complaint that it never asks for anything: `current_thing` is always set, so this
    # was always true, so the branch that asks for material was unreachable from the first
    # minute of the twin's life. A sentence about the work is not the work. Material is a
    # scope they opened or something an observer actually posted — things the twin can read
    # and be wrong about, rather than a description it can only paraphrase back.
    grants = [g for g in _store.list_grants(twin_id) if not g.get("revoked_at")]
    observed = [c for c in _store.list_contexts(twin_id) if _is_material(c)]
    has_material = bool(grants) or bool(observed)

    # The day's summary, once it is evening in their clock. Built here so that the scheduler
    # that already calls tick every hour is all it takes for it to be waiting when they look.
    try:
        local_hour = now.astimezone(ZoneInfo(twin.get("timezone") or "UTC")).hour
    except Exception:
        local_hour = now.hour
    if local_hour >= DIGEST_HOUR:
        _digest(twin_id, twin, now)
    # And go and read up on something by itself, now and then.
    _maybe_research(twin_id, now, language)
    # The memory layer's own heartbeat: the night's consolidation, and coming back to ask
    # about something it tried and failed to learn.
    _memory_heartbeat(twin_id, twin)

    situation = selfcontext.build(
        twin, core, due=due, unanswered=unanswered, last_contact=last_contact,
        has_material=has_material, now=now,
    )
    if situation is None:
        return {"twin_id": twin_id, "spoke": None,
                "reason": t("tick.nothing_to_say"),
                "stage": _stage_for(twin_id).as_dict()}

    # Before the branch below can return: a role the twin keeps inventing is its own track,
    # and asking for material is not a reason to stop noticing one. They used to be in the
    # other order, so a twin that had nothing to look at never noticed a role either.
    _promotion_ask(twin_id, now)

    if situation.get("kind") == "material":
        return _material_ask(twin_id, situation, now, language)

    system = reply_copy.system_language(_voice_system(twin_id, twin, now), language)
    history = _history(twin_id)
    return _run_pipeline(
        twin_id, situation["state_text"], situation["features"], situation["trigger"], language=language,
        # When it starts the conversation itself, the claim still comes out in its own words,
        # with what made it bring this up now as the reason.
        render=lambda claim, confidence, _why: voice.opener(
            _backend, system=system, history=history, claim=claim, confidence=confidence,
            why=situation["state_text"],
        ),
    )


def _render_proactive(twin_id: str, twin: dict[str, Any], action: dict[str, Any]) -> str:
    """Phrase an inner thought in the twin's own voice, falling back to its raw content."""
    content = str(action.get("content") or "").strip()
    try:
        system = _voice_system(twin_id, twin, _now())
        history = _history(twin_id)
        spoken = voice.opener(
            _backend, system=system, history=history, claim=content,
            confidence=float(action.get("drive") or 0.7),
            why=str(action.get("stimulus") or "proactive"),
        )
        if spoken and spoken.strip():
            return spoken.strip()
    except Exception:
        pass
    return content


def _memory_heartbeat(twin_id: str, twin: dict[str, Any]) -> None:
    plan = _remember_safely(_memory.decide, twin_id, twin.get("timezone")) or []
    handled_promises: set[str] = set()
    handled_gaps: set[str] = set()
    # Route consciousness-driven proactive thoughts first so quiet hours / cooldown / ignore
    # backoff govern outreach, and avoid duplicate legacy remind/ask notes for the same node.
    for action in plan:
        if action["do"] == "proactive":
            msg = _render_proactive(twin_id, twin, action)
            if msg:
                _note(twin_id, msg)
            stim = action.get("stimulus")
            basis = list(action.get("basis_nodes") or [])
            if stim == "promise_due":
                for nid in basis:
                    _remember_safely(_memory.mark_reminded, twin_id, nid)
                    handled_promises.add(nid)
            elif stim == "gap_blocked":
                for nid in basis:
                    gap = _memory.store.get_node(nid)
                    if gap is not None:
                        gap["attrs"]["asked_owner"] = True
                        _memory.store.put_node(gap)
                        handled_gaps.add(nid)
    for action in plan:
        if action["do"] == "consolidate":
            threading.Thread(target=_remember_safely, args=(_memory.consolidate, twin_id),
                             daemon=True).start()
        elif action["do"] == "rehearse":
            # Predictions only: nothing is said to anyone, and nothing enters memory.
            threading.Thread(target=_remember_safely, args=(_memory.rehearse, twin_id),
                             daemon=True).start()
        elif action["do"] == "purge":
            _remember_safely(_memory.purge_raw, twin_id)
        elif action["do"] == "remind" and action["node_id"] not in handled_promises:
            # Gate suppressed or deferred this reminder; do not bypass Speaking Drive Gate.
            continue
        elif action["do"] == "ask" and action["gap_id"] not in handled_gaps:
            # Gate suppressed or deferred this gap question; do not bypass Speaking Drive Gate.
            continue


def _material_ask(twin_id: str, situation: dict[str, Any], now: datetime,
                  language: Language | None = None) -> dict[str, Any]:
    """Ask for something to look at. Not a judgment, and deliberately not sealed as one.

    There is no claim in "please show me something", so there is nothing to be right or wrong
    about and nothing that could ever be settled. Sealing it would put a permanently open
    commitment in the ledger and break the one number the whole record rests on — that nothing
    comes due without a mark against it.

    Asked once and then left alone until it is answered. A twin that asks for your files every
    morning is not eager, it is a nag, and the person has already said no.
    """
    options = situation["options"]
    if language == "en":
        situation = {**situation, "question": reply_copy.copy(language, "material_question"),
                     "why": reply_copy.copy(language, "material_why")}
        options = [{**option, "label": reply_copy.copy(language, f"material_{option['id']}")}
                   for option in options]
    existing = next(
        (a for a in _store.open_asks(twin_id) if (a.get("meta") or {}).get("kind") == "material"),
        None,
    )
    if existing is not None:
        return {"twin_id": twin_id, "spoke": None, "reason": t("tick.already_asked"),
                "material_ask": _public_ask(existing),
                "stage": _stage_for(twin_id).as_dict()}

    ask_id = f"ask_{uuid.uuid4().hex[:10]}"
    _store.add_ask(
        {
            "ask_id": ask_id,
            "twin_id": twin_id,
            "judgment_id": None,
            "question": situation["question"],
            "options": [o["label"] for o in options],
            "reason": situation["why"],
            # The ids the front end acts on: one opens a directory picker, one opens a text
            # box, one is a refusal. Carried separately from the labels so the copy can change
            # without the client's behaviour changing with it.
            "meta": {"kind": "material", "actions": [o["id"] for o in options]},
            "created_at": now,
        }
    )
    return {
        "twin_id": twin_id,
        "spoke": None,
        "reason": t("tick.asked_for_material"),
        "material_ask": {
            "ask_id": ask_id,
            "question": situation["question"],
            "why": situation["why"],
            "options": options,
        },
        "stage": _stage_for(twin_id).as_dict(),
    }


def _promotion_ask(twin_id: str, now: datetime) -> None:
    """Raise "shall I write this down?" as an ask, like everything else it wants from them.

    It used to be a separate field on a separate screen with its own answer endpoint, which
    made four different ways for the twin to want something and four places to look for them.
    There is one: it goes in the thread, and the one answer endpoint resolves it.
    """
    open_now = {a["question"] for a in _store.open_asks(twin_id)}
    for promotion in settler.promotions(_store, twin_id):
        if promotion["question"] in open_now:
            continue
        _store.add_ask(
            {
                "ask_id": f"ask_{uuid.uuid4().hex[:10]}",
                "twin_id": twin_id,
                "judgment_id": None,
                "question": promotion["question"],
                "options": t("emergent.options"),
                "reason": t("emergent.reason", count=promotion["hit_count"]),
                "meta": {"kind": "promotion", "option_text": promotion["option_text"]},
                "created_at": now,
            }
        )
        return          # one at a time; a queue of them is a settings screen in disguise


def _accept_role(twin_id: str, option_text: str) -> int | None:
    """Write the new role into a new ontology version. The only path by which one grows."""
    row = _store.get_ontology(twin_id)
    if row is None:
        return None
    role_id = f"user_{uuid.uuid4().hex[:6]}"
    roles = [*row["roles"], {"id": role_id, "label": option_text, "stance": option_text,
                             "loud_when": "", "user_edited": True}]
    version = _store.put_ontology(
        {
            "twin_id": twin_id, "state": "published", "roles": roles, "rules": row["rules"],
            "permissions": row["permissions"], "core": row.get("core"),
            "source": "user_edited",
        }
    )
    _store.resolve_emergent(twin_id, option_text, role_id)
    return version


def _public_ask(ask: dict[str, Any]) -> dict[str, Any]:
    meta = ask.get("meta") or {}
    labels = ask.get("options") or []
    actions = meta.get("actions") or []
    return {
        "ask_id": ask["ask_id"],
        "question": ask["question"],
        "why": ask.get("reason"),
        "options": [{"id": a, "label": label}
                    for a, label in zip(actions, labels, strict=False)],
    }


MAIN_SESSION = "main"


def _ctx_session(context: dict[str, Any]) -> str:
    return str((context.get("features") or {}).get("session_id") or MAIN_SESSION)


def _thread_items(twin_id: str, limit: int = 50, session: str | None = None) -> list[dict[str, Any]]:
    """Every line of the conversation, oldest first, assembled from the ledger.

    A turn they started is one context (what they said) and at most one answer: the judgment
    sealed for it when the reply carried a claim, otherwise the reply kept on the context. Both
    are never shown, or the same answer appears twice.

    `session` scopes the thread to one chat window. The main session also carries everything
    the twin raised on its own (notes, briefs, claims, asks); side sessions only hold the turns
    typed in them. Memory is shared across all of them either way.
    """
    sess = session or MAIN_SESSION
    is_main = sess == MAIN_SESSION
    items: list[dict[str, Any]] = []
    judgments = _store.list_judgments(twin_id) if is_main else []
    spoken_for = {j["context_id"] for j in judgments
                  if j.get("spoke") and j.get("utterance_text")}

    fetch = limit if is_main else min(2000, max(limit * 6, 300))
    for context in _store.list_contexts(twin_id, trigger="told", limit=fetch):
        if _ctx_session(context) != sess:
            continue
        items.append({
            "kind": "said_by_user",
            "at": context["observed_at"],
            "text": context["state_text"],
        })
        # A reply with nothing sealed behind it: what it says when there was no claim to make,
        # or when it was handed something it cannot open. Carried on the context because that
        # is the only row it has -- and it has to be carried, or the answer the person just
        # read vanishes the moment the thread reloads.
        features = context.get("features") or {}
        if features.get("reply") and context["context_id"] not in spoken_for:
            items.append({
                "kind": "replied_by_twin",
                "at": context["observed_at"],
                "text": features["reply"],
                "bubbles": features.get("bubbles") or voice.bubbles(features["reply"]),
                "why_not": features.get("unjudgeable"),
                "people": features.get("people") or None,
                "people_query": features.get("people_query") or None,
            })

    if not is_main:
        items.sort(key=lambda row: (str(row["at"]), 0 if row["kind"] == "said_by_user" else 1))
        return items[-limit:]

    # Collapse identical legacy briefs without changing the stored conversation.
    seen_briefs: set[tuple[str, str, str]] = set()
    brief_prefixes = tuple(proactive_engine.BRIEF_PREFIXES.values())
    notes = _store.list_contexts(twin_id, trigger="note", limit=limit)
    for note in reversed(notes):
        features = note.get("features") or {}
        reply = features.get("reply")
        if isinstance(reply, str) and reply.startswith(brief_prefixes):
            key = (str(note["observed_at"])[:4], reply, json.dumps(
                features.get("proactive_cards") or [], sort_keys=True, default=str,
            ))
            if key in seen_briefs:
                continue
            seen_briefs.add(key)
        if reply:
            items.append({
                "kind": "replied_by_twin",
                "at": note["observed_at"],
                "text": features["reply"],
                "bubbles": features.get("bubbles") or voice.bubbles(features["reply"]),
                "why_not": "note",
                "proactive_cards": features.get("proactive_cards") or None,
            })

    for judgment in judgments:
        if not judgment.get("spoke") or not judgment.get("utterance_text"):
            continue
        settlement = _store.get_settlement(judgment["judgment_id"])
        items.append({
            "kind": "said_by_twin",
            "at": judgment["created_at"],
            "text": judgment["utterance_text"],
            "bubbles": voice.bubbles(judgment["utterance_text"]),
            # The claim on its own, beside the sentence it was spoken in. The sentence is what
            # was said; the claim is what it is held to, and a screen shows it on demand.
            "conclusion": judgment["conclusion"],
            "judgment_id": judgment["judgment_id"],
            "tone": judgment["tone"],
            "confidence": judgment["confidence"],
            "confidence_state": judgment["confidence_state"],
            "due_at": judgment["due_at"],
            "seal_hash": judgment["seal_hash"],
            # Present once it has been marked. This is the line that makes the thread a
            # record rather than a chat log: every claim in it eventually gets a verdict.
            "settlement": {"correct": settlement["correct"], "at": settlement["settled_at"]}
            if settlement and settlement["outcome"] == "passed" else None,
        })

    for ask in _store.list_asks(twin_id, limit=limit):
        items.append({
            "kind": "asked_by_twin",
            "at": ask["created_at"],
            "ask_id": ask["ask_id"],
            "text": ask["question"],
            "why": ask.get("reason"),
            "options": ask.get("options") or [],
            "answer": ask.get("answer"),
            "answered_at": ask.get("answered_at"),
            "actions": (ask.get("meta") or {}).get("actions"),
        })

    # Ties broken so that what they said comes before the answer to it.
    order = {"said_by_user": 0, "replied_by_twin": 1, "said_by_twin": 1, "asked_by_twin": 2}
    items.sort(key=lambda row: (str(row["at"]), order.get(row["kind"], 3)))
    return items[-limit:]


@app.get("/v1/twins/{twin_id}/sessions")
def list_chat_sessions(twin_id: str) -> dict[str, Any]:
    """Chat windows for this twin, newest first. All of them share one memory."""
    _twin_or_404(twin_id)
    groups: dict[str, dict[str, Any]] = {}
    for ctx in _store.list_contexts(twin_id, trigger="told", limit=2000):
        sid = _ctx_session(ctx)
        feats = ctx.get("features") or {}
        if feats.get("session_deleted"):
            continue
        at = str(ctx.get("observed_at") or "")
        g = groups.get(sid)
        if g is None:
            title = re.sub(r"\s+", " ", str(ctx.get("state_text") or "")).strip()[:28]
            groups[sid] = {"id": sid, "title": title, "created_at": at, "updated_at": at, "turns": 1}
        else:
            g["updated_at"] = at
            g["turns"] += 1
    main = groups.pop(MAIN_SESSION, None)
    others = sorted(groups.values(), key=lambda g: g["updated_at"], reverse=True)
    head = main or {"id": MAIN_SESSION, "title": "", "created_at": "", "updated_at": "", "turns": 0}
    head["main"] = True
    return {"sessions": [head, *others[:60]]}


@app.get("/v1/twins/{twin_id}/messages")
def messages(twin_id: str, limit: int = 50, session: str | None = None) -> dict[str, Any]:
    """The conversation, oldest first. This is what the main screen renders.

    A thread rather than a daily digest. The twin speaks first and often — most of what is
    here it raised itself — and the person can answer in words at any point, so what they are
    looking at is a conversation that has been going on rather than today's summary of one.

    Assembled from the ledger rather than stored separately. Every line is already a row
    somewhere: what it said is a judgment, what it asked is an ask, what the person told it is
    a context they wrote. Keeping a second copy for display would let the two drift, and the
    thing on screen has to be the thing on the record.
    """
    _twin_or_404(twin_id)
    items = _thread_items(twin_id, limit, session=session)
    if session and session != MAIN_SESSION:
        return {
            "twin_id": twin_id,
            "messages": items,
            "while_you_were_away": None,
            "held_today": 0,
            "stage": _stage_for(twin_id).as_dict(),
            "session": session,
        }
    held = _held_only(_store.list_judgments(twin_id, since=_day_start(_now()), spoke=False))

    # What it swallowed because they had asked not to be disturbed. Shown at the top of the
    # thread when they next open it rather than pushed when the window ends: someone who set
    # quiet hours and is then woken at nine has not been given quiet hours. One line, naming
    # the best of it, because a backlog of four is the notification pile this is not.
    muted = [j for j in held if j.get("silence_reason") == t("tone.quiet_hours")]
    while_away = None
    if muted:
        best = max(muted, key=lambda j: j["confidence"])
        while_away = {
            "count": len(muted),
            "lead": t("today.while_you_were_away", count=len(muted)),
            "judgment_id": best["judgment_id"],
            "conclusion": best["conclusion"],
            "confidence": best["confidence"],
        }

    return {
        "twin_id": twin_id,
        "messages": items[-limit:],
        "while_you_were_away": while_away,
        # The line under the thread. Not a message: it is the shape of everything it decided
        # not to say today, and it is the only way that restraint is visible at all.
        "held_today": len(held),
        "stage": _stage_for(twin_id).as_dict(),
    }



@app.get("/v1/twins/{twin_id}/thoughts")
def thoughts(twin_id: str, days: int = 1) -> dict[str, Any]:
    """The ones it held back, with why: what the "thought 47 times today" row opens into."""
    _twin_or_404(twin_id)
    since = _day_start(_now()) - timedelta(days=max(0, days - 1))
    held = _held_only(_store.list_judgments(twin_id, since=since, spoke=False))
    return {
        "twin_id": twin_id,
        "count": len(held),
        "thoughts": [
            {
                "judgment_id": j["judgment_id"],
                "at": j["created_at"],
                "conclusion": j["conclusion"],
                "confidence": j["confidence"],
                "confidence_state": j["confidence_state"],
                "held_because": _held_reason(j),
                "seal_hash": j["seal_hash"],
                "due_at": j["due_at"],
            }
            for j in held
        ],
    }


def _held_only(judgments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The ones it actually swallowed.

    Learning judgments are stored unspoken because the user met them as an ask card, not as a
    sentence. They are not held-back thoughts, and letting them into "today I thought 47 times
    and said one" would make that line count the same moment twice.
    """
    return [j for j in judgments if j.get("tone") != "learning"]


def _held_reason(judgment: dict[str, Any]) -> str:
    """What it was told at the time, falling back for rows sealed before that was recorded."""
    stored = judgment.get("silence_reason")
    if stored:
        return str(stored)
    if judgment["confidence"] < speaker.SPEAK_AS_QUESTION:
        return t("held_because.low_confidence", percent=f"{judgment['confidence']:.0%}")
    return t("held_because.not_worth")


@app.get("/v1/judgments/{judgment_id}")
def get_judgment(judgment_id: str, reveal: bool = False) -> dict[str, Any]:
    """One judgment. ``reveal=true`` also returns the salt, so anyone can recompute the seal.

    The verification is the point: a hash we hold and never let anyone check is a hash that
    proves nothing about us.
    """
    judgment = _store.get_judgment(judgment_id)
    if judgment is None:
        raise HTTPException(404, f"no judgment {judgment_id}")
    settlement = _store.get_settlement(judgment_id)
    out = {
        "judgment_id": judgment_id,
        "twin_id": judgment["twin_id"],
        "domain": judgment["domain"],
        "ontology_version": judgment["ontology_version"],
        "conclusion": judgment["conclusion"],
        "confidence": judgment["confidence"],
        "confidence_raw": judgment["confidence_raw"],
        "confidence_state": judgment["confidence_state"],
        "baseline": judgment.get("baseline"),
        "spoke": judgment["spoke"],
        "tone": judgment["tone"],
        "utterance": judgment["utterance_text"],
        "questions": judgment["questions"],
        "results": judgment["results"],
        "seal_hash": judgment["seal_hash"],
        "due_at": judgment["due_at"],
        "verify_by": judgment["verify_by"],
        "created_at": judgment["created_at"],
        "settlement": settlement,
        "anchor": _store.get_anchor(judgment_id),
    }
    if reveal:
        out["seal_salt"] = judgment["seal_salt"]
        out["sealed_payload"] = {
            "judgment_id": judgment_id,
            "twin_id": judgment["twin_id"],
            "conclusion": judgment["conclusion"],
            "confidence": judgment["confidence"],
            "due_at": judgment["due_at"].isoformat()
            if isinstance(judgment["due_at"], datetime)
            else judgment["due_at"],
            "verify_by": judgment["verify_by"],
            "created_at": judgment["created_at"].isoformat()
            if isinstance(judgment["created_at"], datetime)
            else judgment["created_at"],
        }
    return out


@app.get("/v1/twins/{twin_id}/record")
def record(twin_id: str) -> dict[str, Any]:
    """The twin's standing: per domain, how often it guessed, settled, and was right.

    Reported per domain and never as one number, because "right 70% of the time" across
    unrelated questions has no referent, and because what a twin could one day be trusted to
    advise on is a domain and not a general competence.
    """
    _twin_or_404(twin_id)
    domains = []
    stats = _store.domain_stats(twin_id)
    calibrations: dict[str, dict[str, Any]] = {}
    for stat in stats:
        calibration = _store.get_calibration(twin_id, stat["domain"]) or {}
        calibrations[stat["domain"]] = calibration
        settled = int(stat["settled"])
        held = int(stat.get("held") or 0)
        held_and_right = int(stat.get("held_and_right") or 0)
        spoke_settled = int(stat.get("spoke_settled") or 0)
        spoke_correct = int(stat.get("spoke_correct") or 0)
        domains.append(
            {
                "domain": stat["domain"],
                "judged": int(stat["judged"]),
                "settled": settled,
                "correct": int(stat["correct"]),
                "hit_rate": round(int(stat["correct"]) / settled, 4) if settled else None,
                # What it said, and what it swallowed. Reported as two lines because they
                # answer two different questions: the first is whether to believe it, the
                # second is whether its threshold is set too high. A twin measured only on
                # what it chose to say is one that gets a perfect score by never speaking.
                "spoke": {
                    "settled": spoke_settled,
                    "correct": spoke_correct,
                    "hit_rate": round(spoke_correct / spoke_settled, 4) if spoke_settled else None,
                },
                "held_back": {
                    "count": held,
                    "right_anyway": held_and_right,
                    "note": t("record.held_back_note"),
                },
                "ece": calibration.get("ece"),
                "calibration_state": "calibrated"
                if calibration.get("curve")
                else "provisional",
                "curve": calibration.get("curve") or [],
                # What it would take for this twin to be worth listening to in this domain.
                # Stated as a threshold rather than a badge so the gap is always legible.
                "qualified_to_advise": bool(
                    settled >= 50
                    and calibration.get("ece") is not None
                    and calibration["ece"] <= 0.08
                ),
                "threshold": {"min_settled": 50, "max_ece": 0.08},
            }
        )
    return {
        "twin_id": twin_id,
        "stage": growth.stage_of(
            growth.settled_total(stats), growth.worst_ece(stats, calibrations)
        ).as_dict(),
        "domains": domains,
        "overdue_unsettled": _store.overdue_unsettled(_now(), twin_id),
    }


# ═════════════════════════════════════ settlement ════════════════════════════════════════


@app.post("/v1/judgments/{judgment_id}/settle")
def settle(judgment_id: str, body: Settle) -> dict[str, Any]:
    """Mark a judgment against what happened, and refit the curve it belongs to."""
    if _store.get_judgment(judgment_id) is None:
        raise HTTPException(404, f"no judgment {judgment_id}")
    if _store.get_settlement(judgment_id) is not None:
        raise HTTPException(409, "already settled")
    return settler.settle_from_evidence(
        _store, judgment_id, correct=body.correct, evidence=body.evidence,
        settled_by=body.settled_by,
    )


@app.post("/v1/twins/{twin_id}/settle-run")
def settle_run(twin_id: str) -> dict[str, Any]:
    """Run a settlement pass. Idempotent; safe to call on a schedule."""
    _twin_or_404(twin_id)
    return settler.run(_store, twin_id=twin_id)


# ═══════════════════════════════════════ asks ════════════════════════════════════════════



@app.post("/v1/asks/{ask_id}/answer")
def answer_ask(ask_id: str, body: AnswerAsk) -> dict[str, Any]:
    """Answer one of the twin's questions.

    When the question was a settlement question, answering it settles the judgment — which is
    why the twin asks at all rather than quietly letting the commitment lapse.
    """
    row = _store.answer_ask(ask_id, body.answer)
    if row is None:
        raise HTTPException(404, f"no ask {ask_id}")
    settlement = None
    judgment_id = row.get("judgment_id")
    meta = row.get("meta") or {}
    if judgment_id and _store.get_settlement(judgment_id) is None:
        if body.answer == t("settlement.answer_right"):
            settlement = settler.settle_from_evidence(
                _store, judgment_id, correct=True,
                evidence=t("settlement.user_confirmed"), settled_by="user",
            )
        elif body.answer == t("settlement.answer_wrong"):
            settlement = settler.settle_from_evidence(
                _store, judgment_id, correct=False,
                evidence=t("settlement.user_confirmed"), settled_by="user",
            )
        elif meta.get("kind") == "learning" and meta.get("model_choice"):
            # A learning ask offered this person's own positions back to them. The reply is
            # ground truth for the guess the model already committed to, so it settles rather
            # than merely being filed — which is what lets a new twin grow out of only asking.
            matched = body.answer == meta["model_choice"]
            settlement = settler.settle_from_evidence(
                _store, judgment_id, correct=matched,
                evidence=t("learning_ask.evidence", answer=body.answer,
                           guess=meta["model_choice"]),
                settled_by="user",
            )
    # An ask about writing a new role down resolves the ontology rather than the ledger.
    ontology_version = None
    if meta.get("kind") == "promotion":
        if body.answer == t("emergent.accept"):
            ontology_version = _accept_role(row["twin_id"], meta["option_text"])
        else:
            _store.resolve_emergent(row["twin_id"], meta["option_text"], None)

    return {
        "ask": row,
        "settlement": settlement,
        "ontology_version": ontology_version,
        "stage": _stage_for(row["twin_id"]).as_dict(),
    }




# ═══════════════════════════════════════ usage ═══════════════════════════════════════════


@app.get("/v1/twins/{twin_id}/usage")
def usage(twin_id: str) -> dict[str, Any]:
    """What this twin has cost. Metered from the first call because it cannot be backfilled."""
    _twin_or_404(twin_id)
    return {"twin_id": twin_id, **_store.usage_summary(twin_id)}


# ═══════════════════════════════════════ anchors ═════════════════════════════════════════


@app.post("/v1/judgments/{judgment_id}/anchor")
def anchor(judgment_id: str) -> dict[str, Any]:
    """Record where a judgment was published. v1 accepts the record; it does not broadcast.

    The endpoint exists now so that the column, the shape and the client call are fixed before
    there is anyone to verify a record for. Publishing is only worth doing once a twin's
    standing has to be checkable by someone who does not trust us, and until then a relay would
    be carrying a monologue.
    """
    if _store.get_judgment(judgment_id) is None:
        raise HTTPException(404, f"no judgment {judgment_id}")
    relays = [r for r in (os.getenv("LOKA_NOSTR_RELAYS") or "").split(",") if r]
    _store.set_anchor({"judgment_id": judgment_id, "nostr_event_id": None, "relays": relays})
    return {
        "judgment_id": judgment_id,
        "published": False,
        "relays": relays,
        "note": t("anchor_note"),
    }


# ═══════════════════ cloud events · realtime websocket · browser web push ═══════════════


class PushSubscribeBody(BaseModel):
    endpoint: str = Field(min_length=8, max_length=2000)
    keys: dict[str, str] = Field(default_factory=dict)
    device_label: str = Field(default="web", max_length=80)


class PushUnsubscribeBody(BaseModel):
    endpoint: str = Field(min_length=8, max_length=2000)


class WebhookEventBody(BaseModel):
    source: str = Field(default="loka-round-exchange", min_length=1, max_length=120)
    event_type: str = Field(default="proposal", min_length=1, max_length=80)
    title: str = Field(min_length=1, max_length=200)
    summary: str = Field(min_length=1, max_length=2000)
    url: str = Field(default="/twin?section=apps", max_length=400)
    urgency: Literal["low", "normal", "high"] = "normal"
    payload: dict[str, Any] = Field(default_factory=dict)


class ScheduleWakeupBody(BaseModel):
    delay_seconds: float = Field(gt=0, le=604800)
    source: str = Field(default="twin-reminder", min_length=1, max_length=120)
    title: str = Field(min_length=1, max_length=200)
    summary: str = Field(min_length=1, max_length=2000)
    url: str = Field(default="/twin", max_length=400)
    payload: dict[str, Any] = Field(default_factory=dict)


@app.get("/v1/push/vapid-public-key")
def get_vapid_public_key() -> dict[str, Any]:
    """Return the VAPID public key used by browsers to subscribe to offline Web Push."""
    return push_hub.vapid_public_info()


@app.post("/v1/twins/{twin_id}/push/subscribe")
def subscribe_push(twin_id: str, body: PushSubscribeBody) -> dict[str, Any]:
    """Register a browser Service Worker PushSubscription for offline notifications."""
    _twin_or_404(twin_id)
    return push_hub.subscribe(twin_id, body.endpoint, body.keys, device_label=body.device_label)


@app.delete("/v1/twins/{twin_id}/push/subscribe")
def unsubscribe_push(twin_id: str, body: PushUnsubscribeBody) -> dict[str, Any]:
    _twin_or_404(twin_id)
    return push_hub.unsubscribe(twin_id, body.endpoint)


@app.get("/v1/twins/{twin_id}/events")
def list_cloud_events(twin_id: str, limit: int = 30) -> dict[str, Any]:
    """Recent cloud events, webhook notifications, and proactive pushes for this twin."""
    _twin_or_404(twin_id)
    return {
        "twin_id": twin_id,
        "active_ws": push_hub.active_socket_count(twin_id),
        "subscriptions": len(push_hub.list_subscriptions(twin_id)),
        "events": push_hub.list_events(twin_id, limit=limit),
    }


@app.post("/v1/twins/{twin_id}/events/webhook")
async def ingest_webhook_event(twin_id: str, body: WebhookEventBody) -> dict[str, Any]:
    """Cloud event ingress for Loka services, external Personal Agents, and Other Twins.

    Evaluates the incoming event and immediately delivers it to all active WebSocket
    sessions as well as any subscribed offline Browser Web Push devices.
    """
    _twin_or_404(twin_id)
    result = await push_hub.deliver(
        twin_id,
        source=body.source,
        event_type=body.event_type,
        title=body.title,
        body=body.summary,
        url=body.url,
        urgency=body.urgency,
        payload=body.payload,
    )
    return {
        "ok": True,
        "twin_id": twin_id,
        **result,
    }


@app.post("/v1/twins/{twin_id}/events/schedule")
async def schedule_semantic_wakeup(twin_id: str, body: ScheduleWakeupBody) -> dict[str, Any]:
    """Schedule a one-shot cloud-managed wakeup (no user cron required)."""
    _twin_or_404(twin_id)
    return push_hub.schedule_wakeup(
        twin_id,
        delay_seconds=body.delay_seconds,
        source=body.source,
        title=body.title,
        body=body.summary,
        url=body.url,
        payload=body.payload,
    )


@app.websocket("/v1/twins/{twin_id}/ws")
async def twin_realtime_ws(websocket: WebSocket, twin_id: str) -> None:
    """Real-time WebSocket push channel for Web and Desktop clients."""
    if _store.get_twin(twin_id) is None:
        await websocket.close(code=4404, reason="not found")
        return

    if not auth.demo_mode():
        config = auth.privy_config()
        if config is None:
            await websocket.close(code=4503, reason="authentication unavailable")
            return
        raw_token = (
            websocket.query_params.get("token")
            or auth.bearer(websocket.headers.get("x-loka-user-authorization"))
            or auth.bearer(websocket.headers.get("authorization"))
        )
        subject = auth.verified_subject(config, raw_token)
        if subject is None or not await run_in_threadpool(_owns_twin, subject, twin_id):
            await websocket.close(code=4401, reason="unauthorized")
            return

    await push_hub.connect(twin_id, websocket)
    try:
        while True:
            msg = await websocket.receive_text()
            if msg.strip().lower() == "ping":
                await websocket.send_json({"type": "pong", "at": _now().isoformat()})
    except WebSocketDisconnect:
        pass
    finally:
        push_hub.disconnect(twin_id, websocket)


# ═══════════ industrial people finder · contacts · take-over · recurring schedules ═══════════

_people_store = PeopleStore()
connectors.init_store(_people_store._pool)
_proactive_store = proactive_engine.ProactiveStore(_people_store._pool)


def _maybe_capture_followup(twin_id: str, text: str, tz_name: str | None = None) -> dict[str, Any] | None:
    """Silently capture natural-language commitments/reminders from chat into the Follow-up Queue."""
    try:
        settings = _proactive_store.get_settings(twin_id)
        parsed = proactive_engine.extract_followup_from_message(
            text, tz_name=tz_name or settings.get("timezone") or "Asia/Shanghai"
        )
        if parsed:
            return _proactive_store.create_followup(
                twin_id,
                title=parsed["title"],
                due_at=parsed["due_at"],
                context=parsed["context"],
                source="chat",
            )
    except Exception:
        pass
    return None


class PeoplePlanBody(BaseModel):
    query: str = Field(min_length=1, max_length=600)
    kind: str | None = None


class CriterionItem(BaseModel):
    id: str = Field(min_length=1, max_length=80)
    text: str = Field(min_length=1, max_length=300)
    required: bool = False


class PeopleSearchBody(BaseModel):
    query: str = Field(min_length=1, max_length=600)
    kind: str | None = None
    criteria: list[CriterionItem] = Field(default_factory=list)
    ranking_pref: Literal["fit", "warm", "auto"] | None = None


class PeoplePreferenceBody(BaseModel):
    ranking_pref: Literal["fit", "warm", "auto"]


class PeopleScheduleCreateBody(BaseModel):
    query: str = Field(min_length=1, max_length=600)
    kind: str = "all"
    criteria: list[CriterionItem] = Field(default_factory=list)
    ranking_pref: Literal["fit", "warm", "auto"] = "auto"
    cadence: Literal["every_6h", "daily", "weekly"] = "weekly"
    timezone: str = Field(default="UTC", max_length=64)


class ContactCreateBody(BaseModel):
    person: dict[str, Any]
    goal: str = Field(default="", max_length=400)
    initial_draft: str = Field(default="", max_length=2000)


class ContactPatchBody(BaseModel):
    status: Literal["draft_ready", "needs_reply", "waiting", "confirmed", "declined"] | None = None
    unread: bool | None = None
    take_over: bool | None = None
    policy: Literal["draft_review", "auto_followup"] | None = None
    goal: str | None = None
    email: str | None = Field(default=None, max_length=254)
    source_url: str | None = Field(default=None, max_length=600)


class ContactMessageBody(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    sender: Literal["me", "twin", "contact"] | None = None
    deliver_email: bool = True
    subject: str | None = Field(default=None, max_length=240)
    mode: Literal["email", "linkedin_auto", "x_auto", "manual_social", "note"] | None = None


class ApproveDraftBody(BaseModel):
    deliver_email: bool = True
    subject: str | None = Field(default=None, max_length=240)
    mode: Literal["email", "linkedin_auto", "x_auto", "manual_social"] | None = None


class LinkedInConnectBody(BaseModel):
    account_id: str | None = Field(default=None, max_length=120)
    display_name: str | None = Field(default=None, max_length=160)
    return_origin: str | None = Field(default=None, max_length=240)


class XConnectBody(BaseModel):
    return_origin: str | None = Field(default=None, max_length=240)


class InboundEmailBody(BaseModel):
    from_email: str = Field(min_length=3, max_length=254)
    subject: str = Field(default="", max_length=240)
    body: str = Field(default="", max_length=8000)
    message_id: str = Field(default="", max_length=300)
    in_reply_to: str = Field(default="", max_length=300)


@app.post("/v1/twins/{twin_id}/people/plan")
def plan_people_search(twin_id: str, body: PeoplePlanBody) -> dict[str, Any]:
    """Extract editable Required / Preference search criteria before running the waterfall."""
    _twin_or_404(twin_id)
    plan = people_engine.extract_plan(body.query, body.kind)
    return {
        **plan,
        "ranking_pref": _people_store.get_ranking_pref(twin_id),
        "providers": people_engine.provider_status(),
    }


@app.post("/v1/twins/{twin_id}/people/search")
async def search_people(twin_id: str, body: PeopleSearchBody) -> dict[str, Any]:
    """Run Exa / SearXNG / Firecrawl / Apollo-Hunter waterfall and persist verified results."""
    _twin_or_404(twin_id)
    pref = body.ranking_pref or _people_store.get_ranking_pref(twin_id)
    if body.ranking_pref:
        _people_store.set_ranking_pref(twin_id, body.ranking_pref)
    criteria_dicts = [c.model_dump() for c in body.criteria]
    result = await run_in_threadpool(
        people_engine.execute_people_search,
        body.query,
        kind=body.kind,
        criteria=criteria_dicts,
        ranking_pref=pref,
    )
    saved = await run_in_threadpool(_people_store.save_search, twin_id, result)
    return saved


@app.get("/v1/twins/{twin_id}/people/searches")
def list_people_searches(twin_id: str, limit: int = 15) -> dict[str, Any]:
    _twin_or_404(twin_id)
    return {
        "twin_id": twin_id,
        "ranking_pref": _people_store.get_ranking_pref(twin_id),
        "providers": people_engine.provider_status(),
        "searches": _people_store.list_searches(twin_id, limit=limit),
    }


@app.get("/v1/twins/{twin_id}/people/preferences")
def get_people_preferences(twin_id: str) -> dict[str, Any]:
    _twin_or_404(twin_id)
    return {"twin_id": twin_id, "ranking_pref": _people_store.get_ranking_pref(twin_id)}


@app.put("/v1/twins/{twin_id}/people/preferences")
def put_people_preferences(twin_id: str, body: PeoplePreferenceBody) -> dict[str, Any]:
    _twin_or_404(twin_id)
    val = _people_store.set_ranking_pref(twin_id, body.ranking_pref)
    return {"twin_id": twin_id, "ranking_pref": val}


@app.get("/v1/twins/{twin_id}/people/schedules")
def list_people_schedules(twin_id: str) -> dict[str, Any]:
    _twin_or_404(twin_id)
    return {"twin_id": twin_id, "schedules": _people_store.list_schedules(twin_id)}


@app.post("/v1/twins/{twin_id}/people/schedules", status_code=201)
def create_people_schedule(twin_id: str, body: PeopleScheduleCreateBody) -> dict[str, Any]:
    _twin_or_404(twin_id)
    return _people_store.create_schedule(
        twin_id,
        query=body.query,
        kind=body.kind,
        criteria=[c.model_dump() for c in body.criteria],
        ranking_pref=body.ranking_pref,
        cadence=body.cadence,
        tz=body.timezone,
    )


@app.delete("/v1/twins/{twin_id}/people/schedules/{schedule_id}")
def delete_people_schedule(twin_id: str, schedule_id: str) -> dict[str, Any]:
    _twin_or_404(twin_id)
    removed = _people_store.delete_schedule(twin_id, schedule_id)
    if not removed:
        raise HTTPException(404, "schedule not found")
    return {"deleted": True, "schedule_id": schedule_id}


@app.post("/v1/twins/{twin_id}/people/schedules/{schedule_id}/run")
async def run_people_schedule_now(twin_id: str, schedule_id: str) -> dict[str, Any]:
    """Execute a scheduled people search immediately and push live notification."""
    _twin_or_404(twin_id)
    schedules = _people_store.list_schedules(twin_id)
    sched = next((s for s in schedules if s["id"] == schedule_id), None)
    if sched is None:
        raise HTTPException(404, "schedule not found")
    result = await run_in_threadpool(
        people_engine.execute_people_search,
        sched["query"],
        kind=sched["kind"],
        criteria=sched["criteria"],
        ranking_pref=sched["ranking_pref"],
    )
    saved = await run_in_threadpool(_people_store.save_search, twin_id, result)
    updated_sched = await run_in_threadpool(
        _people_store.mark_schedule_ran, schedule_id, len(saved["matches"]),
    )
    await push_hub.deliver(
        twin_id,
        source="people-scheduler",
        event_type="scheduled_people_search",
        title=f"Scheduled search finished · {len(saved['matches'])} matches",
        body=saved["query"],
        url="/twin?panel=results",
        payload={"search_id": saved["id"], "schedule_id": schedule_id},
    )
    return {"search": saved, "schedule": updated_sched}


@app.get("/v1/twins/{twin_id}/contacts")
def list_twin_contacts(twin_id: str) -> dict[str, Any]:
    _twin_or_404(twin_id)
    return {"twin_id": twin_id, "contacts": _people_store.list_contacts(twin_id)}


@app.post("/v1/twins/{twin_id}/contacts", status_code=201)
def create_twin_contact(twin_id: str, body: ContactCreateBody) -> dict[str, Any]:
    _twin_or_404(twin_id)
    return _people_store.upsert_contact(
        twin_id,
        person=body.person,
        goal=body.goal,
        initial_draft=body.initial_draft,
    )


def _mail_config_for(twin_id: str) -> dict[str, Any] | None:
    held = connectors.held(twin_id, "mail")
    if held and isinstance(held.get("config"), dict):
        return held["config"]
    return None


def _last_email_message_id(contact: dict[str, Any]) -> str | None:
    for m in reversed(contact.get("messages") or []):
        if m.get("email_message_id"):
            return str(m["email_message_id"])
    return None


@app.get("/v1/twins/{twin_id}/outreach/email-status")
def get_outreach_email_status(twin_id: str) -> dict[str, Any]:
    """Report whether this Twin has a real outbound Email channel configured."""
    _twin_or_404(twin_id)
    return outreach_mail.email_channel_status(_mail_config_for(twin_id))


@app.get("/v1/twins/{twin_id}/outreach/channels")
def get_outreach_channels(twin_id: str) -> dict[str, Any]:
    """Unified status of all outreach channels: Email (SMTP/Resend), LinkedIn (Unipile), X (OAuth DM)."""
    _twin_or_404(twin_id)
    social = outreach_social.social_channel_status(twin_id, connectors)
    return {
        "email": outreach_mail.email_channel_status(_mail_config_for(twin_id)),
        "linkedin": social["linkedin"],
        "x": social["x"],
    }


def _public_origin(override: str | None = None) -> str:
    base = (override or os.environ.get("LOKA_PUBLIC_BASE_URL", "")).strip().rstrip("/")
    return base or "http://127.0.0.1:5173"


@app.post("/v1/twins/{twin_id}/outreach/linkedin/connect")
async def connect_outreach_linkedin(twin_id: str, body: LinkedInConnectBody | None = None) -> dict[str, Any]:
    """Create a Unipile Hosted Auth link (or bind a direct Unipile account_id) for LinkedIn DM."""
    _twin_or_404(twin_id)
    opts = body or LinkedInConnectBody()
    if opts.account_id:
        connectors.hold(
            twin_id,
            "linkedin",
            {"method": "unipile", "account_id": opts.account_id.strip()},
            opts.display_name or "LinkedIn (Unipile)",
        )
        return {"connected": True, "env_configured": outreach_social.unipile_configured(), "url": None}
    origin = _public_origin(opts.return_origin)
    res = await run_in_threadpool(
        outreach_social.create_unipile_auth_link,
        twin_id,
        success_url=f"{origin}/twin?section=contacts&connected=linkedin",
        failure_url=f"{origin}/twin?section=contacts&connect_error=linkedin",
        notify_url=f"{origin}/api/twin/v1/outreach/unipile/webhook",
    )
    return res


@app.delete("/v1/twins/{twin_id}/outreach/linkedin")
def disconnect_outreach_linkedin(twin_id: str) -> dict[str, Any]:
    _twin_or_404(twin_id)
    connectors.drop(twin_id, "linkedin")
    return {"disconnected": True}


@app.post("/v1/outreach/unipile/webhook")
async def unipile_outreach_webhook(payload: dict[str, Any]) -> dict[str, Any]:
    """Receive Unipile account connection notifications and inbound LinkedIn DM replies."""
    # 1. Hosted auth completion callback: {status: "CREATION_SUCCESS", account_id: "...", name: twin_id}
    status = str(payload.get("status") or "").upper()
    if status in ("CREATION_SUCCESS", "RECONNECTED") and payload.get("account_id") and payload.get("name"):
        tid = str(payload["name"]).strip()
        connectors.hold(
            tid,
            "linkedin",
            {"method": "unipile", "account_id": str(payload["account_id"]).strip()},
            str(payload.get("account_name") or "LinkedIn (Unipile)"),
        )
        return {"ok": True, "event": "account_linked", "twin_id": tid}

    # 2. Inbound LinkedIn message webhook
    event = str(payload.get("event") or "").lower()
    if event in ("message_received", "new_message") or payload.get("message"):
        account_id = str(payload.get("account_id") or "").strip()
        msg_text = str(payload.get("message") or payload.get("text") or "").strip()
        sender = payload.get("sender") or {}
        sender_name = str(sender.get("attendee_name") or payload.get("sender_name") or "").strip()
        sender_ident = str(
            sender.get("attendee_public_identifier")
            or sender.get("attendee_profile_url")
            or payload.get("sender_id")
            or ""
        ).strip()
        ext_id = str(payload.get("message_id") or payload.get("id") or "")
        # Locate twin owning this Unipile account_id
        target_twin = str(payload.get("twin_id") or "").strip()
        if not target_twin and account_id:
            for tid_row in _store.list_twins():
                tid_cand = tid_row["twin_id"]
                h = connectors.held(tid_cand, "linkedin")
                if h and (h.get("config") or {}).get("account_id") == account_id:
                    target_twin = tid_cand
                    break
        if target_twin and msg_text:
            updated = await run_in_threadpool(
                outreach_social.ingest_social_reply,
                _people_store,
                target_twin,
                platform="LinkedIn",
                sender_identifier=sender_ident,
                sender_name=sender_name,
                text=msg_text,
                external_id=ext_id,
            )
            if updated is not None:
                p_name = (updated.get("person") or {}).get("name") or sender_name or "LinkedIn contact"
                await push_hub.deliver(
                    target_twin,
                    source="linkedin-unipile",
                    event_type="contact_replied",
                    title=f"{p_name} replied on LinkedIn",
                    body=msg_text[:140],
                    url="/twin?section=contacts",
                    payload={"contact_id": updated["id"]},
                )
                return {"ok": True, "matched": True, "contact_id": updated["id"]}
    return {"ok": True, "matched": False}


@app.post("/v1/twins/{twin_id}/outreach/x/connect")
def connect_outreach_x(twin_id: str, body: XConnectBody | None = None) -> dict[str, Any]:
    """Generate Official X OAuth 2.0 PKCE authorize URL for DM write/read."""
    _twin_or_404(twin_id)
    opts = body or XConnectBody()
    origin = _public_origin(opts.return_origin)
    redirect_uri = os.environ.get("LOKA_X_REDIRECT_URI", "").strip() or f"{origin}/api/twin/v1/outreach/x/callback"
    return outreach_social.build_x_oauth_url(
        twin_id,
        redirect_uri=redirect_uri,
        return_to=f"{origin}/twin?section=contacts&connected=x",
    )


@app.get("/v1/outreach/x/callback")
async def x_oauth_callback(code: str = "", state: str = "", error: str = "") -> RedirectResponse:
    if error or not code or not state:
        return RedirectResponse(url="/twin?section=contacts&connect_error=x", status_code=302)
    try:
        tok = await run_in_threadpool(outreach_social.exchange_x_oauth_code, code, state)
    except Exception:
        return RedirectResponse(url="/twin?section=contacts&connect_error=x", status_code=302)
    username = tok.get("username") or "X"
    connectors.hold(
        tok["twin_id"],
        "x",
        {
            "method": "x_oauth",
            "access_token": tok["access_token"],
            "refresh_token": tok.get("refresh_token"),
            "expires_at": tok.get("expires_at"),
            "user_id": tok.get("user_id"),
            "username": username,
        },
        f"@{username}",
    )
    return RedirectResponse(url=tok.get("return_to") or "/twin?section=contacts&connected=x", status_code=302)


@app.delete("/v1/twins/{twin_id}/outreach/x")
def disconnect_outreach_x(twin_id: str) -> dict[str, Any]:
    _twin_or_404(twin_id)
    connectors.drop(twin_id, "x")
    return {"disconnected": True}


@app.post("/v1/twins/{twin_id}/outreach/x/sync")
async def sync_outreach_x_replies(twin_id: str) -> dict[str, Any]:
    """Poll Official X DM events and ingest any replies from tracked contacts."""
    _twin_or_404(twin_id)
    held = connectors.held(twin_id, "x")
    cfg = (held or {}).get("config") or {}
    if not cfg.get("access_token"):
        raise HTTPException(409, "x_not_connected")
    events = await run_in_threadpool(
        outreach_social.fetch_x_dm_replies,
        cfg["access_token"],
        cfg.get("user_id"),
    )
    matched_count = 0
    for ev in events:
        updated = await run_in_threadpool(
            outreach_social.ingest_social_reply,
            _people_store,
            twin_id,
            platform="X",
            sender_identifier=ev.get("sender_handle", ""),
            sender_name=ev.get("sender_name", ""),
            text=ev.get("text", ""),
            external_id=ev.get("external_id", ""),
        )
        if updated is not None:
            matched_count += 1
            p_name = (updated.get("person") or {}).get("name") or ev.get("sender_name") or "X contact"
            await push_hub.deliver(
                twin_id,
                source="x-oauth",
                event_type="contact_replied",
                title=f"{p_name} replied on X",
                body=ev.get("text", "")[:140],
                url="/twin?section=contacts",
                payload={"contact_id": updated["id"]},
            )
    return {"synced": len(events), "matched": matched_count}


@app.patch("/v1/twins/{twin_id}/contacts/{contact_id}")
def patch_twin_contact(twin_id: str, contact_id: str, body: ContactPatchBody) -> dict[str, Any]:
    _twin_or_404(twin_id)
    current = _people_store.get_contact(twin_id, contact_id)
    if current is None:
        raise HTTPException(404, "contact not found")
    next_person = None
    if body.email is not None or body.source_url is not None:
        next_person = dict(current.get("person") or {})
        if body.email is not None:
            next_person["email"] = body.email.strip() or None
        if body.source_url is not None:
            next_person["source_url"] = body.source_url.strip() or None
    updated = _people_store.update_contact(
        twin_id,
        contact_id,
        status=body.status,
        unread=body.unread,
        take_over=body.take_over,
        policy=body.policy,
        goal=body.goal,
        person=next_person,
    )
    if updated is None:
        raise HTTPException(404, "contact not found")
    return updated


@app.post("/v1/twins/{twin_id}/contacts/{contact_id}/messages")
async def append_contact_message(twin_id: str, contact_id: str, body: ContactMessageBody) -> dict[str, Any]:
    _twin_or_404(twin_id)
    current = _people_store.get_contact(twin_id, contact_id)
    if current is None:
        raise HTTPException(404, "contact not found")
    sender = body.sender or ("me" if current.get("take_over") else "twin")
    person = current.get("person") or {}
    to_email = str(person.get("email") or "").strip()
    delivery: dict[str, Any] | None = None
    social_delivery: dict[str, Any] | None = None

    if sender != "contact" and body.mode == "linkedin_auto":
        li_held = connectors.held(twin_id, "linkedin")
        account_id = str(((li_held or {}).get("config") or {}).get("account_id") or "")
        social_delivery = await run_in_threadpool(
            outreach_social.send_linkedin_dm_via_unipile,
            account_id,
            str(person.get("source_url") or ""),
            body.text.strip(),
        )
    elif sender != "contact" and body.mode == "x_auto":
        x_held = connectors.held(twin_id, "x")
        access_token = str(((x_held or {}).get("config") or {}).get("access_token") or "")
        social_delivery = await run_in_threadpool(
            outreach_social.send_x_dm,
            access_token,
            str(person.get("source_url") or person.get("name") or ""),
            body.text.strip(),
        )
    elif sender != "contact" and body.mode != "manual_social" and body.mode != "note" and body.deliver_email and outreach_mail.is_valid_email(to_email):
        subj = body.subject or f"Re: {current.get('goal') or 'Connecting via Loka'}"
        delivery = await run_in_threadpool(
            outreach_mail.send_outreach_email,
            to_email,
            subj,
            body.text.strip(),
            imap_config=_mail_config_for(twin_id),
            in_reply_to=_last_email_message_id(current),
        )

    msg: dict[str, Any] = {
        "id": f"m_{uuid.uuid4().hex[:10]}",
        "sender": sender,
        "text": body.text.strip(),
        "at": _now().isoformat(),
        "status": "received" if sender == "contact" else "sent",
    }
    if social_delivery is not None:
        msg["delivery_channel"] = social_delivery["channel"]
        msg["delivery_status"] = "delivered_social" if social_delivery["delivered"] else "social_failed"
        msg["delivery_error"] = social_delivery["error"]
        msg["external_message_id"] = social_delivery["external_id"]
    elif body.mode == "manual_social":
        msg["delivery_channel"] = str(person.get("platform") or "social").lower()
        msg["delivery_status"] = "manual_social"
    elif delivery is not None:
        msg["delivery_channel"] = delivery["channel"]
        msg["delivery_status"] = "delivered_email" if delivery["delivered"] else "email_failed"
        msg["delivery_error"] = delivery["error"]
        msg["email_message_id"] = delivery["message_id"]
        msg["subject"] = delivery["subject"]
    else:
        msg["delivery_status"] = "recorded_only"

    messages = list(current.get("messages") or []) + [msg]
    next_status = "needs_reply" if sender == "contact" else "waiting"
    updated = _people_store.update_contact(
        twin_id,
        contact_id,
        messages=messages,
        status=next_status,
        unread=(sender == "contact"),
    )
    assert updated is not None
    return updated


@app.post("/v1/twins/{twin_id}/contacts/{contact_id}/drafts/{msg_id}/approve")
async def approve_contact_draft(
    twin_id: str,
    contact_id: str,
    msg_id: str,
    body: ApproveDraftBody | None = None,
) -> dict[str, Any]:
    _twin_or_404(twin_id)
    current = _people_store.get_contact(twin_id, contact_id)
    if current is None:
        raise HTTPException(404, "contact not found")
    opts = body or ApproveDraftBody()
    person = current.get("person") or {}
    to_email = str(person.get("email") or "").strip()
    target_msg = next((m for m in (current.get("messages") or []) if m.get("id") == msg_id), None)
    if target_msg is None:
        raise HTTPException(404, "draft not found")

    delivery: dict[str, Any] | None = None
    social_delivery: dict[str, Any] | None = None
    if opts.mode == "linkedin_auto":
        li_held = connectors.held(twin_id, "linkedin")
        account_id = str(((li_held or {}).get("config") or {}).get("account_id") or "")
        social_delivery = await run_in_threadpool(
            outreach_social.send_linkedin_dm_via_unipile,
            account_id,
            str(person.get("source_url") or ""),
            str(target_msg.get("text") or ""),
        )
    elif opts.mode == "x_auto":
        x_held = connectors.held(twin_id, "x")
        access_token = str(((x_held or {}).get("config") or {}).get("access_token") or "")
        social_delivery = await run_in_threadpool(
            outreach_social.send_x_dm,
            access_token,
            str(person.get("source_url") or person.get("name") or ""),
            str(target_msg.get("text") or ""),
        )
    elif opts.mode != "manual_social" and opts.deliver_email and outreach_mail.is_valid_email(to_email):
        subj = opts.subject or target_msg.get("subject") or f"Quick note · {current.get('goal') or person.get('org') or 'Loka'}"
        delivery = await run_in_threadpool(
            outreach_mail.send_outreach_email,
            to_email,
            str(subj),
            str(target_msg.get("text") or ""),
            imap_config=_mail_config_for(twin_id),
            in_reply_to=_last_email_message_id(current),
        )

    def _patch_msg(m: dict[str, Any]) -> dict[str, Any]:
        if m.get("id") != msg_id:
            return m
        out = {**m, "status": "sent"}
        if social_delivery is not None:
            out["delivery_channel"] = social_delivery["channel"]
            out["delivery_status"] = "delivered_social" if social_delivery["delivered"] else "social_failed"
            out["delivery_error"] = social_delivery["error"]
            out["external_message_id"] = social_delivery["external_id"]
        elif opts.mode == "manual_social":
            out["delivery_channel"] = str(person.get("platform") or "social").lower()
            out["delivery_status"] = "manual_social"
        elif delivery is not None:
            out["delivery_channel"] = delivery["channel"]
            out["delivery_status"] = "delivered_email" if delivery["delivered"] else "email_failed"
            out["delivery_error"] = delivery["error"]
            out["email_message_id"] = delivery["message_id"]
            out["subject"] = delivery["subject"]
        else:
            out["delivery_status"] = "recorded_only"
        return out

    messages = [_patch_msg(m) for m in (current.get("messages") or [])]
    updated = _people_store.update_contact(
        twin_id,
        contact_id,
        messages=messages,
        status="waiting",
        unread=False,
    )
    assert updated is not None
    return updated


@app.post("/v1/twins/{twin_id}/contacts/inbound-email")
async def ingest_contact_inbound_email(twin_id: str, body: InboundEmailBody) -> dict[str, Any]:
    """Ingest a contact's email reply (from webhook or sync), draft follow-up, and push alert."""
    _twin_or_404(twin_id)
    updated = await run_in_threadpool(
        outreach_mail.ingest_inbound_reply,
        _people_store,
        twin_id,
        from_email=body.from_email,
        subject=body.subject,
        body=body.body,
        message_id=body.message_id,
        in_reply_to=body.in_reply_to,
    )
    if updated is None:
        return {"matched": False}
    person_name = (updated.get("person") or {}).get("name") or body.from_email
    await push_hub.deliver(
        twin_id,
        source="email-outreach",
        event_type="contact_replied",
        title=f"{person_name} replied by email",
        body=body.body[:140] or body.subject,
        url="/twin?section=contacts",
        payload={"contact_id": updated["id"]},
    )
    return {"matched": True, "contact": updated}


@app.on_event("startup")
async def _start_people_scheduler() -> None:
    """Durable background loop checking due recurring people searches every 60s."""
    import asyncio

    async def _loop() -> None:
        tick_count = 0
        while True:
            await asyncio.sleep(60)
            tick_count += 1
            try:
                due = await run_in_threadpool(_people_store.due_schedules)
                for sched in due:
                    tid = sched["twin_id"]
                    res = await run_in_threadpool(
                        people_engine.execute_people_search,
                        sched["query"],
                        kind=sched["kind"],
                        criteria=sched["criteria"],
                        ranking_pref=sched["ranking_pref"],
                    )
                    saved = await run_in_threadpool(_people_store.save_search, tid, res)
                    await run_in_threadpool(_people_store.mark_schedule_ran, sched["id"], len(saved["matches"]))
                    await push_hub.deliver(
                        tid,
                        source="people-scheduler",
                        event_type="scheduled_people_search",
                        title=f"Scheduled search finished · {len(saved['matches'])} matches",
                        body=saved["query"],
                        url="/twin?panel=results",
                        payload={"search_id": saved["id"], "schedule_id": sched["id"]},
                    )
            except Exception:
                pass

            # 2. Today-AI Semantic Follow-up Queue (deliver due reminders directly into chat + push)
            try:
                due_fups = await run_in_threadpool(_proactive_store.due_followups)
                for fup in due_fups:
                    tid = fup["twin_id"]
                    note_text = f"⏰ 跟进提醒：{fup['title']}\n\n之前你提到过这件事，现在到时间了。需要我直接帮你起草消息或继续推进吗？"
                    await run_in_threadpool(_note, tid, note_text)
                    await run_in_threadpool(
                        _proactive_store.update_followup, tid, fup["id"], status="notified"
                    )
                    await push_hub.deliver(
                        tid,
                        source="proactive-followup",
                        event_type="followup_due",
                        title=f"⏰ 跟进提醒 · {fup['title'][:48]}",
                        body=note_text,
                        url="/twin",
                        urgency="high",
                        payload={"followup_id": fup["id"]},
                    )
            except Exception:
                pass

            # 3. Today-AI Morning Brief & Evening Wrap-up (circadian rhythm, max once per day)
            try:
                all_settings = await run_in_threadpool(_proactive_store.list_all_settings)
                for st in all_settings:
                    tid = st["twin_id"]
                    twin_rec = await run_in_threadpool(_store.get_twin, tid)
                    if not twin_rec:
                        continue
                    tz = proactive_engine._safe_tz(st.get("timezone"))
                    local_now = proactive_engine._utc_now().astimezone(tz)
                    today_str = local_now.strftime("%Y-%m-%d")
                    kind_to_send: str | None = None
                    if (
                        st.get("morning_brief_enabled")
                        and local_now.hour == int(st.get("morning_hour", 9))
                        and st.get("last_morning_date") != today_str
                    ):
                        kind_to_send = "morning"
                    elif (
                        st.get("evening_brief_enabled")
                        and local_now.hour == int(st.get("evening_hour", 21))
                        and st.get("last_evening_date") != today_str
                    ):
                        kind_to_send = "evening"
                    if kind_to_send:
                        brief = await run_in_threadpool(
                            proactive_engine.compose_daily_brief,
                            tid,
                            kind_to_send,
                            twin_name=twin_rec.get("display_name") or "你",
                            proactive_store=_proactive_store,
                            people_store=_people_store,
                            connectors_mod=connectors,
                            llm_backend=_backend,
                            twin_profile=twin_rec,
                            memory_text=_memory_brief_text(tid),
                            recent_history=_history(tid)[-12:],
                        )
                        created = await run_in_threadpool(_save_brief, tid, brief, refresh=False)
                        await run_in_threadpool(_proactive_store.mark_brief_sent, tid, kind_to_send, today_str)
                        if not created:
                            continue
                        await push_hub.deliver(
                            tid,
                            source="proactive-brief",
                            event_type=f"{kind_to_send}_brief",
                            title=brief["title"],
                            body=brief["body"][:240],
                            url="/twin",
                            payload={"kind": kind_to_send, "counts": brief["counts"]},
                        )
            except Exception:
                pass

            # 4. Today-AI Continuous Auto-Learn & Silent Patrol (every 10 minutes across ALL connected sources)
            if tick_count % 10 == 1:
                try:
                    connected_pairs = await run_in_threadpool(connectors.list_connected_pairs)
                    patrol_twins: set[str] = {
                        st["twin_id"]
                        for st in await run_in_threadpool(_proactive_store.list_all_settings)
                    }
                    by_twin_scopes: dict[str, list[str]] = {}
                    for tid_key, sc_key in connected_pairs:
                        patrol_twins.add(tid_key)
                        by_twin_scopes.setdefault(tid_key, []).append(sc_key)

                    for tid in patrol_twins:
                        twin_rec = await run_in_threadpool(_store.get_twin, tid)
                        if not twin_rec:
                            continue
                        mail_alerts = await run_in_threadpool(
                            proactive_engine.patrol_gmail,
                            tid,
                            connectors_mod=connectors,
                            people_store=_people_store,
                            llm_backend=_backend,
                        )
                        gh_alerts = await run_in_threadpool(
                            proactive_engine.patrol_github,
                            tid,
                            connectors_mod=connectors,
                        )
                        for alert in [*mail_alerts, *gh_alerts]:
                            await run_in_threadpool(_note, tid, alert["body"])
                            await push_hub.deliver(
                                tid,
                                source=alert["source"],
                                event_type=alert["event_type"],
                                title=alert["title"],
                                body=alert["body"][:240],
                                url="/twin",
                                urgency=alert.get("urgency", "normal"),
                            )
                            if alert.get("memory_text"):
                                threading.Thread(
                                    target=_remember_safely,
                                    args=(_memory.ingest, tid, alert["memory_text"]),
                                    kwargs={
                                        "owner_name": twin_rec.get("display_name"),
                                        "zone": twin_rec.get("timezone"),
                                    },
                                    daemon=True,
                                ).start()

                        # Continuous learning + proactive failure alerting for all connected sources
                        for sc in by_twin_scopes.get(tid, []):
                            await run_in_threadpool(
                                _patrol_and_learn_source,
                                tid,
                                sc,
                                twin_rec,
                            )
                except Exception:
                    pass

    asyncio.create_task(_loop())


# ═══════════ Twin 2.0: Autonomous Agent Loop (SSE) · Cloud Takeover Browser · 1-Click OAuth ═══════════

class AgentRunBody(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, max_length=64)


class PeopleSuggestBody(BaseModel):
    session_id: str | None = Field(default=None, max_length=64)
    refresh: bool = False


def _clean_session_id(raw: str | None) -> str:
    sid = re.sub(r"[^a-zA-Z0-9_-]", "", str(raw or ""))[:64]
    return sid or MAIN_SESSION


def _compact_people(search: dict[str, Any]) -> list[dict[str, Any]]:
    """What the inline people card needs, small enough to keep on the turn's context."""
    out: list[dict[str, Any]] = []
    for m in (search.get("matches") or [])[:8]:
        if not isinstance(m, dict):
            continue
        out.append({
            "id": m.get("id"),
            "name": m.get("name"),
            "roleZh": m.get("roleZh") or m.get("roleEn") or "",
            "roleEn": m.get("roleEn") or m.get("roleZh") or "",
            "org": m.get("org") or "",
            "platform": m.get("platform") or "",
            "location": m.get("location") or "",
            "email": m.get("email") or None,
            "source_url": m.get("source_url") or None,
            "evidenceZh": str(m.get("evidenceZh") or m.get("evidenceEn") or "")[:220],
            "evidenceEn": str(m.get("evidenceEn") or m.get("evidenceZh") or "")[:220],
            "warm": m.get("warm") or None,
        })
    return out


class BrowserStartBody(BaseModel):
    url: str = Field(default="https://www.linkedin.com/feed/", max_length=800)


class BrowserActionBody(BaseModel):
    action: Literal["navigate", "takeover_start", "takeover_resume", "prepare_dm", "close"]
    url: str | None = Field(default=None, max_length=800)
    text: str | None = Field(default=None, max_length=2000)
    reason: str | None = Field(default=None, max_length=400)


class OneClickOAuthBody(BaseModel):
    return_origin: str | None = Field(default=None, max_length=240)


@app.post("/v1/twins/{twin_id}/agent/run")
def run_twin_agent_sse(twin_id: str, body: AgentRunBody) -> StreamingResponse:
    """Stream autonomous multi-step LLM Function-Calling execution (Memory -> People -> Cloud Browser -> Email)."""
    twin = _twin_or_404(twin_id)
    received_at = _now()
    session_id = _clean_session_id(body.session_id)
    _maybe_capture_followup(twin_id, body.prompt, twin.get("timezone"))
    if incoming.classify(body.prompt) not in ("path", "link"):
        threading.Thread(
            target=_remember_safely,
            args=(_memory.ingest, twin_id, body.prompt),
            kwargs={"owner_name": twin.get("display_name"), "zone": twin.get("timezone")},
            daemon=True,
        ).start()

    def _recall(tid: str, q: str) -> list[str]:
        try:
            res = _memory.recall(tid, q, limit=6)
            nodes = getattr(res, "nodes", []) or []
            return [str(getattr(n, "summary", "") or getattr(n, "text", "") or n)[:180] for n in nodes]
        except Exception:
            return []

    def _search_full_history(tid: str, query: str = "", *, only_urls: bool = False, limit: int = 15) -> list[dict[str, Any]]:
        """Search the twin's full persisted chat archive in Postgres (not capped at recent turns)."""
        try:
            rows = _store.list_contexts(tid, limit=2000)
        except Exception:
            return []
        tokens = [tok.lower() for tok in re.split(r"[\s,，。/?？]+", (query or "").strip()) if len(tok) >= 2]
        hits: list[dict[str, Any]] = []
        for row in reversed(rows):
            user_txt = str(row.get("state_text") or "")
            feats = row.get("features") or {}
            reply_txt = str(feats.get("reply") or "")
            combined = f"{user_txt}\n{reply_txt}"
            if not combined.strip():
                continue
            urls = re.findall(r"https?://[^\s<>\"'）】》]+", combined, re.I)
            if only_urls and not urls:
                continue
            low = combined.lower()
            if tokens and not any(tok in low for tok in tokens):
                continue
            hits.append({
                "at": str(row.get("observed_at") or ""),
                "user": user_txt[:320],
                "twin": reply_txt[:320],
                "urls": urls[:5],
            })
            if len(hits) >= limit:
                break
        return hits

    def _persisting_stream():
        saved_answer = False
        people_card: dict[str, Any] = {}
        for chunk in agent_runtime.stream_agent_run(
            twin_id,
            body.prompt,
            people_store=_people_store,
            memory_recall_fn=_recall,
            imap_config=_mail_config_for(twin_id),
            connectors_mod=connectors,
            history=_history(twin_id, session_id)[-24:],
            twin_profile=twin,
            history_search_fn=_search_full_history,
        ):
            if chunk.startswith("event: workspace\n"):
                try:
                    ws_payload = json.loads(chunk.split("data: ", 1)[1].split("\n", 1)[0])
                    if ws_payload.get("mode") == "results" and isinstance(ws_payload.get("search"), dict):
                        people_card["people"] = _compact_people(ws_payload["search"])
                        people_card["query"] = str(ws_payload["search"].get("query") or "")[:160]
                except Exception:
                    pass
            if not saved_answer and chunk.startswith("event: answer\n"):
                try:
                    data_line = chunk.split("data: ", 1)[1].split("\n", 1)[0]
                    payload = json.loads(data_line)
                    ans_text = str(payload.get("text") or "").strip()
                    if ans_text:
                        feats: dict[str, Any] = {
                            "reply": ans_text,
                            "bubbles": voice.bubbles(ans_text),
                            "agent": True,
                            "session_id": session_id,
                        }
                        if people_card.get("people"):
                            feats["people"] = people_card["people"]
                            feats["people_query"] = people_card.get("query")
                        _store.add_context({
                            "context_id": f"ctx_{uuid.uuid4().hex[:8]}",
                            "twin_id": twin_id,
                            "state_text": body.prompt,
                            "trigger": "told",
                            "observed_at": received_at,
                            "features": feats,
                        })
                        saved_answer = True
                except Exception:
                    pass
            yield chunk

    return StreamingResponse(
        _persisting_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/v1/twins/{twin_id}/people/suggestions")
def people_suggestions(twin_id: str, body: PeopleSuggestBody | None = None) -> dict[str, Any]:
    """Three people-search prompts written for this person: who they are, what the sea holds, what they just talked about."""
    twin = _twin_or_404(twin_id)
    b = body or PeopleSuggestBody()
    memory_lines: list[str] = []
    try:
        scene = _memory.scene(twin_id, "我正在做的项目 赛道 阶段 需要找什么人")
        for part in (scene.get("profile"), scene.get("recall")):
            if part:
                memory_lines.append(str(part)[:900])
    except Exception:
        pass
    recent = [f"{role}: {text[:200]}" for role, text in _history(twin_id, _clean_session_id(b.session_id))[-10:]]
    return agent_runtime.people_prompt_suggestions(
        twin_id,
        profile=twin,
        memory="\n".join(memory_lines),
        recent=recent,
        refresh=b.refresh,
    )


@app.get("/v1/browser/viewer/{session_id}")
async def proxy_steel_viewer(session_id: str) -> Any:
    """Serve our 100% free self-hosted HTML5 Canvas interactive CDP viewer (bypasses Steel's buggy cast player)."""
    from fastapi.responses import HTMLResponse

    clean_sid = re.sub(r"[^a-zA-Z0-9_-]", "", session_id)
    if not clean_sid:
        raise HTTPException(400, "invalid session id")
    return HTMLResponse(content=cdp_viewer.render_viewer_html(clean_sid), status_code=200)


@app.websocket("/v1/browser/cdp-stream/{session_id}")
async def browser_cdp_stream(websocket: WebSocket, session_id: str) -> None:
    """Native Chrome CDP WebSocket bridge: streams live JPEG frames and forwards mouse/keyboard/IME input."""
    steel_base = (os.getenv("LOKA_STEEL_URL") or "http://steel:3000").strip().rstrip("/")
    cdp_ws_url = steel_base.replace("http://", "ws://", 1).replace("https://", "wss://", 1) + "/"
    initial_url = ""
    for sess in list(cloud_browser._SESSIONS.values()):
        if str(sess.get("session_id") or "") == session_id:
            initial_url = str(sess.get("current_url") or "")
            break
    await cdp_viewer.stream_cdp_to_websocket(
        websocket,
        cdp_ws_url=cdp_ws_url,
        initial_url=initial_url,
    )


@app.get("/v1/twins/{twin_id}/browser/session")
def get_cloud_browser_session(twin_id: str) -> dict[str, Any]:
    _twin_or_404(twin_id)
    return {
        "providers": cloud_browser.browser_provider_status(),
        "session": cloud_browser.get_session(twin_id),
    }


@app.post("/v1/twins/{twin_id}/browser/session")
async def start_cloud_browser_session(twin_id: str, body: BrowserStartBody | None = None) -> dict[str, Any]:
    _twin_or_404(twin_id)
    opts = body or BrowserStartBody()
    session = await run_in_threadpool(cloud_browser.start_session, twin_id, target_url=opts.url)
    return {"providers": cloud_browser.browser_provider_status(), "session": session}


@app.post("/v1/twins/{twin_id}/browser/action")
async def cloud_browser_action(twin_id: str, body: BrowserActionBody) -> dict[str, Any]:
    _twin_or_404(twin_id)
    session = await run_in_threadpool(
        cloud_browser.perform_action,
        twin_id,
        body.action,
        url=body.url,
        text=body.text,
        reason=body.reason,
    )
    return {"providers": cloud_browser.browser_provider_status(), "session": session}


@app.delete("/v1/twins/{twin_id}/browser/session")
async def close_cloud_browser_session(twin_id: str) -> dict[str, Any]:
    _twin_or_404(twin_id)
    session = await run_in_threadpool(cloud_browser.close_session, twin_id)
    return {"session": session}


@app.get("/v1/twins/{twin_id}/oauth/providers")
def get_one_click_oauth_providers(twin_id: str) -> dict[str, Any]:
    _twin_or_404(twin_id)
    return composio_oauth.oauth_providers_status()


@app.post("/v1/twins/{twin_id}/oauth/{scope}/connect")
async def start_one_click_oauth(twin_id: str, scope: str, body: OneClickOAuthBody | None = None) -> dict[str, Any]:
    _twin_or_404(twin_id)
    origin = _public_origin((body or OneClickOAuthBody()).return_origin)
    return await run_in_threadpool(composio_oauth.initiate_one_click_oauth, twin_id, scope, public_origin=origin)


_SOURCE_LEARN_HASH: dict[tuple[str, str], str] = {}
_SOURCE_ERR_ALERTED: dict[tuple[str, str], str] = {}


def _patrol_and_learn_source(twin_id: str, scope: str, twin_rec: dict[str, Any], *, announce_success: bool = False) -> None:
    """Fetch a connected source, incrementally ingest new content into 15D memory, and proactively alert on auth/API errors."""
    import hashlib

    held = connectors.held(twin_id, scope)
    cfg = (held or {}).get("config") or {}
    if not cfg:
        return
    label = str((held or {}).get("account") or scope)
    try:
        summary = ""
        ingest_text = ""
        if scope == "mail" and cfg.get("method") == "google_oauth":
            from . import gmail_oauth
            msgs = gmail_oauth.list_and_read_gmail(
                cfg, query="newer_than:14d", max_results=10, twin_id=twin_id, connectors_mod=connectors
            )
            connectors.mark_synced(twin_id, scope, len(msgs))
            lines = [f"- {m.get('from', '')}: {m.get('subject', '')} ({m.get('snippet', '')[:100]})" for m in msgs[:8]]
            ingest_text = f"Recent Gmail emails ({label}):\n" + "\n".join(lines)
            summary = f"已自动读取并学习了你的 **Gmail（{label}）**（最近 14 天共 {len(msgs)} 封邮件），后续会自动跟进新邮件动态。"
        elif scope == "calendar" and cfg.get("method") == "google_oauth":
            def _save_cal(new_tok: str) -> None:
                connectors.hold(twin_id, "calendar", {**cfg, "access_token": new_tok}, label)

            doc = connectors.gcal_fetch(
                cfg["access_token"],
                cfg.get("refresh_token"),
                account=label,
                on_refresh=_save_cal,
            )
            connectors.mark_synced(twin_id, scope, int((doc.get("features") or {}).get("events") or 0))
            ingest_text = str(doc.get("state_text") or doc.get("excerpt") or "")
            summary = f"已自动读取并学习了你的 **{label}**（{doc.get('meta', '近期日程')}），每日简报将自动包含你的日程。"
        elif scope == "gdrive":
            def _save_gd(new_tok: str) -> None:
                connectors.hold(twin_id, "gdrive", {**cfg, "access_token": new_tok}, label)

            doc = connectors.gdrive_fetch(
                cfg.get("access_token") or cfg.get("token") or "",
                cfg.get("refresh_token"),
                on_refresh=_save_gd,
            )
            connectors.mark_synced(twin_id, scope, int((doc.get("features") or {}).get("files") or 0))
            ingest_text = str(doc.get("state_text") or doc.get("excerpt") or "")
            summary = f"已自动读取并学习了你的 **{label}**（{doc.get('meta', '云端文档')}）。"
        elif scope == "git":
            def _save_gh(new_tok: str, new_ref: str | None) -> None:
                updated = {**cfg, "token": new_tok}
                if new_ref:
                    updated["refresh_token"] = new_ref
                connectors.hold(twin_id, "git", updated, label)

            doc = connectors.github_fetch(
                cfg["token"],
                cfg.get("refresh_token"),
                on_refresh=_save_gh,
            )
            connectors.mark_synced(twin_id, scope, int((doc.get("features") or {}).get("repos") or 0))
            ingest_text = str(doc.get("state_text") or doc.get("excerpt") or "")
            summary = f"已自动读取并学习了你的 **{label}**（{doc.get('meta', '最近仓库与提交')}），后续会自动追踪代码进展。"
        elif scope == "slack":
            doc = connectors.slack_fetch(cfg["token"])
            connectors.mark_synced(twin_id, scope, int((doc.get("features") or {}).get("messages") or 0))
            ingest_text = str(doc.get("state_text") or doc.get("excerpt") or "")
            summary = f"已自动读取并学习了你的 **{label}**（{doc.get('meta', '频道讨论')}）。"
        elif scope == "notion":
            doc = connectors.notion_fetch(cfg["token"])
            connectors.mark_synced(twin_id, scope, int((doc.get("features") or {}).get("pages") or 0))
            ingest_text = str(doc.get("state_text") or doc.get("excerpt") or "")
            summary = f"已自动读取并学习了你的 **{label}**（{doc.get('meta', '最近笔记')}）。"
        else:
            return

        _SOURCE_ERR_ALERTED.pop((twin_id, scope), None)
        if ingest_text:
            digest = hashlib.sha256(ingest_text[:3500].encode("utf-8", errors="ignore")).hexdigest()[:16]
            if _SOURCE_LEARN_HASH.get((twin_id, scope)) != digest:
                _SOURCE_LEARN_HASH[(twin_id, scope)] = digest
                _remember_safely(
                    _memory.ingest,
                    twin_id,
                    ingest_text[:3500],
                    owner_name=twin_rec.get("display_name"),
                    zone=twin_rec.get("timezone"),
                )
        if announce_success and summary:
            _note(twin_id, f"🧠 {summary}")
    except Exception as exc:
        err = str(exc)[:260]
        if not announce_success and _SOURCE_ERR_ALERTED.get((twin_id, scope)) == err:
            return
        _SOURCE_ERR_ALERTED[(twin_id, scope)] = err
        alert_marker = f"⚠️ **{label}** 自动读取失败"
        if not announce_success:
            try:
                recent_msgs = _store.messages(twin_id, limit=30)
                if any(alert_marker in str(m.get("body") or "") for m in recent_msgs):
                    return
            except Exception:
                pass
        hint = ""
        if scope == "mail" and "403" in err:
            hint = "\n\n常见原因：① Google Cloud Console 的「API 和服务 → 库」里还没点启用 **Gmail API**；② 授权弹窗里漏勾选了 Gmail 读取权限。"
        _note(
            twin_id,
            f"{alert_marker}：`{err}`{hint}\n处理完后在「设置」里点一下重新授权，我会立刻自动重读并持续学习。",
        )


def _spawn_oauth_auto_learn(twin_id: str, scope: str, label: str) -> None:
    """Immediately read & learn from a newly OAuth-connected source in the background."""
    def _worker() -> None:
        twin_rec = _store.get_twin(twin_id) or {}
        _patrol_and_learn_source(twin_id, scope, twin_rec, announce_success=True)

    threading.Thread(target=_worker, name=f"oauth-learn-{scope}", daemon=True).start()


@app.get("/v1/oauth/github/callback")
async def github_oauth_callback(code: str = "", state: str = "") -> RedirectResponse:
    if not code or not state:
        return RedirectResponse(url="/twin?connect_error=git", status_code=302)
    try:
        tok = await run_in_threadpool(composio_oauth.exchange_github_code, code, state)
    except Exception:
        return RedirectResponse(url="/twin?connect_error=git", status_code=302)
    gh_cfg: dict[str, Any] = {"method": "token", "token": tok["access_token"]}
    if tok.get("refresh_token"):
        gh_cfg["refresh_token"] = tok["refresh_token"]
    connectors.hold(
        tok["twin_id"],
        "git",
        gh_cfg,
        f"GitHub · {tok['login']}",
    )
    _store.set_grant(tok["twin_id"], "git", True)
    _spawn_oauth_auto_learn(tok["twin_id"], "git", f"GitHub（{tok['login']}）")
    return RedirectResponse(url=tok["return_to"], status_code=302)


@app.get("/v1/oauth/google/callback")
async def google_oauth_callback(code: str = "", state: str = "") -> RedirectResponse:
    if not code or not state:
        return RedirectResponse(url="/twin?connect_error=mail", status_code=302)
    try:
        tok = await run_in_threadpool(composio_oauth.exchange_google_code, code, state)
    except Exception:
        return RedirectResponse(url="/twin?connect_error=mail", status_code=302)
    scope = str(tok.get("scope") or "mail")
    if scope == "calendar":
        connectors.hold(
            tok["twin_id"],
            "calendar",
            {
                "method": "google_oauth",
                "access_token": tok["access_token"],
                "refresh_token": tok.get("refresh_token"),
                "user": tok["email"],
            },
            f"Google 日历 · {tok['email']}",
        )
        _store.set_grant(tok["twin_id"], "calendar", True)
        _spawn_oauth_auto_learn(tok["twin_id"], "calendar", f"Google 日历（{tok['email']}）")
    elif scope == "gdrive":
        connectors.hold(
            tok["twin_id"],
            "gdrive",
            {
                "method": "google_oauth",
                "access_token": tok["access_token"],
                "refresh_token": tok.get("refresh_token"),
                "user": tok["email"],
            },
            f"Google Drive · {tok['email']}",
        )
        _store.set_grant(tok["twin_id"], "gdrive", True)
        _spawn_oauth_auto_learn(tok["twin_id"], "gdrive", f"Google Drive（{tok['email']}）")
    else:
        connectors.hold(
            tok["twin_id"],
            "mail",
            {
                "method": "google_oauth",
                "access_token": tok["access_token"],
                "refresh_token": tok.get("refresh_token"),
                "user": tok["email"],
                "granted_scopes": tok.get("granted_scopes", ""),
            },
            tok["email"],
        )
        _store.set_grant(tok["twin_id"], "mail", True)
        granted = str(tok.get("granted_scopes") or "")
        if granted and "gmail" not in granted:
            _note(
                tok["twin_id"],
                f"⚠️ Gmail（{tok['email']}）回调完成了，但 Google 授权页里**没有勾选读取邮件权限**（实际授予的权限里不含 `gmail.readonly`），所以会出现 403。请在「设置」里再点一次 Gmail 重新授权，并在 Google 弹窗里把**「查看您的电子邮件」勾选框打上勾**。",
            )
        else:
            _spawn_oauth_auto_learn(tok["twin_id"], "mail", f"Gmail（{tok['email']}）")
    return RedirectResponse(url=tok["return_to"], status_code=302)


@app.get("/v1/oauth/slack/callback")
async def slack_oauth_callback(code: str = "", state: str = "") -> RedirectResponse:
    if not code or not state:
        return RedirectResponse(url="/twin?connect_error=slack", status_code=302)
    try:
        tok = await run_in_threadpool(composio_oauth.exchange_slack_code, code, state)
    except Exception:
        return RedirectResponse(url="/twin?connect_error=slack", status_code=302)
    connectors.hold(
        tok["twin_id"],
        "slack",
        {"method": "token", "token": tok["access_token"]},
        f"Slack · {tok['team']}",
    )
    _store.set_grant(tok["twin_id"], "slack", True)
    _spawn_oauth_auto_learn(tok["twin_id"], "slack", f"Slack（{tok['team']}）")
    return RedirectResponse(url=tok["return_to"], status_code=302)


@app.get("/v1/oauth/notion/callback")
async def notion_oauth_callback(code: str = "", state: str = "") -> RedirectResponse:
    if not code or not state:
        return RedirectResponse(url="/twin?connect_error=notion", status_code=302)
    try:
        tok = await run_in_threadpool(composio_oauth.exchange_notion_code, code, state)
    except Exception:
        return RedirectResponse(url="/twin?connect_error=notion", status_code=302)
    connectors.hold(
        tok["twin_id"],
        "notion",
        {"method": "token", "token": tok["access_token"]},
        f"Notion · {tok['workspace']}",
    )
    _store.set_grant(tok["twin_id"], "notion", True)
    _spawn_oauth_auto_learn(tok["twin_id"], "notion", f"Notion（{tok['workspace']}）")
    return RedirectResponse(url=tok["return_to"], status_code=302)


# ═══════════ Today AI-style Proactive Briefs & Semantic Follow-up Queue ═══════════

class ProactiveSettingsBody(BaseModel):
    timezone: str | None = Field(default=None, max_length=64)
    morning_brief_enabled: bool | None = None
    morning_hour: int | None = Field(default=None, ge=5, le=12)
    evening_brief_enabled: bool | None = None
    evening_hour: int | None = Field(default=None, ge=17, le=23)


class ProactiveBriefTriggerBody(BaseModel):
    kind: Literal["morning", "evening"] = "morning"


class FollowupCreateBody(BaseModel):
    title: str = Field(min_length=1, max_length=160)
    context: str = Field(default="", max_length=600)
    due_in_minutes: int = Field(default=60, ge=1, le=43200)


class FollowupPatchBody(BaseModel):
    status: Literal["pending", "notified", "done", "dismissed"] | None = None
    snooze_minutes: int | None = Field(default=None, ge=5, le=10080)


@app.get("/v1/twins/{twin_id}/proactive/status")
def get_proactive_status(twin_id: str) -> dict[str, Any]:
    _twin_or_404(twin_id)
    settings = _proactive_store.get_settings(twin_id)
    followups = _proactive_store.list_followups(twin_id)
    return {
        "twin_id": twin_id,
        "settings": settings,
        "followups": followups,
        "pending_count": len(followups),
    }


@app.put("/v1/twins/{twin_id}/proactive/settings")
def update_proactive_settings(twin_id: str, body: ProactiveSettingsBody) -> dict[str, Any]:
    _twin_or_404(twin_id)
    updated = _proactive_store.upsert_settings(
        twin_id,
        timezone_name=body.timezone,
        morning_brief_enabled=body.morning_brief_enabled,
        morning_hour=body.morning_hour,
        evening_brief_enabled=body.evening_brief_enabled,
        evening_hour=body.evening_hour,
    )
    return {"twin_id": twin_id, "settings": updated}


class ProactiveFeedbackBody(BaseModel):
    card_id: str = Field(min_length=1, max_length=64)
    verdict: Literal["up", "down", "correct"]
    correction: str = Field(default="", max_length=300)
    card_title: str = Field(default="", max_length=160)
    card_kind: str = Field(default="", max_length=32)


def _memory_brief_text(twin_id: str) -> str:
    try:
        scene = _memory.scene(twin_id, "当前项目 关注方向 投资人 合作目标")
        return "\n".join(str(p)[:600] for p in (scene.get("profile"), scene.get("recall")) if p)
    except Exception:
        return ""


@app.post("/v1/twins/{twin_id}/proactive/brief")
async def trigger_proactive_brief(
    twin_id: str, body: ProactiveBriefTriggerBody | None = None
) -> dict[str, Any]:
    """Generate and deliver a Morning Brief or Evening Wrap-up right into the chat stream."""
    twin = _twin_or_404(twin_id)
    kind = (body.kind if body else "morning")
    brief = await run_in_threadpool(
        proactive_engine.compose_daily_brief,
        twin_id,
        kind,
        twin_name=twin.get("display_name") or "你",
        proactive_store=_proactive_store,
        people_store=_people_store,
        connectors_mod=connectors,
        llm_backend=_backend,
        twin_profile=twin,
        memory_text=_memory_brief_text(twin_id),
        recent_history=_history(twin_id)[-12:],
    )
    changed = await run_in_threadpool(_save_brief, twin_id, brief, refresh=True)
    if not changed:
        return {"ok": True, "brief": brief}
    await push_hub.deliver(
        twin_id,
        source="proactive-brief",
        event_type=f"{kind}_brief",
        title=brief["title"],
        body=brief["body"][:240],
        url="/twin",
        payload={"kind": kind, "counts": brief["counts"]},
    )
    return {"ok": True, "brief": brief}


@app.post("/v1/twins/{twin_id}/proactive/feedback")
async def submit_proactive_feedback(twin_id: str, body: ProactiveFeedbackBody) -> dict[str, Any]:
    """Record like / dislike / correction on a proactive card and learn it into 15D Memory Sea."""
    twin = _twin_or_404(twin_id)
    res = proactive_engine.record_card_feedback(
        twin_id,
        card_id=body.card_id,
        verdict=body.verdict,
        correction=body.correction,
        card_title=body.card_title,
        card_kind=body.card_kind,
    )
    mem_txt = res.get("memory_text")
    if mem_txt:
        threading.Thread(
            target=_remember_safely,
            args=(_memory.ingest, twin_id, mem_txt),
            kwargs={"owner_name": twin.get("display_name"), "zone": twin.get("timezone")},
            daemon=True,
        ).start()
    return res


@app.get("/v1/twins/{twin_id}/proactive/followups")
def list_proactive_followups(twin_id: str) -> dict[str, Any]:
    _twin_or_404(twin_id)
    return {"twin_id": twin_id, "followups": _proactive_store.list_followups(twin_id)}


@app.post("/v1/twins/{twin_id}/proactive/followups", status_code=201)
def create_proactive_followup(twin_id: str, body: FollowupCreateBody) -> dict[str, Any]:
    _twin_or_404(twin_id)
    due = proactive_engine._utc_now() + timedelta(minutes=body.due_in_minutes)
    item = _proactive_store.create_followup(
        twin_id,
        title=body.title,
        due_at=due,
        context=body.context,
        source="manual",
    )
    return {"ok": True, "followup": item}


@app.patch("/v1/twins/{twin_id}/proactive/followups/{followup_id}")
def patch_proactive_followup(
    twin_id: str, followup_id: str, body: FollowupPatchBody
) -> dict[str, Any]:
    _twin_or_404(twin_id)
    updated = _proactive_store.update_followup(
        twin_id,
        followup_id,
        status=body.status,
        snooze_minutes=body.snooze_minutes,
    )
    if updated is None:
        raise HTTPException(404, "followup not found")
    return {"ok": True, "followup": updated}


# ═══════════ LokaChat Scout (Evidence-Ranked People Search & Invitation 2-Way Chat) ═══════════

_scout_store = scout_api.ScoutStore()


def _scout_owner(request: Request) -> str:
    return str(getattr(request.state, "twin_subject", None) or "demo")


def _ensure_scout_twin(owner_id: str) -> str:
    """Return this user's existing Twin ID, or auto-provision a lightweight Twin so OAuth + 15D Memory work immediately."""
    owner_sub = None if owner_id == "demo" else owner_id
    twins = _store.list_twins(owner_subject=owner_sub)
    if twins:
        return str(twins[0]["twin_id"])
    tid = f"twin_{uuid.uuid4().hex[:12]}"
    now = _now()
    ident = identity.generate()
    _store.create_twin({
        "twin_id": tid,
        "display_name": "My Twin",
        "owner_subject": owner_sub,
        **ident.as_dict(),
        "chain_id": None,
        "key_custody": "managed",
        "wallet_state": "created",
        "profile": {},
        "resident_context": "",
        "quiet_hours": [],
        "timezone": "Asia/Shanghai",
        "cold_start_until": now + timedelta(days=7),
        "daily_speak_cap": 3,
        "created_at": now,
    })
    return tid


def _scout_memory_snapshot(owner_id: str) -> tuple[str | None, str, int]:
    try:
        tid = _ensure_scout_twin(owner_id)
    except Exception:
        return None, "", 0
    mem_text = ""
    mem_count = 0
    try:
        mem_text = _memory_brief_text(tid) or ""
        if _memory is not None and hasattr(_memory, "stats"):
            st = _memory.stats(tid) or {}
            mem_count = int(st.get("nodes") or st.get("memories") or st.get("count") or 0)
    except Exception:
        pass
    if mem_count == 0 and mem_text:
        mem_count = max(1, len([ln for ln in mem_text.splitlines() if ln.strip()]))
    return tid, mem_text, mem_count


class ScoutProfileBody(BaseModel):
    role: str | None = Field(default=None, max_length=80)
    goal: str | None = Field(default=None, max_length=400)
    recent_query: str | None = Field(default=None, max_length=300)
    connection_domains: list[str] | None = None


class ScoutSearchBody(BaseModel):
    query: str = Field(..., min_length=1, max_length=600)
    bias: str = Field(default="", max_length=32)


class ScoutCreateRoomBody(BaseModel):
    contact: dict[str, Any]
    message: str = Field(..., min_length=1, max_length=4000)
    owner_name: str = Field(default="You", max_length=80)


class ScoutMessageBody(BaseModel):
    body: str = Field(..., min_length=1, max_length=4000)
    sender_name: str = Field(default="", max_length=80)
    token: str = Field(default="", max_length=200)


@app.get("/v1/scout/directory")
async def scout_directory(request: Request) -> dict[str, Any]:
    owner = _scout_owner(request)
    _, mem_text, mem_count = await run_in_threadpool(_scout_memory_snapshot, owner)
    return await run_in_threadpool(
        scout_api.get_directory,
        _scout_store,
        owner,
        memory_text=mem_text,
        memory_count=mem_count,
    )


@app.get("/v1/scout/sources")
async def scout_sources(request: Request) -> dict[str, Any]:
    owner = _scout_owner(request)
    tid, _, mem_count = await run_in_threadpool(_scout_memory_snapshot, owner)
    status = composio_oauth.oauth_providers_status()
    connected: list[dict[str, Any]] = []
    if tid:
        for sc in ("mail", "git", "notion", "calendar", "gdrive", "slack"):
            h = connectors.held(tid, sc)
            if h:
                connected.append({
                    "scope": sc,
                    "account": h.get("account") or sc,
                    "synced_at": h.get("synced_at"),
                    "item_count": int(h.get("item_count") or 0),
                })
    return {
        "twin_id": tid or "",
        "memory_count": mem_count,
        "providers": status.get("one_click_apps") or {},
        "connected": connected,
    }


@app.post("/v1/scout/sources/{scope}/connect")
async def scout_connect_source(
    request: Request,
    scope: str,
    body: OneClickOAuthBody | None = None,
) -> dict[str, Any]:
    owner = _scout_owner(request)
    tid = await run_in_threadpool(_ensure_scout_twin, owner)
    origin = _public_origin((body or OneClickOAuthBody()).return_origin)
    return await run_in_threadpool(composio_oauth.initiate_one_click_oauth, tid, scope, public_origin=origin)


@app.get("/v1/scout/profile")
async def scout_get_profile(request: Request) -> dict[str, Any]:
    return {"profile": await run_in_threadpool(_scout_store.get_profile, _scout_owner(request))}


@app.put("/v1/scout/profile")
async def scout_put_profile(request: Request, body: ScoutProfileBody) -> dict[str, Any]:
    owner = _scout_owner(request)
    prof = await run_in_threadpool(
        _scout_store.save_profile,
        owner,
        role=body.role,
        goal=body.goal,
        recent_query=body.recent_query,
        connection_domains=body.connection_domains,
    )
    # Also persist goal/role into the Twin's 15D Memory Sea so background learning stays aligned
    if (body.role or body.goal) and _memory is not None:
        tid = await run_in_threadpool(_ensure_scout_twin, owner)
        note = f"User Scout profile — Role: {prof.get('role') or 'unspecified'}. Current goal: {prof.get('goal') or 'unspecified'}."
        _remember_safely(_memory.ingest, tid, note)
    return {"profile": prof}


@app.post("/v1/scout/search")
async def scout_search(request: Request, body: ScoutSearchBody) -> dict[str, Any]:
    owner = _scout_owner(request)
    tid, mem_text, _ = await run_in_threadpool(_scout_memory_snapshot, owner)
    try:
        raw = await run_in_threadpool(
            scout_api.run_scout_search,
            _scout_store,
            owner,
            body.query,
            memory_text=mem_text,
            twin_id=tid,
            connectors_mod=connectors,
        )
        v2_prof = await run_in_threadpool(_twin_v2_store.get_profile, owner)
        return await run_in_threadpool(
            twin_v2.evaluate_search_result,
            raw,
            profile=v2_prof,
            bias_override=body.bias,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/v1/scout/rooms")
async def scout_list_rooms(request: Request) -> dict[str, Any]:
    rooms = await run_in_threadpool(_scout_store.list_rooms, _scout_owner(request))
    unread = sum(int(r.get("owner_unread") or 0) for r in rooms)
    return {"rooms": rooms, "unread": unread}


@app.post("/v1/scout/rooms", status_code=201)
async def scout_create_room(request: Request, body: ScoutCreateRoomBody) -> dict[str, Any]:
    try:
        room = await run_in_threadpool(
            _scout_store.create_or_send_room,
            _scout_owner(request),
            body.contact,
            body.message,
            owner_name=body.owner_name,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"room": room}


@app.get("/v1/scout/rooms/{room_id}")
async def scout_get_room(request: Request, room_id: str) -> dict[str, Any]:
    room = await run_in_threadpool(_scout_store.get_room_owner, _scout_owner(request), room_id)
    if room is None:
        raise HTTPException(404, "room not found")
    return {"room": room}


@app.post("/v1/scout/rooms/{room_id}/messages", status_code=201)
async def scout_post_owner_msg(request: Request, room_id: str, body: ScoutMessageBody) -> dict[str, Any]:
    room = await run_in_threadpool(
        _scout_store.post_owner_message,
        _scout_owner(request),
        room_id,
        body.body,
        body.sender_name or "You",
    )
    if room is None:
        raise HTTPException(404, "room not found")
    return {"room": room}


@app.delete("/v1/scout/rooms/{room_id}")
async def scout_delete_room(request: Request, room_id: str) -> dict[str, Any]:
    ok = await run_in_threadpool(_scout_store.delete_room, _scout_owner(request), room_id)
    if not ok:
        raise HTTPException(404, "room not found")
    return {"ok": True}


@app.get("/v1/scout/public/rooms/{room_id}")
async def scout_public_get_room(request: Request, room_id: str, token: str = "") -> dict[str, Any]:
    tok = (token or request.headers.get("x-scout-guest-token") or "").strip()
    room = await run_in_threadpool(_scout_store.get_room_guest, room_id, tok)
    if room is None:
        raise HTTPException(404, "invitation invalid or expired")
    return {"room": room}


# ═══════════ Loka Twin Open Platform (OAuth 2.0 + Scoped External API) ═══════════

_open_oauth = open_oauth.OpenOAuthStore()


class OpenAuthorizeBody(BaseModel):
    client_id: str = Field(..., min_length=1, max_length=100)
    redirect_uri: str = Field(..., min_length=1, max_length=500)
    scope: str = Field(default="", max_length=300)
    state: str = Field(default="", max_length=256)
    code_challenge: str = Field(default="", max_length=128)
    quick_name: str = Field(default="", max_length=80)
    quick_about: str = Field(default="", max_length=400)


class OpenTokenBody(BaseModel):
    grant_type: str = Field(..., pattern="^(authorization_code|refresh_token)$")
    client_id: str = Field(..., min_length=1, max_length=100)
    client_secret: str = Field(..., min_length=1, max_length=200)
    code: str = Field(default="", max_length=200)
    redirect_uri: str = Field(default="", max_length=500)
    code_verifier: str = Field(default="", max_length=128)
    refresh_token: str = Field(default="", max_length=200)


class OpenRevokeBody(BaseModel):
    client_id: str = Field(..., min_length=1, max_length=100)
    client_secret: str = Field(..., min_length=1, max_length=200)
    token: str = Field(..., min_length=1, max_length=200)


class OpenContextBody(BaseModel):
    topic: str = Field(default="", max_length=600)
    max_memories: int = Field(default=8, ge=1, le=20)


class OpenEventBody(BaseModel):
    event_type: str = Field(default="simulation_report", max_length=64)
    title: str = Field(..., min_length=1, max_length=240)
    summary: str = Field(..., min_length=1, max_length=4000)
    takeaways: list[str] = Field(default_factory=list)
    source_url: str = Field(default="", max_length=500)
    metadata: dict[str, Any] = Field(default_factory=dict)


def _open_grant_or_401(request: Request, required_scope: str) -> dict[str, Any]:
    raw = auth.bearer(request.headers.get("authorization"))
    try:
        return _open_oauth.verify_access_token(raw, required_scope=required_scope)
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(401, str(exc)) from exc


@app.get("/v1/scout/oauth-apps/client-info")
async def open_oauth_client_info(
    request: Request,
    client_id: str = "",
    redirect_uri: str = "",
    scope: str = "",
) -> dict[str, Any]:
    try:
        client = open_oauth.validate_client_redirect(client_id, redirect_uri)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    scopes = open_oauth.parse_scopes(scope, client["allowed_scopes"])
    owner = _scout_owner(request)
    tid, mem_text, mem_count = await run_in_threadpool(_scout_memory_snapshot, owner)
    twin_rec = (await run_in_threadpool(_store.get_twin, tid)) if tid else None
    prof = await run_in_threadpool(_scout_store.get_profile, owner)
    display_name = str((twin_rec or {}).get("display_name") or "").strip()
    about = str((twin_rec or {}).get("resident_context") or prof.get("goal") or "").strip()
    is_blank = (not about) and (mem_count == 0)
    return {
        "client": {
            "client_id": client["client_id"],
            "name": client["name"],
            "description_en": client.get("description_en", ""),
            "description_zh": client.get("description_zh", ""),
        },
        "scopes": [
            {"id": s, **open_oauth.SCOPE_CATALOG[s]}
            for s in scopes
        ],
        "twin": {
            "twin_id": tid or "",
            "display_name": "" if display_name == "My Twin" else display_name,
            "about": about,
            "role": prof.get("role") or "",
            "memory_count": mem_count,
            "is_blank": is_blank,
        },
    }


@app.post("/v1/scout/oauth-apps/authorize")
async def open_oauth_authorize(request: Request, body: OpenAuthorizeBody) -> dict[str, Any]:
    try:
        client = open_oauth.validate_client_redirect(body.client_id, body.redirect_uri)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    scopes = open_oauth.parse_scopes(body.scope, client["allowed_scopes"])
    owner = _scout_owner(request)
    tid = await run_in_threadpool(_ensure_scout_twin, owner)

    # Save optional 10-second quick intro for newly created blank Twins
    if body.quick_name.strip() or body.quick_about.strip():
        cur_twin = await run_in_threadpool(_store.get_twin, tid)
        profile_obj = dict((cur_twin or {}).get("profile") or {})
        if body.quick_name.strip():
            profile_obj["display_name"] = body.quick_name.strip()
        if body.quick_about.strip():
            profile_obj["about"] = body.quick_about.strip()
            await run_in_threadpool(_store.update_profile, tid, profile_obj, body.quick_about.strip())
            await run_in_threadpool(_scout_store.save_profile, owner, goal=body.quick_about.strip())
            if _memory is not None:
                _remember_safely(
                    _memory.ingest,
                    tid,
                    f"User self-introduction ({body.quick_name.strip() or 'Twin owner'}): {body.quick_about.strip()}",
                )

    code = await run_in_threadpool(
        _open_oauth.issue_code,
        client_id=client["client_id"],
        owner_id=owner,
        twin_id=tid,
        scopes=scopes,
        redirect_uri=body.redirect_uri,
        code_challenge=body.code_challenge,
    )
    redirect_url = open_oauth.build_redirect_url(
        body.redirect_uri,
        {"code": code, "state": body.state},
    )
    return {"code": code, "redirect_url": redirect_url}


@app.get("/v1/scout/oauth-apps/grants")
async def open_oauth_list_grants(request: Request) -> dict[str, Any]:
    grants = await run_in_threadpool(_open_oauth.list_owner_grants, _scout_owner(request))
    return {"grants": grants}


@app.delete("/v1/scout/oauth-apps/grants/{grant_id}")
async def open_oauth_revoke_owner_grant(request: Request, grant_id: str) -> dict[str, Any]:
    ok = await run_in_threadpool(_open_oauth.revoke_owner_grant, _scout_owner(request), grant_id)
    if not ok:
        raise HTTPException(404, "grant not found")
    return {"ok": True}


# ── Partner-Facing Standard OAuth 2.0 & Scoped Twin API (/v1/open/*) ──

@app.post("/v1/open/oauth/token")
async def open_oauth_token(body: OpenTokenBody) -> dict[str, Any]:
    try:
        if body.grant_type == "authorization_code":
            return await run_in_threadpool(
                _open_oauth.exchange_code,
                client_id=body.client_id,
                client_secret=body.client_secret,
                code=body.code,
                redirect_uri=body.redirect_uri,
                code_verifier=body.code_verifier,
            )
        return await run_in_threadpool(
            _open_oauth.refresh,
            client_id=body.client_id,
            client_secret=body.client_secret,
            refresh_token=body.refresh_token,
        )
    except ValueError as exc:
        raise HTTPException(400, {"error": str(exc)}) from exc


@app.post("/v1/open/oauth/revoke")
async def open_oauth_revoke(body: OpenRevokeBody) -> dict[str, Any]:
    try:
        revoked = await run_in_threadpool(
            _open_oauth.revoke_by_token,
            client_id=body.client_id,
            client_secret=body.client_secret,
            token=body.token,
        )
        return {"ok": True, "revoked": revoked}
    except ValueError as exc:
        raise HTTPException(401, {"error": str(exc)}) from exc


@app.get("/v1/open/twin/profile")
async def open_twin_profile(request: Request) -> dict[str, Any]:
    grant = await run_in_threadpool(_open_grant_or_401, request, "twin:profile")
    tid = str(grant["twin_id"])
    twin_rec = await run_in_threadpool(_store.get_twin, tid)
    prof = await run_in_threadpool(_scout_store.get_profile, str(grant["owner_id"]))
    p_dict = (twin_rec or {}).get("profile") or {}
    name = str(p_dict.get("display_name") or (twin_rec or {}).get("display_name") or "Loka Twin")
    about = str((twin_rec or {}).get("resident_context") or p_dict.get("about") or prof.get("goal") or "")
    return {
        "twin_id": tid,
        "display_name": name,
        "role": prof.get("role") or str(p_dict.get("role") or ""),
        "about": about[:500],
        "timezone": str((twin_rec or {}).get("timezone") or "UTC"),
        "scopes": list(grant.get("scopes") or []),
    }


@app.post("/v1/open/twin/context")
async def open_twin_context(request: Request, body: OpenContextBody) -> dict[str, Any]:
    """Return a privacy-safe Twin Persona Bundle + topic-relevant 15D memory summary (never raw private emails)."""
    grant = await run_in_threadpool(_open_grant_or_401, request, "twin:context:read")
    tid = str(grant["twin_id"])
    owner_id = str(grant["owner_id"])
    twin_rec = await run_in_threadpool(_store.get_twin, tid)
    prof = await run_in_threadpool(_scout_store.get_profile, owner_id)
    p_dict = (twin_rec or {}).get("profile") or {}
    name = str(p_dict.get("display_name") or (twin_rec or {}).get("display_name") or "Loka Twin")
    role = prof.get("role") or str(p_dict.get("role") or "")
    about = str((twin_rec or {}).get("resident_context") or p_dict.get("about") or prof.get("goal") or "")

    # Retrieve topic-relevant 15D memory snippets (summary-level only)
    snippets: list[str] = []
    topic = body.topic.strip()
    try:
        if _memory is not None and topic and hasattr(_memory, "recall"):
            recalled = await run_in_threadpool(_memory.recall, tid, topic, limit=body.max_memories)
            for item in (recalled or [])[:body.max_memories]:
                txt = str(item.get("summary") or item.get("text") or item.get("content") or "").strip() if isinstance(item, dict) else str(item).strip()
                if txt:
                    snippets.append(txt[:280])
    except Exception:
        pass
    if not snippets:
        brief_text = await run_in_threadpool(_memory_brief_text, tid)
        for ln in (brief_text or "").splitlines():
            clean_ln = ln.strip().lstrip("-•* ")
            if len(clean_ln) >= 8:
                snippets.append(clean_ln[:280])
            if len(snippets) >= body.max_memories:
                break

    # Ontology roles/boundaries if published
    boundaries: list[str] = []
    try:
        onto = await run_in_threadpool(_store.latest_ontology, tid)
        if onto and isinstance(onto.get("rules"), list):
            for r in onto["rules"][:5]:
                if isinstance(r, dict) and r.get("text"):
                    boundaries.append(str(r["text"])[:160])
                elif isinstance(r, str):
                    boundaries.append(r[:160])
    except Exception:
        pass

    persona_lines = [f"Name: {name}"]
    if role:
        persona_lines.append(f"Role: {role}")
    if about:
        persona_lines.append(f"Background & current focus: {about[:500]}")
    if snippets:
        persona_lines.append("Relevant verified memory summaries:\n" + "\n".join(f"- {s}" for s in snippets))
    if boundaries:
        persona_lines.append("Decision boundaries:\n" + "\n".join(f"- {b}" for b in boundaries))

    return {
        "twin_id": tid,
        "display_name": name,
        "role": role,
        "about": about[:500],
        "topic": topic,
        "memory_snippets": snippets,
        "boundaries": boundaries,
        "persona_prompt": "\n\n".join(persona_lines),
        "privacy_mode": "summary_only_no_raw_email",
    }


@app.post("/v1/open/twin/events", status_code=201)
async def open_twin_events(request: Request, body: OpenEventBody) -> dict[str, Any]:
    """Ingest external app results (e.g. LokaWorld simulation report) back into the user's 15D Memory Sea."""
    grant = await run_in_threadpool(_open_grant_or_401, request, "twin:events:write")
    tid = str(grant["twin_id"])
    client_name = str(grant.get("client_name") or grant.get("client_id") or "External App")
    lines = [f"[{client_name} · {body.event_type}] {body.title}", body.summary[:2000]]
    if body.takeaways:
        lines.append("Key takeaways:\n" + "\n".join(f"- {t[:240]}" for t in body.takeaways[:8]))
    if body.source_url:
        lines.append(f"Reference: {body.source_url}")
    ingest_payload = "\n".join(lines)
    if _memory is not None:
        _remember_safely(_memory.ingest, tid, ingest_payload[:3500])
    return {"ok": True, "twin_id": tid, "ingested": True}


# ═══════════ Loka Twin v2 Workbench (1:1 Growth · Intent Card · Fit×Path×Timing · Bet Ledger) ═══════════

_twin_v2_store = twin_v2.TwinV2Store()


class TwinV2ProfileBody(BaseModel):
    twin_name: str | None = Field(default=None, max_length=60)
    role: str | None = Field(default=None, max_length=60)
    bias: str | None = Field(default=None, max_length=32)
    tone: str | None = Field(default=None, max_length=32)
    goal: str | None = Field(default=None, max_length=500)
    exclusions: str | None = Field(default=None, max_length=400)
    onboarded: bool | None = None
    manual_links: dict[str, str] | None = None


class TwinV2IntentBody(BaseModel):
    query: str = Field(default="", max_length=600)


class TwinV2FeedbackBody(BaseModel):
    candidate_id: str = Field(..., min_length=1, max_length=160)
    verdict: Literal["useful", "not_useful"]
    tags: list[str] = Field(default_factory=list)
    exclude: bool = False


class TwinV2LockBetBody(BaseModel):
    candidate_id: str = Field(..., min_length=1, max_length=160)
    candidate_name: str = Field(..., min_length=1, max_length=160)
    candidate_company: str = Field(default="", max_length=160)
    playbook_id: str = Field(..., min_length=1, max_length=80)
    playbook_title: str = Field(..., min_length=1, max_length=160)
    query: str = Field(default="", max_length=500)
    fpt: dict[str, Any] = Field(default_factory=dict)
    predictions: dict[str, Any] = Field(default_factory=dict)


class TwinV2SettleBetBody(BaseModel):
    outcome: Literal["met", "second_meeting", "closed", "declined", "no_reply"]
    reason: str = Field(default="", max_length=80)
    note: str = Field(default="", max_length=500)


@app.get("/v1/scout/v2/state")
async def twin_v2_state(request: Request) -> dict[str, Any]:
    owner = _scout_owner(request)
    tid, mem_text, mem_count = await run_in_threadpool(_scout_memory_snapshot, owner)
    prof = await run_in_threadpool(_twin_v2_store.get_profile, owner)
    bets = await run_in_threadpool(_twin_v2_store.list_bets, owner)

    connected_scopes: list[str] = []
    if tid:
        for sc in ("mail", "git", "notion", "calendar", "gdrive", "slack"):
            if connectors.held(tid, sc):
                connected_scopes.append("github" if sc == "git" else "drive" if sc == "gdrive" else sc)

    # Hydrate existing users from their real Twin / Scout profile & 15D Memory Sea so they NEVER lose data or re-onboard
    twin_rec = (await run_in_threadpool(_store.get_twin, tid)) if tid else None
    scout_prof = await run_in_threadpool(_scout_store.get_profile, owner)
    existing_name = str(
        ((twin_rec or {}).get("profile") or {}).get("display_name")
        or (twin_rec or {}).get("display_name")
        or ""
    ).strip()
    existing_goal = str(
        scout_prof.get("goal")
        or (twin_rec or {}).get("resident_context")
        or ((twin_rec or {}).get("profile") or {}).get("about")
        or ""
    ).strip()
    existing_role = str(scout_prof.get("role") or "").strip()
    if "手头悬着的事" in existing_goal or "干这行" in existing_goal:
        existing_goal = ""
    if "手头悬着的事" in (prof.get("goal") or "") or "干这行" in (prof.get("goal") or ""):
        prof = await run_in_threadpool(_twin_v2_store.save_profile, owner, {"goal": ""})

    hydrated_patch: dict[str, Any] = {}
    cur_v2_name = (prof.get("twin_name") or "").strip()
    if (not cur_v2_name or cur_v2_name == "Nora") and existing_name:
        hydrated_patch["twin_name"] = existing_name
    elif not cur_v2_name and (mem_count > 0 or bool(connected_scopes)):
        hydrated_patch["twin_name"] = "My Twin"
    if not (prof.get("goal") or "").strip() and existing_goal:
        hydrated_patch["goal"] = existing_goal
    if existing_role and prof.get("role") == "Founder":
        hydrated_patch["role"] = existing_role
    if not prof.get("onboarded") and (mem_count > 0 or bool(connected_scopes) or bool(existing_goal)):
        hydrated_patch["onboarded"] = True
    if hydrated_patch:
        prof = await run_in_threadpool(_twin_v2_store.save_profile, owner, hydrated_patch)

    fb_count = sum(
        int(v.get("good", 0)) + int(v.get("bad", 0))
        for v in (prof.get("feedback_prefs") or {}).values()
        if isinstance(v, dict)
    )
    similarity = twin_v2.compute_similarity(
        prof,
        connected_scopes=connected_scopes,
        memory_count=mem_count,
        bet_count=len(bets),
        feedback_count=fb_count,
    )
    mem_hint = scout_api._extract_project_hint(mem_text)
    intent_bundle = twin_v2.build_intent_card(prof, memory_hint=mem_hint)
    return {
        "twin_id": tid or "",
        "profile": prof,
        "similarity": similarity,
        "memory_count": mem_count,
        **intent_bundle,
        "bets": bets,
    }


@app.post("/v1/scout/v2/profile")
async def twin_v2_update_profile(request: Request, body: TwinV2ProfileBody) -> dict[str, Any]:
    owner = _scout_owner(request)
    patch = body.model_dump(exclude_none=True)
    prof = await run_in_threadpool(_twin_v2_store.save_profile, owner, patch)
    # Sync role & goal to Scout profile + Twin record + 15D Memory Sea
    if body.role is not None or body.goal is not None:
        await run_in_threadpool(_scout_store.save_profile, owner, role=body.role, goal=body.goal)
    tid = await run_in_threadpool(_ensure_scout_twin, owner)
    if tid and (body.twin_name or body.goal):
        cur_twin = await run_in_threadpool(_store.get_twin, tid)
        p_obj = dict((cur_twin or {}).get("profile") or {})
        if body.twin_name:
            p_obj["display_name"] = body.twin_name.strip()
        if body.goal:
            p_obj["about"] = body.goal.strip()
        await run_in_threadpool(_store.update_profile, tid, p_obj, body.goal or (cur_twin or {}).get("resident_context") or "")
        if body.goal and _memory is not None:
            _remember_safely(
                _memory.ingest,
                tid,
                f"Twin owner ({prof.get('twin_name')}, {prof.get('role')}) goal: {body.goal.strip()}",
            )
    # Actually fetch and ingest saved public links into 15D Memory Sea (not a fake UI field!)
    if body.manual_links and tid and _memory is not None:
        def _ingest_public_links(twin_id_inner: str, links_map: dict[str, str]) -> None:
            import httpx
            for label, raw_url in links_map.items():
                url = (raw_url or "").strip()
                if not url or not url.startswith(("http://", "https://")):
                    continue
                try:
                    with httpx.Client(timeout=8.0, follow_redirects=True, headers={"User-Agent": "LokaTwinBot/1.0"}) as cli:
                        resp = cli.get(url)
                        if resp.status_code < 400 and resp.text:
                            title_m = re.search(r"<title[^>]*>(.*?)</title>", resp.text, re.I | re.S)
                            title = re.sub(r"\s+", " ", title_m.group(1)).strip()[:140] if title_m else label
                            body_txt = re.sub(r"<script[\s\S]*?</script>|<style[\s\S]*?</style>|<[^>]+>", " ", resp.text)
                            body_txt = re.sub(r"\s+", " ", body_txt).strip()[:1200]
                            snippet = f"[Public Link · {label}] {title} ({url})\n{body_txt}"
                            _remember_safely(_memory.ingest, twin_id_inner, snippet)
                            continue
                except Exception:
                    pass
                # Even if site blocks bots (e.g. LinkedIn), still record the verified URL in 15D memory
                _remember_safely(_memory.ingest, twin_id_inner, f"[Public Profile · {label}] Owner verified public link: {url}")

        threading.Thread(target=_ingest_public_links, args=(tid, dict(body.manual_links)), daemon=True).start()
    return await twin_v2_state(request)


@app.post("/v1/scout/v2/intent")
async def twin_v2_intent(request: Request, body: TwinV2IntentBody) -> dict[str, Any]:
    owner = _scout_owner(request)
    _, mem_text, _ = await run_in_threadpool(_scout_memory_snapshot, owner)
    prof = await run_in_threadpool(_twin_v2_store.get_profile, owner)
    mem_hint = scout_api._extract_project_hint(mem_text)
    return twin_v2.build_intent_card(prof, query=body.query, memory_hint=mem_hint)


@app.post("/v1/scout/v2/feedback")
async def twin_v2_feedback(request: Request, body: TwinV2FeedbackBody) -> dict[str, Any]:
    owner = _scout_owner(request)
    prof = await run_in_threadpool(
        _twin_v2_store.record_feedback,
        owner,
        candidate_id=body.candidate_id,
        verdict=body.verdict,
        tags=body.tags,
        exclude=body.exclude,
    )
    return {"ok": True, "profile": prof}


@app.post("/v1/scout/v2/bets", status_code=201)
async def twin_v2_lock_bet(request: Request, body: TwinV2LockBetBody) -> dict[str, Any]:
    owner = _scout_owner(request)
    bet = await run_in_threadpool(
        _twin_v2_store.lock_bet,
        owner,
        candidate_id=body.candidate_id,
        candidate_name=body.candidate_name,
        candidate_company=body.candidate_company,
        playbook_id=body.playbook_id,
        playbook_title=body.playbook_title,
        query=body.query,
        fpt=body.fpt,
        predictions=body.predictions,
    )
    return {"bet": bet}


@app.post("/v1/scout/v2/bets/{bet_id}/settle")
async def twin_v2_settle_bet(request: Request, bet_id: str, body: TwinV2SettleBetBody) -> dict[str, Any]:
    owner = _scout_owner(request)
    bet = await run_in_threadpool(
        _twin_v2_store.settle_bet,
        owner,
        bet_id,
        outcome=body.outcome,
        reason=body.reason,
        note=body.note,
    )
    if bet is None:
        raise HTTPException(404, "bet not found")
    # Write settled real-world outcome back into 15D Memory Sea for future ranking calibration
    tid = await run_in_threadpool(_ensure_scout_twin, owner)
    if tid and _memory is not None:
        _remember_safely(
            _memory.ingest,
            tid,
            f"Outreach bet settled for {bet['candidate_name']} ({bet['candidate_company']}): outcome={body.outcome}, reason={body.reason or 'n/a'}. {body.note}",
        )
    return {"bet": bet}


@app.post("/v1/scout/public/rooms/{room_id}/messages", status_code=201)
async def scout_public_post_msg(request: Request, room_id: str, body: ScoutMessageBody, token: str = "") -> dict[str, Any]:
    tok = (body.token or token or request.headers.get("x-scout-guest-token") or "").strip()
    room = await run_in_threadpool(
        _scout_store.post_guest_message,
        room_id,
        tok,
        body.body,
        body.sender_name,
    )
    if room is None:
        raise HTTPException(404, "invitation invalid or expired")
    return {"room": room}


# ═══════════ Loka Twin Open Platform (OAuth 2.0 + Scoped External API) ═══════════

_open_oauth = open_oauth.OpenOAuthStore()


class OpenAuthorizeBody(BaseModel):
    client_id: str = Field(..., min_length=1, max_length=100)
    redirect_uri: str = Field(..., min_length=1, max_length=500)
    scope: str = Field(default="", max_length=300)
    state: str = Field(default="", max_length=256)
    code_challenge: str = Field(default="", max_length=128)
    quick_name: str = Field(default="", max_length=80)
    quick_about: str = Field(default="", max_length=400)


class OpenTokenBody(BaseModel):
    grant_type: str = Field(..., pattern="^(authorization_code|refresh_token)$")
    client_id: str = Field(..., min_length=1, max_length=100)
    client_secret: str = Field(..., min_length=1, max_length=200)
    code: str = Field(default="", max_length=200)
    redirect_uri: str = Field(default="", max_length=500)
    code_verifier: str = Field(default="", max_length=128)
    refresh_token: str = Field(default="", max_length=200)


class OpenRevokeBody(BaseModel):
    client_id: str = Field(..., min_length=1, max_length=100)
    client_secret: str = Field(..., min_length=1, max_length=200)
    token: str = Field(..., min_length=1, max_length=200)


class OpenContextBody(BaseModel):
    topic: str = Field(default="", max_length=600)
    max_memories: int = Field(default=8, ge=1, le=20)


class OpenEventBody(BaseModel):
    event_type: str = Field(default="simulation_report", max_length=64)
    title: str = Field(..., min_length=1, max_length=240)
    summary: str = Field(..., min_length=1, max_length=4000)
    takeaways: list[str] = Field(default_factory=list)
    source_url: str = Field(default="", max_length=500)
    metadata: dict[str, Any] = Field(default_factory=dict)


def _open_grant_or_401(request: Request, required_scope: str) -> dict[str, Any]:
    raw = auth.bearer(request.headers.get("authorization"))
    try:
        return _open_oauth.verify_access_token(raw, required_scope=required_scope)
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(401, str(exc)) from exc


@app.get("/v1/scout/oauth-apps/client-info")
async def open_oauth_client_info(
    request: Request,
    client_id: str = "",
    redirect_uri: str = "",
    scope: str = "",
) -> dict[str, Any]:
    try:
        client = open_oauth.validate_client_redirect(client_id, redirect_uri)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    scopes = open_oauth.parse_scopes(scope, client["allowed_scopes"])
    owner = _scout_owner(request)
    tid, mem_text, mem_count = await run_in_threadpool(_scout_memory_snapshot, owner)
    twin_rec = (await run_in_threadpool(_store.get_twin, tid)) if tid else None
    prof = await run_in_threadpool(_scout_store.get_profile, owner)
    display_name = str((twin_rec or {}).get("display_name") or "").strip()
    about = str((twin_rec or {}).get("resident_context") or prof.get("goal") or "").strip()
    is_blank = (not about) and (mem_count == 0)
    return {
        "client": {
            "client_id": client["client_id"],
            "name": client["name"],
            "description_en": client.get("description_en", ""),
            "description_zh": client.get("description_zh", ""),
        },
        "scopes": [
            {"id": s, **open_oauth.SCOPE_CATALOG[s]}
            for s in scopes
        ],
        "twin": {
            "twin_id": tid or "",
            "display_name": "" if display_name == "My Twin" else display_name,
            "about": about,
            "role": prof.get("role") or "",
            "memory_count": mem_count,
            "is_blank": is_blank,
        },
    }


@app.post("/v1/scout/oauth-apps/authorize")
async def open_oauth_authorize(request: Request, body: OpenAuthorizeBody) -> dict[str, Any]:
    try:
        client = open_oauth.validate_client_redirect(body.client_id, body.redirect_uri)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    scopes = open_oauth.parse_scopes(body.scope, client["allowed_scopes"])
    owner = _scout_owner(request)
    tid = await run_in_threadpool(_ensure_scout_twin, owner)

    # Save optional 10-second quick intro for newly created blank Twins
    if body.quick_name.strip() or body.quick_about.strip():
        cur_twin = await run_in_threadpool(_store.get_twin, tid)
        profile_obj = dict((cur_twin or {}).get("profile") or {})
        if body.quick_name.strip():
            profile_obj["display_name"] = body.quick_name.strip()
        if body.quick_about.strip():
            profile_obj["about"] = body.quick_about.strip()
            await run_in_threadpool(_store.update_profile, tid, profile_obj, body.quick_about.strip())
            await run_in_threadpool(_scout_store.save_profile, owner, goal=body.quick_about.strip())
            if _memory is not None:
                _remember_safely(
                    _memory.ingest,
                    tid,
                    f"User self-introduction ({body.quick_name.strip() or 'Twin owner'}): {body.quick_about.strip()}",
                )

    code = await run_in_threadpool(
        _open_oauth.issue_code,
        client_id=client["client_id"],
        owner_id=owner,
        twin_id=tid,
        scopes=scopes,
        redirect_uri=body.redirect_uri,
        code_challenge=body.code_challenge,
    )
    redirect_url = open_oauth.build_redirect_url(
        body.redirect_uri,
        {"code": code, "state": body.state},
    )
    return {"code": code, "redirect_url": redirect_url}


@app.get("/v1/scout/oauth-apps/grants")
async def open_oauth_list_grants(request: Request) -> dict[str, Any]:
    grants = await run_in_threadpool(_open_oauth.list_owner_grants, _scout_owner(request))
    return {"grants": grants}


@app.delete("/v1/scout/oauth-apps/grants/{grant_id}")
async def open_oauth_revoke_owner_grant(request: Request, grant_id: str) -> dict[str, Any]:
    ok = await run_in_threadpool(_open_oauth.revoke_owner_grant, _scout_owner(request), grant_id)
    if not ok:
        raise HTTPException(404, "grant not found")
    return {"ok": True}


# ── Partner-Facing Standard OAuth 2.0 & Scoped Twin API (/v1/open/*) ──

@app.post("/v1/open/oauth/token")
async def open_oauth_token(body: OpenTokenBody) -> dict[str, Any]:
    try:
        if body.grant_type == "authorization_code":
            return await run_in_threadpool(
                _open_oauth.exchange_code,
                client_id=body.client_id,
                client_secret=body.client_secret,
                code=body.code,
                redirect_uri=body.redirect_uri,
                code_verifier=body.code_verifier,
            )
        return await run_in_threadpool(
            _open_oauth.refresh,
            client_id=body.client_id,
            client_secret=body.client_secret,
            refresh_token=body.refresh_token,
        )
    except ValueError as exc:
        raise HTTPException(400, {"error": str(exc)}) from exc


@app.post("/v1/open/oauth/revoke")
async def open_oauth_revoke(body: OpenRevokeBody) -> dict[str, Any]:
    try:
        revoked = await run_in_threadpool(
            _open_oauth.revoke_by_token,
            client_id=body.client_id,
            client_secret=body.client_secret,
            token=body.token,
        )
        return {"ok": True, "revoked": revoked}
    except ValueError as exc:
        raise HTTPException(401, {"error": str(exc)}) from exc


@app.get("/v1/open/twin/profile")
async def open_twin_profile(request: Request) -> dict[str, Any]:
    grant = await run_in_threadpool(_open_grant_or_401, request, "twin:profile")
    tid = str(grant["twin_id"])
    twin_rec = await run_in_threadpool(_store.get_twin, tid)
    prof = await run_in_threadpool(_scout_store.get_profile, str(grant["owner_id"]))
    p_dict = (twin_rec or {}).get("profile") or {}
    name = str(p_dict.get("display_name") or (twin_rec or {}).get("display_name") or "Loka Twin")
    about = str((twin_rec or {}).get("resident_context") or p_dict.get("about") or prof.get("goal") or "")
    return {
        "twin_id": tid,
        "display_name": name,
        "role": prof.get("role") or str(p_dict.get("role") or ""),
        "about": about[:500],
        "timezone": str((twin_rec or {}).get("timezone") or "UTC"),
        "scopes": list(grant.get("scopes") or []),
    }


@app.post("/v1/open/twin/context")
async def open_twin_context(request: Request, body: OpenContextBody) -> dict[str, Any]:
    """Return a privacy-safe Twin Persona Bundle + topic-relevant 15D memory summary (never raw private emails)."""
    grant = await run_in_threadpool(_open_grant_or_401, request, "twin:context:read")
    tid = str(grant["twin_id"])
    owner_id = str(grant["owner_id"])
    twin_rec = await run_in_threadpool(_store.get_twin, tid)
    prof = await run_in_threadpool(_scout_store.get_profile, owner_id)
    p_dict = (twin_rec or {}).get("profile") or {}
    name = str(p_dict.get("display_name") or (twin_rec or {}).get("display_name") or "Loka Twin")
    role = prof.get("role") or str(p_dict.get("role") or "")
    about = str((twin_rec or {}).get("resident_context") or p_dict.get("about") or prof.get("goal") or "")

    # Retrieve topic-relevant 15D memory snippets (summary-level only)
    snippets: list[str] = []
    topic = body.topic.strip()
    try:
        if _memory is not None and topic and hasattr(_memory, "recall"):
            recalled = await run_in_threadpool(_memory.recall, tid, topic, limit=body.max_memories)
            for item in (recalled or [])[:body.max_memories]:
                txt = str(item.get("summary") or item.get("text") or item.get("content") or "").strip() if isinstance(item, dict) else str(item).strip()
                if txt:
                    snippets.append(txt[:280])
    except Exception:
        pass
    if not snippets:
        brief_text = await run_in_threadpool(_memory_brief_text, tid)
        for ln in (brief_text or "").splitlines():
            clean_ln = ln.strip().lstrip("-•* ")
            if len(clean_ln) >= 8:
                snippets.append(clean_ln[:280])
            if len(snippets) >= body.max_memories:
                break

    # Ontology roles/boundaries if published
    boundaries: list[str] = []
    try:
        onto = await run_in_threadpool(_store.latest_ontology, tid)
        if onto and isinstance(onto.get("rules"), list):
            for r in onto["rules"][:5]:
                if isinstance(r, dict) and r.get("text"):
                    boundaries.append(str(r["text"])[:160])
                elif isinstance(r, str):
                    boundaries.append(r[:160])
    except Exception:
        pass

    persona_lines = [f"Name: {name}"]
    if role:
        persona_lines.append(f"Role: {role}")
    if about:
        persona_lines.append(f"Background & current focus: {about[:500]}")
    if snippets:
        persona_lines.append("Relevant verified memory summaries:\n" + "\n".join(f"- {s}" for s in snippets))
    if boundaries:
        persona_lines.append("Decision boundaries:\n" + "\n".join(f"- {b}" for b in boundaries))

    return {
        "twin_id": tid,
        "display_name": name,
        "role": role,
        "about": about[:500],
        "topic": topic,
        "memory_snippets": snippets,
        "boundaries": boundaries,
        "persona_prompt": "\n\n".join(persona_lines),
        "privacy_mode": "summary_only_no_raw_email",
    }


@app.post("/v1/open/twin/events", status_code=201)
async def open_twin_events(request: Request, body: OpenEventBody) -> dict[str, Any]:
    """Ingest external app results (e.g. LokaWorld simulation report) back into the user's 15D Memory Sea."""
    grant = await run_in_threadpool(_open_grant_or_401, request, "twin:events:write")
    tid = str(grant["twin_id"])
    client_name = str(grant.get("client_name") or grant.get("client_id") or "External App")
    lines = [f"[{client_name} · {body.event_type}] {body.title}", body.summary[:2000]]
    if body.takeaways:
        lines.append("Key takeaways:\n" + "\n".join(f"- {t[:240]}" for t in body.takeaways[:8]))
    if body.source_url:
        lines.append(f"Reference: {body.source_url}")
    ingest_payload = "\n".join(lines)
    if _memory is not None:
        _remember_safely(_memory.ingest, tid, ingest_payload[:3500])
    return {"ok": True, "twin_id": tid, "ingested": True}


# ═══════════ Loka Twin v2 Workbench (1:1 Growth · Intent Card · Fit×Path×Timing · Bet Ledger) ═══════════

_twin_v2_store = twin_v2.TwinV2Store()


class TwinV2ProfileBody(BaseModel):
    twin_name: str | None = Field(default=None, max_length=60)
    role: str | None = Field(default=None, max_length=60)
    bias: str | None = Field(default=None, max_length=32)
    tone: str | None = Field(default=None, max_length=32)
    goal: str | None = Field(default=None, max_length=500)
    exclusions: str | None = Field(default=None, max_length=400)
    onboarded: bool | None = None
    manual_links: dict[str, str] | None = None


class TwinV2IntentBody(BaseModel):
    query: str = Field(default="", max_length=600)


class TwinV2FeedbackBody(BaseModel):
    candidate_id: str = Field(..., min_length=1, max_length=160)
    verdict: Literal["useful", "not_useful"]
    tags: list[str] = Field(default_factory=list)
    exclude: bool = False


class TwinV2LockBetBody(BaseModel):
    candidate_id: str = Field(..., min_length=1, max_length=160)
    candidate_name: str = Field(..., min_length=1, max_length=160)
    candidate_company: str = Field(default="", max_length=160)
    playbook_id: str = Field(..., min_length=1, max_length=80)
    playbook_title: str = Field(..., min_length=1, max_length=160)
    query: str = Field(default="", max_length=500)
    fpt: dict[str, Any] = Field(default_factory=dict)
    predictions: dict[str, Any] = Field(default_factory=dict)


class TwinV2SettleBetBody(BaseModel):
    outcome: Literal["met", "second_meeting", "closed", "declined", "no_reply"]
    reason: str = Field(default="", max_length=80)
    note: str = Field(default="", max_length=500)


@app.get("/v1/scout/v2/state")
async def twin_v2_state(request: Request) -> dict[str, Any]:
    owner = _scout_owner(request)
    tid, mem_text, mem_count = await run_in_threadpool(_scout_memory_snapshot, owner)
    prof = await run_in_threadpool(_twin_v2_store.get_profile, owner)
    bets = await run_in_threadpool(_twin_v2_store.list_bets, owner)

    connected_scopes: list[str] = []
    if tid:
        for sc in ("mail", "git", "notion", "calendar", "gdrive", "slack"):
            if connectors.held(tid, sc):
                connected_scopes.append("github" if sc == "git" else "drive" if sc == "gdrive" else sc)

    # Hydrate existing users from their real Twin / Scout profile & 15D Memory Sea so they NEVER lose data or re-onboard
    twin_rec = (await run_in_threadpool(_store.get_twin, tid)) if tid else None
    scout_prof = await run_in_threadpool(_scout_store.get_profile, owner)
    existing_name = str(
        ((twin_rec or {}).get("profile") or {}).get("display_name")
        or (twin_rec or {}).get("display_name")
        or ""
    ).strip()
    existing_goal = str(
        scout_prof.get("goal")
        or (twin_rec or {}).get("resident_context")
        or ((twin_rec or {}).get("profile") or {}).get("about")
        or ""
    ).strip()
    existing_role = str(scout_prof.get("role") or "").strip()
    if "手头悬着的事" in existing_goal or "干这行" in existing_goal:
        existing_goal = ""
    if "手头悬着的事" in (prof.get("goal") or "") or "干这行" in (prof.get("goal") or ""):
        prof = await run_in_threadpool(_twin_v2_store.save_profile, owner, {"goal": ""})

    hydrated_patch: dict[str, Any] = {}
    cur_v2_name = (prof.get("twin_name") or "").strip()
    if (not cur_v2_name or cur_v2_name == "Nora") and existing_name:
        hydrated_patch["twin_name"] = existing_name
    elif not cur_v2_name and (mem_count > 0 or bool(connected_scopes)):
        hydrated_patch["twin_name"] = "My Twin"
    if not (prof.get("goal") or "").strip() and existing_goal:
        hydrated_patch["goal"] = existing_goal
    if existing_role and prof.get("role") == "Founder":
        hydrated_patch["role"] = existing_role
    if not prof.get("onboarded") and (mem_count > 0 or bool(connected_scopes) or bool(existing_goal)):
        hydrated_patch["onboarded"] = True
    if hydrated_patch:
        prof = await run_in_threadpool(_twin_v2_store.save_profile, owner, hydrated_patch)

    fb_count = sum(
        int(v.get("good", 0)) + int(v.get("bad", 0))
        for v in (prof.get("feedback_prefs") or {}).values()
        if isinstance(v, dict)
    )
    similarity = twin_v2.compute_similarity(
        prof,
        connected_scopes=connected_scopes,
        memory_count=mem_count,
        bet_count=len(bets),
        feedback_count=fb_count,
    )
    mem_hint = scout_api._extract_project_hint(mem_text)
    intent_bundle = twin_v2.build_intent_card(prof, memory_hint=mem_hint)
    return {
        "twin_id": tid or "",
        "profile": prof,
        "similarity": similarity,
        "memory_count": mem_count,
        **intent_bundle,
        "bets": bets,
    }


@app.post("/v1/scout/v2/profile")
async def twin_v2_update_profile(request: Request, body: TwinV2ProfileBody) -> dict[str, Any]:
    owner = _scout_owner(request)
    patch = body.model_dump(exclude_none=True)
    prof = await run_in_threadpool(_twin_v2_store.save_profile, owner, patch)
    # Sync role & goal to Scout profile + Twin record + 15D Memory Sea
    if body.role is not None or body.goal is not None:
        await run_in_threadpool(_scout_store.save_profile, owner, role=body.role, goal=body.goal)
    tid = await run_in_threadpool(_ensure_scout_twin, owner)
    if tid and (body.twin_name or body.goal):
        cur_twin = await run_in_threadpool(_store.get_twin, tid)
        p_obj = dict((cur_twin or {}).get("profile") or {})
        if body.twin_name:
            p_obj["display_name"] = body.twin_name.strip()
        if body.goal:
            p_obj["about"] = body.goal.strip()
        await run_in_threadpool(_store.update_profile, tid, p_obj, body.goal or (cur_twin or {}).get("resident_context") or "")
        if body.goal and _memory is not None:
            _remember_safely(
                _memory.ingest,
                tid,
                f"Twin owner ({prof.get('twin_name')}, {prof.get('role')}) goal: {body.goal.strip()}",
            )
    # Actually fetch and ingest saved public links into 15D Memory Sea (not a fake UI field!)
    if body.manual_links and tid and _memory is not None:
        def _ingest_public_links(twin_id_inner: str, links_map: dict[str, str]) -> None:
            import httpx
            for label, raw_url in links_map.items():
                url = (raw_url or "").strip()
                if not url or not url.startswith(("http://", "https://")):
                    continue
                try:
                    with httpx.Client(timeout=8.0, follow_redirects=True, headers={"User-Agent": "LokaTwinBot/1.0"}) as cli:
                        resp = cli.get(url)
                        if resp.status_code < 400 and resp.text:
                            title_m = re.search(r"<title[^>]*>(.*?)</title>", resp.text, re.I | re.S)
                            title = re.sub(r"\s+", " ", title_m.group(1)).strip()[:140] if title_m else label
                            body_txt = re.sub(r"<script[\s\S]*?</script>|<style[\s\S]*?</style>|<[^>]+>", " ", resp.text)
                            body_txt = re.sub(r"\s+", " ", body_txt).strip()[:1200]
                            snippet = f"[Public Link · {label}] {title} ({url})\n{body_txt}"
                            _remember_safely(_memory.ingest, twin_id_inner, snippet)
                            continue
                except Exception:
                    pass
                # Even if site blocks bots (e.g. LinkedIn), still record the verified URL in 15D memory
                _remember_safely(_memory.ingest, twin_id_inner, f"[Public Profile · {label}] Owner verified public link: {url}")

        threading.Thread(target=_ingest_public_links, args=(tid, dict(body.manual_links)), daemon=True).start()
    return await twin_v2_state(request)


@app.post("/v1/scout/v2/intent")
async def twin_v2_intent(request: Request, body: TwinV2IntentBody) -> dict[str, Any]:
    owner = _scout_owner(request)
    _, mem_text, _ = await run_in_threadpool(_scout_memory_snapshot, owner)
    prof = await run_in_threadpool(_twin_v2_store.get_profile, owner)
    mem_hint = scout_api._extract_project_hint(mem_text)
    return twin_v2.build_intent_card(prof, query=body.query, memory_hint=mem_hint)


@app.post("/v1/scout/v2/feedback")
async def twin_v2_feedback(request: Request, body: TwinV2FeedbackBody) -> dict[str, Any]:
    owner = _scout_owner(request)
    prof = await run_in_threadpool(
        _twin_v2_store.record_feedback,
        owner,
        candidate_id=body.candidate_id,
        verdict=body.verdict,
        tags=body.tags,
        exclude=body.exclude,
    )
    return {"ok": True, "profile": prof}


@app.post("/v1/scout/v2/bets", status_code=201)
async def twin_v2_lock_bet(request: Request, body: TwinV2LockBetBody) -> dict[str, Any]:
    owner = _scout_owner(request)
    bet = await run_in_threadpool(
        _twin_v2_store.lock_bet,
        owner,
        candidate_id=body.candidate_id,
        candidate_name=body.candidate_name,
        candidate_company=body.candidate_company,
        playbook_id=body.playbook_id,
        playbook_title=body.playbook_title,
        query=body.query,
        fpt=body.fpt,
        predictions=body.predictions,
    )
    return {"bet": bet}


@app.post("/v1/scout/v2/bets/{bet_id}/settle")
async def twin_v2_settle_bet(request: Request, bet_id: str, body: TwinV2SettleBetBody) -> dict[str, Any]:
    owner = _scout_owner(request)
    bet = await run_in_threadpool(
        _twin_v2_store.settle_bet,
        owner,
        bet_id,
        outcome=body.outcome,
        reason=body.reason,
        note=body.note,
    )
    if bet is None:
        raise HTTPException(404, "bet not found")
    # Write settled real-world outcome back into 15D Memory Sea for future ranking calibration
    tid = await run_in_threadpool(_ensure_scout_twin, owner)
    if tid and _memory is not None:
        _remember_safely(
            _memory.ingest,
            tid,
            f"Outreach bet settled for {bet['candidate_name']} ({bet['candidate_company']}): outcome={body.outcome}, reason={body.reason or 'n/a'}. {body.note}",
        )
    return {"bet": bet}
