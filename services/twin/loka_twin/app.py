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

import os
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import composer, identity, judge as judging, settler, speaker
from .store import Store, build_store

VERSION = "0.1.0"

#: How long a new twin watches before it is allowed to speak. Presented to the user as a trait
#: rather than a limitation — "let me watch for a fortnight first" — and it is also when the
#: first calibration samples accrue, so the twin's first spoken guess is not also its first
#: guess of any kind.
COLD_START_DAYS = 14

app = FastAPI(
    title="Loka Twin Backend",
    version=VERSION,
    description="A twin that guesses, seals the guess, and settles it on the day.",
)

_store: Store = build_store()
_backend = judging.build_backend()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _day_start(moment: datetime) -> datetime:
    return moment.replace(hour=0, minute=0, second=0, microsecond=0)


def _twin_or_404(twin_id: str) -> dict[str, Any]:
    twin = _store.get_twin(twin_id)
    if twin is None:
        raise HTTPException(404, f"no twin {twin_id}")
    return twin


def _public_question(question: dict[str, Any]) -> dict[str, Any]:
    """A composed question as the API shows it: ``from_`` is published as ``from``."""
    out = {k: v for k, v in question.items() if k != "from_"}
    out["from"] = question.get("from_")
    return out


# ═════════════════════════════════════ the default guess ═════════════════════════════════

#: What a brand-new twin assumes about an ML researcher until it has watched for a fortnight.
#: Shipped as a guess, not as a template the user picks: the user's first contact with their
#: own ontology is a sentence saying "I think you are like this — am I right?", and a guess is
#: the only thing that sentence can be made of.
DEFAULT_ONTOLOGY: dict[str, Any] = {
    "roles": [
        {"id": "explorer",  "label": "想试新东西的",   "stance": "还有希望",
         "loud_when": "刚读完一篇好论文"},
        {"id": "executor",  "label": "想跑完手上的",   "stance": "不想承认白费",
         "loud_when": "已经投进去之后"},
        {"id": "skeptic",   "label": "觉得这事不行的", "stance": "早该停了",
         "loud_when": "投得越多声音越小"},
        {"id": "publisher", "label": "要凑出论文的",   "stance": "得有东西能写",
         "loud_when": "临近 deadline"},
    ],
    "rules": [
        {"id": "r1", "text": "投入超过两周，怀疑者的声音必须被放大",
         "check": {"question": "这件事投入超过两周了吗？"}, "then": "raise_role:skeptic"},
        {"id": "r2", "text": "临近 deadline 时，把关者说了算",
         "check": {"question": "距离 deadline 不到七天了吗？"}, "then": "raise_role:publisher"},
    ],
    "permissions": {
        "can_read": ["~/work/**", "git", "calendar"],
        "cannot_do": ["替我回消息", "对外接单", "动钱"],
        "must_ask": ["读 ~/work 之外的目录"],
    },
    "default_domain": "判断一件事会不会白做",
}


# ════════════════════════════════════════ schemas ════════════════════════════════════════


class CreateTwin(BaseModel):
    display_name: str = Field(..., description="用户给分身起的名字")
    #: Deterministic identity for demos and fixtures. Omitted in production, where a key is
    #: generated and never returned.
    seed: str | None = None
    daily_speak_cap: int = 3
    cold_start_days: int = COLD_START_DAYS


class PutOntology(BaseModel):
    roles: list[dict[str, Any]]
    rules: list[dict[str, Any]] = []
    permissions: dict[str, Any] = {}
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
        # The one number grade.py asks for. Non-zero means commitments have come due with
        # nothing said about them, which is the failure this whole ledger exists to prevent.
        "overdue_unsettled": _store.overdue_unsettled(now),
    }


# ═════════════════════════════════════════ twins ═════════════════════════════════════════


@app.post("/v1/twins", status_code=201)
def create_twin(body: CreateTwin) -> dict[str, Any]:
    """Create a twin, its keys and its first guessed ontology.

    One secp256k1 key yields both the nostr public key it will sign its record with and the
    address it can be paid to. The private key is derived, used and dropped: v1 runs in managed
    custody and no endpoint returns it, which is why ``key_custody`` is recorded rather than
    assumed.
    """
    twin_id = f"twin_{uuid.uuid4().hex[:8]}"
    privkey = identity.new_private_key(body.seed.encode() if body.seed else None)
    ident = identity.derive(privkey)

    _store.create_twin(
        {
            "twin_id": twin_id,
            "display_name": body.display_name,
            **ident.as_dict(),
            "chain_id": None,
            "key_custody": "managed",
            "wallet_state": "created",
            "cold_start_until": _now() + timedelta(days=body.cold_start_days),
            "daily_speak_cap": body.daily_speak_cap,
            "created_at": _now(),
        }
    )
    version = _store.put_ontology(
        {
            "twin_id": twin_id,
            "state": "published",
            "roles": DEFAULT_ONTOLOGY["roles"],
            "rules": DEFAULT_ONTOLOGY["rules"],
            "permissions": DEFAULT_ONTOLOGY["permissions"],
            "source": "guessed",
        }
    )
    return {
        "twin_id": twin_id,
        "display_name": body.display_name,
        "identity": {**ident.as_dict(), "chain_id": None, "key_custody": "managed",
                     "wallet_state": "created"},
        "ontology_version": version,
        "cold_start_days": body.cold_start_days,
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
        "cold_start": {
            "active": now < twin["cold_start_until"],
            "until": twin["cold_start_until"],
            "days_left": max(0, (twin["cold_start_until"] - now).days),
            "behavior": "记录但不说出口",
        },
        "daily_speak_cap": twin["daily_speak_cap"],
    }


@app.get("/v1/twins")
def list_twins() -> dict[str, Any]:
    return {"twins": [{"twin_id": t["twin_id"], "display_name": t["display_name"]}
                      for t in _store.list_twins()]}


# ═══════════════════════════════════════ authorisation ═══════════════════════════════════


@app.post("/v1/twins/{twin_id}/grants")
def set_grant(twin_id: str, body: Grant) -> dict[str, Any]:
    """Grant or revoke one scope.

    Separate from logging in and separate from signing, because the whitepaper is explicit that
    these are three acts and that registering opens neither of the other two. One scope per
    call, so that a UI cannot accidentally present "allow everything" as a single tap.
    """
    _twin_or_404(twin_id)
    _store.set_grant(twin_id, body.scope, body.granted)
    return {"twin_id": twin_id, "grants": _store.list_grants(twin_id)}


@app.get("/v1/twins/{twin_id}/grants")
def list_grants(twin_id: str) -> dict[str, Any]:
    _twin_or_404(twin_id)
    return {"twin_id": twin_id, "grants": _store.list_grants(twin_id)}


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
    }


@app.put("/v1/twins/{twin_id}/ontology")
def put_ontology(twin_id: str, body: PutOntology) -> dict[str, Any]:
    """Write a new version. Never an update: a sealed judgment cites the version it was
    composed from, and that citation has to keep resolving to what was actually asked."""
    _twin_or_404(twin_id)
    permissions = body.permissions or DEFAULT_ONTOLOGY["permissions"]
    version = _store.put_ontology(
        {
            "twin_id": twin_id,
            "state": "published",
            "roles": body.roles,
            "rules": body.rules,
            "permissions": permissions,
            "source": body.source,
        }
    )
    return {"twin_id": twin_id, "version": version, "source": body.source}


# ═════════════════════════════════ the pipeline ══════════════════════════════════════════


@app.post("/v1/contexts", status_code=201)
def post_context(body: PostContext) -> dict[str, Any]:
    """Observe → compose → judge → calibrate → decide → seal. The whole product, once.

    Returns the judgment either way. A held-back judgment is not a non-event: it is sealed,
    dated, and will be settled like any other, and the count of them is what the user sees at
    the bottom of their day.
    """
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
        "default_domain": DEFAULT_ONTOLOGY["default_domain"],
    }

    questions = composer.compose(ontology, body.features)
    judged = _backend.judge(body.state_text, questions)
    results = judged["results"]

    # Options the model invented for itself are counted, so that one it keeps choosing can
    # later become a role the ontology names.
    for question in questions:
        if question.get("source") == "model":
            chosen = (results.get(question["id"]) or {}).get("selected")
            if chosen and chosen != composer.ABSTAIN:
                _store.bump_emergent(body.twin_id, str(chosen))

    domain = composer.domain_of(questions, ontology)
    conclusion, confidence_raw, triggered_rule = composer.conclusion_from(
        questions, results, ontology
    )

    calibration = _store.get_calibration(body.twin_id, domain)
    curve = (calibration or {}).get("curve") or []
    calibrated = bool(curve)
    confidence = judging.apply_calibration(curve, confidence_raw) if calibrated else confidence_raw

    worth = speaker.worth_score(results)
    tone, reason = speaker.decide_tone(
        confidence,
        in_cold_start=now < twin["cold_start_until"],
        spoken_today=_store.count_spoken_since(body.twin_id, _day_start(now)),
        daily_cap=twin["daily_speak_cap"],
        calibrated=calibrated,
        worth_speaking=worth,
    )

    due_at = speaker.horizon(results)
    rule_text = None
    if triggered_rule:
        rule_text = next(
            (r.get("text") for r in onto_row["rules"] if r["id"] == triggered_rule), None
        )
    basis = body.features.get("basis")

    text = (
        speaker.utterance(
            tone=tone, conclusion=conclusion, confidence=confidence, rule_text=rule_text,
            basis=basis, due_at=due_at, calibrated=calibrated,
        )
        if tone != "silent"
        else None
    )

    judgment_id = f"j_{uuid.uuid4().hex[:10]}"
    sealed_payload = {
        "judgment_id": judgment_id,
        "twin_id": body.twin_id,
        "conclusion": conclusion,
        "confidence": round(confidence, 4),
        "due_at": due_at.isoformat(),
        "verify_by": "30 天内是否被用于论文、下一步实验或汇报",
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
            "utterance_text": text,
            "seal_hash": seal_hash,
            "seal_salt": seal_salt,
            "due_at": due_at,
            "verify_by": sealed_payload["verify_by"],
            "created_at": now,
        }
    )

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
        "seal_hash": seal_hash,
        "due_at": due_at,
        "ontology_version": onto_row["version"],
        "judge_backend": judged["backend"],
        "questions": [_public_question(q) for q in questions],
    }


# ════════════════════════════════════ reading the record ═════════════════════════════════


@app.get("/v1/twins/{twin_id}/today")
def today(twin_id: str) -> dict[str, Any]:
    """The main screen: what it said, and how much it held back.

    The held-back count is not a debug statistic. A twin that said one thing looks like a
    notification; a twin that thought forty-eight times and said one looks like someone with
    judgment, and the difference between those two products is this number being visible.
    """
    _twin_or_404(twin_id)
    now = _now()
    since = _day_start(now)
    spoken = _store.list_judgments(twin_id, since=since, spoke=True)
    held = _store.list_judgments(twin_id, since=since, spoke=False)
    return {
        "twin_id": twin_id,
        "date": since.date().isoformat(),
        "said": [
            {
                "judgment_id": j["judgment_id"],
                "at": j["created_at"],
                "tone": j["tone"],
                "text": j["utterance_text"],
                "confidence": j["confidence"],
                "confidence_state": j["confidence_state"],
                "due_at": j["due_at"],
                "seal_hash": j["seal_hash"],
            }
            for j in spoken
        ],
        "thought_but_held": len(held),
        "open_asks": _store.open_asks(twin_id),
        "pending_roles": settler.promotions(_store, twin_id),
    }


@app.get("/v1/twins/{twin_id}/thoughts")
def thoughts(twin_id: str, days: int = 1) -> dict[str, Any]:
    """The ones it held back, with why. This is what the "今天还想了 47 次" row opens into."""
    _twin_or_404(twin_id)
    since = _day_start(_now()) - timedelta(days=max(0, days - 1))
    held = _store.list_judgments(twin_id, since=since, spoke=False)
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


def _held_reason(judgment: dict[str, Any]) -> str:
    if judgment["confidence"] < speaker.SPEAK_AS_QUESTION:
        return f"把握只有 {judgment['confidence']:.0%}，不够说出口"
    return "值不值得打断你，我拿不准"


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
    for stat in _store.domain_stats(twin_id):
        calibration = _store.get_calibration(twin_id, stat["domain"]) or {}
        settled = int(stat["settled"])
        domains.append(
            {
                "domain": stat["domain"],
                "judged": int(stat["judged"]),
                "settled": settled,
                "correct": int(stat["correct"]),
                "hit_rate": round(int(stat["correct"]) / settled, 4) if settled else None,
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


@app.get("/v1/twins/{twin_id}/asks")
def asks(twin_id: str) -> dict[str, Any]:
    _twin_or_404(twin_id)
    return {"twin_id": twin_id, "asks": _store.open_asks(twin_id)}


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
    if row.get("judgment_id") and _store.get_settlement(row["judgment_id"]) is None:
        if body.answer == "你猜对了":
            settlement = settler.settle_from_evidence(
                _store, row["judgment_id"], correct=True, evidence="本人确认", settled_by="user"
            )
        elif body.answer == "你猜错了":
            settlement = settler.settle_from_evidence(
                _store, row["judgment_id"], correct=False, evidence="本人确认", settled_by="user"
            )
    return {"ask": row, "settlement": settlement}


@app.post("/v1/twins/{twin_id}/roles/resolve")
def resolve_role(twin_id: str, body: ResolveRole) -> dict[str, Any]:
    """Accept or decline a role the twin noticed it kept needing.

    Accepting writes a new ontology version, so the next question composed for this person has
    one more option in it. This is the only path by which an ontology grows, and the user
    experienced it as agreeing with a sentence.
    """
    _twin_or_404(twin_id)
    if body.role_id is None:
        _store.resolve_emergent(twin_id, body.option_text, None)
        return {"twin_id": twin_id, "declined": body.option_text}

    row = _store.get_ontology(twin_id)
    if row is None:
        raise HTTPException(409, "twin has no published ontology")
    roles = [*row["roles"], {"id": body.role_id, "label": body.option_text,
                             "stance": body.option_text, "loud_when": "", "user_edited": True}]
    version = _store.put_ontology(
        {
            "twin_id": twin_id, "state": "published", "roles": roles, "rules": row["rules"],
            "permissions": row["permissions"], "source": "user_edited",
        }
    )
    _store.resolve_emergent(twin_id, body.option_text, body.role_id)
    return {"twin_id": twin_id, "ontology_version": version, "added_role": body.role_id}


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
        "note": "v1 不广播：等到战绩需要被不信任我们的人核验时才发",
    }
