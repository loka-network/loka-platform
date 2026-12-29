"""Intent Card Axiom Interventions, 5-Person Calibration Trial, Playbooks & Immutable Bet Ledger.

Implements:
- ``POST /api/v1/intent/interventions``: 7-category axiom-style one-at-a-time strategic moves
  with anti-echo-chamber far-direction enforcement (>= 1 per 5).
- ``POST /api/v1/intent/calibration`` & ``GET /api/v1/intent/calibration``: 5-person calibration
  trial with honest ``understand_score = clamp((agreed_rate - 0.5) / 0.5, 0, 1)`` and pass gate.
- ``POST /api/v1/ledger/playbooks``: Three Gates + Multiplicative ``Fit x Path x Timing`` (0..27)
  + 4 concrete Playbook Cards grounded in real ``bet_ledger`` outcomes.
- ``POST /api/v1/ledger/bets``, ``GET /api/v1/ledger/bets``, and
  ``POST /api/v1/ledger/bets/{bet_id}/outcome``: Immutable forecast lock + real Brier calibration.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from fastapi import APIRouter, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field, model_validator

from .storage import ExtensionStore, utc_now_iso

router = APIRouter(tags=["intent-ledger"])

InterventionCategory = Literal[
    "change_person",
    "change_order",
    "change_terms",
    "change_story",
    "change_goal",
    "change_timing",
    "give_first",
]

ALL_INTERVENTION_CATEGORIES: tuple[InterventionCategory, ...] = (
    "change_person",
    "change_order",
    "change_terms",
    "change_story",
    "change_goal",
    "change_timing",
    "give_first",
)

CalibrationVerdict = Literal["accepted", "rejected"]
TrustLevel = Literal["say", "lend", "give"]
ClockType = Literal["fast", "slow"]
OutcomeStage = Literal[
    "met",
    "second_meeting",
    "written_intent",
    "wired",
    "no_response",
    "declined",
]
OutcomeReason = Literal["price", "trust", "timing", "other"]
ActorType = Literal["human", "their_ai"]

POSITIVE_OUTCOME_STAGES: frozenset[str] = frozenset(
    {"met", "second_meeting", "written_intent", "wired"}
)
UNCERTAIN_BASIS_THRESHOLD = 3
UNCERTAIN_LABEL = "Too uncertain — your call"

_TRUST_RANK: dict[str, int] = {
    "say": 1,
    "lend": 2,
    "give": 3,
}

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "into",
        "your",
        "their",
        "about",
        "want",
        "need",
        "looking",
        "find",
        "seeking",
        "build",
        "help",
    }
)


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------


class InterventionsRequest(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    intent_id: str = ""
    intent_title: str = ""
    intent: str = ""
    goal: str = ""
    target_persona: str = ""
    who_i_am: str = ""
    what_i_offer: str = ""
    terms: str = ""
    timeline: str = ""
    constraints: list[str] = Field(default_factory=list)
    seen_ids: list[str] = Field(default_factory=list)
    rejected_categories: list[str] = Field(default_factory=list)
    limit: int = Field(default=7, ge=1, le=14)

    @model_validator(mode="after")
    def _normalize_intent(self) -> InterventionsRequest:
        if not self.intent_title.strip():
            self.intent_title = (
                self.intent.strip() or self.goal.strip() or "High-conviction partner outreach"
            )
        return self


class CalibrationVerdictItem(BaseModel):
    candidate_key: str = Field(..., min_length=1)
    candidate_name: str = ""
    verdict: CalibrationVerdict
    reason: str = ""


class CalibrationRequest(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    intent_id: str = Field(default="default", min_length=1)
    verdicts: list[CalibrationVerdictItem] = Field(..., min_length=1, max_length=5)


class PlaybooksRequest(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    intent_id: str = ""
    intent_title: str = Field(..., min_length=1)
    candidate_key: str = ""
    candidate_name: str = Field(..., min_length=1)
    candidate_org: str = ""
    candidate_role: str = ""
    candidate_bio: str = ""
    expected_deal_value_usd: int = Field(default=50000, ge=0)
    expected_value_usd: int | None = Field(default=None, ge=0)
    hard_constraints: list[str] = Field(default_factory=list)
    violated_constraints: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    already_contacted: bool = False
    mutual_connections: list[str] = Field(default_factory=list)
    fit_signals: list[str] = Field(default_factory=list)
    timing_signals: list[str] = Field(default_factory=list)
    boundary_rules: list[str] = Field(default_factory=list)
    max_trust_level: TrustLevel = "give"
    fit_score: int | None = Field(default=None, ge=0, le=3)
    path_score: int | None = Field(default=None, ge=0, le=3)
    timing_score: int | None = Field(default=None, ge=0, le=3)
    fit_evidence: str | None = None
    path_evidence: str | None = None
    timing_evidence: str | None = None

    @model_validator(mode="after")
    def _sync_value_alias(self) -> PlaybooksRequest:
        if self.expected_value_usd is not None:
            self.expected_deal_value_usd = self.expected_value_usd
        return self


class LockBetRequest(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    intent_id: str = ""
    intent_title: str = Field(..., min_length=1)
    candidate_key: str = Field(..., min_length=1)
    candidate_name: str = Field(..., min_length=1)
    candidate_org: str = ""
    playbook_id: str = Field(..., min_length=1)
    playbook_title: str = Field(..., min_length=1)
    locked_prob_pct: int = Field(..., ge=0, le=100)
    locked_prob_low: int | None = Field(default=None, ge=0, le=100)
    locked_prob_high: int | None = Field(default=None, ge=0, le=100)
    outcomes_basis_count: int | None = Field(default=None, ge=0)
    uncertain_label: str | None = None
    expected_value_usd: int = Field(default=0, ge=0)
    check_in_date: str = ""
    facts_snapshot: dict[str, Any] = Field(default_factory=dict)
    clock_type: ClockType = "fast"


class SettleBetOutcomeRequest(BaseModel):
    outcome_stage: OutcomeStage
    outcome_reason: OutcomeReason = "other"
    actor_type: ActorType = "human"
    auditor_name: str = ""
    note: str = ""
    outcome_note: str = ""

    @model_validator(mode="after")
    def _sync_note(self) -> SettleBetOutcomeRequest:
        if not self.note.strip() and self.outcome_note.strip():
            self.note = self.outcome_note.strip()
        return self


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_store(request: Request) -> ExtensionStore:
    store: ExtensionStore = request.app.state.ext_store
    return store


def _resolve_account_id(
    store: ExtensionStore,
    *,
    account_id: str | None,
    user_id: str | None,
    authorization: str | None,
) -> str:
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
        if token:
            token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
            session = store.get_session(token_hash)
            if session is not None:
                return str(session["account_id"])
    for candidate in (account_id, user_id):
        if candidate and candidate.strip():
            return candidate.strip()
    return "me"


def _tokenize(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", text.lower())
        if tok not in _STOPWORDS
    }


def _compute_ledger_metrics(bets: list[dict[str, Any]]) -> dict[str, Any]:
    total_bets = len(bets)
    settled_bets = [b for b in bets if str(b.get("outcome_stage") or "").strip()]
    settled_count = len(settled_bets)
    met_count = sum(
        1 for b in settled_bets if str(b["outcome_stage"]) in POSITIVE_OUTCOME_STAGES
    )
    fast_clock_count = sum(1 for b in bets if str(b.get("clock_type")) == "fast")
    slow_clock_count = sum(1 for b in bets if str(b.get("clock_type")) == "slow")

    avg_locked_prob: float | None = (
        round(sum(int(b["locked_prob_pct"]) for b in bets) / (100.0 * total_bets), 4)
        if total_bets > 0
        else None
    )
    actual_hit_rate: float | None = (
        round(met_count / settled_count, 4) if settled_count > 0 else None
    )

    brier_terms: list[float] = []
    for bet in settled_bets:
        p = int(bet["locked_prob_pct"]) / 100.0
        y = 1.0 if str(bet["outcome_stage"]) in POSITIVE_OUTCOME_STAGES else 0.0
        brier_terms.append((p - y) ** 2)
    brier_score: float | None = (
        round(sum(brier_terms) / len(brier_terms), 4) if brier_terms else None
    )

    return {
        "total_bets": total_bets,
        "settled_count": settled_count,
        "met_count": met_count,
        "avg_locked_prob": avg_locked_prob,
        "actual_hit_rate": actual_hit_rate,
        "brier_score": brier_score,
        "fast_clock_count": fast_clock_count,
        "slow_clock_count": slow_clock_count,
    }


def _build_interventions_catalog(
    payload: InterventionsRequest,
    *,
    rejection_notes: list[str],
    settled_count: int,
) -> list[dict[str, Any]]:
    intent = payload.intent_title.strip()
    persona = payload.target_persona.strip() or "top-decile decision makers"
    offer = payload.what_i_offer.strip() or "a concrete pilot with measurable ROI"
    terms = payload.terms.strip() or "standard upfront commitment"
    timeline = payload.timeline.strip() or "the next 30 days"
    rejection_hint = (
        f"Recent calibration rejections cited: {'; '.join(rejection_notes[:2])}."
        if rejection_notes
        else f"Intent card currently targets '{persona}' on '{intent}'."
    )
    ledger_hint = (
        f"Grounded in {settled_count} settled ledger outcomes."
        if settled_count > 0
        else "Cold-start prior (0 settled ledger bets yet — treat as testable hypothesis)."
    )

    return [
        {
            "id": "itv_change_person_1",
            "category": "change_person",
            "title": "Shift from title-holder to active champion",
            "where_to_move": (
                f"Move one rung laterally from '{persona}' to the operator or partner "
                f"who already owns the pain behind '{intent}' and pulls the decision maker in."
            ),
            "what_changes": (
                "Replaces cold gatekeeper screening with internal advocacy and shortens "
                "time-to-first-substantive-reply."
            ),
            "cost": (
                "Adds one extra handoff step before reaching final budget or investment authority."
            ),
            "wrong_if": (
                "Only the top principal can evaluate the opportunity and delegates zero "
                "scoping authority to operators."
            ),
            "target_field": "target_persona",
            "suggested_patch": {
                "field": "target_persona",
                "mode": "replace",
                "value": f"Hands-on operator/partner champion adjacent to {persona}",
            },
            "evidence_basis": f"{rejection_hint} {ledger_hint}",
            "is_far_direction": True,
        },
        {
            "id": "itv_change_order_1",
            "category": "change_order",
            "title": "Sequence social proof before flagship targets",
            "where_to_move": (
                f"Engage 2 faster-moving tier-2 allies on '{intent}' first so their verbal "
                f"signal precedes outreach to your flagship '{persona}'."
            ),
            "what_changes": (
                "Converts an unanchored cold ask into a warm momentum story backed by "
                "peer conviction."
            ),
            "cost": (
                "Delays flagship outreach by 7–10 days while initial reference allies engage."
            ),
            "wrong_if": (
                "Your top target is already in an expiring decision window and any delay "
                "forfeits the slot."
            ),
            "target_field": "sequence_order",
            "suggested_patch": {
                "field": "sequence_order",
                "mode": "replace",
                "value": "Wave 1: 2 fast-response peer allies -> Wave 2: flagship decision makers",
            },
            "evidence_basis": (
                f"Sequencing reduces cold-start friction for '{intent}'. {ledger_hint}"
            ),
            "is_far_direction": False,
        },
        {
            "id": "itv_change_terms_1",
            "category": "change_terms",
            "title": "De-risk the first commitment into a reversible step",
            "where_to_move": (
                f"Replace '{terms}' with a time-boxed, reversible 14-day working trial "
                "or mutual evaluation memo before negotiating final terms."
            ),
            "what_changes": (
                "Lowers counterparty trust threshold from 'give' to 'say', eliminating "
                "premature valuation or scope friction."
            ),
            "cost": (
                "Requires absorbing 2–4 hours of upfront scoping work without an upfront lock-in."
            ),
            "wrong_if": (
                "The counterparty requires binding terms upfront to clear internal compliance "
                "or procurement."
            ),
            "target_field": "terms",
            "suggested_patch": {
                "field": "terms",
                "mode": "replace",
                "value": "14-day reversible co-evaluation with clear exit criteria before terms",
            },
            "evidence_basis": (
                f"Current terms framing ('{terms}') raises perceived downside on cold contact."
            ),
            "is_far_direction": False,
        },
        {
            "id": "itv_change_story_1",
            "category": "change_story",
            "title": "Reframe pitch around counterparty's bottleneck",
            "where_to_move": (
                f"Rewrite '{offer}' around the single measurable bottleneck '{persona}' "
                "is trying to solve this quarter instead of listing product capabilities."
            ),
            "what_changes": (
                "Shifts the opening frame from vendor/pitcher to peer problem-solver, "
                "lifting reply relevance."
            ),
            "cost": (
                "Narrows message appeal to one sharp thesis and drops secondary features "
                "from the hook."
            ),
            "wrong_if": (
                "The counterparty already knows your category well and only wants "
                "benchmark specs and pricing."
            ),
            "target_field": "what_i_offer",
            "suggested_patch": {
                "field": "what_i_offer",
                "mode": "replace",
                "value": (
                    f"Targeted benchmark + 15-min working teardown solving {persona}'s "
                    f"core bottleneck on {intent}"
                ),
            },
            "evidence_basis": (
                f"Problem-anchored framing outperforms capability pitches. {rejection_hint}"
            ),
            "is_far_direction": False,
        },
        {
            "id": "itv_change_goal_1",
            "category": "change_goal",
            "title": "Invert the goal from direct close to co-authored artifact",
            "where_to_move": (
                f"Reframe '{intent}' from closing a transaction immediately to co-producing "
                "a shared market note, benchmark, or reference customer case."
            ),
            "what_changes": (
                "Removes adversarial buyer/seller posture and opens doors to skeptical "
                "leaders who ignore direct asks."
            ),
            "cost": (
                "Pushes direct revenue or capital conversion out by one cycle in exchange "
                "for high-trust relationship equity."
            ),
            "wrong_if": (
                "You face a hard cash or deadline cliff within weeks and cannot afford "
                "a two-step relationship arc."
            ),
            "target_field": "intent_title",
            "suggested_patch": {
                "field": "intent_title",
                "mode": "replace",
                "value": f"Co-author benchmark / mutual evaluation leading into {intent}",
            },
            "evidence_basis": (
                f"Anti-echo-chamber contrarian pivot on '{intent}' to unlock stalled paths."
            ),
            "is_far_direction": True,
        },
        {
            "id": "itv_change_timing_1",
            "category": "change_timing",
            "title": "Anchor outreach to an observable trigger event",
            "where_to_move": (
                f"Pause broad outreach within '{timeline}' and fire only within 72 hours "
                "of a concrete trigger (launch, funding, hiring surge, or public thread)."
            ),
            "what_changes": (
                "Lifts Timing score from 1 to 3 so the multiplicative Fit x Path x Timing "
                "product triples without changing the target list."
            ),
            "cost": (
                "Reduces weekly outreach volume while waiting for real trigger signals."
            ),
            "wrong_if": (
                "Your target cohort rarely publishes public signals and operates on "
                "private quarterly planning calendars."
            ),
            "target_field": "timeline",
            "suggested_patch": {
                "field": "timeline",
                "mode": "replace",
                "value": f"Trigger-gated within {timeline} (send within 72h of live signal)",
            },
            "evidence_basis": (
                "Multiplicative scoring penalizes Timing=0/1 heavily; trigger gating restores "
                "conversion efficiency."
            ),
            "is_far_direction": False,
        },
        {
            "id": "itv_give_first_1",
            "category": "give_first",
            "title": "Lead with a bespoke zero-ask diagnostic artifact",
            "where_to_move": (
                f"Send '{persona}' a 1-page teardown, warm customer intro, or verified data "
                f"cut relevant to '{intent}' before asking for calendar time."
            ),
            "what_changes": (
                "Demonstrates competence and goodwill immediately, turning an unverified "
                "claim into observable proof."
            ),
            "cost": (
                "Takes 45–90 minutes of bespoke preparation per high-value candidate with "
                "no guarantee of reciprocation."
            ),
            "wrong_if": (
                "The target volume is high (>50 candidates) where bespoke prep cannot "
                "scale within your available hours."
            ),
            "target_field": "first_touch_asset",
            "suggested_patch": {
                "field": "first_touch_asset",
                "mode": "replace",
                "value": f"1-page bespoke diagnostic teardown tailored to {persona}",
            },
            "evidence_basis": (
                f"Upfront proof converts skeptical experts faster than asks. {ledger_hint}"
            ),
            "is_far_direction": False,
        },
    ]


def _enforce_far_direction_rule(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Guarantee at least 1 of every 5 items has ``is_far_direction = True``."""
    if not items:
        return items

    n = len(items)
    # Check every contiguous window of 5 (or entire list if shorter than 5)
    window = min(5, n)
    for start in range(0, n - window + 1):
        chunk = items[start : start + window]
        if not any(bool(it.get("is_far_direction")) for it in chunk):
            # Mark the final item in the window as far-direction
            chunk[-1]["is_far_direction"] = True
    return items


# ---------------------------------------------------------------------------
# 1. Intent Card Axiom Interventions & 5-Person Calibration Trial
# ---------------------------------------------------------------------------


@router.post("/api/v1/intent/interventions")
def generate_intent_interventions(
    payload: InterventionsRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Generate 7 axiom-style one-at-a-time strategic interventions with anti-echo-chamber rule."""
    store = _get_store(request)
    resolved_account = _resolve_account_id(
        store,
        account_id=payload.account_id,
        user_id=payload.user_id,
        authorization=authorization,
    )

    calibrations = store.list_intent_calibrations(
        account_id=resolved_account,
        intent_id=payload.intent_id or None,
        limit=20,
    )
    rejection_notes = [
        str(c["reason"]).strip()
        for c in calibrations
        if c["verdict"] == "rejected" and str(c["reason"]).strip()
    ]
    settled_count = store.count_settled_bets(account_id=resolved_account)

    catalog = _build_interventions_catalog(
        payload,
        rejection_notes=rejection_notes,
        settled_count=settled_count,
    )

    seen_set = {s.strip() for s in payload.seen_ids if s.strip()}
    rejected_cat_set = {c.strip().lower() for c in payload.rejected_categories if c.strip()}

    filtered = [item for item in catalog if item["id"] not in seen_set]
    filtered_seen_count = len(catalog) - len(filtered)

    # Deprioritize rejected categories (move them after non-rejected categories)
    prioritized: list[dict[str, Any]] = []
    deprioritized: list[dict[str, Any]] = []
    for item in filtered:
        is_deprioritized = item["category"] in rejected_cat_set
        item["deprioritized"] = is_deprioritized
        if is_deprioritized:
            deprioritized.append(item)
        else:
            prioritized.append(item)

    ordered = (prioritized + deprioritized)[: payload.limit]
    ordered = _enforce_far_direction_rule(ordered)

    return {
        "ok": True,
        "account_id": resolved_account,
        "intent_id": payload.intent_id or "default",
        "interventions": ordered,
        "next_intervention": ordered[0] if ordered else None,
        "total_count": len(ordered),
        "far_direction_count": sum(1 for it in ordered if it["is_far_direction"]),
        "categories_covered": [it["category"] for it in ordered],
        "filtered_seen_count": filtered_seen_count,
        "deprioritized_categories": sorted(rejected_cat_set),
    }


@router.post("/api/v1/intent/calibration")
def submit_intent_calibration(
    payload: CalibrationRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Persist up to 5 trial calibration verdicts and compute honest understand_score + pass."""
    store = _get_store(request)
    resolved_account = _resolve_account_id(
        store,
        account_id=payload.account_id,
        user_id=payload.user_id,
        authorization=authorization,
    )
    now_iso = utc_now_iso()
    records = [
        {
            "id": f"cal_{uuid.uuid4().hex[:12]}",
            "candidate_key": item.candidate_key.strip(),
            "candidate_name": item.candidate_name.strip() or item.candidate_key.strip(),
            "verdict": item.verdict,
            "reason": item.reason.strip(),
            "created_at": now_iso,
        }
        for item in payload.verdicts
    ]
    saved = store.save_intent_calibrations(
        account_id=resolved_account,
        intent_id=payload.intent_id.strip(),
        records=records,
    )

    total_count = len(saved)
    agreed_count = sum(1 for item in saved if item["verdict"] == "accepted")
    rejected_count = total_count - agreed_count
    agreed_rate = agreed_count / total_count if total_count > 0 else 0.0
    understand_score = round(max(0.0, min(1.0, (agreed_rate - 0.5) / 0.5)), 4)
    passed = agreed_count >= 4

    return {
        "ok": True,
        "account_id": resolved_account,
        "intent_id": payload.intent_id.strip(),
        "agreed_count": agreed_count,
        "rejected_count": rejected_count,
        "total_count": total_count,
        "agreed_rate": round(agreed_rate, 4),
        "understand_score": understand_score,
        "passed": passed,
        "rejection_reasons": [
            item["reason"]
            for item in saved
            if item["verdict"] == "rejected" and item["reason"]
        ],
        "calibrations": saved,
    }


@router.get("/api/v1/intent/calibration")
def list_intent_calibration(
    request: Request,
    intent_id: str | None = Query(default=None),
    account_id: str | None = Query(default=None),
    user_id: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Retrieve persisted calibration verdicts for an account (optionally scoped by intent_id)."""
    store = _get_store(request)
    resolved_account = _resolve_account_id(
        store,
        account_id=account_id,
        user_id=user_id,
        authorization=authorization,
    )
    items = store.list_intent_calibrations(
        account_id=resolved_account,
        intent_id=intent_id,
    )
    total_count = len(items)
    agreed_count = sum(1 for item in items if item["verdict"] == "accepted")
    agreed_rate = agreed_count / total_count if total_count > 0 else 0.0
    understand_score = round(max(0.0, min(1.0, (agreed_rate - 0.5) / 0.5)), 4)
    return {
        "ok": True,
        "account_id": resolved_account,
        "intent_id": intent_id or "",
        "agreed_count": agreed_count,
        "total_count": total_count,
        "understand_score": understand_score,
        "passed": agreed_count >= 4,
        "calibrations": items,
    }


# ---------------------------------------------------------------------------
# 2. Multiplicative Scoring (Fit x Path x Timing), Playbooks & Bet Ledger
# ---------------------------------------------------------------------------


def _score_fit_path_timing(payload: PlaybooksRequest) -> dict[str, Any]:
    """Compute multiplicative Fit (0..3) x Path (0..3) x Timing (0..3) = Product (0..27)."""
    # Fit score
    if payload.fit_score is not None:
        fit = payload.fit_score
        fit_ev = (
            payload.fit_evidence.strip()
            if payload.fit_evidence and payload.fit_evidence.strip()
            else (
                f"Explicit fit assessment {fit}/3 for {payload.candidate_name} on "
                f"'{payload.intent_title}'."
            )
        )
    elif payload.violated_constraints:
        fit = 0
        fit_ev = (
            f"Hard constraint violation disqualifies fit: "
            f"{', '.join(payload.violated_constraints)}."
        )
    else:
        intent_tokens = _tokenize(payload.intent_title)
        cand_tokens = _tokenize(
            f"{payload.candidate_role} {payload.candidate_org} {payload.candidate_bio} "
            f"{' '.join(payload.fit_signals)}"
        )
        overlap = sorted(intent_tokens & cand_tokens)
        if len(payload.fit_signals) >= 2 or len(overlap) >= 3:
            fit = 3
            fit_ev = (
                f"Strong thesis alignment ({len(payload.fit_signals)} explicit fit signals; "
                f"shared keywords: {', '.join(overlap[:4]) or 'role/domain match'})."
            )
        elif len(payload.fit_signals) == 1 or len(overlap) >= 1:
            fit = 2
            fit_ev = (
                f"Moderate alignment via {payload.fit_signals[0]}"
                if payload.fit_signals
                else f"Keyword overlap on {', '.join(overlap[:3])} with {payload.candidate_name}."
            )
        elif payload.candidate_role.strip() or payload.candidate_bio.strip():
            fit = 1
            fit_ev = (
                f"Partial profile match ({payload.candidate_role or payload.candidate_org}); "
                "needs direct validation."
            )
        else:
            fit = 0
            fit_ev = f"No verified fit evidence or profile signals for {payload.candidate_name}."

    # Path score
    if payload.path_score is not None:
        path = payload.path_score
        path_ev = (
            payload.path_evidence.strip()
            if payload.path_evidence and payload.path_evidence.strip()
            else f"Explicit path assessment {path}/3 to reach {payload.candidate_name}."
        )
    elif len(payload.mutual_connections) >= 2:
        path = 3
        path_ev = (
            f"Multiple warm intro bridges available: "
            f"{', '.join(payload.mutual_connections[:3])}."
        )
    elif len(payload.mutual_connections) == 1:
        path = 2
        path_ev = f"Single verified mutual connector: {payload.mutual_connections[0]}."
    elif payload.sources or payload.candidate_org.strip():
        path = 1
        path_ev = (
            f"Direct public surface via {payload.sources[0]}"
            if payload.sources
            else f"Direct org surface at {payload.candidate_org} (cold path, no warm bridge)."
        )
    else:
        path = 0
        path_ev = (
            f"No reachable path, mutual connector, or verified channel to "
            f"{payload.candidate_name}."
        )

    # Timing score
    if payload.timing_score is not None:
        timing = payload.timing_score
        timing_ev = (
            payload.timing_evidence.strip()
            if payload.timing_evidence and payload.timing_evidence.strip()
            else f"Explicit timing assessment {timing}/3 for {payload.candidate_name}."
        )
    elif len(payload.timing_signals) >= 2:
        timing = 3
        timing_ev = f"Multiple active timing triggers: {'; '.join(payload.timing_signals[:2])}."
    elif len(payload.timing_signals) == 1:
        timing = 2
        timing_ev = f"Active timing signal observed: {payload.timing_signals[0]}."
    else:
        timing = 1
        timing_ev = "No explicit trigger event logged yet; standard open outreach window."

    product = fit * path * timing
    zeroed = [
        name
        for name, val in (("fit", fit), ("path", path), ("timing", timing))
        if val == 0
    ]

    return {
        "fit": {"score": fit, "max": 3, "evidence": fit_ev},
        "path": {"score": path, "max": 3, "evidence": path_ev},
        "timing": {"score": timing, "max": 3, "evidence": timing_ev},
        "product": product,
        "max_product": 27,
        "zeroed_dimensions": zeroed,
    }


def _build_playbook_cards(
    payload: PlaybooksRequest,
    *,
    fit_path_timing: dict[str, Any],
    hard_constraints_passed: bool,
    outcomes_basis_count: int,
    empirical_hit_rate: float | None,
) -> list[dict[str, Any]]:
    today = datetime.now(UTC).date()
    product = int(fit_path_timing["product"])
    fit = int(fit_path_timing["fit"]["score"])
    path = int(fit_path_timing["path"]["score"])
    score_ratio = product / 27.0

    cand = payload.candidate_name.strip()
    org = payload.candidate_org.strip() or "their team"
    intent = payload.intent_title.strip()
    connector = (
        payload.mutual_connections[0]
        if payload.mutual_connections
        else "a shared peer connector"
    )
    ev_usd = payload.expected_deal_value_usd
    rules_norm = {r.strip().lower() for r in payload.boundary_rules if r.strip()}
    max_rank = _TRUST_RANK[payload.max_trust_level]

    uncertain_label = (
        UNCERTAIN_LABEL if outcomes_basis_count < UNCERTAIN_BASIS_THRESHOLD else ""
    )
    half_width = (
        15
        if outcomes_basis_count < UNCERTAIN_BASIS_THRESHOLD
        else max(5, 15 - outcomes_basis_count)
    )

    def _calc_prob(base_pct: int) -> tuple[int, list[int]]:
        if product == 0 or not hard_constraints_passed:
            return 0, [0, 5]
        prob = base_pct
        if empirical_hit_rate is not None and outcomes_basis_count >= UNCERTAIN_BASIS_THRESHOLD:
            weight = min(0.5, outcomes_basis_count / 12.0)
            prob = round((1.0 - weight) * prob + weight * (empirical_hit_rate * 100.0))
        prob = max(1, min(92, prob))
        low = max(0, prob - half_width)
        high = min(98, prob + half_width)
        return prob, [low, high]

    specs: list[dict[str, Any]] = [
        {
            "playbook_id": "warm_intro",
            "title": "Double Opt-In Warm Intro",
            "base_pct": round(18 + score_ratio * 56 + (10 if path >= 2 else -10)),
            "days": 7,
            "trust_level_required": "lend",
            "rule_triggers": {"no_warm_intro", "no_connector_ask"},
            "downside": (
                f"Spends social capital with {connector}; awkward if {cand} is not actively "
                "prioritizing this area."
            ),
            "first_message_skeleton": (
                f"Hi {connector} — would you be open to a quick double opt-in intro to {cand} "
                f"at {org}? We're focused on {intent}, and happy to send a 3-line forwardable note."
            ),
            "boost_lever": (
                f"Include a 2-sentence forwardable blurb showing concrete proof tied to {org}."
            ),
        },
        {
            "playbook_id": "give_first",
            "title": "Give-First Diagnostic Asset",
            "base_pct": round(16 + score_ratio * 52 + (6 if fit >= 2 else -6)),
            "days": 10,
            "trust_level_required": "give",
            "rule_triggers": {"no_upfront_work", "no_give_first"},
            "downside": (
                "Costs 60–90 minutes of bespoke preparation upfront with no guaranteed reply."
            ),
            "first_message_skeleton": (
                f"Hi {cand} — put together a short 1-page note on {intent} specifically for "
                f"{org} (no ask attached). Sharing here in case it saves your team an hour."
            ),
            "boost_lever": (
                "Attach one verifiable benchmark or customer insight they cannot "
                "Google in 5 minutes."
            ),
        },
        {
            "playbook_id": "co_evaluate",
            "title": "Async Co-Evaluation Reception Link",
            "base_pct": round(14 + score_ratio * 46),
            "days": 14,
            "trust_level_required": "say",
            "rule_triggers": {"no_async_link", "no_ai_reception"},
            "downside": (
                "Lower urgency than a live intro; may sit unread if the recipient prefers "
                "synchronous calls."
            ),
            "first_message_skeleton": (
                f"Hi {cand} — rather than pitching blind on {intent}, I set up a private "
                f"1-person brief with approved facts so you can check fit for {org} in 2 minutes."
            ),
            "boost_lever": (
                "Send a personalized single-person Reception link bound to approved materials."
            ),
        },
        {
            "playbook_id": "direct_founder",
            "title": "Direct Founder-to-Founder Note",
            "base_pct": round(10 + score_ratio * 40),
            "days": 5,
            "trust_level_required": "say",
            "rule_triggers": {"no_cold_dm", "no_direct_outreach", "no_direct_pitch"},
            "downside": (
                "Highest risk of landing in cold inbox noise if timing or hook is weak."
            ),
            "first_message_skeleton": (
                f"Hi {cand} — saw your work at {org}. We are working on {intent} and think "
                "there is a concrete overlap; open to a 15-min exchange next week?"
            ),
            "boost_lever": (
                "Reference one specific recent public signal in the opening sentence and keep "
                "under 60 words."
            ),
        },
    ]

    cards: list[dict[str, Any]] = []
    for spec in specs:
        prob_pct, prob_range = _calc_prob(int(spec["base_pct"]))
        trust_req: TrustLevel = spec["trust_level_required"]
        violates_trust = _TRUST_RANK[trust_req] > max_rank
        violates_rule = bool(rules_norm & set(spec["rule_triggers"]))
        violates_boundary = (
            not hard_constraints_passed or violates_trust or violates_rule
        )
        check_in_date = (today + timedelta(days=int(spec["days"]))).isoformat()
        expected_weighted = round(ev_usd * (prob_pct / 100.0))

        cards.append(
            {
                "playbook_id": spec["playbook_id"],
                "title": spec["title"],
                "probability_pct": prob_pct,
                "probability_range": prob_range,
                "outcomes_basis_count": outcomes_basis_count,
                "uncertain_label": uncertain_label,
                "expected_value_usd": ev_usd,
                "expected_weighted_usd": expected_weighted,
                "downside": spec["downside"],
                "first_message_skeleton": spec["first_message_skeleton"],
                "boost_lever": spec["boost_lever"],
                "check_in_date": check_in_date,
                "trust_level_required": trust_req,
                "violates_boundary": violates_boundary,
            }
        )

    cards.sort(key=lambda c: (not c["violates_boundary"], c["probability_pct"]), reverse=True)
    return cards


@router.post("/api/v1/ledger/playbooks")
def compute_playbooks(
    payload: PlaybooksRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Evaluate Three Gates, Multiplicative Fit x Path x Timing, and 4 Playbook Cards."""
    store = _get_store(request)
    resolved_account = _resolve_account_id(
        store,
        account_id=payload.account_id,
        user_id=payload.user_id,
        authorization=authorization,
    )

    # Three Gates
    hard_constraints_passed = len(payload.violated_constraints) == 0
    unique_sources = {s.strip().lower() for s in payload.sources if s.strip()}
    independent_sources_count = len(unique_sources)
    existing_bet_for_candidate = store.has_candidate_bet(
        account_id=resolved_account,
        candidate_key=payload.candidate_key,
    )
    dedup_clear = (not payload.already_contacted) and (not existing_bet_for_candidate)

    three_gates = {
        "hard_constraints_passed": hard_constraints_passed,
        "independent_sources_count": independent_sources_count,
        "dedup_clear": dedup_clear,
        "all_gates_passed": (
            hard_constraints_passed and independent_sources_count >= 1 and dedup_clear
        ),
        "violated_constraints": list(payload.violated_constraints),
    }

    # Multiplicative Fit x Path x Timing
    fit_path_timing = _score_fit_path_timing(payload)

    # Real settled outcomes from bet_ledger for honest uncertainty labeling
    all_bets = store.list_bets(account_id=resolved_account, limit=500)
    metrics = _compute_ledger_metrics(all_bets)
    outcomes_basis_count = int(metrics["settled_count"])
    empirical_hit_rate = metrics["actual_hit_rate"]

    playbooks = _build_playbook_cards(
        payload,
        fit_path_timing=fit_path_timing,
        hard_constraints_passed=hard_constraints_passed,
        outcomes_basis_count=outcomes_basis_count,
        empirical_hit_rate=(
            float(empirical_hit_rate) if empirical_hit_rate is not None else None
        ),
    )

    return {
        "ok": True,
        "account_id": resolved_account,
        "intent_id": payload.intent_id or "default",
        "intent_title": payload.intent_title.strip(),
        "candidate_key": payload.candidate_key.strip(),
        "candidate_name": payload.candidate_name.strip(),
        "candidate_org": payload.candidate_org.strip(),
        "three_gates": three_gates,
        "fit_path_timing": fit_path_timing,
        "outcomes_basis_count": outcomes_basis_count,
        "playbooks": playbooks,
    }


@router.post("/api/v1/ledger/bets")
def lock_bet(
    payload: LockBetRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Immutably lock a forecast bet + facts snapshot into ``bet_ledger``."""
    store = _get_store(request)
    resolved_account = _resolve_account_id(
        store,
        account_id=payload.account_id,
        user_id=payload.user_id,
        authorization=authorization,
    )

    prob = payload.locked_prob_pct
    prob_low = (
        payload.locked_prob_low if payload.locked_prob_low is not None else max(0, prob - 15)
    )
    prob_high = (
        payload.locked_prob_high if payload.locked_prob_high is not None else min(100, prob + 15)
    )
    if prob_low > prob_high:
        raise HTTPException(
            status_code=400,
            detail="locked_prob_low cannot exceed locked_prob_high",
        )

    outcomes_basis = (
        payload.outcomes_basis_count
        if payload.outcomes_basis_count is not None
        else store.count_settled_bets(account_id=resolved_account)
    )
    uncertain_label = (
        payload.uncertain_label
        if payload.uncertain_label is not None
        else (UNCERTAIN_LABEL if outcomes_basis < UNCERTAIN_BASIS_THRESHOLD else "")
    )

    bet_id = f"bet_{uuid.uuid4().hex[:12]}"
    facts_json = json.dumps(payload.facts_snapshot, sort_keys=True, ensure_ascii=False)
    check_in = payload.check_in_date.strip() or (
        (datetime.now(UTC).date() + timedelta(days=7)).isoformat()
    )

    stored = store.create_bet(
        {
            "bet_id": bet_id,
            "account_id": resolved_account,
            "intent_id": payload.intent_id.strip(),
            "intent_title": payload.intent_title.strip(),
            "candidate_key": payload.candidate_key.strip(),
            "candidate_name": payload.candidate_name.strip(),
            "candidate_org": payload.candidate_org.strip(),
            "playbook_id": payload.playbook_id.strip(),
            "playbook_title": payload.playbook_title.strip(),
            "locked_prob_pct": prob,
            "locked_prob_low": prob_low,
            "locked_prob_high": prob_high,
            "outcomes_basis_count": outcomes_basis,
            "uncertain_label": uncertain_label,
            "expected_value_usd": payload.expected_value_usd,
            "check_in_date": check_in,
            "facts_snapshot_json": facts_json,
            "clock_type": payload.clock_type,
            "locked_at": utc_now_iso(),
        }
    )

    return {
        "ok": True,
        "bet": stored,
    }


@router.get("/api/v1/ledger/bets")
def list_bets(
    request: Request,
    account_id: str | None = Query(default=None),
    user_id: str | None = Query(default=None),
    intent_id: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=500),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Return all locked bets and honest calibration metrics (Brier score, hit rate, clocks)."""
    store = _get_store(request)
    resolved_account = _resolve_account_id(
        store,
        account_id=account_id,
        user_id=user_id,
        authorization=authorization,
    )
    bets = store.list_bets(
        account_id=resolved_account,
        intent_id=intent_id,
        limit=limit,
    )
    metrics = _compute_ledger_metrics(bets)
    return {
        "ok": True,
        "account_id": resolved_account,
        "bets": bets,
        "metrics": metrics,
        **metrics,
    }


@router.post("/api/v1/ledger/bets/{bet_id}/outcome")
def settle_bet_outcome(
    bet_id: str,
    payload: SettleBetOutcomeRequest,
    request: Request,
) -> dict[str, Any]:
    """Settle a bet's real outcome without mutating its locked forecast or facts snapshot."""
    store = _get_store(request)
    updated = store.settle_bet_outcome(
        bet_id,
        outcome_stage=payload.outcome_stage,
        outcome_reason=payload.outcome_reason,
        actor_type=payload.actor_type,
        auditor_name=payload.auditor_name.strip(),
        outcome_note=payload.note.strip(),
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"bet '{bet_id}' not found")

    bets = store.list_bets(account_id=str(updated["account_id"]), limit=500)
    metrics = _compute_ledger_metrics(bets)
    return {
        "ok": True,
        "bet": updated,
        "metrics": metrics,
    }
