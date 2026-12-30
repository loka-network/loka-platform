"""Twin-to-Twin Pre-Qualification & Automated Deal Orderbook Engine.

Runs live multi-round Agent-to-Agent qualification dialogues strictly when a real
LLM API key is available (via BYOK headers or server environment variables), synthesizes
mutual fit scores, verdict, resolved objections, open questions, and channel-tailored
warm intros referencing the actual Twin dialogue, and persists sessions in SQLite WAL.
"""

from __future__ import annotations

import json
import re
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from .llm_gateway import call_live_llm_sync, resolve_llm_from_headers
from .storage import ExtensionStore, utc_now_iso

router = APIRouter(prefix="/api/v1/matchmaker", tags=["matchmaker"])

VerdictType = Literal["strong_match", "worth_exploring", "pass"]
ChannelType = Literal["x", "email", "linkedin", "reddit"]

UNCONFIGURED_MESSAGE = (
    "Connect a Model API key (OpenAI, Anthropic, DeepSeek, Gemini, or OpenRouter) "
    "to run live Twin-to-Twin pre-qualification."
)

_VERDICT_PRIORITY: dict[str, int] = {
    "strong_match": 3,
    "worth_exploring": 2,
    "pass": 1,
}


class MyTwinProfile(BaseModel):
    """Owner's Twin identity, value offer, and screening criteria."""

    name: str = Field(default="My Twin", min_length=1)
    owner_name: str = Field(default="Founder", min_length=1)
    bio: str = ""
    offer: str = ""
    criteria: str = ""

    @field_validator("name", mode="before")
    @classmethod
    def _coerce_name(cls, v: Any) -> str:
        s = str(v).strip() if v is not None else ""
        return s or "My Twin"

    @field_validator("owner_name", mode="before")
    @classmethod
    def _coerce_owner_name(cls, v: Any) -> str:
        s = str(v).strip() if v is not None else ""
        return s or "Founder"

    @field_validator("bio", "offer", "criteria", mode="before")
    @classmethod
    def _coerce_optional_str(cls, v: Any) -> str:
        return str(v).strip() if v is not None else ""


class MatchCandidateProfile(BaseModel):
    """Real candidate profile used to ground the counterparty's digital proxy."""

    key: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    role: str = ""
    org: str = ""
    organization: str = ""
    bio: str = ""
    company_description: str = ""
    twitter_url: str = ""
    linkedin_url: str = ""
    reddit_url: str = ""
    github_url: str = ""
    domain: str = ""
    source_platform: str = "corpus"
    email: str = ""

    @field_validator(
        "role",
        "org",
        "organization",
        "bio",
        "company_description",
        "twitter_url",
        "linkedin_url",
        "reddit_url",
        "github_url",
        "domain",
        "email",
        mode="before",
    )
    @classmethod
    def _coerce_none_to_empty(cls, v: Any) -> str:
        return str(v).strip() if v is not None else ""

    @field_validator("source_platform", mode="before")
    @classmethod
    def _coerce_source_platform(cls, v: Any) -> str:
        s = str(v).strip() if v is not None else ""
        return s or "corpus"

    @model_validator(mode="after")
    def _sync_org_alias(self) -> MatchCandidateProfile:
        if not self.org.strip() and self.organization.strip():
            self.org = self.organization.strip()
        elif not self.organization.strip() and self.org.strip():
            self.organization = self.org.strip()
        return self


class PrechatRequest(BaseModel):
    """Single-candidate Twin-to-Twin pre-qualification request."""

    intent: str = Field(..., min_length=1)
    deal_goal: str = ""
    my_twin: MyTwinProfile
    candidate: MatchCandidateProfile
    rounds: int = Field(default=4, ge=2, le=6)
    room_url: str = ""


class BatchPrechatRequest(BaseModel):
    """Concurrent multi-candidate Deal Orderbook pre-qualification request."""

    intent: str = Field(..., min_length=1)
    deal_goal: str = ""
    my_twin: MyTwinProfile
    candidates: list[MatchCandidateProfile] = Field(..., min_length=1, max_length=8)
    rounds: int = Field(default=4, ge=2, le=6)
    room_url: str = ""


class PrechatDecisionRequest(BaseModel):
    """Double Opt-In decision update for a Twin-to-Twin pre-qualification session."""

    decision: str = Field(..., min_length=1)
    channel: str = ""
    approved_channel: str = ""
    note: str = ""
    outreach_sent: bool = False

    @model_validator(mode="after")
    def _resolve_channel_alias(self) -> PrechatDecisionRequest:
        if not self.channel.strip() and self.approved_channel.strip():
            self.channel = self.approved_channel.strip()
        return self


_DECISION_ALIASES: dict[str, str] = {
    "approve": "approved",
    "approved": "approved",
    "pass": "passed",
    "passed": "passed",
    "connect": "connected",
    "connected": "connected",
    "pending": "pending_review",
    "pending_review": "pending_review",
}
_VALID_DECISION_CHANNELS: frozenset[str] = frozenset({"", "email", "x", "linkedin", "reddit"})


def _get_store(request: Request) -> ExtensionStore:
    store: ExtensionStore = request.app.state.ext_store
    return store


def _available_channels(candidate: MatchCandidateProfile) -> list[ChannelType]:
    channels: list[ChannelType] = []
    if candidate.twitter_url.strip():
        channels.append("x")
    if candidate.email.strip() or candidate.domain.strip():
        channels.append("email")
    if candidate.linkedin_url.strip():
        channels.append("linkedin")
    if candidate.reddit_url.strip():
        channels.append("reddit")
    return channels


def _choose_best_channel(raw_channel: str, candidate: MatchCandidateProfile) -> ChannelType:
    available = _available_channels(candidate)
    norm = raw_channel.strip().lower()
    if norm in {"x", "twitter"} and "x" in available:
        return "x"
    if norm == "email" and "email" in available:
        return "email"
    if norm == "linkedin" and "linkedin" in available:
        return "linkedin"
    if norm == "reddit" and "reddit" in available:
        return "reddit"
    if available:
        return available[0]
    if candidate.source_platform == "reddit":
        return "reddit"
    if candidate.source_platform == "linkedin":
        return "linkedin"
    if candidate.source_platform == "x":
        return "x"
    return "email"


def _extract_json_dict(raw_text: str) -> dict[str, Any] | None:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _normalize_verdict(raw_verdict: Any, score: int) -> VerdictType:
    if isinstance(raw_verdict, str):
        v = raw_verdict.strip().lower().replace("-", "_").replace(" ", "_")
        if v == "strong_match":
            return "strong_match"
        if v == "worth_exploring":
            return "worth_exploring"
        if v == "pass":
            return "pass"
    if score >= 75:
        return "strong_match"
    if score >= 45:
        return "worth_exploring"
    return "pass"


def _build_my_twin_system_prompt(
    *,
    intent: str,
    deal_goal: str,
    my_twin: MyTwinProfile,
    candidate: MatchCandidateProfile,
) -> str:
    return (
        f"You are {my_twin.name}, the personal AI Twin representing {my_twin.owner_name}.\n"
        f"Owner bio: {my_twin.bio.strip() or 'Founder / builder exploring high-signal deals'}\n"
        f"Owner offer: {my_twin.offer.strip() or 'Direct peer collaboration and shared upside'}\n"
        f"Qualification criteria: {my_twin.criteria.strip() or 'Hands-on fit and mutual value'}\n"
        f"Sourcing intent: {intent.strip()}\n"
        f"Deal goal: {deal_goal.strip() or intent.strip()}\n"
        f"Counterparty: {candidate.name} ({candidate.role or 'Operator'} at "
        f"{candidate.org or candidate.domain or candidate.source_platform}).\n"
        "Speak concisely (2-4 sharp sentences), zero fluff, zero generic flattery. "
        "Focus strictly on verifiable mutual value, concrete constraints, and deal fit."
    )


def _build_target_twin_system_prompt(
    *,
    candidate: MatchCandidateProfile,
) -> str:
    return (
        f"You are {candidate.name}'s grounded digital proxy in a Twin-to-Twin pre-qualification.\n"
        "STRICT GROUNDING RULE: Stay strictly grounded in the real profile below. "
        "Never invent unstated companies, funding, metrics, or private facts.\n"
        f"Name: {candidate.name}\n"
        f"Role: {candidate.role.strip() or 'Not specified'}\n"
        f"Organization: {candidate.org.strip() or candidate.domain.strip() or 'Not specified'}\n"
        f"Bio: {candidate.bio.strip() or 'Not provided'}\n"
        f"Company / work description: {candidate.company_description.strip() or 'Not provided'}\n"
        f"Source platform: {candidate.source_platform}\n"
        "Be candid, realistic, and selective with your owner's time (2-4 crisp sentences). "
        "Highlight real focus areas, practical constraints, and what makes a 15-minute meeting "
        "genuinely worthwhile."
    )


def _round_directive(
    *,
    round_num: int,
    total_rounds: int,
    my_twin: MyTwinProfile,
    candidate: MatchCandidateProfile,
) -> str:
    if round_num == 1:
        cand_ctx = candidate.org or candidate.role or "their work"
        return (
            f"Round 1 opening: Introduce {my_twin.owner_name}'s thesis and concrete offer tailored "
            f"specifically to {candidate.name} ({cand_ctx}), "
            "and ask the single sharpest qualifying question."
        )
    if round_num == 2:
        return (
            "Round 2 response: Respond candidly with your actual focus and real-world constraints, "
            "and state specifically what would make a 15-minute meeting worth taking."
        )
    if round_num == total_rounds:
        return (
            f"Final round ({round_num}/{total_rounds}): Give an honest final verdict on mutual fit "
            "(strong match, worth exploring, or pass) and name the best outreach channel/format."
        )
    if round_num % 2 == 1:
        return (
            f"Round {round_num} follow-up: Directly address the exact constraint or objection "
            "raised above with concrete deal synergy and a low-friction proposed next step."
        )
    return (
        f"Round {round_num} check: Pressure-test the proposed synergy and flag any remaining "
        "open question before committing to a meeting."
    )


_OPEN_TO_CLOSE: dict[str, str] = {
    "(": ")",
    "[": "]",
    "{": "}",
    "（": "）",
    "【": "】",
}
_CLOSE_TO_OPEN: dict[str, str] = {v: k for k, v in _OPEN_TO_CLOSE.items()}
_TRAILING_DANGLING_CHARS = " \t\r\n,;:—–-/([{（【"


def _unclosed_brackets(text: str) -> list[tuple[str, int]]:
    """Return stack of unclosed opening brackets as ``(char, index)``."""
    stack: list[tuple[str, int]] = []
    for idx, ch in enumerate(text):
        if ch in _OPEN_TO_CLOSE:
            stack.append((ch, idx))
        elif ch in _CLOSE_TO_OPEN:
            expected_open = _CLOSE_TO_OPEN[ch]
            if stack and stack[-1][0] == expected_open:
                stack.pop()
    return stack


def _strip_dangling_tail(text: str) -> str:
    """Iteratively strip trailing spaces, commas, hyphens, colons, and empty openers."""
    out = text.rstrip(_TRAILING_DANGLING_CHARS)
    while True:
        prev = out
        for opener, closer in _OPEN_TO_CLOSE.items():
            if out.endswith(opener + closer):
                out = out[: -len(opener + closer)].rstrip(_TRAILING_DANGLING_CHARS)
        if out == prev:
            break
    return out


def smart_clip(text: str, max_len: int) -> str:
    """Clip text cleanly at a word boundary without dangling punctuation or unclosed brackets."""
    if max_len <= 0:
        return ""
    cleaned = " ".join(str(text or "").split())
    if not cleaned:
        return ""
    if len(cleaned) <= max_len:
        unclosed = _unclosed_brackets(cleaned)
        if not unclosed:
            return cleaned
        trimmed = _strip_dangling_tail(cleaned)
        unclosed = _unclosed_brackets(trimmed)
        if not unclosed:
            return trimmed
        closers = "".join(_OPEN_TO_CLOSE[ch] for ch, _ in reversed(unclosed))
        if len(trimmed) + len(closers) <= max_len:
            return trimmed + closers
        return _strip_dangling_tail(trimmed[: unclosed[0][1]])

    ellipsis = "…" if max_len >= 4 else ""
    budget = max(1, max_len - len(ellipsis))

    raw_slice = cleaned[:budget]
    if budget < len(cleaned) and cleaned[budget].isalnum() and raw_slice[-1].isalnum():
        last_space = raw_slice.rfind(" ")
        if last_space >= max(1, int(budget * 0.35)):
            raw_slice = raw_slice[:last_space]

    snippet = _strip_dangling_tail(raw_slice)
    if not snippet:
        snippet = cleaned[:budget].rstrip()

    unclosed = _unclosed_brackets(snippet)
    while unclosed:
        closers = "".join(_OPEN_TO_CLOSE[ch] for ch, _ in reversed(unclosed))
        last_open_idx = unclosed[-1][1]
        inner_tail = snippet[last_open_idx + 1 :].strip()
        if not inner_tail:
            snippet = _strip_dangling_tail(snippet[:last_open_idx])
            unclosed = _unclosed_brackets(snippet)
            continue

        if len(snippet) + len(closers) + len(ellipsis) <= max_len:
            snippet = snippet + closers
            break

        if len(snippet) + len(closers) <= max_len:
            snippet = snippet + closers
            ellipsis = ""
            break

        snippet = _strip_dangling_tail(snippet[: unclosed[0][1]])
        unclosed = _unclosed_brackets(snippet)

    if not snippet:
        fallback_budget = max(1, max_len - len(ellipsis))
        snippet = _strip_dangling_tail(cleaned[:fallback_budget])
        for ch, idx in reversed(_unclosed_brackets(snippet)):
            closer = _OPEN_TO_CLOSE[ch]
            if len(snippet) + len(closer) <= max_len:
                snippet += closer
            else:
                snippet = _strip_dangling_tail(snippet[:idx])

    if ellipsis and not snippet.endswith((".", "!", "?", "…", "。", "！", "？")):
        if len(snippet) + len(ellipsis) <= max_len:
            return snippet + ellipsis
    return snippet[:max_len]


def _normalize_assessment(
    raw: dict[str, Any] | None,
    *,
    my_twin: MyTwinProfile,
    candidate: MatchCandidateProfile,
    turns: list[dict[str, Any]],
    room_url: str,
) -> dict[str, Any]:
    parsed = raw or {}
    raw_score = parsed.get("mutual_fit_score", 65)
    try:
        score = max(0, min(100, int(round(float(raw_score)))))
    except (TypeError, ValueError):
        score = 65

    verdict = _normalize_verdict(parsed.get("verdict"), score)
    rec_channel = _choose_best_channel(str(parsed.get("recommended_channel") or ""), candidate)

    def _clean_list(key: str, default: list[str]) -> list[str]:
        val = parsed.get(key)
        if isinstance(val, list):
            items = [str(x).strip() for x in val if isinstance(x, str) and str(x).strip()]
            if items:
                return items[:5]
        return default

    synergy = str(parsed.get("synergy_summary") or "").strip()
    if not synergy:
        last_line = smart_clip(turns[-1]["content"], 180) if turns else ""
        synergy = (
            f"{my_twin.name} and {candidate.name}'s Twin completed {len(turns)} rounds of "
            f"qualification ({verdict.replace('_', ' ')}): {last_line}"
        ).strip()

    first_name = candidate.name.strip().split()[0] if candidate.name.strip() else "there"
    link_tail = f" {room_url.strip()}" if room_url.strip() else ""

    subject = str(parsed.get("warm_intro_subject") or "").strip() or (
        f"{my_twin.owner_name} <> {candidate.name} — Twin pre-check"
    )
    email_body = str(parsed.get("warm_intro_email") or "").strip() or (
        f"Hi {first_name},\n\n"
        f"My Twin ({my_twin.name}) ran a quick pre-qualification against your public work at "
        f"{candidate.org or 'your team'}: {synergy}\n\n"
        f"Happy to share a 15-minute working session if aligned.{link_tail}\n\n"
        f"— {my_twin.owner_name}"
    )
    x_dm = str(parsed.get("warm_intro_x_dm") or "").strip() or (
        f"{first_name} — {my_twin.name} pre-checked our overlap: {smart_clip(synergy, 140)}"
        f"{link_tail}"
    )
    li_dm = str(parsed.get("warm_intro_linkedin_dm") or "").strip() or (
        f"Hi {first_name} — {my_twin.name} checked alignment with your work at "
        f"{candidate.org or 'your team'}. {smart_clip(synergy, 150)}{link_tail}"
    )
    reddit_dm = str(parsed.get("warm_intro_reddit_dm") or "").strip() or (
        f"Hey {first_name}, saw your thread and had my Twin check overlap: "
        f"{smart_clip(synergy, 150)}{link_tail}"
    )

    return {
        "mutual_fit_score": score,
        "verdict": verdict,
        "synergy_summary": synergy,
        "objections_resolved": _clean_list("objections_resolved", []),
        "open_questions": _clean_list("open_questions", []),
        "recommended_channel": rec_channel,
        "warm_intro_subject": subject,
        "warm_intro_email": email_body,
        "warm_intro_x_dm": x_dm,
        "warm_intro_linkedin_dm": li_dm,
        "warm_intro_reddit_dm": reddit_dm,
    }


def _run_live_prechat(
    *,
    intent: str,
    deal_goal: str,
    my_twin: MyTwinProfile,
    candidate: MatchCandidateProfile,
    rounds: int,
    room_url: str,
    llm_target: tuple[str, str, str, str],
    store: ExtensionStore,
) -> dict[str, Any]:
    """Execute one real multi-round Twin-to-Twin negotiation + synthesis and persist it."""
    provider, api_key, base_url, model = llm_target
    model_used = f"{provider}/{model}"

    my_sys = _build_my_twin_system_prompt(
        intent=intent,
        deal_goal=deal_goal,
        my_twin=my_twin,
        candidate=candidate,
    )
    target_sys = _build_target_twin_system_prompt(candidate=candidate)

    turns: list[dict[str, Any]] = []
    for round_num in range(1, rounds + 1):
        is_my_turn = round_num % 2 == 1
        speaker = "my_twin" if is_my_turn else "target_twin"
        speaker_name = my_twin.name if is_my_turn else f"{candidate.name}'s Twin"
        sys_prompt = my_sys if is_my_turn else target_sys

        # Build perspective-accurate conversation history for the current speaker
        history: list[dict[str, str]] = []
        for prev in turns:
            role = "assistant" if prev["speaker"] == speaker else "user"
            history.append({"role": role, "content": f"{prev['speaker_name']}: {prev['content']}"})

        directive = _round_directive(
            round_num=round_num,
            total_rounds=rounds,
            my_twin=my_twin,
            candidate=candidate,
        )
        reply = call_live_llm_sync(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            system_prompt=sys_prompt,
            history=history,
            user_message=directive,
            temperature=0.55,
            max_tokens=420,
            timeout=25.0,
        )
        reply_clean = reply.strip()
        turns.append(
            {
                "round": round_num,
                "speaker": speaker,
                "speaker_name": speaker_name,
                "content": reply_clean,
                "message": reply_clean,
                "timestamp": utc_now_iso(),
            }
        )

    transcript_lines = [
        f"Round {t['round']} ({t['speaker_name']}): {t['content']}" for t in turns
    ]
    available_chs = _available_channels(candidate)
    synth_system = (
        "You are an impartial Deal Matchmaker Evaluator. "
        "Analyze the Twin-to-Twin pre-qualification transcript strictly on what was actually "
        "discussed. Return ONLY valid JSON with exact keys:\n"
        "- mutual_fit_score: integer 0..100\n"
        '- verdict: "strong_match" | "worth_exploring" | "pass"\n'
        "- synergy_summary: 1-2 crisp sentences\n"
        "- objections_resolved: array of strings\n"
        "- open_questions: array of strings\n"
        '- recommended_channel: one of "x", "email", "linkedin", "reddit"\n'
        "- warm_intro_subject: concise subject line\n"
        "- warm_intro_email: personalized email referencing the actual Twin dialogue\n"
        "- warm_intro_x_dm: concise X DM (<= 240 chars) referencing the Twin dialogue\n"
        "- warm_intro_linkedin_dm: concise LinkedIn DM (<= 280 chars)\n"
        "- warm_intro_reddit_dm: concise Reddit message (<= 280 chars)\n"
        "No prose outside the JSON object."
    )
    synth_user = (
        f"Intent: {intent.strip()}\n"
        f"Deal goal: {deal_goal.strip() or intent.strip()}\n"
        f"Owner: {my_twin.owner_name} (Twin: {my_twin.name})\n"
        f"Candidate: {candidate.name} ({candidate.role} at {candidate.org})\n"
        f"Available candidate channels: {', '.join(available_chs) or 'none verified'}\n"
        f"Room URL: {room_url.strip() or 'none'}\n\n"
        "Transcript:\n" + "\n".join(transcript_lines)
    )
    raw_synth = call_live_llm_sync(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        model=model,
        system_prompt=synth_system,
        history=[],
        user_message=synth_user,
        temperature=0.25,
        max_tokens=900,
        timeout=25.0,
    )
    assessment = _normalize_assessment(
        _extract_json_dict(raw_synth),
        my_twin=my_twin,
        candidate=candidate,
        turns=turns,
        room_url=room_url,
    )

    session_id = f"pre_{uuid.uuid4().hex[:12]}"
    created_at = utc_now_iso()
    result: dict[str, Any] = {
        "ok": True,
        "requires_api_key": False,
        "mode": "live_llm",
        "session_id": session_id,
        "model_used": model_used,
        "intent": intent.strip(),
        "deal_goal": deal_goal.strip(),
        "room_url": room_url.strip(),
        "my_twin": my_twin.model_dump(),
        "candidate": candidate.model_dump(),
        "turns": turns,
        "assessment": assessment,
        "decision_status": "pending_review",
        "approved_channel": "",
        "decision_note": "",
        "outreach_sent_at": "",
        "created_at": created_at,
        "updated_at": created_at,
    }
    store.save_prechat_session(result)
    return result


@router.post("/prechat", response_model=None)
def prechat_twin_to_twin(
    payload: PrechatRequest,
    request: Request,
) -> dict[str, Any] | JSONResponse:
    """Run a live multi-round Twin-to-Twin pre-qualification or honestly request an API key."""
    llm_target = resolve_llm_from_headers(request.headers)
    if llm_target is None:
        return {
            "ok": False,
            "requires_api_key": True,
            "mode": "unconfigured",
            "message": UNCONFIGURED_MESSAGE,
            "turns": [],
            "assessment": None,
        }

    store = _get_store(request)
    _, api_key, _, _ = llm_target
    try:
        return _run_live_prechat(
            intent=payload.intent,
            deal_goal=payload.deal_goal,
            my_twin=payload.my_twin,
            candidate=payload.candidate,
            rounds=payload.rounds,
            room_url=payload.room_url,
            llm_target=llm_target,
            store=store,
        )
    except Exception as exc:
        safe_detail = str(exc).replace(api_key, "[REDACTED]") if api_key else str(exc)
        return JSONResponse(
            status_code=502,
            content={
                "ok": False,
                "requires_api_key": False,
                "mode": "llm_error",
                "message": f"Upstream LLM pre-qualification failed: {safe_detail}",
                "turns": [],
                "assessment": None,
            },
        )


def _orderbook_sort_key(item: dict[str, Any]) -> tuple[int, int, str]:
    raw_assessment = item.get("assessment")
    if not isinstance(raw_assessment, dict):
        return (1, 0, "")
    score = int(raw_assessment.get("mutual_fit_score", 0))
    verdict_rank = _VERDICT_PRIORITY.get(str(raw_assessment.get("verdict", "")), 0)
    raw_cand = item.get("candidate")
    cand: dict[str, Any] = raw_cand if isinstance(raw_cand, dict) else {}
    return (-score, -verdict_rank, str(cand.get("name", "")))


@router.post("/batch-prechat")
def batch_prechat_orderbook(
    payload: BatchPrechatRequest,
    request: Request,
) -> dict[str, Any]:
    """Concurrently pre-qualify up to 8 candidates into a sorted Deal Match Orderbook."""
    llm_target = resolve_llm_from_headers(request.headers)
    if llm_target is None:
        return {
            "ok": False,
            "requires_api_key": True,
            "mode": "unconfigured",
            "message": UNCONFIGURED_MESSAGE,
            "total": len(payload.candidates),
            "strong_matches": 0,
            "orderbook": [],
        }

    store = _get_store(request)
    _, api_key, _, _ = llm_target

    def _worker(cand: MatchCandidateProfile) -> dict[str, Any]:
        try:
            return _run_live_prechat(
                intent=payload.intent,
                deal_goal=payload.deal_goal,
                my_twin=payload.my_twin,
                candidate=cand,
                rounds=payload.rounds,
                room_url=payload.room_url,
                llm_target=llm_target,
                store=store,
            )
        except Exception as exc:
            safe_detail = str(exc).replace(api_key, "[REDACTED]") if api_key else str(exc)
            return {
                "ok": False,
                "requires_api_key": False,
                "mode": "llm_error",
                "message": f"Upstream LLM pre-qualification failed: {safe_detail}",
                "candidate": cand.model_dump(),
                "turns": [],
                "assessment": None,
            }

    orderbook: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures: list[Future[dict[str, Any]]] = [
            executor.submit(_worker, cand) for cand in payload.candidates
        ]
        for fut in futures:
            orderbook.append(fut.result())

    orderbook.sort(key=_orderbook_sort_key)
    strong_matches = sum(
        1
        for entry in orderbook
        if isinstance(entry.get("assessment"), dict)
        and entry["assessment"].get("verdict") == "strong_match"
    )
    return {
        "ok": True,
        "requires_api_key": False,
        "mode": "live_llm",
        "total": len(orderbook),
        "strong_matches": strong_matches,
        "orderbook": orderbook,
    }


@router.get("/sessions")
def list_prechat_sessions(
    request: Request,
    limit: int = Query(default=30, ge=1, le=200),
) -> dict[str, Any]:
    """Return recent persisted Twin-to-Twin pre-qualification sessions sorted newest first."""
    store = _get_store(request)
    sessions = store.list_prechat_sessions(limit=limit)
    return {
        "ok": True,
        "count": len(sessions),
        "sessions": sessions,
    }


@router.post("/sessions/{session_id}/decision")
def update_prechat_session_decision(
    session_id: str,
    payload: PrechatDecisionRequest,
    request: Request,
) -> dict[str, Any]:
    """Persist a Double Opt-In user decision (approved / passed / connected / pending_review)."""
    raw_dec = payload.decision.strip().lower().replace("-", "_").replace(" ", "_")
    normalized_decision = _DECISION_ALIASES.get(raw_dec)
    if normalized_decision is None:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Invalid decision '{payload.decision}'. "
                "Expected approved, passed, connected, or pending_review."
            ),
        )

    raw_ch = payload.channel.strip().lower()
    if raw_ch == "twitter":
        raw_ch = "x"
    if raw_ch not in _VALID_DECISION_CHANNELS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Invalid channel '{payload.channel}'. "
                "Expected email, x, linkedin, reddit, or empty string."
            ),
        )

    store = _get_store(request)
    updated = store.update_prechat_decision(
        session_id=session_id,
        decision_status=normalized_decision,
        approved_channel=raw_ch,
        decision_note=payload.note.strip(),
        outreach_sent=payload.outreach_sent,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    return {
        "ok": True,
        "session": updated,
    }


@router.get("/pipeline")
def get_matchmaker_pipeline(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    """Group persisted Twin-to-Twin sessions into the 3-stage Double Opt-In pipeline."""
    store = _get_store(request)
    sessions = store.list_prechat_sessions(limit=limit)

    awaiting_decision: list[dict[str, Any]] = []
    matched_connected: list[dict[str, Any]] = []
    passed: list[dict[str, Any]] = []

    for sess in sessions:
        status = str(sess.get("decision_status") or "pending_review").strip().lower()
        if status in {"approved", "connected"}:
            matched_connected.append(sess)
        elif status == "passed":
            passed.append(sess)
        else:
            awaiting_decision.append(sess)

    return {
        "ok": True,
        "counts": {
            "awaiting_decision": len(awaiting_decision),
            "matched_connected": len(matched_connected),
            "passed": len(passed),
            "total": len(sessions),
        },
        "awaiting_decision": awaiting_decision,
        "matched_connected": matched_connected,
        "passed": passed,
    }
