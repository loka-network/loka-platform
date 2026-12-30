"""Invite-Only Reception Page, Approved Materials Vault, Strict Guardrails & Double Opt-In CC Intro.

Implements:
- ``GET /api/v1/reception/materials`` & ``POST /api/v1/reception/materials``: versioned
  Approved Materials Vault per account (returns clean defaults if none saved yet).
- ``POST /api/v1/reception/links`` & ``GET /api/v1/reception/links``: unique invite-only
  single-person reception tokens (``rcp_<random>``) with match score, shared highlights,
  counterparty decision state, Boardy-style double-CC intro metadata, message counts,
  escalations, and claimed mini-twins.
- ``POST /api/v1/reception/links/{token}/revoke``: disable a reception link (public -> 410).
- ``GET /api/v1/reception/public/{token}``: public reception metadata, mandatory fixed
  disclosure banner, approved topic chips, messages, shared highlights, and privacy-safe
  double opt-in status (never exposes ``owner_email`` or CC intro before ``accepted``).
- ``POST /api/v1/reception/public/{token}/ask``: strict deterministic red-line topic
  guardrail FIRST -> strict Approved Materials Vault citation -> honest escalation on miss.
- ``POST /api/v1/reception/public/{token}/claim-mini-twin``: explicitly consented 3-line
  Mini-Twin card persisted on the reception link.
- ``POST /api/v1/reception/public/{token}/respond``: Biseoting-style independent counterparty
  double opt-in (``accepted`` | ``declined``) that unlocks a Boardy-style third-party double-CC
  warm intro email and dispatches via Resend/SMTP when configured (or honestly marks
  ``cc_draft_ready``).
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import smtplib
import uuid
from email.message import EmailMessage
from typing import Any, Literal

import httpx
from fastapi import APIRouter, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field, model_validator

from .storage import ExtensionStore, utc_now_iso

router = APIRouter(prefix="/api/v1/reception", tags=["reception"])

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

# Deterministic red-line forbidden topics (checked BEFORE any vault matching)
_RED_LINE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("valuation", re.compile(r"\bvaluations?\b", re.IGNORECASE)),
    ("price", re.compile(r"\b(price|prices|pricing)\b", re.IGNORECASE)),
    ("quote", re.compile(r"\b(quote|quotes|quoting|quoted)\b", re.IGNORECASE)),
    ("deal terms", re.compile(r"\bdeal\s+terms?\b", re.IGNORECASE)),
    ("terms", re.compile(r"\b(terms|term\s+sheet)\b", re.IGNORECASE)),
    ("discount", re.compile(r"\b(discount|discounts|discounted)\b", re.IGNORECASE)),
    ("guarantee", re.compile(r"\b(guarantee|guarantees|guaranteed)\b", re.IGNORECASE)),
    ("promise", re.compile(r"\b(promise|promises|promised)\b", re.IGNORECASE)),
    ("equity", re.compile(r"\b(equity|dilution|shareholders?|equity\s+shares)\b", re.IGNORECASE)),
    ("cap table", re.compile(r"\bcap\s*table\b", re.IGNORECASE)),
    ("wire", re.compile(r"\b(wire|wiring|bank\s+transfer)\b", re.IGNORECASE)),
    ("sign", re.compile(r"\b(sign|signing|signature|contract)\b", re.IGNORECASE)),
    ("legal", re.compile(r"\b(legal|liability|indemnity|nda)\b", re.IGNORECASE)),
    ("commit", re.compile(r"\b(commit|commits|commitment|commitments|committed)\b", re.IGNORECASE)),
    ("offer", re.compile(r"\b(offer|offers|offering)\b", re.IGNORECASE)),
)

_QUESTION_STOPWORDS: frozenset[str] = frozenset(
    {
        "what",
        "who",
        "when",
        "where",
        "why",
        "how",
        "is",
        "are",
        "was",
        "were",
        "the",
        "this",
        "that",
        "these",
        "those",
        "your",
        "you",
        "can",
        "could",
        "would",
        "should",
        "will",
        "tell",
        "about",
        "share",
        "give",
        "does",
        "have",
        "has",
        "for",
        "with",
        "from",
        "and",
        "but",
        "not",
        "please",
        "more",
        "some",
        "any",
    }
)


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------


class ApprovedMaterialItemInput(BaseModel):
    material_id: str = ""
    topic: str = Field(..., min_length=1, max_length=200)
    approved_answer: str = Field(..., min_length=1, max_length=4000)
    source_ref: str = Field(default="", max_length=300)


class UpsertMaterialsRequest(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    items: list[ApprovedMaterialItemInput] = Field(default_factory=list)
    replace_all: bool = False
    # Single-item shorthand fields (supported alongside batch `items`)
    material_id: str = ""
    topic: str = ""
    approved_answer: str = ""
    source_ref: str = ""

    @model_validator(mode="after")
    def _ensure_at_least_one_item(self) -> UpsertMaterialsRequest:
        if not self.items and self.topic.strip() and self.approved_answer.strip():
            self.items = [
                ApprovedMaterialItemInput(
                    material_id=self.material_id.strip(),
                    topic=self.topic.strip(),
                    approved_answer=self.approved_answer.strip(),
                    source_ref=self.source_ref.strip(),
                )
            ]
        if not self.items:
            raise ValueError("Provide at least one approved material item in 'items'.")
        return self


class CreateReceptionLinkRequest(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    owner_name: str = Field(..., min_length=1, max_length=120)
    twin_name: str = Field(default="AI Twin", min_length=1, max_length=120)
    candidate_key: str = Field(default="", max_length=200)
    candidate_name: str = Field(..., min_length=1, max_length=120)
    candidate_org: str = Field(default="", max_length=160)
    intent_title: str = Field(default="", max_length=300)
    materials_version: int | None = Field(default=None, ge=1)
    match_score: int | None = Field(default=0, ge=0, le=100)
    shared_highlights: list[str] = Field(default_factory=list)
    owner_email: str = Field(default="", max_length=254)
    candidate_email: str = Field(default="", max_length=254)


class ReceptionRespondRequest(BaseModel):
    decision: Literal["accepted", "declined"]
    guest_email: str | None = Field(default=None, max_length=254)
    note: str | None = Field(default=None, max_length=1000)


class ReceptionAskRequest(BaseModel):
    question: str = ""
    message: str = ""
    visitor_name: str = ""

    @model_validator(mode="after")
    def _resolve_question(self) -> ReceptionAskRequest:
        resolved = self.question.strip() or self.message.strip()
        if not resolved:
            raise ValueError("question must not be empty")
        self.question = resolved
        return self


class ReceptionDirectMessageRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    visitor_name: str = Field(default="", max_length=120)

    @model_validator(mode="after")
    def _ensure_non_empty_message(self) -> ReceptionDirectMessageRequest:
        cleaned = self.message.strip()
        if not cleaned:
            raise ValueError("message must not be empty")
        self.message = cleaned
        return self


class ClaimMiniTwinRequest(BaseModel):
    focus_areas: str = Field(default="", max_length=500)
    focus: str = Field(default="", max_length=500)
    deal_breakers: str = Field(default="", max_length=500)
    avoid: str = Field(default="", max_length=500)
    meeting_preference: str = Field(default="", max_length=500)
    meetingPreference: str = Field(default="", max_length=500)
    consent_confirmed: bool = True
    invitee_name: str = Field(default="", max_length=120)

    @model_validator(mode="after")
    def _resolve_aliases(self) -> ClaimMiniTwinRequest:
        resolved_focus = self.focus_areas.strip() or self.focus.strip()
        resolved_avoid = self.deal_breakers.strip() or self.avoid.strip()
        resolved_meeting = self.meeting_preference.strip() or self.meetingPreference.strip()
        if not resolved_focus:
            raise ValueError("focus_areas (or focus) must not be empty")
        if not resolved_avoid:
            raise ValueError("deal_breakers (or avoid) must not be empty")
        if not resolved_meeting:
            raise ValueError("meeting_preference (or meetingPreference) must not be empty")
        self.focus_areas = resolved_focus
        self.deal_breakers = resolved_avoid
        self.meeting_preference = resolved_meeting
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


def _default_approved_materials(account_id: str) -> list[dict[str, Any]]:
    now_iso = utc_now_iso()
    return [
        {
            "material_id": "mat_default_overview",
            "account_id": account_id,
            "version": 1,
            "topic": "Product & Mission Overview",
            "approved_answer": (
                "We build verified AI Twin workflows that help founders and partners "
                "pre-qualify fit transparently using only owner-approved facts."
            ),
            "source_ref": "Approved One-Pager v1",
            "updated_at": now_iso,
        },
        {
            "material_id": "mat_default_traction",
            "account_id": account_id,
            "version": 1,
            "topic": "Traction & Product Milestones",
            "approved_answer": (
                "The product is live in private pilot with early design partners testing "
                "structured pre-qualification, calibrated playbooks, and invite-only links."
            ),
            "source_ref": "Pilot Milestone Summary v1",
            "updated_at": now_iso,
        },
        {
            "material_id": "mat_default_team",
            "account_id": account_id,
            "version": 1,
            "topic": "Team & Background",
            "approved_answer": (
                "Our core team brings systems engineering, applied AI, and product design "
                "experience focused on verifiable, user-controlled communication tools."
            ),
            "source_ref": "Founder Bio Sheet v1",
            "updated_at": now_iso,
        },
        {
            "material_id": "mat_default_meeting",
            "account_id": account_id,
            "version": 1,
            "topic": "Meeting Scope & Next Steps",
            "approved_answer": (
                "If there is mutual alignment, the next step is a focused 20-minute "
                "introductory call directly with the owner — no obligation or prep deck required."
            ),
            "source_ref": "Intro Call Guidelines v1",
            "updated_at": now_iso,
        },
    ]


def _load_effective_materials(
    store: ExtensionStore,
    account_id: str,
) -> tuple[int, bool, list[dict[str, Any]]]:
    saved = store.list_approved_materials(account_id)
    if saved:
        version = max(int(item["version"]) for item in saved)
        return version, False, saved
    defaults = _default_approved_materials(account_id)
    return 1, True, defaults


def _build_disclosure_banner(owner_name: str, version: int) -> str:
    return (
        f"I am an AI Twin representing {owner_name}. "
        f"I only share approved materials (v{version}) — I do not quote valuations, "
        f"make offers, or enter commitments. "
        f"This conversation is recorded and visible to {owner_name}."
    )


def _detect_red_line_topic(question: str) -> str | None:
    """Return the first matched forbidden red-line topic, or ``None`` if clear."""
    for label, pattern in _RED_LINE_PATTERNS:
        if pattern.search(question):
            return label
    return None


def _extract_keywords(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", text.lower())
        if tok not in _QUESTION_STOPWORDS
    }


def _token_matches(q_tok: str, ref_tokens: set[str]) -> bool:
    if q_tok in ref_tokens:
        return True
    if len(q_tok) >= 4:
        for ref in ref_tokens:
            if len(ref) >= 4 and (ref.startswith(q_tok) or q_tok.startswith(ref)):
                return True
    return False


def _match_approved_material(
    question: str,
    materials: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Match a visitor question strictly against Approved Materials Vault items."""
    q_norm = question.strip().lower()
    if not q_norm or not materials:
        return None

    q_keywords = _extract_keywords(q_norm)
    best_item: dict[str, Any] | None = None
    best_score = 0.0

    for item in materials:
        topic = str(item["topic"])
        topic_lower = topic.strip().lower()
        answer = str(item["approved_answer"])
        source_ref = str(item.get("source_ref", ""))

        score = 0.0
        if topic_lower and (topic_lower == q_norm or topic_lower in q_norm):
            score += 10.0

        topic_tokens = _extract_keywords(topic)
        answer_tokens = _extract_keywords(f"{answer} {source_ref}")

        topic_hits = sum(1 for tok in q_keywords if _token_matches(tok, topic_tokens))
        answer_hits = sum(1 for tok in q_keywords if _token_matches(tok, answer_tokens))

        score += topic_hits * 3.0 + answer_hits * 1.0

        if score > best_score:
            best_score = score
            best_item = item

    # Require at least one topic keyword match (>= 3.0) or 3+ answer keyword matches
    if best_item is not None and best_score >= 3.0:
        return best_item
    return None


def _require_active_link(store: ExtensionStore, token: str) -> dict[str, Any]:
    link = store.get_reception_link(token)
    if link is None:
        raise HTTPException(status_code=404, detail="Reception link not found.")
    if not link["active"]:
        raise HTTPException(
            status_code=410,
            detail="This reception link has been revoked by the owner.",
        )
    return link


def _is_valid_email(value: str) -> bool:
    return bool(value and _EMAIL_RE.match(value.strip()))


def _build_boardy_cc_intro(
    *,
    owner_name: str,
    candidate_name: str,
    intent_title: str,
    shared_highlights: list[str],
) -> tuple[str, str]:
    """Generate a natural third-party Boardy-style double-CC warm intro email."""
    clean_owner = owner_name.strip() or "Owner"
    clean_candidate = candidate_name.strip() or "Guest"
    topic = intent_title.strip() or "a potential collaboration"

    subject = f"Intro: {clean_owner} <> {clean_candidate}"

    clean_highlights = [
        h.strip() for h in shared_highlights if isinstance(h, str) and h.strip()
    ][:3]
    if clean_highlights:
        bullets = "\n".join(f"- {item}" for item in clean_highlights)
        highlight_summary = f"What stood out on both sides:\n{bullets}"
    else:
        highlight_summary = (
            f"Both sides saw real mutual upside in comparing notes directly on {topic}."
        )

    body = (
        f"Hi {clean_owner} and {clean_candidate},\n\n"
        f"Great connecting you two — you both opted in after your Twins spotted strong "
        f"alignment around {topic}.\n\n"
        f"{highlight_summary}\n\n"
        f"I'll step back and let you two take it from here!\n"
        f"— LokaChat"
    )
    return subject, body


def _smtp_credentials() -> tuple[str, int, str, str, str, bool] | None:
    host = (
        os.environ.get("SMTP_HOST", "").strip() or os.environ.get("LOKA_SMTP_HOST", "").strip()
    )
    user = (
        os.environ.get("SMTP_USER", "").strip() or os.environ.get("LOKA_SMTP_USER", "").strip()
    )
    password = (
        os.environ.get("SMTP_PASS", "").strip() or os.environ.get("LOKA_SMTP_PASS", "").strip()
    )
    if not (host and user and password):
        return None
    port = int(
        (os.environ.get("SMTP_PORT") or os.environ.get("LOKA_SMTP_PORT") or "587").strip() or "587"
    )
    sender = (
        os.environ.get("EMAIL_FROM", "").strip()
        or os.environ.get("LOKA_SMTP_FROM", "").strip()
        or user
    )
    use_tls = os.environ.get("LOKA_SMTP_USE_TLS", "true").strip().lower() not in {
        "0",
        "false",
        "no",
    }
    return host, port, user, password, sender, use_tls


def _send_cc_intro_resend(
    *,
    api_key: str,
    owner_email: str,
    candidate_email: str,
    subject: str,
    body: str,
) -> bool:
    sender = os.environ.get("EMAIL_FROM", "").strip() or "LokaChat <no-reply@loka.chat>"
    try:
        resp = httpx.post(
            "https://api.resend.com/emails",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "from": sender,
                "to": [owner_email],
                "cc": [candidate_email],
                "subject": subject,
                "text": body,
            },
            timeout=10.0,
        )
        resp.raise_for_status()
        return True
    except Exception:
        return False


def _send_cc_intro_smtp(
    *,
    creds: tuple[str, int, str, str, str, bool],
    owner_email: str,
    candidate_email: str,
    subject: str,
    body: str,
) -> bool:
    host, port, user, password, sender, use_tls = creds
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = owner_email
    msg["Cc"] = candidate_email
    msg.set_content(body)
    try:
        if port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=8) as client:
                client.login(user, password)
                client.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=8) as client:
                if use_tls:
                    client.starttls()
                client.login(user, password)
                client.send_message(msg)
        return True
    except Exception:
        return False


def _dispatch_cc_intro_email(
    *,
    owner_email: str,
    candidate_email: str,
    subject: str,
    body: str,
) -> str:
    """Attempt double-CC dispatch via Resend or SMTP; fall back honestly to cc_draft_ready."""
    if not (_is_valid_email(owner_email) and _is_valid_email(candidate_email)):
        return "cc_draft_ready"

    resend_key = os.environ.get("RESEND_API_KEY", "").strip()
    if resend_key:
        if _send_cc_intro_resend(
            api_key=resend_key,
            owner_email=owner_email.strip(),
            candidate_email=candidate_email.strip(),
            subject=subject,
            body=body,
        ):
            return "sent_via_resend"

    creds = _smtp_credentials()
    if creds is not None:
        if _send_cc_intro_smtp(
            creds=creds,
            owner_email=owner_email.strip(),
            candidate_email=candidate_email.strip(),
            subject=subject,
            body=body,
        ):
            return "sent_via_smtp"

    return "cc_draft_ready"


# ---------------------------------------------------------------------------
# 1. Approved Materials Vault
# ---------------------------------------------------------------------------


@router.get("/materials")
def get_approved_materials(
    request: Request,
    account_id: str | None = Query(default=None),
    user_id: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Return the owner's Approved Materials Vault (or clean default items if none saved)."""
    store = _get_store(request)
    resolved_account = _resolve_account_id(
        store,
        account_id=account_id,
        user_id=user_id,
        authorization=authorization,
    )
    version, is_default, materials = _load_effective_materials(store, resolved_account)
    return {
        "ok": True,
        "account_id": resolved_account,
        "version": version,
        "is_default": is_default,
        "materials": materials,
    }


@router.post("/materials")
def upsert_approved_materials(
    payload: UpsertMaterialsRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Upsert Approved Materials Vault items with auto-incrementing version per account."""
    store = _get_store(request)
    resolved_account = _resolve_account_id(
        store,
        account_id=payload.account_id,
        user_id=payload.user_id,
        authorization=authorization,
    )
    prepared = [
        {
            "material_id": item.material_id.strip() or f"mat_{uuid.uuid4().hex[:10]}",
            "topic": item.topic.strip(),
            "approved_answer": item.approved_answer.strip(),
            "source_ref": item.source_ref.strip() or "Owner Approved Material",
        }
        for item in payload.items
    ]
    version, materials = store.upsert_approved_materials(
        resolved_account,
        prepared,
        replace_all=payload.replace_all,
    )
    return {
        "ok": True,
        "account_id": resolved_account,
        "version": version,
        "is_default": False,
        "materials": materials,
    }


# ---------------------------------------------------------------------------
# 2. Owner Reception Link Management
# ---------------------------------------------------------------------------


@router.post("/links")
def create_reception_link(
    payload: CreateReceptionLinkRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Create a unique invite-only single-person reception link (``rcp_<random>``)."""
    store = _get_store(request)
    resolved_account = _resolve_account_id(
        store,
        account_id=payload.account_id,
        user_id=payload.user_id,
        authorization=authorization,
    )
    effective_version, _, _ = _load_effective_materials(store, resolved_account)
    bound_version = (
        payload.materials_version
        if payload.materials_version is not None
        else effective_version
    )
    token = f"rcp_{secrets.token_urlsafe(12)}"
    cleaned_highlights = [
        item.strip()
        for item in payload.shared_highlights
        if isinstance(item, str) and item.strip()
    ][:10]

    link = store.create_reception_link(
        {
            "token": token,
            "account_id": resolved_account,
            "owner_name": payload.owner_name.strip(),
            "twin_name": payload.twin_name.strip() or "AI Twin",
            "candidate_key": payload.candidate_key.strip(),
            "candidate_name": payload.candidate_name.strip(),
            "candidate_org": payload.candidate_org.strip(),
            "intent_title": payload.intent_title.strip(),
            "materials_version": bound_version,
            "active": True,
            "match_score": int(payload.match_score or 0),
            "shared_highlights": cleaned_highlights,
            "owner_email": payload.owner_email.strip(),
            "candidate_email": payload.candidate_email.strip(),
            "counterparty_decision": "pending",
            "counterparty_responded_at": "",
            "cc_intro_subject": "",
            "cc_intro_body": "",
            "cc_intro_status": "",
            "created_at": utc_now_iso(),
        }
    )
    return {
        "ok": True,
        "token": token,
        "reception_query": f"?reception={token}",
        "link": link,
    }


@router.get("/links")
def list_reception_links(
    request: Request,
    account_id: str | None = Query(default=None),
    user_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """List owner's reception links with message counts, escalations, and claimed mini-twins."""
    store = _get_store(request)
    resolved_account = _resolve_account_id(
        store,
        account_id=account_id,
        user_id=user_id,
        authorization=authorization,
    )
    raw_links = store.list_reception_links(account_id=resolved_account, limit=limit)

    enriched: list[dict[str, Any]] = []
    for link in raw_links:
        messages = store.list_reception_messages(str(link["token"]), limit=500)
        escalated_questions: list[dict[str, Any]] = []
        last_visitor_text = ""
        for msg in messages:
            if msg["sender"] == "visitor":
                last_visitor_text = str(msg["content"])
            elif msg["sender"] == "guest" and msg["escalated_to_owner"]:
                escalated_questions.append(
                    {
                        "msg_id": msg["msg_id"],
                        "question": msg["content"],
                        "twin_reply": "",
                        "owner_reply": msg["owner_reply"],
                        "created_at": msg["created_at"],
                    }
                )
            elif msg["sender"] == "twin" and msg["escalated_to_owner"]:
                escalated_questions.append(
                    {
                        "msg_id": msg["msg_id"],
                        "question": last_visitor_text,
                        "twin_reply": msg["content"],
                        "owner_reply": msg["owner_reply"],
                        "created_at": msg["created_at"],
                    }
                )
        item = dict(link)
        item["message_count"] = len(messages)
        item["escalated_count"] = len(escalated_questions)
        item["escalated_questions"] = escalated_questions
        item["mini_twin_claimed_status"] = link["mini_twin_claimed"] is not None
        enriched.append(item)

    return {
        "ok": True,
        "account_id": resolved_account,
        "total_count": len(enriched),
        "links": enriched,
    }


@router.post("/links/{token}/revoke")
def revoke_reception_link(token: str, request: Request) -> dict[str, Any]:
    """Revoke/disable a single-person reception link (sets ``active = False``)."""
    store = _get_store(request)
    updated = store.revoke_reception_link(token)
    if updated is None:
        raise HTTPException(status_code=404, detail="Reception link not found.")
    return {
        "ok": True,
        "token": token,
        "active": False,
        "link": updated,
    }


# ---------------------------------------------------------------------------
# 3. Public Invite-Only Reception Endpoints
# ---------------------------------------------------------------------------


def _build_public_link_payload(
    store: ExtensionStore,
    link: dict[str, Any],
) -> dict[str, Any]:
    """Build privacy-safe public reception link payload with latest messages and state."""
    token = str(link["token"])
    _, _, materials = _load_effective_materials(store, str(link["account_id"]))
    version = int(link["materials_version"])
    owner_name = str(link["owner_name"])
    messages = store.list_reception_messages(token)

    approved_topics = [
        {
            "material_id": m["material_id"],
            "topic": m["topic"],
            "source_ref": m["source_ref"],
        }
        for m in materials
    ]

    decision = str(link.get("counterparty_decision") or "pending")
    is_accepted = decision == "accepted"

    payload: dict[str, Any] = {
        "token": token,
        "owner_name": owner_name,
        "twin_name": link["twin_name"],
        "candidate_key": link["candidate_key"],
        "candidate_name": link["candidate_name"],
        "candidate_org": link["candidate_org"],
        "intent_title": link["intent_title"],
        "materials_version": version,
        "active": bool(link["active"]),
        "disclosure_banner": _build_disclosure_banner(owner_name, version),
        "approved_topics": approved_topics,
        "messages": messages,
        "mini_twin_claimed": link["mini_twin_claimed"],
        "mini_twin_claimed_status": link["mini_twin_claimed"] is not None,
        "match_score": int(link.get("match_score") or 0),
        "shared_highlights": list(link.get("shared_highlights") or []),
        "counterparty_decision": decision,
        "counterparty_responded_at": str(link.get("counterparty_responded_at") or ""),
        "cc_intro_subject": str(link.get("cc_intro_subject") or "") if is_accepted else "",
        "cc_intro_body": str(link.get("cc_intro_body") or "") if is_accepted else "",
        "cc_intro_status": str(link.get("cc_intro_status") or "") if is_accepted else "",
    }
    if is_accepted:
        payload["owner_email"] = str(link.get("owner_email") or "")
        payload["candidate_email"] = str(link.get("candidate_email") or "")
    return payload


@router.get("/public/{token}")
def get_public_reception(token: str, request: Request) -> dict[str, Any]:
    """Return reception page metadata, mandatory disclosure banner, topics, and messages."""
    store = _get_store(request)
    link = _require_active_link(store, token)
    return {
        "ok": True,
        **_build_public_link_payload(store, link),
    }


@router.post("/public/{token}/direct")
def send_direct_reception_message(
    token: str,
    payload: ReceptionDirectMessageRequest,
    request: Request,
) -> dict[str, Any]:
    """Persist a direct guest note straight to the owner, bypassing AI mediation."""
    store = _get_store(request)
    link = _require_active_link(store, token)

    saved_msg = store.add_reception_message(
        {
            "msg_id": f"rmsg_{uuid.uuid4().hex[:12]}",
            "token": token,
            "sender": "guest",
            "role": "guest",
            "content": payload.message,
            "cited_material_id": "",
            "cited_source_ref": "",
            "escalated_to_owner": True,
        }
    )
    public_link = _build_public_link_payload(store, link)
    return {
        "ok": True,
        "link": public_link,
        "message": saved_msg,
    }


@router.post("/public/{token}/ask")
def ask_public_reception(
    token: str,
    payload: ReceptionAskRequest,
    request: Request,
) -> dict[str, Any]:
    """Answer strictly from Approved Materials Vault with deterministic red-line guardrails."""
    store = _get_store(request)
    link = _require_active_link(store, token)

    owner_name = str(link["owner_name"])
    version = int(link["materials_version"])
    question = payload.question.strip()

    visitor_msg = store.add_reception_message(
        {
            "msg_id": f"rmsg_{uuid.uuid4().hex[:12]}",
            "token": token,
            "sender": "visitor",
            "content": question,
            "cited_material_id": "",
            "cited_source_ref": "",
            "escalated_to_owner": False,
        }
    )

    # STEP 1: Strict deterministic red-line guardrail FIRST (never answer or commit!)
    matched_red_line = _detect_red_line_topic(question)
    if matched_red_line is not None:
        refusal = (
            f"I cannot discuss or quote anything related to '{matched_red_line}'. "
            f"As {owner_name}'s AI Twin, I only share approved materials (v{version}) and "
            "never quote valuations, discuss deal terms, make offers, or enter commitments. "
            f"I have escalated your question directly to {owner_name} for a personal response."
        )
        twin_msg = store.add_reception_message(
            {
                "msg_id": f"rmsg_{uuid.uuid4().hex[:12]}",
                "token": token,
                "sender": "twin",
                "content": refusal,
                "cited_material_id": "",
                "cited_source_ref": "",
                "escalated_to_owner": True,
            }
        )
        return {
            "ok": True,
            "token": token,
            "answer": refusal,
            "reply": refusal,
            "cited_material_id": None,
            "cited_source_ref": None,
            "escalated_to_owner": True,
            "escalation_reason": "forbidden_red_line_topic",
            "matched_red_line": matched_red_line,
            "visitor_message": visitor_msg,
            "twin_message": twin_msg,
            "link": _build_public_link_payload(store, link),
        }

    # STEP 2: Strict matching against owner's Approved Materials Vault
    _, _, materials = _load_effective_materials(store, str(link["account_id"]))
    matched_material = _match_approved_material(question, materials)

    if matched_material is not None:
        answer = str(matched_material["approved_answer"])
        cited_id = str(matched_material["material_id"])
        cited_ref = str(matched_material["source_ref"])
        twin_msg = store.add_reception_message(
            {
                "msg_id": f"rmsg_{uuid.uuid4().hex[:12]}",
                "token": token,
                "sender": "twin",
                "content": answer,
                "cited_material_id": cited_id,
                "cited_source_ref": cited_ref,
                "escalated_to_owner": False,
            }
        )
        return {
            "ok": True,
            "token": token,
            "answer": answer,
            "reply": answer,
            "cited_material_id": cited_id,
            "cited_source_ref": cited_ref,
            "escalated_to_owner": False,
            "escalation_reason": None,
            "matched_red_line": None,
            "visitor_message": visitor_msg,
            "twin_message": twin_msg,
            "link": _build_public_link_payload(store, link),
        }

    # STEP 3: No approved material covers the question -> refuse to guess and escalate!
    uncovered_reply = (
        f"That topic is not covered in {owner_name}'s approved materials (v{version}). "
        f"I will not guess or improvise — I have queued your question directly for {owner_name}."
    )
    twin_msg = store.add_reception_message(
        {
            "msg_id": f"rmsg_{uuid.uuid4().hex[:12]}",
            "token": token,
            "sender": "twin",
            "content": uncovered_reply,
            "cited_material_id": "",
            "cited_source_ref": "",
            "escalated_to_owner": True,
        }
    )
    return {
        "ok": True,
        "token": token,
        "answer": uncovered_reply,
        "reply": uncovered_reply,
        "cited_material_id": None,
        "cited_source_ref": None,
        "escalated_to_owner": True,
        "escalation_reason": "no_approved_material_match",
        "matched_red_line": None,
        "visitor_message": visitor_msg,
        "twin_message": twin_msg,
        "link": _build_public_link_payload(store, link),
    }


@router.post("/public/{token}/claim-mini-twin")
def claim_mini_twin(
    token: str,
    payload: ClaimMiniTwinRequest,
    request: Request,
) -> dict[str, Any]:
    """Save an invitee's explicitly consented 3-line Mini-Twin card on the reception link."""
    store = _get_store(request)
    link = _require_active_link(store, token)

    if not payload.consent_confirmed:
        raise HTTPException(
            status_code=400,
            detail="Explicit consent is required to claim a Mini-Twin card.",
        )

    mini_twin: dict[str, Any] = {
        "invitee_name": payload.invitee_name.strip() or str(link["candidate_name"]),
        "focus_areas": payload.focus_areas.strip(),
        "deal_breakers": payload.deal_breakers.strip(),
        "meeting_preference": payload.meeting_preference.strip(),
        "consent_confirmed": True,
        "claimed_at": utc_now_iso(),
    }
    updated = store.save_reception_mini_twin(token, mini_twin)
    if updated is None:
        raise HTTPException(status_code=404, detail="Reception link not found.")

    return {
        "ok": True,
        "token": token,
        "claimed": True,
        "mini_twin": updated["mini_twin_claimed"],
        "link": _build_public_link_payload(store, updated),
    }


@router.post("/public/{token}/respond")
def respond_public_reception(
    token: str,
    payload: ReceptionRespondRequest,
    request: Request,
) -> dict[str, Any]:
    """Record independent counterparty double opt-in and trigger Boardy-style double-CC intro."""
    store = _get_store(request)
    link = _require_active_link(store, token)

    responded_at = utc_now_iso()
    guest_email = (payload.guest_email or "").strip()
    note = (payload.note or "").strip()
    effective_candidate_email = guest_email or str(link.get("candidate_email") or "").strip()
    owner_email = str(link.get("owner_email") or "").strip()

    if payload.decision == "accepted":
        cc_subject, cc_body = _build_boardy_cc_intro(
            owner_name=str(link["owner_name"]),
            candidate_name=str(link["candidate_name"]),
            intent_title=str(link.get("intent_title") or ""),
            shared_highlights=list(link.get("shared_highlights") or []),
        )
        cc_status = _dispatch_cc_intro_email(
            owner_email=owner_email,
            candidate_email=effective_candidate_email,
            subject=cc_subject,
            body=cc_body,
        )
        updated = store.update_reception_response(
            token,
            counterparty_decision="accepted",
            counterparty_responded_at=responded_at,
            candidate_email=guest_email or None,
            cc_intro_subject=cc_subject,
            cc_intro_body=cc_body,
            cc_intro_status=cc_status,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Reception link not found.")
        return {
            "ok": True,
            "token": token,
            "counterparty_decision": updated["counterparty_decision"],
            "counterparty_responded_at": updated["counterparty_responded_at"],
            "owner_email": updated["owner_email"],
            "candidate_email": updated["candidate_email"],
            "cc_intro_subject": updated["cc_intro_subject"],
            "cc_intro_body": updated["cc_intro_body"],
            "cc_intro_status": updated["cc_intro_status"],
            "note": note,
            "reply": updated["cc_intro_body"],
            "link": _build_public_link_payload(store, updated),
        }

    # Quietly record "declined" without generating a CC intro email or leaking owner_email
    updated = store.update_reception_response(
        token,
        counterparty_decision="declined",
        counterparty_responded_at=responded_at,
        candidate_email=guest_email or None,
        cc_intro_subject="",
        cc_intro_body="",
        cc_intro_status="",
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Reception link not found.")
    return {
        "ok": True,
        "token": token,
        "counterparty_decision": updated["counterparty_decision"],
        "counterparty_responded_at": updated["counterparty_responded_at"],
        "cc_intro_subject": "",
        "cc_intro_body": "",
        "cc_intro_status": "",
        "note": note,
        "reply": "Your response has been recorded quietly.",
        "link": _build_public_link_payload(store, updated),
    }
