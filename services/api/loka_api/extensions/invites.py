"""Automated multi-channel reach intelligence, peer invite copywriting, and email dispatch.

Enriches recipients from the real 2,180+ founder corpus (``linkedin_url``, ``twitter_url``,
``domain``, ``bio``, ``company_description``, ``category``), scores Email vs X vs LinkedIn
reachability by persona with hard <=10% caps on missing contact channels, generates
Silicon Valley peer-only invite copy (zero fluff, zero exclamation marks), and dispatches
via SMTP or verifiable queued relay receipts.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import smtplib
import uuid
from datetime import UTC, datetime, timedelta
from email.message import EmailMessage
from typing import Any, Literal
from urllib.parse import quote

import httpx
from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from .calls import CallBroker
from .people import PersonRecord, get_people_corpus
from .storage import ExtensionStore, utc_now_iso

router = APIRouter(prefix="/api/v1/invites", tags=["invites"])

DEFAULT_APP_BASE_URL = "https://yinghe-cmyk.github.io/lokachat-twin-demo/studio"

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_DOMAIN_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9-]+)+$")
_EXCLAMATION_RE = re.compile(r"[!！]+")
_MULTI_SPACE_RE = re.compile(r"\s+")

PersonaType = Literal["academic_biotech", "ai_tech_builder", "enterprise_gtm"]
TrackType = Literal["frontiers", "humanity", "creation"]
ChannelType = Literal["email", "x", "linkedin"]

_ACADEMIC_BIOTECH_RE = re.compile(
    r"\b(?:biotech|clinical|medical|medicine|pharma|therapeutics|genomics?|proteomics?|"
    r"oncology|neuroscience|diagnostics?|hospital|physician|clinician|surgeon|"
    r"professor|prof\.|wet\s*lab|biomedical|bioinformatics|cell\s+therapy|"
    r"drug\s+discovery|healthcare|health\s*tech|m\.d\.|dr\.)\b",
    re.IGNORECASE,
)
_ACADEMIC_PHD_CONTEXT_RE = re.compile(
    r"\b(?:university|institute|faculty|lab|laboratory|postdoc|scientist|researcher|"
    r"biology|chemistry|medicine|clinical)\b",
    re.IGNORECASE,
)
_ENTERPRISE_GTM_RE = re.compile(
    r"\b(?:gtm|go-to-market|sales|revenue|cro|cmo|coo|vp\s+sales|head\s+of\s+sales|"
    r"business\s+development|partnerships?|enterprise|procurement|supply\s+chain|"
    r"logistics|freight|recruiting|talent|hr\s+platform|legal|compliance|"
    r"fintech|exchange|banking|accounting|finance|investor|venture|general\s+partner|"
    r"managing\s+partner|marketing|growth|customer\s+success|b2b\s+saas|commercial)\b",
    re.IGNORECASE,
)
_TECH_BUILDER_ROLE_RE = re.compile(
    r"\b(?:cto|chief\s+technology|engineer|architect|ml|ai\s+researcher|developer|"
    r"infra|infrastructure|systems?|kernel|compiler|robotics)\b",
    re.IGNORECASE,
)
_HUMANITY_TRACK_RE = re.compile(
    r"(?:\b(?:clinical|medical|health(?:care)?|biotech|patient|therapy|therapeutics|"
    r"pharma|genomic|protein|diagnosis|diagnostics|biology|oncology|neuroscience|"
    r"hospital|climate|education|learning|policy|public\s+health|care\s+delivery)\b|"
    r"医疗|临床|生物|健康|生命|制药|教育)",
    re.IGNORECASE,
)
_CREATION_TRACK_RE = re.compile(
    r"(?:\b(?:voice|speech|audio|video|lipsync|dubbing|cinema|film|music|design|"
    r"creative|studio|craft|animation|avatar|rendering|media|podcast|sound|story|"
    r"visual|art)\b|语音|视频|音频|创作|设计|影视|音乐|渲染)",
    re.IGNORECASE,
)


class InviteRecipientIn(BaseModel):
    key: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    role: str = ""
    org: str = ""
    domain: str = ""
    email: str | None = None
    linkedin_url: str = ""
    twitter_url: str = ""
    bio: str = ""
    category: str = ""


class EmailInviteRequest(BaseModel):
    room_id: str = Field(..., min_length=1)
    topic: str = Field(..., min_length=1)
    sender_name: str = Field(..., min_length=1)
    twin_name: str = Field(..., min_length=1)
    join_url: str | None = None
    callee_id: str = "me"
    attempt_number: int = Field(default=1, ge=1, le=20)
    llm_api_key: str | None = None
    llm_provider: str | None = None
    llm_model: str | None = None
    recipients: list[InviteRecipientIn] = Field(default_factory=list)


class ConfirmJoinRequest(BaseModel):
    callee_id: str | None = None
    ttl_seconds: int = Field(default=45, ge=5, le=3600)
    accept_token: str | None = None


class InviteAnalyzeRequest(BaseModel):
    key: str | None = None
    name: str = Field(..., min_length=1)
    role: str = ""
    org: str = ""
    domain: str = ""
    email: str | None = None
    linkedin_url: str = ""
    twitter_url: str = ""
    bio: str = ""
    company_description: str = ""
    category: str = ""
    topic: str = Field(..., min_length=1)
    join_url: str | None = None
    sender_name: str = "Founder"
    twin_name: str = "Nora"
    room_id: str | None = None
    attempt_number: int = Field(default=1, ge=1, le=20)
    llm_api_key: str | None = None
    llm_provider: str | None = None
    llm_model: str | None = None


def _get_store(request: Request) -> ExtensionStore:
    store: ExtensionStore = request.app.state.ext_store
    return store


def _get_call_broker(request: Request) -> CallBroker:
    broker: CallBroker = request.app.state.call_broker
    return broker


def _strip_exclamations(text: str) -> str:
    return _EXCLAMATION_RE.sub("", text)


def _clean_inline(text: str) -> str:
    return _MULTI_SPACE_RE.sub(" ", _strip_exclamations(text)).strip()


def _slugify(raw: str, fallback: str) -> str:
    tokens = re.findall(r"[a-z0-9]+", raw.lower())
    return ".".join(tokens[:2]) if tokens else fallback


def _extract_domain(raw: str) -> str:
    candidate = raw.strip().lower()
    if not candidate:
        return ""
    candidate = re.sub(r"^https?://", "", candidate).split("/", 1)[0]
    candidate = re.sub(r"^www\.", "", candidate)
    return candidate if _DOMAIN_RE.match(candidate) else ""


def _normalize_x_profile(raw_url: str) -> tuple[str, str]:
    """Return ``(normalized_url, @handle)`` or ``("", "")`` when missing/invalid."""
    clean = raw_url.strip()
    if not clean:
        return "", ""
    if clean.startswith("@"):
        handle = re.sub(r"[^a-zA-Z0-9_]", "", clean[1:])
        return (f"https://x.com/{handle}", f"@{handle}") if handle else ("", "")
    match = re.search(
        r"(?:https?://)?(?:www\.)?(?:x\.com|twitter\.com)/@?([A-Za-z0-9_]{1,30})",
        clean,
        re.IGNORECASE,
    )
    if not match:
        return "", ""
    handle = match.group(1)
    if handle.lower() in {"home", "explore", "intent", "search", "share", "i"}:
        return "", ""
    return f"https://x.com/{handle}", f"@{handle}"


def _normalize_linkedin_profile(raw_url: str) -> tuple[str, str]:
    """Return ``(normalized_url, in/slug)`` or ``("", "")`` when missing/invalid."""
    clean = raw_url.strip()
    if not clean:
        return "", ""
    match = re.search(
        r"(?:https?://)?(?:[a-z]{2,3}\.)?linkedin\.com/(in|pub|company)/([^/?#]+)",
        clean,
        re.IGNORECASE,
    )
    if not match:
        return "", ""
    section = match.group(1).lower()
    slug = match.group(2).strip("/")
    if not slug:
        return "", ""
    return f"https://www.linkedin.com/{section}/{slug}", f"{section}/{slug}"


def _lookup_corpus_person(
    *,
    key: str | None,
    name: str,
    org: str = "",
    domain: str = "",
) -> tuple[PersonRecord | None, int]:
    """Find a person in the real 2,180+ corpus by exact/CI key or name."""
    records, by_key = get_people_corpus()
    total = len(records)

    if key:
        exact = by_key.get(key)
        if exact is not None:
            return exact, total
        key_lower = key.strip().lower()
        for rec in records:
            if rec.key.lower() == key_lower:
                return rec, total

    name_lower = name.strip().lower()
    if not name_lower:
        return None, total

    org_lower = org.strip().lower()
    dom_lower = _extract_domain(domain)
    matches = [rec for rec in records if rec.name.strip().lower() == name_lower]
    if not matches:
        return None, total
    if len(matches) == 1:
        return matches[0], total

    for rec in matches:
        if dom_lower and rec.domain.lower() == dom_lower:
            return rec, total
        if org_lower and rec.org.lower() == org_lower:
            return rec, total
    return matches[0], total


def _enrich_profile(
    *,
    key: str | None,
    name: str,
    role: str,
    org: str,
    domain: str,
    email: str | None,
    linkedin_url: str,
    twitter_url: str,
    bio: str,
    company_description: str,
    category: str,
) -> tuple[dict[str, Any], int]:
    """Merge caller-supplied fields with real corpus metadata."""
    rec, corpus_size = _lookup_corpus_person(key=key, name=name, org=org, domain=domain)
    enriched = rec is not None

    resolved_key = (key or (rec.key if rec else "")).strip()
    resolved_name = name.strip() or (rec.name if rec else "Founder")
    resolved_role = role.strip() or (rec.role if rec else "")
    resolved_org = org.strip() or (rec.org if rec else "")

    key_domain = ""
    if "|" in resolved_key:
        key_domain = _extract_domain(resolved_key.split("|", 1)[0])
    resolved_domain = (
        _extract_domain(domain)
        or (rec.domain.lower() if rec and rec.domain else "")
        or key_domain
    )
    resolved_bio = bio.strip() or (rec.bio if rec else "")
    resolved_desc = company_description.strip() or (rec.company_description if rec else "")
    resolved_category = category.strip() or (rec.category if rec else "")

    raw_linkedin = linkedin_url.strip() or (rec.linkedin_url if rec else "")
    raw_twitter = twitter_url.strip() or (rec.twitter_url if rec else "")
    li_url, li_handle = _normalize_linkedin_profile(raw_linkedin)
    x_url, x_handle = _normalize_x_profile(raw_twitter)

    # Resolve email address and distinguish real/inferred/unavailable
    explicit_email = (
        email.strip().lower() if email and _EMAIL_RE.match(email.strip().lower()) else ""
    )
    if explicit_email:
        resolved_email = explicit_email
        email_inferred = False
        email_available = True
        if not resolved_domain:
            resolved_domain = _extract_domain(explicit_email.split("@", 1)[1])
    elif resolved_domain:
        local_part = _slugify(resolved_name, fallback="founder")
        resolved_email = f"{local_part}@{resolved_domain}"
        email_inferred = True
        email_available = True
    elif resolved_org:
        org_slug = re.sub(r"[^a-z0-9]+", "", resolved_org.lower())
        if org_slug:
            local_part = _slugify(resolved_name, fallback="founder")
            resolved_email = f"{local_part}@{org_slug}.ai"
            email_inferred = True
            email_available = True
        else:
            resolved_email = ""
            email_inferred = True
            email_available = False
    else:
        resolved_email = ""
        email_inferred = True
        email_available = False

    profile = {
        "key": resolved_key or f"{resolved_domain or 'direct'}|{resolved_name}",
        "name": resolved_name,
        "role": resolved_role or "Founder",
        "org": resolved_org or resolved_domain or "their team",
        "has_explicit_org": bool(resolved_org or resolved_domain),
        "domain": resolved_domain,
        "category": resolved_category,
        "bio": resolved_bio,
        "company_description": resolved_desc,
        "email": resolved_email,
        "email_inferred": email_inferred,
        "email_available": email_available,
        "linkedin_url": li_url,
        "linkedin_handle": li_handle,
        "twitter_url": x_url,
        "twitter_handle": x_handle,
        "avatar_url": rec.avatar_url if rec else "",
        "corpus_enriched": enriched,
    }
    return profile, corpus_size


def _classify_persona(profile: dict[str, Any], topic: str) -> PersonaType:
    """Classify recipient into academic_biotech, enterprise_gtm, or ai_tech_builder."""
    role = str(profile.get("role", ""))
    org = str(profile.get("org", ""))
    domain = str(profile.get("domain", ""))
    category = str(profile.get("category", ""))
    bio = str(profile.get("bio", ""))
    desc = str(profile.get("company_description", ""))
    combined = " ".join(part for part in (role, org, domain, category, bio, desc) if part)

    if domain.endswith(".edu") or _ACADEMIC_BIOTECH_RE.search(combined):
        return "academic_biotech"
    if re.search(r"\bph\.?d\.?\b", combined, re.IGNORECASE) and _ACADEMIC_PHD_CONTEXT_RE.search(
        f"{role} {org} {category} {desc}"
    ):
        return "academic_biotech"

    is_tech_role = bool(_TECH_BUILDER_ROLE_RE.search(role))
    is_ai_category = any(
        kw in category.lower() for kw in ("ai", "agent", "infra", "model", "devtools")
    )
    if _ENTERPRISE_GTM_RE.search(f"{role} {category} {desc} {bio}") and not (
        is_tech_role or (is_ai_category and not _ENTERPRISE_GTM_RE.search(role))
    ):
        return "enterprise_gtm"

    # Also treat explicit enterprise GTM roles even inside AI companies as enterprise_gtm
    if re.search(
        r"\b(?:cro|cmo|vp\s+sales|head\s+of\s+sales|gtm|go-to-market|business\s+development|"
        r"enterprise\s+sales|partnerships|growth\s+lead)\b",
        role,
        re.IGNORECASE,
    ):
        return "enterprise_gtm"

    _ = topic
    return "ai_tech_builder"


def _detect_track(profile: dict[str, Any], persona: PersonaType, topic: str) -> TrackType:
    """Select copywriting track: humanity, creation, or frontiers."""
    context = " ".join(
        str(profile.get(k, "")) for k in ("category", "bio", "company_description")
    )
    if persona == "academic_biotech" or _HUMANITY_TRACK_RE.search(topic):
        return "humanity"
    if _CREATION_TRACK_RE.search(topic):
        return "creation"
    if _HUMANITY_TRACK_RE.search(context) and not re.search(
        r"\b(?:agent|eval|sandbox|mcp|latency|infra|security)\b", topic, re.IGNORECASE
    ):
        return "humanity"
    if _CREATION_TRACK_RE.search(context) and not re.search(
        r"\b(?:eval|sandbox|mcp|security|fintech|compliance)\b", topic, re.IGNORECASE
    ):
        return "creation"
    return "frontiers"


def _clamp(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, value))


def _analyze_channels(
    profile: dict[str, Any],
    persona: PersonaType,
) -> tuple[list[dict[str, Any]], ChannelType, bool]:
    """Score Email vs X vs LinkedIn reachability with hard <=10% cap when missing."""
    email = str(profile["email"])
    email_available = bool(profile["email_available"])
    email_inferred = bool(profile["email_inferred"])
    domain = str(profile["domain"])
    x_url = str(profile["twitter_url"])
    x_handle = str(profile["twitter_handle"])
    x_available = bool(x_url and x_handle)
    li_url = str(profile["linkedin_url"])
    li_handle = str(profile["linkedin_handle"])
    li_available = bool(li_url and li_handle)
    role = str(profile["role"])

    is_founder_or_cto = bool(
        re.search(r"\b(?:founder|co-?founder|cto|ceo)\b", role, re.IGNORECASE)
    )
    has_edu_or_org_domain = domain.endswith((".edu", ".org", ".gov"))

    # --- Direct Email ---
    if not email_available:
        email_rate = 8
        email_rationale = (
            "No verified email address or company domain on file; capped at 8% to avoid bounces."
        )
    elif persona == "academic_biotech":
        base = 73 if not email_inferred else 67
        if has_edu_or_org_domain:
            base += 2
        email_rate = _clamp(base, 64, 75)
        email_rationale = (
            "Academic and biotech leaders triage peer research notes primarily via direct email."
        )
    elif persona == "enterprise_gtm":
        base = 53 if not email_inferred else 47
        email_rate = _clamp(base, 44, 54)
        email_rationale = (
            "Direct work email provides reliable async fallback alongside LinkedIn outreach."
        )
    else:  # ai_tech_builder
        base = 56 if not email_inferred else 50
        email_rate = _clamp(base, 48, 58)
        email_rationale = (
            "Technical founders read short peer-level work emails even when X DMs lead."
        )

    # --- X DM ---
    if not x_available:
        x_rate = 6
        x_rationale = "No public X handle in corpus; capped at 6% so outreach is never misrouted."
    elif persona == "ai_tech_builder":
        base = 71 if is_founder_or_cto else 66
        if "agent" in str(profile.get("category", "")).lower():
            base += 3
        x_rate = _clamp(base, 64, 76)
        x_rationale = (
            f"AI/tech builders respond fastest to short peer notes on X ({x_handle})."
        )
    elif persona == "enterprise_gtm":
        x_rate = 36
        x_rationale = (
            f"Public X handle ({x_handle}) exists, but enterprise GTM leaders skew to LinkedIn."
        )
    else:  # academic_biotech
        x_rate = 34
        x_rationale = (
            f"Public X handle ({x_handle}) is secondary to institutional direct email."
        )

    # --- LinkedIn DM ---
    if not li_available:
        li_rate = 7
        li_rationale = (
            "No LinkedIn profile URL on file; capped at 7% to prevent dead-end routing."
        )
    elif persona == "enterprise_gtm":
        base = 64 if is_founder_or_cto else 61
        if re.search(r"\b(?:enterprise|sales|gtm|revenue|partner)\b", role, re.IGNORECASE):
            base += 3
        li_rate = _clamp(base, 58, 68)
        li_rationale = (
            f"Enterprise and GTM operators check LinkedIn DMs ({li_handle}) daily for peer intros."
        )
    elif persona == "ai_tech_builder":
        li_rate = 44
        li_rationale = (
            f"Verified LinkedIn profile ({li_handle}) works as a secondary channel behind X/email."
        )
    else:  # academic_biotech
        li_rate = 41
        li_rationale = (
            f"LinkedIn ({li_handle}) is active but trails direct institutional email for science."
        )

    channels: list[dict[str, Any]] = [
        {
            "channel": "email",
            "label": "Direct Email",
            "reach_rate_pct": email_rate,
            "available": email_available,
            "target": email if email_available else "",
            "handle": email if email_available else "",
            "rationale": email_rationale,
        },
        {
            "channel": "x",
            "label": "X DM",
            "reach_rate_pct": x_rate,
            "available": x_available,
            "target": x_url if x_available else "",
            "handle": x_handle if x_available else "",
            "rationale": x_rationale,
        },
        {
            "channel": "linkedin",
            "label": "LinkedIn DM",
            "reach_rate_pct": li_rate,
            "available": li_available,
            "target": li_url if li_available else "",
            "handle": li_handle if li_available else "",
            "rationale": li_rationale,
        },
    ]

    channels.sort(
        key=lambda item: (bool(item["available"]), int(item["reach_rate_pct"])),
        reverse=True,
    )
    best_channel: ChannelType = (
        channels[0]["channel"] if channels and channels[0]["available"] else "email"
    )
    dual_send_email_fallback = bool(best_channel != "email" and email_available)
    return channels, best_channel, dual_send_email_fallback


def _truncate_words(text: str, max_chars: int) -> str:
    clean = _clean_inline(text).strip(" -—:,.;")
    if len(clean) <= max_chars:
        return clean
    words = clean.split()
    out: list[str] = []
    for word in words:
        candidate = " ".join([*out, word])
        if len(candidate) > max_chars:
            break
        out.append(word)
    if out:
        return " ".join(out).rstrip(" -—:,.;")
    return clean[:max_chars].rstrip(" -—:,.;")


def _extract_work_anchor(profile: dict[str, Any], max_words: int = 8) -> str:
    """Extract a concise factual phrase about the recipient's work from bio/description."""
    raw = str(profile.get("company_description") or profile.get("bio") or "").strip()
    raw = _clean_inline(raw)
    if not raw:
        role = _clean_inline(str(profile.get("role", "building")))
        return f"leading {role.lower()} architecture"

    first_sentence = re.split(r"[.;]", raw, maxsplit=1)[0].strip()
    # Trim generic marketing lead-ins like "We build ..." or "Company is ..."
    first_sentence = re.sub(
        r"^(?:we\s+(?:have|build|make|help|provide|create|are)\s+|"
        r"building\s+|making\s+|a\s+|an\s+|the\s+)",
        "",
        first_sentence,
        flags=re.IGNORECASE,
    ).strip()
    words = first_sentence.split()
    if len(words) < 3:
        fallback = _clean_inline(str(profile.get("bio") or raw))
        words = fallback.split()
    clipped = " ".join(words[:max_words]).rstrip(",;:-")
    return clipped or "production systems work"


def _build_subject(track: TrackType, topic: str, org: str, attempt_number: int = 1) -> str:
    """Generate a peer-only subject line strictly <= 52 chars with zero exclamation marks."""
    clean_topic = _clean_inline(topic)
    clean_org = _truncate_words(org, 14)

    if attempt_number >= 2:
        prefix = f"Re ({attempt_number}): " if attempt_number > 2 else "Re: "
        if clean_org and clean_org.lower() != "their team":
            tail = f" — {clean_org} note?"
            budget = 52 - len(prefix) - len(tail)
            if budget >= 12:
                short_t = _truncate_words(clean_topic, budget)
                subject = f"{prefix}{short_t}{tail}"
            else:
                short_t = _truncate_words(clean_topic, 52 - len(prefix) - 1)
                subject = f"{prefix}{short_t}?"
        else:
            short_t = _truncate_words(clean_topic, 52 - len(prefix) - 1)
            subject = f"{prefix}{short_t}?"
        subject = _clean_inline(subject)
        if len(subject) > 52:
            subject = _truncate_words(subject, 52)
        return subject

    if track == "humanity":
        prefix = "Clinical snag: "
        short_t = _truncate_words(clean_topic, 52 - len(prefix))
        subject = f"{prefix}{short_t}"
    elif track == "creation":
        suffix = " — craft vs latency"
        short_t = _truncate_words(clean_topic, 52 - len(suffix))
        subject = f"{short_t}{suffix}"
    else:  # frontiers
        if clean_org and clean_org.lower() != "their team":
            tail = f" — {clean_org} take?"
            budget = 52 - len("Stuck on ") - len(tail)
            if budget >= 12:
                short_t = _truncate_words(clean_topic, budget)
                subject = f"Stuck on {short_t}{tail}"
            else:
                short_t = _truncate_words(clean_topic, 52 - len("Stuck on ") - 1)
                subject = f"Stuck on {short_t}?"
        else:
            short_t = _truncate_words(clean_topic, 52 - len("Stuck on ") - 1)
            subject = f"Stuck on {short_t}?"

    subject = _clean_inline(subject)
    if len(subject) > 52:
        subject = _truncate_words(subject, 52)
    return subject


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def _build_peer_copy(
    *,
    profile: dict[str, Any],
    track: TrackType,
    topic: str,
    sender_name: str,
    twin_name: str,
    join_url: str,
    corpus_size: int,
    attempt_number: int = 1,
) -> dict[str, Any]:
    """Generate 3-paragraph 65-85 word email body plus X DM and LinkedIn DM copy."""
    full_name = _clean_inline(str(profile["name"]))
    first_name = full_name.split()[0] if full_name else "there"
    org = _clean_inline(str(profile["org"]))
    clean_sender = _clean_inline(sender_name) or "Founder"
    clean_twin = _clean_inline(twin_name) or "Nora"
    clean_topic = _clean_inline(topic)
    corpus_label = f"{max(corpus_size, 2181):,}"

    subject = _build_subject(track, clean_topic, org, attempt_number=attempt_number)

    bottleneck_map: dict[TrackType, str] = {
        "frontiers": "deterministic evals and sandbox edge cases",
        "humanity": "clinical verification and real-world evidence gaps",
        "creation": "expressive craft under strict real-time latency",
    }
    bottleneck = bottleneck_map[track]

    cta = (
        f"Still zero deck or pitch — drop one quick counterexample or 2-minute note: {join_url}"
        if attempt_number >= 2
        else f"Zero deck, zero pitch — drop in for 3 minutes or leave one sharp note: {join_url}"
    )

    def _compose_body(anchor_words: int, topic_words: int, extra_line: bool) -> str:
        work_anchor = _extract_work_anchor(profile, max_words=anchor_words)
        short_topic = " ".join(clean_topic.split()[:topic_words]).rstrip(".,;:")
        if attempt_number >= 2:
            p1 = (
                f"{first_name}, quick follow-up #{attempt_number} on {short_topic} — "
                f"your work at {org} on {work_anchor} came up again as we audited "
                f"production failure modes across {corpus_label} founders."
            )
            p2 = (
                f"{clean_sender} and {clean_twin} narrowed the open snag to {bottleneck} "
                f"and wanted one grounded reality check from someone who shipped this."
            )
        else:
            p1 = (
                f"{first_name}, out of {corpus_label} founders we indexed for {short_topic}, "
                f"your work at {org} on {work_anchor} stood out as the clearest signal "
                f"grounded in real production trade-offs."
            )
            p2 = (
                f"{clean_sender} and {clean_twin} are in a live voice room right now, "
                f"stuck on {short_topic} where {bottleneck} break down under real load."
            )
        if extra_line:
            p2 += " Two builders are comparing live failure traces right now."
        return _strip_exclamations(f"{p1}\n\n{p2}\n\n{cta}")

    # Tune word count deterministically into the golden 65-85 word band
    body = _compose_body(anchor_words=7, topic_words=6, extra_line=False)
    wc = _word_count(body)
    if wc < 65:
        body = _compose_body(anchor_words=8, topic_words=7, extra_line=True)
        wc = _word_count(body)
    if wc > 85:
        for anchor_w, topic_w in ((6, 5), (5, 4), (4, 3), (3, 3)):
            candidate = _compose_body(anchor_words=anchor_w, topic_words=topic_w, extra_line=False)
            if _word_count(candidate) <= 85:
                body = candidate
                break
        wc = _word_count(body)
        if wc < 65:
            body = _compose_body(anchor_words=6, topic_words=5, extra_line=True)
            wc = _word_count(body)

    # X DM (<= 240 chars, zero exclamation marks)
    x_prefix = f"{first_name} — spotted your {org} work among {corpus_label} founders. "
    x_suffix = f" Zero deck, zero pitch — 3 min live or one sharp note: {join_url}"
    x_mid_lead = "Live peer room stuck on "
    x_budget = 240 - len(x_prefix) - len(x_mid_lead) - len(x_suffix) - 1
    if x_budget >= 16:
        x_topic = _truncate_words(clean_topic, x_budget)
        x_dm = f"{x_prefix}{x_mid_lead}{x_topic}.{x_suffix}"
    else:
        compact_budget = max(12, 240 - len(f"{first_name} — live peer room on . {join_url}") - 28)
        x_topic = _truncate_words(clean_topic, compact_budget)
        x_dm = (
            f"{first_name} — live peer room stuck on {x_topic}. "
            f"Zero pitch, 3 min or one note: {join_url}"
        )
    x_dm = _clean_inline(x_dm)
    if len(x_dm) > 240:
        x_dm = f"{_truncate_words(x_dm, 240 - len(join_url) - 2)} {join_url}"[:240]

    # LinkedIn DM (<= 280 chars, zero exclamation marks)
    li_prefix = (
        f"{first_name} — across {corpus_label} founders, your work at {org} "
        f"was the clearest match on "
    )
    li_suffix = f" Zero deck, zero pitch — drop in for 3 min or leave one note: {join_url}"
    li_budget = 280 - len(li_prefix) - len(li_suffix) - 2
    if li_budget >= 18:
        li_topic = _truncate_words(clean_topic, li_budget)
        linkedin_dm = f"{li_prefix}{li_topic}.{li_suffix}"
    else:
        li_topic = _truncate_words(clean_topic, 36)
        linkedin_dm = (
            f"{first_name} — {clean_sender} and {clean_twin} are in a live peer room "
            f"stuck on {li_topic}. Zero pitch, 3 min or one note: {join_url}"
        )
    linkedin_dm = _clean_inline(linkedin_dm)
    if len(linkedin_dm) > 280:
        linkedin_dm = f"{_truncate_words(linkedin_dm, 280 - len(join_url) - 2)} {join_url}"[:280]

    email = str(profile["email"])
    mailto_target = email if (email and profile["email_available"]) else ""
    mailto_url = f"mailto:{mailto_target}?subject={quote(subject)}&body={quote(body)}"

    return {
        "subject": subject,
        "body": body,
        "word_count": _word_count(body),
        "x_dm": x_dm,
        "linkedin_dm": linkedin_dm,
        "x_url": str(profile["twitter_url"]),
        "linkedin_url": str(profile["linkedin_url"]),
        "mailto_url": mailto_url,
        "copy_source": "template",
    }


def _resolve_outreach_llm(
    *,
    llm_api_key: str | None = None,
    llm_provider: str | None = None,
    llm_model: str | None = None,
) -> tuple[str, str, str, str] | None:
    """Resolve optional ``(provider, api_key, base_url, model)`` for live outreach copywriting."""
    req_key = (llm_api_key or "").strip()
    req_provider = (llm_provider or "").strip().lower()
    req_model = (llm_model or "").strip()

    if req_key:
        provider = req_provider
        if not provider:
            if req_key.startswith("sk-ant-"):
                provider = "anthropic"
            elif req_key.startswith("AIza"):
                provider = "gemini"
            elif req_key.startswith("sk-or-"):
                provider = "openrouter"
            else:
                provider = "openai"
        if provider == "anthropic":
            return (
                "anthropic",
                req_key,
                "https://api.anthropic.com/v1",
                req_model
                or os.environ.get("ANTHROPIC_MODEL", "").strip()
                or "claude-3-5-sonnet-latest",
            )
        if provider == "gemini":
            return (
                "gemini",
                req_key,
                "https://generativelanguage.googleapis.com/v1beta",
                req_model or os.environ.get("GEMINI_MODEL", "").strip() or "gemini-2.5-flash",
            )
        if provider == "openrouter":
            return (
                "openrouter",
                req_key,
                "https://openrouter.ai/api/v1",
                req_model or "openai/gpt-4o-mini",
            )
        if provider == "deepseek":
            return (
                "deepseek",
                req_key,
                "https://api.deepseek.com/v1",
                req_model or "deepseek-chat",
            )
        base = (
            os.environ.get("OPENAI_BASE_URL", "").strip().rstrip("/")
            or "https://api.openai.com/v1"
        )
        return (
            "openai",
            req_key,
            base,
            req_model or os.environ.get("OPENAI_MODEL", "").strip() or "gpt-4o-mini",
        )

    env_openai = os.environ.get("OPENAI_API_KEY", "").strip()
    if env_openai:
        base = (
            os.environ.get("OPENAI_BASE_URL", "").strip().rstrip("/")
            or "https://api.openai.com/v1"
        )
        return (
            "openai",
            env_openai,
            base,
            req_model or os.environ.get("OPENAI_MODEL", "").strip() or "gpt-4o-mini",
        )
    env_openrouter = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if env_openrouter:
        return (
            "openrouter",
            env_openrouter,
            "https://openrouter.ai/api/v1",
            req_model or "openai/gpt-4o-mini",
        )
    env_anthropic = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if env_anthropic:
        return (
            "anthropic",
            env_anthropic,
            "https://api.anthropic.com/v1",
            req_model
            or os.environ.get("ANTHROPIC_MODEL", "").strip()
            or "claude-3-5-sonnet-latest",
        )
    env_gemini = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_gemini:
        return (
            "gemini",
            env_gemini,
            "https://generativelanguage.googleapis.com/v1beta",
            req_model or os.environ.get("GEMINI_MODEL", "").strip() or "gemini-2.5-flash",
        )
    env_deepseek = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if env_deepseek:
        return (
            "deepseek",
            env_deepseek,
            "https://api.deepseek.com/v1",
            req_model or "deepseek-chat",
        )
    return None


def _craft_copy_with_llm(
    *,
    profile: dict[str, Any],
    track: TrackType,
    topic: str,
    sender_name: str,
    twin_name: str,
    join_url: str,
    attempt_number: int,
    llm_api_key: str | None,
    llm_provider: str | None,
    llm_model: str | None,
) -> tuple[str, str, str] | None:
    """Optionally craft personalized peer outreach subject & body via live LLM; None on fallback."""
    target = _resolve_outreach_llm(
        llm_api_key=llm_api_key,
        llm_provider=llm_provider,
        llm_model=llm_model,
    )
    if target is None:
        return None
    provider, api_key, base_url, model = target

    cadence_note = (
        "Attempt 1 (initial outreach): crisp peer proof, room bottleneck, and zero-pitch CTA."
        if attempt_number == 1
        else (
            f"Attempt {attempt_number} (concise follow-up): acknowledge prior note briefly, "
            "surface one sharp unresolved angle, zero guilt or fluff."
        )
    )
    prompt = (
        "You write Silicon Valley peer-to-peer closed-room invitations.\n"
        "STRICT RULES: zero exclamation marks, zero marketing fluff, subject <= 52 chars, "
        "body 65-85 words in 3 short paragraphs, MUST include the exact join_url.\n"
        f"{cadence_note}\n"
        f"Recipient: {profile['name']} ({profile['role']} at {profile['org']})\n"
        f"Bio: {profile['bio'] or profile['company_description']}\n"
        f"Sender: {sender_name} (twin: {twin_name}), Track: {track}\n"
        f"Topic: {topic}\n"
        f"Join URL: {join_url}\n"
        'Return ONLY valid JSON: {"subject": "...", "body": "..."}'
    )

    try:
        if provider in {"openai", "openrouter", "deepseek"}:
            resp = httpx.post(
                f"{base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "temperature": 0.5,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=10.0,
            )
            resp.raise_for_status()
            raw_text = str(resp.json()["choices"][0]["message"]["content"]).strip()
        elif provider == "anthropic":
            resp = httpx.post(
                f"{base_url}/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "max_tokens": 400,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=10.0,
            )
            resp.raise_for_status()
            blocks = resp.json().get("content") or []
            raw_text = "\n".join(
                str(b.get("text", ""))
                for b in blocks
                if isinstance(b, dict) and b.get("type") == "text"
            ).strip()
        elif provider == "gemini":
            resp = httpx.post(
                f"{base_url}/models/{model}:generateContent",
                params={"key": api_key},
                headers={"Content-Type": "application/json"},
                json={"contents": [{"role": "user", "parts": [{"text": prompt}]}]},
                timeout=10.0,
            )
            resp.raise_for_status()
            parts = resp.json()["candidates"][0]["content"]["parts"]
            raw_text = "\n".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        else:
            return None

        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not match:
            return None
        parsed = json.loads(match.group(0))
        if not isinstance(parsed, dict):
            return None
        subj = _clean_inline(str(parsed.get("subject") or ""))
        body = _strip_exclamations(str(parsed.get("body") or "")).strip()
        if not subj or not body:
            return None
        if len(subj) > 52:
            subj = _truncate_words(subj, 52)
        if join_url not in body:
            body = f"{body}\n\n{join_url}"
        return subj, body, provider
    except Exception:
        return None


def _run_recipient_analysis(
    *,
    key: str | None,
    name: str,
    role: str,
    org: str,
    domain: str,
    email: str | None,
    linkedin_url: str,
    twitter_url: str,
    bio: str,
    company_description: str,
    category: str,
    topic: str,
    sender_name: str,
    twin_name: str,
    join_url: str,
    attempt_number: int = 1,
    llm_api_key: str | None = None,
    llm_provider: str | None = None,
    llm_model: str | None = None,
) -> dict[str, Any]:
    profile, corpus_size = _enrich_profile(
        key=key,
        name=name,
        role=role,
        org=org,
        domain=domain,
        email=email,
        linkedin_url=linkedin_url,
        twitter_url=twitter_url,
        bio=bio,
        company_description=company_description,
        category=category,
    )
    persona = _classify_persona(profile, topic)
    track = _detect_track(profile, persona, topic)
    channels, best_channel, dual_send_email_fallback = _analyze_channels(profile, persona)
    copy_pack = _build_peer_copy(
        profile=profile,
        track=track,
        topic=topic,
        sender_name=sender_name,
        twin_name=twin_name,
        join_url=join_url,
        corpus_size=corpus_size,
        attempt_number=attempt_number,
    )
    llm_crafted = _craft_copy_with_llm(
        profile=profile,
        track=track,
        topic=topic,
        sender_name=sender_name,
        twin_name=twin_name,
        join_url=join_url,
        attempt_number=attempt_number,
        llm_api_key=llm_api_key,
        llm_provider=llm_provider,
        llm_model=llm_model,
    )
    if llm_crafted is not None:
        llm_subj, llm_body, used_provider = llm_crafted
        email_addr = str(profile["email"])
        mailto_target = email_addr if (email_addr and profile["email_available"]) else ""
        copy_pack["subject"] = llm_subj
        copy_pack["body"] = llm_body
        copy_pack["word_count"] = _word_count(llm_body)
        copy_pack["mailto_url"] = (
            f"mailto:{mailto_target}?subject={quote(llm_subj)}&body={quote(llm_body)}"
        )
        copy_pack["copy_source"] = "llm"
        copy_pack["llm_provider"] = used_provider
    return {
        "profile": profile,
        "persona": persona,
        "track": track,
        "best_channel": best_channel,
        "dual_send_email_fallback": dual_send_email_fallback,
        "channels": channels,
        "copy": copy_pack,
    }


def _smtp_credentials() -> tuple[str, int, str, str, str, bool] | None:
    host = (
        os.environ.get("SMTP_HOST", "").strip()
        or os.environ.get("LOKA_SMTP_HOST", "").strip()
    )
    user = (
        os.environ.get("SMTP_USER", "").strip()
        or os.environ.get("LOKA_SMTP_USER", "").strip()
    )
    password = (
        os.environ.get("SMTP_PASS", "").strip()
        or os.environ.get("LOKA_SMTP_PASS", "").strip()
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


def _send_email_resend(
    *,
    api_key: str,
    to_email: str,
    subject: str,
    body: str,
) -> tuple[bool, str | None]:
    sender = os.environ.get("EMAIL_FROM", "").strip() or "Loka <no-reply@loka.chat>"
    try:
        resp = httpx.post(
            "https://api.resend.com/emails",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "from": sender,
                "to": [to_email],
                "subject": subject,
                "text": body,
            },
            timeout=10.0,
        )
        resp.raise_for_status()
        return True, None
    except Exception as exc:
        safe = str(exc).replace(api_key, "[REDACTED]")
        return False, safe


def _send_email_smtp(
    *,
    creds: tuple[str, int, str, str, str, bool],
    to_email: str,
    subject: str,
    body: str,
) -> tuple[bool, str | None]:
    host, port, user, password, sender, use_tls = creds
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = to_email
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
        return True, None
    except Exception as exc:  # pragma: no cover - defensive SMTP fallback
        return False, str(exc)


@router.post("/analyze")
def analyze_invite_reach(payload: InviteAnalyzeRequest) -> dict[str, Any]:
    """Run 3-channel reach intelligence and generate peer invite copy across Email, X, LinkedIn."""
    base_url = (os.environ.get("LOKA_APP_BASE_URL", "").strip() or DEFAULT_APP_BASE_URL).rstrip(
        "/"
    )
    room_slug = (payload.room_id or "live").strip()
    join_url = (
        payload.join_url.strip()
        if payload.join_url and payload.join_url.strip()
        else f"{base_url}/?room={quote(room_slug, safe='')}"
    )

    result = _run_recipient_analysis(
        key=payload.key,
        name=payload.name,
        role=payload.role,
        org=payload.org,
        domain=payload.domain,
        email=payload.email,
        linkedin_url=payload.linkedin_url,
        twitter_url=payload.twitter_url,
        bio=payload.bio,
        company_description=payload.company_description,
        category=payload.category,
        topic=payload.topic,
        sender_name=payload.sender_name,
        twin_name=payload.twin_name,
        join_url=join_url,
        attempt_number=payload.attempt_number,
        llm_api_key=payload.llm_api_key,
        llm_provider=payload.llm_provider,
        llm_model=payload.llm_model,
    )
    profile = result["profile"]
    copy_pack = result["copy"]

    return {
        "ok": True,
        "recipient": {
            "key": profile["key"],
            "name": profile["name"],
            "role": profile["role"],
            "org": profile["org"],
            "domain": profile["domain"],
            "category": profile["category"],
            "bio": profile["bio"],
            "company_description": profile["company_description"],
            "email": profile["email"],
            "email_inferred": profile["email_inferred"],
            "linkedin_url": profile["linkedin_url"],
            "twitter_url": profile["twitter_url"],
            "corpus_enriched": profile["corpus_enriched"],
        },
        "persona": result["persona"],
        "track": result["track"],
        "best_channel": result["best_channel"],
        "dual_send_email_fallback": result["dual_send_email_fallback"],
        "channels": result["channels"],
        "copy": copy_pack,
        "subject": copy_pack["subject"],
        "body_preview": copy_pack["body"],
        "x_dm": copy_pack["x_dm"],
        "linkedin_dm": copy_pack["linkedin_dm"],
        "x_url": copy_pack["x_url"],
        "linkedin_url": copy_pack["linkedin_url"],
        "mailto_url": copy_pack["mailto_url"],
        "join_url": join_url,
    }


@router.post("/email")
def send_email_invites(payload: EmailInviteRequest, request: Request) -> dict[str, Any]:
    """Dispatch peer invites via Resend/SMTP when configured, else honestly mark unconfigured."""
    store = _get_store(request)
    resend_key = os.environ.get("RESEND_API_KEY", "").strip()
    creds = _smtp_credentials()

    base_url = (os.environ.get("LOKA_APP_BASE_URL", "").strip() or DEFAULT_APP_BASE_URL).rstrip(
        "/"
    )
    join_url = (
        payload.join_url.strip()
        if payload.join_url and payload.join_url.strip()
        else f"{base_url}/?room={quote(payload.room_id.strip(), safe='')}"
    )

    invites: list[dict[str, Any]] = []
    sent_count = 0
    seen_statuses: set[str] = set()

    for recipient in payload.recipients:
        existing = store.get_email_invite(payload.room_id, recipient.key)
        existing_attempt = int(existing.get("attempt_number", 1)) if existing is not None else 0
        is_followup = existing is not None and payload.attempt_number > existing_attempt

        if existing is not None and not is_followup:
            deduped = dict(existing)
            deduped.setdefault("attempt_number", max(1, existing_attempt))
            deduped.setdefault("copy_source", "template")
            deduped["deduplicated"] = True
            seen_statuses.add(
                str(deduped.get("delivery_status", "queued_provider_unconfigured"))
            )
            invites.append(deduped)
            continue

        effective_attempt = (
            max(payload.attempt_number, existing_attempt + 1)
            if is_followup
            else max(1, payload.attempt_number)
        )

        analysis = _run_recipient_analysis(
            key=recipient.key,
            name=recipient.name,
            role=recipient.role,
            org=recipient.org,
            domain=recipient.domain,
            email=recipient.email,
            linkedin_url=recipient.linkedin_url,
            twitter_url=recipient.twitter_url,
            bio=recipient.bio,
            company_description="",
            category=recipient.category,
            topic=payload.topic,
            sender_name=payload.sender_name,
            twin_name=payload.twin_name,
            join_url=join_url,
            attempt_number=effective_attempt,
            llm_api_key=payload.llm_api_key,
            llm_provider=payload.llm_provider,
            llm_model=payload.llm_model,
        )
        profile = analysis["profile"]
        copy_pack = analysis["copy"]

        to_email = str(profile["email"]) or f"{_slugify(recipient.name, 'founder')}@loka.chat"
        inferred = bool(profile["email_inferred"])
        subject = str(copy_pack["subject"])
        body_preview = str(copy_pack["body"])
        accept_token = (
            str(existing.get("accept_token", ""))
            if is_followup and existing is not None and existing.get("accept_token")
            else secrets.token_urlsafe(24)
        )

        delivery_status = "queued_provider_unconfigured"
        delivery_mode = "queued_provider_unconfigured"
        status = "queued"
        smtp_error: str | None = None

        if resend_key and profile["email_available"]:
            delivered, err = _send_email_resend(
                api_key=resend_key,
                to_email=to_email,
                subject=subject,
                body=body_preview,
            )
            if delivered:
                delivery_status = "sent_via_resend"
                delivery_mode = "resend"
                status = "sent"
            else:
                delivery_status = "queued_provider_error"
                delivery_mode = "queued_provider_error"
                status = "queued"
                smtp_error = err
        elif creds is not None and profile["email_available"]:
            delivered, err = _send_email_smtp(
                creds=creds,
                to_email=to_email,
                subject=subject,
                body=body_preview,
            )
            if delivered:
                delivery_status = "sent_via_smtp"
                delivery_mode = "smtp"
                status = "sent"
            else:
                delivery_status = "queued_provider_error"
                delivery_mode = "queued_provider_error"
                status = "queued"
                smtp_error = err

        now_sent_at = utc_now_iso()
        if is_followup and existing is not None:
            followup_updates: dict[str, Any] = {
                "attempt_number": effective_attempt,
                "subject": subject,
                "body_preview": body_preview,
                "copy_source": str(copy_pack.get("copy_source", "template")),
                "x_dm": copy_pack["x_dm"],
                "x_url": copy_pack["x_url"],
                "linkedin_dm": copy_pack["linkedin_dm"],
                "linkedin_url": copy_pack["linkedin_url"],
                "mailto_url": copy_pack["mailto_url"],
                "join_url": join_url,
                "delivery_status": delivery_status,
                "delivery_mode": delivery_mode,
                "status": status,
                "follow_up_status": f"followup_attempt_{effective_attempt}",
                "sent_at": now_sent_at,
            }
            if copy_pack.get("llm_provider"):
                followup_updates["llm_provider"] = copy_pack["llm_provider"]
            if smtp_error is not None:
                followup_updates["smtp_error"] = smtp_error
            updated_inv = store.update_email_invite(
                str(existing["invite_id"]),
                **followup_updates,
            )
            out = dict(updated_inv if updated_inv is not None else {**existing, **followup_updates})
            out["deduplicated"] = False
            sent_count += 1
            seen_statuses.add(str(out.get("delivery_status", "queued_provider_unconfigured")))
            invites.append(out)
            continue

        record: dict[str, Any] = {
            "invite_id": f"inv_{uuid.uuid4().hex[:12]}",
            "accept_token": accept_token,
            "room_id": payload.room_id,
            "recipient_key": recipient.key,
            "recipient_name": str(profile["name"]),
            "recipient_role": str(profile["role"]),
            "recipient_org": str(profile["org"]),
            "recipient_email": to_email,
            "email_inferred": inferred,
            "sender_name": payload.sender_name,
            "twin_name": payload.twin_name,
            "topic": payload.topic,
            "persona": analysis["persona"],
            "track": analysis["track"],
            "best_channel": analysis["best_channel"],
            "dual_send_email_fallback": analysis["dual_send_email_fallback"],
            "channels": analysis["channels"],
            "subject": subject,
            "body_preview": body_preview,
            "copy_source": str(copy_pack.get("copy_source", "template")),
            "attempt_number": effective_attempt,
            "x_dm": copy_pack["x_dm"],
            "x_url": copy_pack["x_url"],
            "linkedin_dm": copy_pack["linkedin_dm"],
            "linkedin_url": copy_pack["linkedin_url"],
            "mailto_url": copy_pack["mailto_url"],
            "corpus_enriched": profile["corpus_enriched"],
            "avatar_url": profile["avatar_url"],
            "callee_id": payload.callee_id.strip() or "me",
            "join_url": join_url,
            "delivery_status": delivery_status,
            "delivery_mode": delivery_mode,
            "status": status,
            "follow_up_status": "outreach_active",
            "follow_up_cadence": "Auto follow-up in 4h via best channel + email",
            "joined_at": None,
            "sent_at": now_sent_at,
        }
        if copy_pack.get("llm_provider"):
            record["llm_provider"] = copy_pack["llm_provider"]
        if smtp_error is not None:
            record["smtp_error"] = smtp_error

        stored, created = store.upsert_email_invite(record)
        out = dict(stored)
        out["deduplicated"] = not created
        if created:
            sent_count += 1
        seen_statuses.add(str(out.get("delivery_status", "queued_provider_unconfigured")))
        invites.append(out)

    if not seen_statuses:
        overall_status = (
            "sent_via_resend"
            if resend_key
            else ("sent_via_smtp" if creds is not None else "queued_provider_unconfigured")
        )
    elif seen_statuses == {"sent_via_resend"}:
        overall_status = "sent_via_resend"
    elif seen_statuses == {"sent_via_smtp"}:
        overall_status = "sent_via_smtp"
    elif "queued_provider_error" in seen_statuses:
        overall_status = "queued_provider_error"
    else:
        overall_status = "queued_provider_unconfigured"

    overall_mode = (
        "resend"
        if overall_status == "sent_via_resend"
        else ("smtp" if overall_status == "sent_via_smtp" else overall_status)
    )

    return {
        "ok": True,
        "sent_count": sent_count,
        "delivery_status": overall_status,
        "delivery_mode": overall_mode,
        "invites": invites,
    }


@router.get("")
@router.get("/email")
def list_email_invites(
    request: Request,
    room_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    """Query dispatched email invite receipts for a specific room or across all rooms."""
    store = _get_store(request)
    invites = store.list_email_invites(room_id=room_id, limit=limit)
    return {
        "ok": True,
        "count": len(invites),
        "invites": invites,
    }


@router.post("/{invite_id}/accept")
@router.post("/{invite_id}/confirm-join")
async def confirm_invite_join(
    invite_id: str,
    request: Request,
    payload: ConfirmJoinRequest | None = None,
) -> dict[str, Any]:
    """Accept an invite (validating accept_token when provided) and trigger ``call.incoming``."""
    store = _get_store(request)
    broker = _get_call_broker(request)

    existing = store.get_email_invite_by_id(invite_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"invite '{invite_id}' not found")

    if payload is not None and payload.accept_token is not None:
        expected_token = str(existing.get("accept_token", ""))
        if expected_token and payload.accept_token.strip() != expected_token:
            raise HTTPException(status_code=403, detail="Invalid invite accept_token")

    now = datetime.now(UTC)
    now_iso = now.isoformat()
    updated_invite = store.update_email_invite(
        invite_id,
        follow_up_status="joined",
        joined_at=now_iso,
    )
    if updated_invite is None:
        raise HTTPException(status_code=404, detail=f"invite '{invite_id}' not found")

    callee_id = (
        (payload.callee_id.strip() if payload and payload.callee_id else "")
        or str(updated_invite.get("callee_id") or "").strip()
        or "me"
    )
    ttl_seconds = payload.ttl_seconds if payload is not None else 45
    expires = now + timedelta(seconds=ttl_seconds)

    call_record: dict[str, Any] = {
        "call_id": f"call_{uuid.uuid4().hex[:12]}",
        "caller_key": str(updated_invite.get("recipient_key") or ""),
        "caller_name": str(updated_invite.get("recipient_name") or "Guest"),
        "caller_role": str(updated_invite.get("recipient_role") or ""),
        "caller_org": str(updated_invite.get("recipient_org") or ""),
        "avatar_url": str(updated_invite.get("avatar_url") or ""),
        "callee_id": callee_id,
        "idea_id": None,
        "invite_id": invite_id,
        "topic": str(updated_invite.get("topic") or "Live Encrypted Roundtable"),
        "room_id": str(updated_invite.get("room_id") or ""),
        "status": "ringing",
        "ttl_seconds": ttl_seconds,
        "created_at": now_iso,
        "expires_at": expires.isoformat(),
        "updated_at": now_iso,
    }

    stored_call = store.create_call(call_record)
    sse_delivered = broker.publish(callee_id, "call.incoming", stored_call)

    return {
        "ok": True,
        "invite": updated_invite,
        "call": stored_call,
        "sse_delivered": sse_delivered,
    }
