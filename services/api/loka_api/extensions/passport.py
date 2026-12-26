"""Database-backed Trust Passport & tiered credit-limit ledger (zero fabricated seed stats)."""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any, Literal

from fastapi import APIRouter, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field

from .storage import ExtensionStore, utc_now_iso

router = APIRouter(prefix="/api/v1/passport", tags=["passport"])

GENESIS_HASH = "0" * 64
BASE_UNVERIFIED_CREDIT_LIMIT_USD = 5000.0
TIER_1_CREDIT_LIMIT_USD = 15000.0  # 3x baseline after first verified fulfillment

VerificationStatus = Literal["fulfilled_on_time", "fulfilled_late", "disputed", "defaulted"]


class CreateCommitmentRequest(BaseModel):
    account_id: str | None = None
    user_id: str | None = None
    counterparty: str = Field(..., min_length=1)
    amount_usd: float = Field(..., gt=0)
    criterion: str = Field(..., min_length=1)
    due_date: str = Field(..., min_length=1)
    predicted_prob: float = Field(default=0.85, ge=0.0, le=1.0)


class VerifyCommitmentRequest(BaseModel):
    status: VerificationStatus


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


def _compute_commitment_digest(
    *,
    commitment_id: str,
    account_id: str,
    counterparty: str,
    amount_usd: float,
    criterion: str,
    due_date: str,
    status: str,
    predicted_prob: float,
    prev_hash: str,
    created_at: str,
    resolved_at: str | None,
) -> str:
    payload = {
        "commitment_id": commitment_id,
        "account_id": account_id,
        "counterparty": counterparty,
        "amount_usd": round(amount_usd, 2),
        "criterion": criterion,
        "due_date": due_date,
        "status": status,
        "predicted_prob": round(predicted_prob, 6),
        "prev_hash": prev_hash,
        "created_at": created_at,
        "resolved_at": resolved_at,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _compute_passport_state(
    account_id: str,
    commitments: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute honest passport stats & tiered credit limit strictly from SQLite ledger rows."""
    fulfilled_count = 0
    fulfilled_on_time_count = 0
    fulfilled_late_count = 0
    disputed_count = 0
    defaulted_count = 0
    open_count = 0
    verified_volume_usd = 0.0
    verified_counterparties: set[str] = set()
    brier_terms: list[float] = []

    tier = 0
    on_time_streak = 0
    unlocked_tier_1 = False

    resolved_rows = [c for c in commitments if c["status"] != "open"]
    resolved_rows.sort(key=lambda c: (str(c.get("resolved_at") or ""), int(c.get("seq", 0))))

    for row in commitments:
        st = str(row["status"])
        if st == "open":
            open_count += 1
        elif st == "fulfilled_on_time":
            fulfilled_count += 1
            fulfilled_on_time_count += 1
            verified_volume_usd += float(row["amount_usd"])
            verified_counterparties.add(str(row["counterparty"]).strip().lower())
        elif st == "fulfilled_late":
            fulfilled_count += 1
            fulfilled_late_count += 1
            verified_volume_usd += float(row["amount_usd"])
            verified_counterparties.add(str(row["counterparty"]).strip().lower())
        elif st == "disputed":
            disputed_count += 1
        elif st == "defaulted":
            defaulted_count += 1

    for row in resolved_rows:
        st = str(row["status"])
        prob = float(row["predicted_prob"])
        if st == "fulfilled_on_time":
            brier_terms.append((prob - 1.0) ** 2)
            if not unlocked_tier_1:
                tier = 1
                unlocked_tier_1 = True
            on_time_streak += 1
            if on_time_streak % 5 == 0:
                tier += 1
        elif st == "fulfilled_late":
            brier_terms.append((prob - 0.7) ** 2)
            if not unlocked_tier_1:
                tier = 1
                unlocked_tier_1 = True
            on_time_streak = 0
        elif st == "disputed":
            brier_terms.append((prob - 0.25) ** 2)
            on_time_streak = 0
        elif st == "defaulted":
            brier_terms.append((prob - 0.0) ** 2)
            on_time_streak = 0
            tier = max(0, tier - 2)

    credit_limit_usd = (
        BASE_UNVERIFIED_CREDIT_LIMIT_USD
        if tier == 0
        else TIER_1_CREDIT_LIMIT_USD * (2 ** (tier - 1))
    )
    single_tx_cap_usd = round(min(credit_limit_usd, verified_volume_usd * 0.30), 2)
    brier_score = round(sum(brier_terms) / len(brier_terms), 4) if brier_terms else None
    chain_head_hash = (
        str(commitments[-1]["digest_sha256"]) if commitments else GENESIS_HASH
    )

    return {
        "account_id": account_id,
        "tier": tier,
        "credit_limit_usd": round(credit_limit_usd, 2),
        "single_tx_cap_usd": single_tx_cap_usd,
        "base_credit_limit_usd": BASE_UNVERIFIED_CREDIT_LIMIT_USD,
        "verified_volume_usd": round(verified_volume_usd, 2),
        "total_commitments": len(commitments),
        "open_commitments": open_count,
        "fulfilled_count": fulfilled_count,
        "fulfilled_on_time_count": fulfilled_on_time_count,
        "fulfilled_late_count": fulfilled_late_count,
        "disputed_count": disputed_count,
        "defaulted_count": defaulted_count,
        "on_time_streak": on_time_streak,
        "unique_counterparties": len(verified_counterparties),
        "brier_score": brier_score,
        "chain_head_hash": chain_head_hash,
        "commitments": commitments,
    }


@router.get("")
@router.get("/me")
def get_passport_me(
    request: Request,
    account_id: str | None = Query(default=None),
    user_id: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Compute and return the user's real database-backed Trust Passport state."""
    store = _get_store(request)
    resolved_account = _resolve_account_id(
        store,
        account_id=account_id,
        user_id=user_id,
        authorization=authorization,
    )
    commitments = store.list_passport_commitments(resolved_account)
    passport = _compute_passport_state(resolved_account, commitments)
    return {
        "ok": True,
        "passport": passport,
    }


@router.post("/commitments")
def create_commitment(
    payload: CreateCommitmentRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Append a verifiable SHA-256 chained commitment to SQLite."""
    store = _get_store(request)
    resolved_account = _resolve_account_id(
        store,
        account_id=payload.account_id,
        user_id=payload.user_id,
        authorization=authorization,
    )
    prev = store.get_last_passport_commitment(resolved_account)
    prev_hash = str(prev["digest_sha256"]) if prev is not None else GENESIS_HASH

    commitment_id = f"cmt_{uuid.uuid4().hex[:12]}"
    created_at = utc_now_iso()
    digest = _compute_commitment_digest(
        commitment_id=commitment_id,
        account_id=resolved_account,
        counterparty=payload.counterparty.strip(),
        amount_usd=payload.amount_usd,
        criterion=payload.criterion.strip(),
        due_date=payload.due_date.strip(),
        status="open",
        predicted_prob=payload.predicted_prob,
        prev_hash=prev_hash,
        created_at=created_at,
        resolved_at=None,
    )

    stored = store.create_passport_commitment(
        {
            "commitment_id": commitment_id,
            "account_id": resolved_account,
            "counterparty": payload.counterparty.strip(),
            "amount_usd": round(payload.amount_usd, 2),
            "criterion": payload.criterion.strip(),
            "due_date": payload.due_date.strip(),
            "status": "open",
            "predicted_prob": payload.predicted_prob,
            "prev_hash": prev_hash,
            "digest_sha256": digest,
            "created_at": created_at,
            "resolved_at": None,
        }
    )
    commitments = store.list_passport_commitments(resolved_account)
    passport = _compute_passport_state(resolved_account, commitments)
    return {
        "ok": True,
        "commitment": stored,
        "passport": passport,
    }


@router.post("/commitments/{commitment_id}/verify")
def verify_commitment(
    commitment_id: str,
    payload: VerifyCommitmentRequest,
    request: Request,
) -> dict[str, Any]:
    """Verify a commitment outcome, recompute its SHA-256 digest, and return updated tier."""
    store = _get_store(request)
    existing = store.get_passport_commitment(commitment_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"commitment '{commitment_id}' not found")

    resolved_at = utc_now_iso()
    new_digest = _compute_commitment_digest(
        commitment_id=str(existing["commitment_id"]),
        account_id=str(existing["account_id"]),
        counterparty=str(existing["counterparty"]),
        amount_usd=float(existing["amount_usd"]),
        criterion=str(existing["criterion"]),
        due_date=str(existing["due_date"]),
        status=payload.status,
        predicted_prob=float(existing["predicted_prob"]),
        prev_hash=str(existing["prev_hash"]),
        created_at=str(existing["created_at"]),
        resolved_at=resolved_at,
    )

    updated = store.update_passport_commitment(
        commitment_id,
        status=payload.status,
        resolved_at=resolved_at,
        digest_sha256=new_digest,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"commitment '{commitment_id}' not found")

    account_id = str(updated["account_id"])
    commitments = store.list_passport_commitments(account_id)
    passport = _compute_passport_state(account_id, commitments)
    return {
        "ok": True,
        "commitment": updated,
        "passport": passport,
    }
