"""Production Boardy x Meta Muse REST APIs: Capabilities, Bilateral Profile, Intros & Inbound Email Lifecycle.

Exposes:
- ``GET  /api/v1/canvas/capabilities`` — Honest live/reserved status of every built-in & external port.
- ``GET  /api/v1/canvas/profile`` & ``POST /api/v1/canvas/profile`` — Persist user profile into
  the bilateral opt-in network graph (``twin_network_profiles``).
- ``GET  /api/v1/canvas/intros`` — Persistent intro history joined with live email thread status.
- ``POST /api/v1/canvas/intros/{reception_id}/feedback`` — Calibrate future matching from feedback.
- ``POST /api/v1/canvas/intros/{reception_id}/withdraw`` — Withdraw pending Double Opt-In invite.
- ``GET  /api/v1/email/threads/{thread_id}`` & ``GET /api/v1/email/threads/by-reception/{reception_id}``
- ``POST /api/v1/email/inbound`` — Production inbound email webhook (Resend / Postmark / SendGrid / CF).
- ``POST /api/v1/email/inbound/simulate`` — Local/dev simulator for Reply-All, Move-to-BCC & Scheduling.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Literal

from fastapi import APIRouter, Header, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .boardy_email import (
    dispatch_boardy_dual_cc_intro,
    ensure_email_thread_schema,
    get_calendar_port_status,
    get_email_inbound_status,
    get_email_outbound_status,
    get_email_thread_snapshot,
    process_inbound_email,
    send_owner_reply_in_thread,
    verify_inbound_webhook_signature,
)
from .boardy_engine import (
    ensure_boardy_engine_schema,
    external_people_search_status,
    get_or_default_profile,
    record_intro_feedback,
    upsert_network_profile,
)
from .mcp_server import (
    WEEKLY_MOMENT_QUOTA,
    McpToolError,
    PublicResponseSanitizer,
    get_mcp_service,
    resolve_user_context,
)
from .people import get_people_corpus
from .storage import utc_now_iso

router = APIRouter(tags=["boardy-canvas-v1"])

_EMAIL_EXTRACT_RE = re.compile(r"([a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,})")


def _normalize_addr_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return _EMAIL_EXTRACT_RE.findall(raw)
    if isinstance(raw, list):
        out: list[str] = []
        for item in raw:
            if isinstance(item, str):
                out.extend(_EMAIL_EXTRACT_RE.findall(item))
            elif isinstance(item, dict):
                addr = str(item.get("email") or item.get("address") or "")
                out.extend(_EMAIL_EXTRACT_RE.findall(addr))
        return out
    return []


def _extract_single_email(raw: Any) -> str:
    found = _normalize_addr_list(raw)
    return found[0].lower() if found else str(raw or "").strip().lower()


def _llm_port_status() -> dict[str, Any]:
    providers = [
        ("openai", bool(os.environ.get("OPENAI_API_KEY", "").strip())),
        ("anthropic", bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())),
        ("gemini", bool(os.environ.get("GEMINI_API_KEY", "").strip())),
        ("deepseek", bool(os.environ.get("DEEPSEEK_API_KEY", "").strip())),
        ("openrouter", bool(os.environ.get("OPENROUTER_API_KEY", "").strip())),
        ("huggingface", bool(os.environ.get("HF_TOKEN", "").strip())),
    ]
    active = [name for name, ok in providers if ok]
    return {
        "configured": bool(active),
        "provider": active[0] if active else None,
        "env_vars": [
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GEMINI_API_KEY",
            "DEEPSEEK_API_KEY",
        ],
    }


def _google_oauth_port_status() -> dict[str, Any]:
    g_id = bool(os.environ.get("GOOGLE_OAUTH_CLIENT_ID", "").strip())
    g_sec = bool(os.environ.get("GOOGLE_OAUTH_CLIENT_SECRET", "").strip())
    privy = bool(os.environ.get("PRIVY_APP_ID", "").strip())
    return {
        "configured": (g_id and g_sec) or privy,
        "provider": "google_oauth" if (g_id and g_sec) else ("privy" if privy else None),
        "env_vars": ["GOOGLE_OAUTH_CLIENT_ID", "GOOGLE_OAUTH_CLIENT_SECRET", "PRIVY_APP_ID"],
    }


# ---------------------------------------------------------------------------
# 1. Honest System & External Port Capabilities Registry
# ---------------------------------------------------------------------------


@router.get("/api/v1/canvas/capabilities")
def get_canvas_capabilities(request: Request) -> dict[str, Any]:
    """Report real live capabilities and reserved external interface slots honestly."""
    service = get_mcp_service(request)
    ensure_boardy_engine_schema(service.store)
    ensure_email_thread_schema(service.store)

    records, _ = get_people_corpus()
    with service.store._lock:
        member_row = service.store._conn.execute(
            "SELECT COUNT(*) FROM twin_network_profiles WHERE discoverable = 1 AND matching_paused = 0"
        ).fetchone()
        thread_row = service.store._conn.execute(
            "SELECT COUNT(*) FROM intro_email_threads"
        ).fetchone()
    bilateral_members = int(member_row[0]) if member_row is not None else 0
    total_threads = int(thread_row[0]) if thread_row is not None else 0

    email_out = get_email_outbound_status()
    email_in = get_email_inbound_status()
    llm_port = _llm_port_status()
    people_search = external_people_search_status()
    calendar_port = get_calendar_port_status()
    oauth_port = _google_oauth_port_status()

    ports = [
        {
            "id": "email_outbound",
            "title": "分身居中发信（双人暖引荐）",
            "configured": email_out["configured"],
            "provider": email_out["provider"],
            "status_label": (
                f"已接入 {email_out['provider'].upper()} 实发"
                if email_out["configured"] and email_out["provider"]
                else "待接入发信密钥（当前存库预览）"
            ),
            "env_vars": email_out["env_vars"],
            "from_address": email_out["from_address"],
        },
        {
            "id": "email_inbound",
            "title": "入站邮件回信同步（Reply All / 密送退场）",
            "configured": email_in["configured"],
            "provider": "webhook" if email_in["configured"] else None,
            "status_label": (
                f"已监听 {email_in['inbound_domain']}"
                if email_in["configured"]
                else "已预留 /api/v1/email/inbound（待绑定域名 MX）"
            ),
            "env_vars": email_in["env_vars"],
            "webhook_path": email_in["webhook_path"],
        },
        {
            "id": "llm",
            "title": "实时大模型 4 轮分身核验",
            "configured": llm_port["configured"],
            "provider": llm_port["provider"],
            "status_label": (
                f"已接入 {llm_port['provider'].upper()} 实时推理"
                if llm_port["configured"] and llm_port["provider"]
                else "待接入大模型密钥（当前使用实据锚定核验）"
            ),
            "env_vars": llm_port["env_vars"],
        },
        {
            "id": "people_search",
            "title": "圈外实时联网找人扩展",
            "configured": people_search["configured"],
            "provider": people_search["provider"],
            "status_label": (
                f"已接入 {people_search['provider'].upper()} 实时索引"
                if people_search["configured"] and people_search["provider"]
                else "待接入搜索密钥（当前使用双边图谱 + 2,180+ 库）"
            ),
            "env_vars": people_search["env_vars"],
        },
        {
            "id": "calendar",
            "title": "邮件内自动协调会议时段",
            "configured": calendar_port["configured"],
            "provider": calendar_port["provider"],
            "status_label": (
                "已接入 Google 日历"
                if calendar_port["configured"]
                else "已预留日历槽位（回复邮件约时间自动触发）"
            ),
            "env_vars": calendar_port["env_vars"],
        },
        {
            "id": "google_oauth",
            "title": "Google 一键登录与邮箱校验",
            "configured": oauth_port["configured"],
            "provider": oauth_port["provider"],
            "status_label": (
                f"已接入 {oauth_port['provider']}"
                if oauth_port["configured"]
                else "待接入 OAuth（当前支持邮箱直登建档）"
            ),
            "env_vars": oauth_port["env_vars"],
        },
    ]

    return PublicResponseSanitizer.sanitize_dict(
        {
            "ok": True,
            "runtime": os.environ.get("LOKA_ENV", "development"),
            "core_live": {
                "bilateral_network_members": bilateral_members,
                "verified_corpus_count": len(records),
                "email_threads_tracked": total_threads,
                "sqlite_persistence": True,
                "mcp_endpoint": "/mcp/v1",
            },
            "ports": ports,
            "ports_by_id": {p["id"]: p for p in ports},
        }
    )


# ---------------------------------------------------------------------------
# 2. Bilateral Member Profile & Matching Settings
# ---------------------------------------------------------------------------


class CanvasProfilePatchRequest(BaseModel):
    display_name: str | None = Field(default=None, max_length=80)
    email: str | None = Field(default=None, max_length=200)
    twin_name: str | None = Field(default=None, max_length=40)
    role_label: str | None = Field(default=None, max_length=80)
    bio: str | None = Field(default=None, max_length=400)
    linkedin_url: str | None = Field(default=None, max_length=240)
    target_scenario: str | None = Field(default=None, max_length=40)
    target_summary: str | None = Field(default=None, max_length=400)
    weekly_cap: int | None = Field(default=None, ge=1, le=5)
    matching_paused: bool | None = None
    pause_until: str | None = Field(default=None, max_length=40)
    discoverable: bool | None = None
    tone_style: Literal["direct", "warm", "rigorous"] | None = None


@router.get("/api/v1/canvas/profile")
def get_canvas_profile(request: Request) -> dict[str, Any]:
    service = get_mcp_service(request)
    user_id, owner_name, owner_email = resolve_user_context(service.store, request)
    profile = get_or_default_profile(service.store, user_id)
    if not profile["display_name"] and owner_name and owner_name != "创始人":
        profile["display_name"] = owner_name
    if not profile["email"] and owner_email and not owner_email.endswith("@lokachat.ai"):
        profile["email"] = owner_email
    weekly_used = service._count_weekly_delivered_moments(user_id)
    weekly_cap = int(profile.get("weekly_cap") or WEEKLY_MOMENT_QUOTA)
    return PublicResponseSanitizer.sanitize_dict(
        {
            "ok": True,
            "profile": profile,
            "quota": {
                "weekly_used": weekly_used,
                "weekly_cap": weekly_cap,
                "remaining": max(0, weekly_cap - weekly_used),
            },
        }
    )


@router.post("/api/v1/canvas/profile")
def update_canvas_profile(body: CanvasProfilePatchRequest, request: Request) -> dict[str, Any]:
    service = get_mcp_service(request)
    user_id, _, _ = resolve_user_context(service.store, request)
    saved = upsert_network_profile(
        service.store,
        user_id,
        body.model_dump(exclude_none=True),
    )
    weekly_used = service._count_weekly_delivered_moments(user_id)
    weekly_cap = int(saved.get("weekly_cap") or WEEKLY_MOMENT_QUOTA)
    return PublicResponseSanitizer.sanitize_dict(
        {
            "ok": True,
            "profile": saved,
            "quota": {
                "weekly_used": weekly_used,
                "weekly_cap": weekly_cap,
                "remaining": max(0, weekly_cap - weekly_used),
            },
        }
    )


# ---------------------------------------------------------------------------
# 3. Persistent Intros Ledger, Feedback Calibration & Withdraw
# ---------------------------------------------------------------------------


class IntroFeedbackRequest(BaseModel):
    feedback: Literal["spot_on", "off_target"]
    note: str = Field(default="", max_length=300)


@router.get("/api/v1/canvas/intros")
def list_canvas_intros(request: Request) -> dict[str, Any]:
    """Return persistent intro history joined with live email thread & feedback state."""
    service = get_mcp_service(request)
    ensure_boardy_engine_schema(service.store)
    ensure_email_thread_schema(service.store)
    user_id, _, _ = resolve_user_context(service.store, request)

    with service.store._lock:
        rows = service.store._conn.execute(
            """
            SELECT r.reception_id, r.moment_id, r.mission_id, r.state AS reception_state,
                   r.guest_url, r.mutual_consent, r.mutual_consent_ts, r.cc_intro_json,
                   r.created_at, r.updated_at,
                   m.candidate_key, m.peer_public_card_json, m.commercial_overlap, m.state AS moment_state
            FROM mcp_receptions r
            LEFT JOIN mcp_moments m ON m.moment_id = r.moment_id
            WHERE r.user_id = ?
            ORDER BY r.updated_at DESC
            LIMIT 40
            """,
            (user_id,),
        ).fetchall()
        fb_rows = service.store._conn.execute(
            """
            SELECT reception_id, feedback, note, created_at
            FROM intro_feedback_signals
            WHERE user_id = ?
            ORDER BY id DESC
            """,
            (user_id,),
        ).fetchall()

    fb_map: dict[str, str] = {}
    for fb in fb_rows:
        rid = str(fb["reception_id"] or "")
        if rid and rid not in fb_map:
            fb_map[rid] = str(fb["feedback"])

    intros: list[dict[str, Any]] = []
    for r in rows:
        reception_id = str(r["reception_id"])
        peer_card = json.loads(str(r["peer_public_card_json"] or "{}"))
        cc_intro = json.loads(str(r["cc_intro_json"] or "{}"))
        thread = get_email_thread_snapshot(service.store, reception_id=reception_id)

        rec_state = str(r["reception_state"] or "INVITED")
        if bool(r["mutual_consent"]) or rec_state == "CC_INTRO_SENT":
            status = "confirmed"
        elif rec_state in {"DECLINED", "WITHDRAWN", "EXPIRED"}:
            status = "withdrawn"
        else:
            status = "waiting"

        intros.append(
            {
                "id": reception_id,
                "reception_id": reception_id,
                "moment_id": str(r["moment_id"]),
                "mission_id": str(r["mission_id"]),
                "peer_name": str(peer_card.get("name") or "未知联系人"),
                "peer_role": str(peer_card.get("role") or ""),
                "peer_org": str(peer_card.get("company") or ""),
                "commercial_overlap": str(r["commercial_overlap"] or ""),
                "status": status,
                "reception_state": rec_state,
                "guest_url": str(r["guest_url"] or ""),
                "cc_intro": cc_intro if status == "confirmed" else None,
                "email_thread": thread,
                "feedback": fb_map.get(reception_id),
                "created_at": str(r["created_at"]),
                "updated_at": str(r["updated_at"]),
            }
        )

    return PublicResponseSanitizer.sanitize_dict(
        {
            "ok": True,
            "count": len(intros),
            "intros": intros,
        }
    )


@router.post("/api/v1/canvas/intros/{reception_id}/feedback", response_model=None)
def submit_intro_feedback(
    reception_id: str,
    body: IntroFeedbackRequest,
    request: Request,
) -> JSONResponse:
    service = get_mcp_service(request)
    user_id, _, _ = resolve_user_context(service.store, request)

    with service.store._lock:
        row = service.store._conn.execute(
            """
            SELECT r.moment_id, m.candidate_key, m.peer_public_card_json
            FROM mcp_receptions r
            LEFT JOIN mcp_moments m ON m.moment_id = r.moment_id
            WHERE r.reception_id = ? AND r.user_id = ?
            """,
            (reception_id, user_id),
        ).fetchone()

    moment_id = str(row["moment_id"]) if row is not None else ""
    cand_key = str(row["candidate_key"]) if row is not None else ""
    peer_card = json.loads(str(row["peer_public_card_json"] or "{}")) if row is not None else {}

    res = record_intro_feedback(
        service.store,
        user_id=user_id,
        feedback=body.feedback,
        reception_id=reception_id,
        moment_id=moment_id,
        candidate_key=cand_key,
        candidate_org=str(peer_card.get("company") or ""),
        candidate_role=str(peer_card.get("role") or ""),
        note=body.note,
    )
    return JSONResponse(status_code=200, content=PublicResponseSanitizer.sanitize(res))


@router.post("/api/v1/canvas/intros/{reception_id}/withdraw", response_model=None)
def withdraw_intro_reception(reception_id: str, request: Request) -> JSONResponse:
    service = get_mcp_service(request)
    ensure_email_thread_schema(service.store)
    user_id, _, _ = resolve_user_context(service.store, request)
    now_iso = utc_now_iso()

    with service.store._lock:
        rec = service.store._conn.execute(
            "SELECT * FROM mcp_receptions WHERE reception_id = ? AND user_id = ?",
            (reception_id, user_id),
        ).fetchone()
        if rec is None:
            return McpToolError(
                code="NOT_FOUND",
                message=f"未找到引荐记录：{reception_id}",
            ).to_http_response()
        if bool(rec["mutual_consent"]):
            return McpToolError(
                code="BOUNDARY_NEVER",
                message="双方已完成引荐并抄送至收件箱，无法再撤回。",
            ).to_http_response()
        service.store._conn.execute(
            "UPDATE mcp_receptions SET state = 'WITHDRAWN', version = version + 1, updated_at = ? WHERE reception_id = ?",
            (now_iso, reception_id),
        )
        service.store._conn.execute(
            "UPDATE mcp_moments SET status = 'closed', state = 'closed', version = version + 1, updated_at = ? WHERE moment_id = ?",
            (now_iso, str(rec["moment_id"])),
        )
        service.store._conn.execute(
            "UPDATE intro_email_threads SET state = 'withdrawn', updated_at = ? WHERE reception_id = ?",
            (now_iso, reception_id),
        )
        service.store._conn.commit()

    return JSONResponse(
        status_code=200,
        content={"ok": True, "reception_id": reception_id, "state": "WITHDRAWN"},
    )


# ---------------------------------------------------------------------------
# 4. Authentic Boardy Email Thread & Inbound Reply Webhook Lifecycle
# ---------------------------------------------------------------------------


@router.get("/api/v1/email/threads/{thread_id}", response_model=None)
def get_email_thread(thread_id: str, request: Request) -> JSONResponse:
    service = get_mcp_service(request)
    snap = get_email_thread_snapshot(service.store, thread_id=thread_id)
    if snap is None:
        return McpToolError(code="NOT_FOUND", message=f"未找到邮件会话：{thread_id}").to_http_response()
    return JSONResponse(status_code=200, content=PublicResponseSanitizer.sanitize({"ok": True, "thread": snap}))


@router.get("/api/v1/email/threads/by-reception/{reception_id}", response_model=None)
def get_email_thread_by_reception(reception_id: str, request: Request) -> JSONResponse:
    service = get_mcp_service(request)
    snap = get_email_thread_snapshot(service.store, reception_id=reception_id)
    if snap is None:
        return JSONResponse(status_code=200, content={"ok": True, "thread": None})
    return JSONResponse(status_code=200, content=PublicResponseSanitizer.sanitize({"ok": True, "thread": snap}))


class OwnerThreadReplyRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    move_twin_to_bcc: bool = False


@router.post("/api/v1/email/threads/{thread_id}/reply", response_model=None)
def reply_in_email_thread(
    thread_id: str,
    body: OwnerThreadReplyRequest,
    request: Request,
) -> JSONResponse:
    """Dual-track reply: owner replies directly inside LokaChat dialog, dispatched into the same email thread."""
    service = get_mcp_service(request)
    res = send_owner_reply_in_thread(
        service.store,
        thread_id=thread_id,
        reply_text=body.text,
        move_twin_to_bcc=body.move_twin_to_bcc,
    )
    if not res.get("ok"):
        return McpToolError(
            code="NOT_FOUND",
            message=f"未找到可回复的引荐邮件会话：{thread_id}",
        ).to_http_response()
    return JSONResponse(status_code=200, content=PublicResponseSanitizer.sanitize(res))


@router.post("/api/v1/email/threads/by-reception/{reception_id}/reply", response_model=None)
def reply_in_email_thread_by_reception(
    reception_id: str,
    body: OwnerThreadReplyRequest,
    request: Request,
) -> JSONResponse:
    """Dual-track reply resolved by reception_id."""
    service = get_mcp_service(request)
    res = send_owner_reply_in_thread(
        service.store,
        reception_id=reception_id,
        reply_text=body.text,
        move_twin_to_bcc=body.move_twin_to_bcc,
    )
    if not res.get("ok"):
        return McpToolError(
            code="NOT_FOUND",
            message=f"未找到可回复的引荐邮件会话：{reception_id}",
        ).to_http_response()
    return JSONResponse(status_code=200, content=PublicResponseSanitizer.sanitize(res))


def _finalize_email_triggered_opt_in(service: Any, reception_id: str, peer_email: str) -> dict[str, Any] | None:
    """When peer replies 'Yes/同意' directly by email, complete Double Opt-In and send Dual-CC."""
    with service.store._lock:
        rec = service.store._conn.execute(
            "SELECT * FROM mcp_receptions WHERE reception_id = ?",
            (reception_id,),
        ).fetchone()
        if rec is None or bool(rec["mutual_consent"]):
            return None
        moment_row = service.store._conn.execute(
            "SELECT * FROM mcp_moments WHERE moment_id = ?",
            (str(rec["moment_id"]),),
        ).fetchone()
        mission_row = service.store._conn.execute(
            "SELECT * FROM mcp_missions WHERE mission_id = ?",
            (str(rec["mission_id"]),),
        ).fetchone()
    if moment_row is None:
        return None

    owner_id = str(rec["user_id"])
    profile = get_or_default_profile(service.store, owner_id)
    owner_acc = service.store.get_auth_user(owner_id)
    owner_name = (
        profile["display_name"]
        or (str(owner_acc.get("name") or "") if owner_acc else "")
        or "发起方负责人"
    )
    owner_email = (
        profile["email"]
        or (str(owner_acc.get("email") or "") if owner_acc else "")
        or f"{owner_id}@lokachat.ai"
    )
    twin_name = profile["twin_name"] or "我的分身"
    peer_card = json.loads(str(moment_row["peer_public_card_json"]))
    peer_vault = json.loads(str(moment_row["peer_vault_json"]))
    peer_name = str(peer_card.get("name") or "受邀负责人")
    peer_company = str(peer_card.get("company") or "")
    final_peer_email = peer_email.strip() or str(peer_vault.get("email") or "")
    intent_text = str(mission_row["intent"]) if mission_row is not None else ""
    blockers = json.loads(str(moment_row["pre_meeting_blockers_json"]))

    subject = f"引荐：{owner_name} ↔ {peer_name}（{peer_company}）"
    checklist = "\n".join(f"{idx}. {item}" for idx, item in enumerate(blockers[:2], start=1))
    body_text = (
        f"{owner_name}，认识一下 {peer_name}（{peer_card.get('role') or ''} · {peer_company}）。\n\n"
        f"{peer_name}，认识一下 {owner_name}——围绕「{intent_text[:80]}」双方分身已提前核对方向并守住底线，"
        "且两位均已独立确认愿意见面。\n\n"
        f"建议开场对齐的 2 个话题：\n{checklist}"
    )

    cc_intro = dispatch_boardy_dual_cc_intro(
        service.store,
        reception_id=reception_id,
        moment_id=str(rec["moment_id"]),
        mission_id=str(rec["mission_id"]),
        user_id=owner_id,
        twin_name=twin_name,
        owner_name=owner_name,
        owner_email=owner_email,
        peer_name=peer_name,
        peer_email=final_peer_email,
        peer_org=peer_company,
        subject=subject,
        body_text=body_text,
    )

    now_iso = utc_now_iso()
    with service.store._lock:
        service.store._conn.execute(
            """
            UPDATE mcp_receptions
            SET state = 'CC_INTRO_SENT',
                mutual_consent = 1,
                mutual_consent_ts = ?,
                cc_intro_json = ?,
                version = version + 1,
                updated_at = ?
            WHERE reception_id = ?
            """,
            (now_iso, json.dumps(cc_intro, ensure_ascii=False), now_iso, reception_id),
        )
        service.store._conn.execute(
            "UPDATE mcp_moments SET status = 'mutual_locked', state = 'mutual_locked', version = version + 1, updated_at = ? WHERE moment_id = ?",
            (now_iso, str(rec["moment_id"])),
        )
        service.store._conn.commit()
    return cc_intro


@router.post("/api/v1/email/inbound", response_model=None)
async def inbound_email_webhook(
    request: Request,
    x_loka_email_signature: str | None = Header(default=None),
    x_webhook_signature: str | None = Header(default=None),
) -> JSONResponse:
    """Receive real inbound email replies (Resend / Postmark / SendGrid / Cloudflare Email)."""
    raw_body = await request.body()
    sig = x_loka_email_signature or x_webhook_signature
    if not verify_inbound_webhook_signature(raw_body, sig):
        return McpToolError(
            code="BOUNDARY_NEVER",
            message="入站邮件 Webhook 验签失败。",
            http_status=401,
        ).to_http_response()

    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except Exception:
        return McpToolError(code="INVALID_PARAMS", message="Webhook 请求体必须为合法 JSON。").to_http_response()

    data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
    headers_map = data.get("headers") if isinstance(data.get("headers"), dict) else {}

    sender_email = _extract_single_email(data.get("from") or data.get("sender") or data.get("From"))
    to_addrs = _normalize_addr_list(data.get("to") or data.get("To"))
    cc_addrs = _normalize_addr_list(data.get("cc") or data.get("Cc"))
    subject = str(data.get("subject") or data.get("Subject") or "")
    text_body = str(
        data.get("stripped_text")
        or data.get("text")
        or data.get("TextBody")
        or data.get("body")
        or ""
    )
    in_reply_to = str(
        data.get("in_reply_to")
        or headers_map.get("In-Reply-To")
        or headers_map.get("in-reply-to")
        or ""
    )
    rfc_message_id = str(
        data.get("message_id")
        or headers_map.get("Message-ID")
        or headers_map.get("message-id")
        or ""
    )
    explicit_thread_id = str(data.get("thread_id") or "")
    moved_to_bcc = bool(data.get("moved_to_bcc"))

    service = get_mcp_service(request)
    res = process_inbound_email(
        service.store,
        sender_email=sender_email,
        to_addrs=to_addrs,
        cc_addrs=cc_addrs,
        subject=subject,
        text_body=text_body,
        in_reply_to=in_reply_to,
        rfc_message_id=rfc_message_id,
        explicit_thread_id=explicit_thread_id,
        moved_to_bcc=moved_to_bcc,
    )
    if not res.get("ok"):
        return JSONResponse(status_code=200, content={"ok": False, "ignored": True, **res})

    # Auto-complete Double Opt-In if peer replied "Yes" directly via email
    cc_intro_sent = None
    if res.get("state") == "peer_replied_yes" and res.get("reception_id"):
        cc_intro_sent = _finalize_email_triggered_opt_in(
            service,
            str(res["reception_id"]),
            sender_email,
        )
    elif res.get("state") == "peer_declined" and res.get("reception_id"):
        now_iso = utc_now_iso()
        with service.store._lock:
            service.store._conn.execute(
                "UPDATE mcp_receptions SET state = 'DECLINED', version = version + 1, updated_at = ? WHERE reception_id = ?",
                (now_iso, str(res["reception_id"])),
            )
            service.store._conn.commit()

    thread_snap = get_email_thread_snapshot(service.store, thread_id=str(res["thread_id"]))
    return JSONResponse(
        status_code=200,
        content=PublicResponseSanitizer.sanitize(
            {
                **res,
                "cc_intro_triggered": bool(cc_intro_sent),
                "cc_intro": cc_intro_sent,
                "thread": thread_snap,
            }
        ),
    )


class SimulateInboundEmailRequest(BaseModel):
    reception_id: str | None = None
    thread_id: str | None = None
    scenario: Literal[
        "peer_reply_all",
        "owner_reply_all",
        "move_to_bcc",
        "scheduling_ask",
        "peer_email_yes",
    ] = "peer_reply_all"
    text_body: str | None = None


@router.post("/api/v1/email/inbound/simulate", response_model=None)
def simulate_inbound_email_event(
    body: SimulateInboundEmailRequest,
    request: Request,
) -> JSONResponse:
    """Dev/QA helper to trigger authentic Boardy post-intro email lifecycle events locally."""
    if (
        os.environ.get("LOKA_ENV", "development").strip().lower() == "production"
        and os.environ.get("LOKA_ALLOW_EMAIL_SIMULATE", "").strip() != "1"
    ):
        return McpToolError(
            code="BOUNDARY_NEVER",
            message="生产环境已关闭入站邮件模拟接口，请使用真实 /api/v1/email/inbound Webhook。",
            http_status=403,
        ).to_http_response()

    service = get_mcp_service(request)
    snap = get_email_thread_snapshot(
        service.store,
        thread_id=(body.thread_id or "").strip(),
        reception_id=(body.reception_id or "").strip(),
    )
    if snap is None:
        return McpToolError(
            code="NOT_FOUND",
            message="未找到对应的引荐邮件线程，请先完成双方同意触发双人引荐信。",
        ).to_http_response()

    owner_email = snap["owner_email"]
    peer_email = snap["peer_email"]
    reply_to = snap["reply_to_address"]
    subject = f"Re: {snap['subject']}"

    if body.scenario == "peer_reply_all":
        sender = peer_email
        to_addrs = [owner_email]
        cc_addrs = [reply_to]
        default_text = "很高兴认识！刚才看了你们的进展很对口，我这周四下午或周五上午都方便，直接邮件里对一下时间吧。"
        moved_to_bcc = False
    elif body.scenario == "owner_reply_all":
        sender = owner_email
        to_addrs = [peer_email]
        cc_addrs = [reply_to]
        default_text = "感谢引荐！我先把脱敏的量产进展发你，周四下午 3 点我们可以直接聊 20 分钟。"
        moved_to_bcc = False
    elif body.scenario == "move_to_bcc":
        sender = owner_email
        to_addrs = [peer_email]
        cc_addrs = []
        default_text = "感谢分身牵线，先把你移入密送（BCC），后面我们两位直接邮件推进！"
        moved_to_bcc = True
    elif body.scenario == "scheduling_ask":
        sender = peer_email
        to_addrs = [owner_email, reply_to]
        cc_addrs = []
        default_text = "方向很契合，请帮我们约个时间，这周四或周五挑一个 20 分钟窗口发会议邀请。"
        moved_to_bcc = False
    else:  # peer_email_yes
        sender = peer_email
        to_addrs = [reply_to]
        cc_addrs = []
        default_text = "同意，很感兴趣，请把我们介绍认识一下。"
        moved_to_bcc = False

    res = process_inbound_email(
        service.store,
        sender_email=sender,
        to_addrs=to_addrs,
        cc_addrs=cc_addrs,
        subject=subject,
        text_body=(body.text_body or default_text).strip(),
        explicit_thread_id=snap["thread_id"],
        moved_to_bcc=moved_to_bcc,
    )

    cc_intro_sent = None
    if res.get("state") == "peer_replied_yes" and res.get("reception_id"):
        cc_intro_sent = _finalize_email_triggered_opt_in(
            service,
            str(res["reception_id"]),
            sender,
        )

    updated_thread = get_email_thread_snapshot(service.store, thread_id=snap["thread_id"])
    return JSONResponse(
        status_code=200,
        content=PublicResponseSanitizer.sanitize(
            {
                **res,
                "cc_intro_triggered": bool(cc_intro_sent),
                "cc_intro": cc_intro_sent,
                "thread": updated_thread,
            }
        ),
    )


__all__ = ["router"]
