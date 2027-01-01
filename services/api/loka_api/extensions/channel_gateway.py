"""LokaChat Unified Multi-Channel Gateway v1.0, Guest Reception & Single-Canvas Facade.

Implements:
- ``POST /internal/v1/gateway/ingest``: HMAC-SHA256 signed (``X-Loka-Signature``),
  ±300s replay-protected, idempotent cross-channel ingest routing into ``mcp_server``.
- ``POST /internal/v1/gateway/webhooks`` & ``GET /internal/v1/gateway/webhooks``:
  outbound adapter webhook registry + signed event constructor.
- ``GET /internal/v1/gateway/bindings`` & ``POST /internal/v1/gateway/bindings``:
  cross-channel identity binding table (``channel_identity_bindings``) + compliant
  WhatsApp ``UTILITY`` template builder (``loka_moment_ready_v1``).
- B-side zero-login ``guest_token`` 3-endpoint state machine:
  - ``GET /api/v1/guest/receptions/{reception_id}``
  - ``POST /api/v1/guest/receptions/{reception_id}/ask``
  - ``POST /api/v1/guest/receptions/{reception_id}/respond``
- Frontend Living Concierge Single-Canvas REST facade (100% delegating to ``mcp_server``):
  - ``POST /api/v1/canvas/delegate``
  - ``GET /api/v1/canvas/missions/{mission_id}``
  - ``POST /api/v1/canvas/missions/{mission_id}/refine``
  - ``POST /api/v1/canvas/moments/{moment_id}/decide``
  - ``POST /api/v1/canvas/moments/{moment_id}/reception``
  - ``POST /api/v1/canvas/commitments/{commitment_id}/confirm``
  - ``GET /api/v1/canvas/memory`` & ``POST /api/v1/canvas/memory``
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from fastapi import APIRouter, Header, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .boardy_email import get_email_thread_snapshot
from .boardy_engine import get_or_default_profile
from .mcp_server import (
    McpToolError,
    PublicResponseSanitizer,
    _app_base_url,
    _new_id,
    ensure_mcp_schema,
    get_mcp_service,
    resolve_client_surface,
    resolve_user_context,
    verify_guest_token,
)
from .storage import ExtensionStore, utc_now_iso

router = APIRouter(tags=["channel-gateway-v1"])

GATEWAY_REPLAY_WINDOW_SECONDS = 300

VALID_ADAPTER_IDS: frozenset[str] = frozenset(
    {"email_resend", "tg_bot", "wa_cloud", "web_canvas", "mcp_http"}
)
VALID_WEBHOOK_EVENTS: frozenset[str] = frozenset(
    {
        "task.completed",
        "moment.ready",
        "match.assert_required",
        "commitment.due_24h",
        "guard.blocked",
    }
)
VALID_CHANNELS: frozenset[str] = frozenset(
    {"email", "tg", "web", "mcp", "whatsapp", "imessage_biz"}
)
VALID_OPT_IN_STATUSES: frozenset[str] = frozenset(
    {"opted_in", "single_session", "opted_out_global"}
)


def _gateway_secret() -> bytes:
    secret = os.environ.get("LOKA_GATEWAY_SECRET", "").strip() or "loka-dev-gateway-secret-v1"
    return secret.encode("utf-8")


def sign_gateway_payload(
    raw_body: bytes,
    *,
    timestamp: int | None = None,
    secret: str | None = None,
) -> tuple[int, str]:
    """Compute ``(ts, 't=<ts>,v1=<hmac_sha256_hex>')`` for gateway ingest & webhooks."""
    ts = int(timestamp if timestamp is not None else time.time())
    key = secret.encode("utf-8") if secret is not None else _gateway_secret()
    signed = f"{ts}.".encode("ascii") + raw_body
    digest = hmac.new(key, signed, hashlib.sha256).hexdigest()
    return ts, f"t={ts},v1={digest}"


def verify_gateway_signature(
    *,
    raw_body: bytes,
    signature_header: str | None,
    now_ts: int | None = None,
) -> int:
    """Verify ``X-Loka-Signature`` HMAC-SHA256 and ±300s anti-replay window."""
    if not signature_header or not signature_header.strip():
        raise McpToolError(
            code="BOUNDARY_NEVER",
            message="缺少 X-Loka-Signature 网关签名头。",
            http_status=401,
        )
    parts: dict[str, str] = {}
    for seg in signature_header.split(","):
        if "=" in seg:
            k, v = seg.split("=", 1)
            parts[k.strip()] = v.strip()
    ts_raw = parts.get("t", "")
    v1_raw = parts.get("v1", "")
    if not ts_raw or not v1_raw:
        raise McpToolError(
            code="BOUNDARY_NEVER",
            message="X-Loka-Signature 格式非法，应为 t=<unix_ts>,v1=<hex>。",
            http_status=401,
        )
    try:
        ts = int(ts_raw)
    except ValueError as exc:
        raise McpToolError(
            code="BOUNDARY_NEVER",
            message="X-Loka-Signature 时间戳非法。",
            http_status=401,
        ) from exc

    current = int(now_ts if now_ts is not None else time.time())
    if abs(current - ts) > GATEWAY_REPLAY_WINDOW_SECONDS:
        raise McpToolError(
            code="BOUNDARY_NEVER",
            message="网关请求时间戳超出 ±300s 防重放窗口。",
            http_status=401,
        )

    _, expected_header = sign_gateway_payload(raw_body, timestamp=ts)
    expected_v1 = expected_header.split("v1=", 1)[1]
    if not hmac.compare_digest(expected_v1, v1_raw):
        raise McpToolError(
            code="BOUNDARY_NEVER",
            message="X-Loka-Signature 验签失败。",
            http_status=401,
        )
    return ts


def build_signed_webhook_event(
    *,
    event_type: str,
    payload: dict[str, Any],
    secret: str | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    """Construct a signed outbound webhook event envelope with standard security headers."""
    if event_type not in VALID_WEBHOOK_EVENTS:
        raise McpToolError(
            code="INVALID_PARAMS",
            message=f"不支持的 Webhook 事件类型：{event_type}",
        )
    eid = event_id or str(uuid.uuid4())
    sanitized_body = PublicResponseSanitizer.sanitize(
        {
            "event_id": eid,
            "event_type": event_type,
            "created_at": utc_now_iso(),
            "data": payload,
        }
    )
    raw_bytes = json.dumps(
        sanitized_body, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    ts, sig = sign_gateway_payload(raw_bytes, secret=secret)
    return {
        "event_id": eid,
        "event_type": event_type,
        "timestamp": ts,
        "headers": {
            "X-Loka-Signature": sig,
            "X-Loka-Timestamp": str(ts),
            "X-Loka-Event-Id": eid,
        },
        "retry_backoff_seconds": [2, 8, 30],
        "body": sanitized_body,
    }


def build_whatsapp_utility_template(
    *,
    category_label: str,
    peer_label: str,
    moment_id: str,
    language: str = "zh_CN",
) -> dict[str, Any]:
    """Construct the compliant WhatsApp Business ``UTILITY`` template ``loka_moment_ready_v1``."""
    return {
        "template_name": "loka_moment_ready_v1",
        "category": "UTILITY",
        "language": language,
        "components": [
            {
                "type": "body",
                "parameters": [
                    {"type": "text", "text": category_label[:60]},
                    {"type": "text", "text": peer_label[:80]},
                ],
            },
            {
                "type": "button",
                "sub_type": "url",
                "index": "0",
                "parameters": [{"type": "text", "text": f"m/{moment_id}"}],
            },
        ],
    }


# ---------------------------------------------------------------------------
# Identity Binding Persistence Helpers
# ---------------------------------------------------------------------------


def _upsert_channel_binding(
    store: ExtensionStore,
    *,
    loka_user_id: str | None,
    channel: str,
    external_user_ref: str,
    last_thread_ref: str = "",
    opt_in_status: str | None = None,
    window_expires_at: str | None = None,
) -> dict[str, Any]:
    ensure_mcp_schema(store)
    ch = channel.strip().lower()
    ext_ref = external_user_ref.strip()
    now_iso = utc_now_iso()
    with store._lock:
        existing = store._conn.execute(
            """
            SELECT * FROM channel_identity_bindings
            WHERE channel = ? AND external_user_ref = ?
            """,
            (ch, ext_ref),
        ).fetchone()

        if existing is not None:
            resolved_uid = (loka_user_id or "").strip() or str(existing["loka_user_id"])
            resolved_thread = last_thread_ref.strip() or str(existing["last_thread_ref"])
            resolved_opt = (
                opt_in_status if opt_in_status is not None else str(existing["opt_in_status"])
            )
            resolved_win = (
                window_expires_at
                if window_expires_at is not None
                else str(existing["window_expires_at"])
            )
            store._conn.execute(
                """
                UPDATE channel_identity_bindings
                SET loka_user_id = ?,
                    last_thread_ref = ?,
                    opt_in_status = ?,
                    window_expires_at = ?,
                    updated_at = ?
                WHERE channel = ? AND external_user_ref = ?
                """,
                (resolved_uid, resolved_thread, resolved_opt, resolved_win, now_iso, ch, ext_ref),
            )
        else:
            resolved_uid = (loka_user_id or "").strip() or f"loka_usr_{secrets.token_hex(6)}"
            resolved_opt = opt_in_status or "single_session"
            resolved_win = window_expires_at or (
                (datetime.now(UTC) + timedelta(hours=24)).isoformat().replace("+00:00", "Z")
                if ch == "whatsapp"
                else ""
            )
            store._conn.execute(
                """
                INSERT INTO channel_identity_bindings
                    (loka_user_id, channel, external_user_ref, last_thread_ref,
                     opt_in_status, window_expires_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resolved_uid,
                    ch,
                    ext_ref,
                    last_thread_ref.strip(),
                    resolved_opt,
                    resolved_win,
                    now_iso,
                ),
            )
        store._conn.commit()
        row = store._conn.execute(
            """
            SELECT * FROM channel_identity_bindings
            WHERE channel = ? AND external_user_ref = ?
            """,
            (ch, ext_ref),
        ).fetchone()
    assert row is not None
    return {
        "loka_user_id": str(row["loka_user_id"]),
        "channel": str(row["channel"]),
        "external_user_ref": str(row["external_user_ref"]),
        "last_thread_ref": str(row["last_thread_ref"]),
        "opt_in_status": str(row["opt_in_status"]),
        "window_expires_at": str(row["window_expires_at"]) or None,
        "updated_at": str(row["updated_at"]),
    }


def _extract_guest_token(authorization: str | None, query_token: str | None) -> str:
    if authorization and authorization.lower().startswith("bearer "):
        tok = authorization[7:].strip()
        if tok:
            return tok
    if query_token and query_token.strip():
        return query_token.strip()
    raise McpToolError(
        code="GUEST_TOKEN_EXPIRED",
        message="缺少受邀方免登凭证（请通过 Authorization: Bearer 或 ?t= 提供）。",
    )


# ---------------------------------------------------------------------------
# 1. Unified Multi-Channel Gateway Ingest, Webhooks & Bindings
# ---------------------------------------------------------------------------


class GatewayGuardModel(BaseModel):
    no_train: bool = True
    client_surface: str = "web"
    human_assert_token: str | None = None


class GatewayIngestRequest(BaseModel):
    envelope_id: str = Field(default_factory=lambda: _new_id("env"))
    idempotency_key: str = Field(..., min_length=1, max_length=128)
    channel: Literal["email", "tg", "web", "mcp", "whatsapp", "imessage_biz"]
    external_user_ref: str = Field(..., min_length=1, max_length=255)
    external_thread_ref: str = Field(default="", max_length=255)
    loka_user_id: str | None = Field(default=None, max_length=64)
    modality: Literal["text", "voice_asr", "card_action"] = "text"
    payload: dict[str, Any] = Field(default_factory=dict)
    guard: GatewayGuardModel = Field(default_factory=GatewayGuardModel)
    received_at: int | None = None


class RegisterWebhookRequest(BaseModel):
    adapter_id: Literal["email_resend", "tg_bot", "wa_cloud", "web_canvas", "mcp_http"]
    callback_url: str = Field(..., min_length=8, max_length=500)
    subscribed_events: list[str] = Field(..., min_length=1)
    secret_ref: str = Field(..., min_length=1, max_length=128)


class UpsertBindingRequest(BaseModel):
    loka_user_id: str = Field(..., min_length=1, max_length=64)
    channel: Literal["email", "tg", "web", "mcp", "whatsapp", "imessage_biz"]
    external_user_ref: str = Field(..., min_length=1, max_length=255)
    last_thread_ref: str = Field(default="", max_length=255)
    opt_in_status: Literal["opted_in", "single_session", "opted_out_global"] = "single_session"
    window_expires_at: str | None = None


@router.post("/internal/v1/gateway/ingest", response_model=None)
async def gateway_ingest(
    request: Request,
    x_loka_adapter_id: str | None = Header(default=None),
    x_loka_signature: str | None = Header(default=None),
    x_loka_event_id: str | None = Header(default=None),
) -> JSONResponse:
    """Unified multi-channel ingest endpoint with HMAC verification, replay protection & routing."""
    raw_body = await request.body()
    service = get_mcp_service(request)
    try:
        verify_gateway_signature(raw_body=raw_body, signature_header=x_loka_signature)
        if x_loka_adapter_id and x_loka_adapter_id.strip() not in VALID_ADAPTER_IDS:
            raise McpToolError(
                code="INVALID_PARAMS",
                message=f"未知适配器 ID：{x_loka_adapter_id}",
            )
        try:
            body_dict = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise McpToolError(code="INVALID_PARAMS", message="请求体必须为合法 JSON。") from exc
        req = GatewayIngestRequest.model_validate(body_dict)

        binding = _upsert_channel_binding(
            service.store,
            loka_user_id=req.loka_user_id,
            channel=req.channel,
            external_user_ref=req.external_user_ref,
            last_thread_ref=req.external_thread_ref,
        )
        loka_user_id = str(binding["loka_user_id"])

        # Check global opt-out status across all channels
        if binding["opt_in_status"] == "opted_out_global":
            raise McpToolError(
                code="BOUNDARY_NEVER",
                message="该用户已开启全局退订，所有渠道静默中止交互。",
            )

        # Enforce WhatsApp 24h window unless opted_in
        if req.channel == "whatsapp" and binding.get("window_expires_at"):
            try:
                win_dt = datetime.fromisoformat(
                    str(binding["window_expires_at"]).replace("Z", "+00:00")
                )
                if win_dt < datetime.now(UTC) and binding["opt_in_status"] != "opted_in":
                    raise McpToolError(
                        code="WINDOW_EXPIRED",
                        message=(
                            "WhatsApp 24 小时会话窗已过期且未开启 Opt-in，"
                            "请回落 Email 或使用合规 UTILITY 模板。"
                        ),
                    )
            except ValueError:
                pass

        # Gateway-level idempotency check
        idem_scope_key = f"gw:{req.idempotency_key}"
        idem_payload = {
            "channel": req.channel,
            "external_user_ref": req.external_user_ref,
            "modality": req.modality,
            "payload": req.payload,
        }
        payload_hash, cached = service._check_idempotency(
            user_id=loka_user_id,
            tool_name="gateway_ingest",
            idempotency_key=idem_scope_key,
            payload=idem_payload,
        )
        if cached is not None:
            return JSONResponse(status_code=200, content=cached)

        # Route to the canonical MCP tool
        p = req.payload
        surface = (req.guard.client_surface or req.channel).strip().lower()
        owner_name = str(p.get("owner_name") or "创始人")

        routed_tool: str
        tool_result: dict[str, Any]
        task_id: str | None = None
        render_type: str = "status_dot"
        text_fallback: str = "已收到你的委托，正在处理。"
        web_url: str = _app_base_url()
        version: int = 1

        if req.modality == "card_action" or (
            p.get("moment_id")
            and str(p.get("action") or p.get("decision") or "").lower() in {"want", "pass", "pivot"}
        ):
            routed_tool = "twin_decide_match"
            decision = str(p.get("action") or p.get("decision") or "").lower()
            decide_args: dict[str, Any] = {
                "moment_id": p.get("moment_id"),
                "decision": decision,
                "selected_slots": p.get("selected_slots"),
                "pivot_hint": p.get("pivot_hint") or p.get("text"),
                "record_consent_ts": p.get("record_consent_ts"),
                "human_assert_token": req.guard.human_assert_token or p.get("human_assert_token"),
                "idempotency_key": req.idempotency_key,
                "expected_version": p.get("expected_version", 1),
            }
            tool_result = service.twin_decide_match(
                user_id=loka_user_id,
                owner_name=owner_name,
                args=decide_args,
            )
            task_id = tool_result.get("task_id")
            version = int(tool_result.get("version", 1))
            render_type = "moment_card"
            if decision == "want":
                text_fallback = "已锁定你的确认时段，正在向对方发出免登核验邀请。"
                web_url = str(
                    tool_result.get("next_step_url") or f"{_app_base_url()}/m/{p.get('moment_id')}"
                )
            elif decision == "pass":
                text_fallback = "已静默关闭该人选，不会打扰对方。"
                web_url = f"{_app_base_url()}/m/{p.get('moment_id')}"
            else:
                text_fallback = "已按你的新方向重新筛选下一位人选。"
                new_mom = tool_result.get("new_moment_id") or p.get("moment_id")
                web_url = f"{_app_base_url()}/m/{new_mom}"
        elif p.get("commitment_id") and p.get("stage"):
            routed_tool = "twin_confirm_fulfillment"
            cmt_args: dict[str, Any] = {
                "commitment_id": p.get("commitment_id"),
                "stage": p.get("stage"),
                "promise_text": p.get("promise_text"),
                "due_at": p.get("due_at"),
                "fulfilled": p.get("fulfilled"),
                "human_assert_token": req.guard.human_assert_token or p.get("human_assert_token"),
                "idempotency_key": req.idempotency_key,
                "expected_version": p.get("expected_version", 1),
            }
            tool_result = service.twin_confirm_fulfillment(
                user_id=loka_user_id,
                client_surface=surface,
                args=cmt_args,
            )
            version = int(tool_result.get("version", 1))
            render_type = "handshake_card"
            text_fallback = f"握手承诺状态已更新为 {tool_result.get('state')}。"
            web_url = str(
                tool_result.get("web_settlement_url")
                or f"{_app_base_url()}/c/{p.get('commitment_id')}"
            )
        elif p.get("mission_id") and (
            p.get("action") in {"refine", "cancel"} or p.get("delta_text")
        ):
            routed_tool = "twin_refine_intent"
            refine_args: dict[str, Any] = {
                "mission_id": p.get("mission_id"),
                "action": p.get("action") or "refine",
                "delta_text": p.get("delta_text") or p.get("text"),
                "idempotency_key": req.idempotency_key,
                "expected_version": p.get("expected_version", 1),
            }
            tool_result = service.twin_refine_intent(
                user_id=loka_user_id,
                owner_name=owner_name,
                args=refine_args,
            )
            task_id = tool_result.get("task_id")
            version = int(tool_result.get("version", 1))
            render_type = "moment_card" if refine_args["action"] == "refine" else "status_dot"
            text_fallback = (
                "已按你的纠偏更新方向并核验新的人选。"
                if refine_args["action"] == "refine"
                else "已取消本次委托。"
            )
            web_url = f"{_app_base_url()}/missions/{p.get('mission_id')}"
        else:
            intent_text = str(p.get("text") or p.get("intent") or "").strip()
            routed_tool = "twin_delegate_mission"
            delegate_args: dict[str, Any] = {
                "intent": intent_text,
                "stake": p.get("stake"),
                "boundaries_tighten": p.get("boundaries_tighten"),
                "idempotency_key": req.idempotency_key,
            }
            tool_result = service.twin_delegate_mission(
                user_id=loka_user_id,
                owner_name=owner_name,
                args=delegate_args,
            )
            task_id = str(tool_result["task_id"])
            version = int(tool_result.get("version", 1))
            render_type = "moment_card"
            text_fallback = "已为你核验好 1 位合适人选，点击查看会前卡点并拍板。"
            web_url = f"{_app_base_url()}/missions/{tool_result['mission_id']}"

        response_payload = PublicResponseSanitizer.sanitize(
            {
                "accepted": True,
                "envelope_id": req.envelope_id,
                "event_id": x_loka_event_id or req.envelope_id,
                "loka_user_id": loka_user_id,
                "channel": req.channel,
                "routed_tool": routed_tool,
                "task_id": task_id,
                "result": tool_result,
                "outbound_reply": {
                    "render_type": render_type,
                    "text_fallback": text_fallback,
                    "web_url": web_url,
                },
                "version": version,
            }
        )
        service._save_idempotency(
            user_id=loka_user_id,
            tool_name="gateway_ingest",
            idempotency_key=idem_scope_key,
            payload_hash=payload_hash,
            response=response_payload,
        )
        return JSONResponse(status_code=200, content=response_payload)
    except McpToolError as err:
        return err.to_http_response()


@router.post("/internal/v1/gateway/webhooks", response_model=None)
def register_gateway_webhook(
    body: RegisterWebhookRequest,
    request: Request,
) -> JSONResponse:
    """Register an outbound channel adapter webhook."""
    service = get_mcp_service(request)
    invalid_events = [e for e in body.subscribed_events if e not in VALID_WEBHOOK_EVENTS]
    if invalid_events:
        return McpToolError(
            code="INVALID_PARAMS",
            message=f"包含不支持的订阅事件：{', '.join(invalid_events)}",
        ).to_http_response()
    webhook_id = _new_id("whk")
    now_iso = utc_now_iso()
    events = list(dict.fromkeys(body.subscribed_events))
    with service.store._lock:
        service.store._conn.execute(
            """
            INSERT INTO gateway_webhooks
                (webhook_id, adapter_id, callback_url, subscribed_events_json,
                 secret_ref, active, created_at)
            VALUES (?, ?, ?, ?, ?, 1, ?)
            """,
            (
                webhook_id,
                body.adapter_id,
                body.callback_url.strip(),
                json.dumps(events, ensure_ascii=False),
                body.secret_ref.strip(),
                now_iso,
            ),
        )
        service.store._conn.commit()
    return JSONResponse(
        status_code=201,
        content={
            "ok": True,
            "webhook": {
                "webhook_id": webhook_id,
                "adapter_id": body.adapter_id,
                "callback_url": body.callback_url.strip(),
                "subscribed_events": events,
                "secret_ref": body.secret_ref.strip(),
                "active": True,
                "retry_backoff_seconds": [2, 8, 30],
                "created_at": now_iso,
            },
        },
    )


@router.get("/internal/v1/gateway/webhooks")
def list_gateway_webhooks(request: Request) -> dict[str, Any]:
    """List registered outbound channel adapter webhooks."""
    service = get_mcp_service(request)
    with service.store._lock:
        rows = service.store._conn.execute(
            "SELECT * FROM gateway_webhooks ORDER BY created_at DESC"
        ).fetchall()
    webhooks = [
        {
            "webhook_id": str(r["webhook_id"]),
            "adapter_id": str(r["adapter_id"]),
            "callback_url": str(r["callback_url"]),
            "subscribed_events": json.loads(str(r["subscribed_events_json"])),
            "secret_ref": str(r["secret_ref"]),
            "active": bool(r["active"]),
            "created_at": str(r["created_at"]),
        }
        for r in rows
    ]
    return {"ok": True, "count": len(webhooks), "webhooks": webhooks}


@router.get("/internal/v1/gateway/bindings")
def list_channel_bindings(
    request: Request,
    loka_user_id: str | None = Query(default=None),
    channel: str | None = Query(default=None),
) -> dict[str, Any]:
    """List cross-channel identity bindings."""
    service = get_mcp_service(request)
    query = "SELECT * FROM channel_identity_bindings WHERE 1=1"
    params: list[Any] = []
    if loka_user_id:
        query += " AND loka_user_id = ?"
        params.append(loka_user_id.strip())
    if channel:
        query += " AND channel = ?"
        params.append(channel.strip().lower())
    query += " ORDER BY updated_at DESC"
    with service.store._lock:
        rows = service.store._conn.execute(query, tuple(params)).fetchall()
    bindings = [
        {
            "loka_user_id": str(r["loka_user_id"]),
            "channel": str(r["channel"]),
            "external_user_ref": str(r["external_user_ref"]),
            "last_thread_ref": str(r["last_thread_ref"]),
            "opt_in_status": str(r["opt_in_status"]),
            "window_expires_at": str(r["window_expires_at"]) or None,
            "updated_at": str(r["updated_at"]),
        }
        for r in rows
    ]
    return {"ok": True, "count": len(bindings), "bindings": bindings}


@router.post("/internal/v1/gateway/bindings")
def upsert_channel_binding_endpoint(
    body: UpsertBindingRequest,
    request: Request,
) -> dict[str, Any]:
    """Create or update a cross-channel identity binding."""
    service = get_mcp_service(request)
    binding = _upsert_channel_binding(
        service.store,
        loka_user_id=body.loka_user_id,
        channel=body.channel,
        external_user_ref=body.external_user_ref,
        last_thread_ref=body.last_thread_ref,
        opt_in_status=body.opt_in_status,
        window_expires_at=body.window_expires_at,
    )
    out: dict[str, Any] = {"ok": True, "binding": binding}
    if body.channel == "whatsapp" and body.opt_in_status == "opted_in":
        out["whatsapp_utility_template_sample"] = build_whatsapp_utility_template(
            category_label="商业引荐直连",
            peer_label="已核验人选",
            moment_id="mom_sample000001",
        )
    return out


# ---------------------------------------------------------------------------
# 2. B-Side Zero-Login guest_token 3 Endpoints
# ---------------------------------------------------------------------------


class GuestAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=600)
    idempotency_key: str | None = None


class GuestRespondRequest(BaseModel):
    decision: Literal["want", "pass"]
    selected_slot: str | None = None
    guest_email: str | None = Field(default=None, max_length=254)
    opt_out_future: bool = False
    idempotency_key: str = Field(..., min_length=1, max_length=128)
    expected_version: int = Field(..., ge=1)


@router.get("/api/v1/guest/receptions/{reception_id}", response_model=None)
def get_guest_reception(
    reception_id: str,
    request: Request,
    t: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
) -> JSONResponse:
    """Zero-login B-side reception briefing (strictly hides owner PII before mutual_consent)."""
    service = get_mcp_service(request)
    try:
        token = _extract_guest_token(authorization, t)
        verify_guest_token(token, expected_reception_id=reception_id)

        with service.store._lock:
            rec = service.store._conn.execute(
                "SELECT * FROM mcp_receptions WHERE reception_id = ?",
                (reception_id,),
            ).fetchone()
            if rec is None:
                raise McpToolError(code="GUEST_TOKEN_EXPIRED", message="接待页不存在或已失效。")
            if int(rec["expires_ts"]) < int(time.time()) or str(rec["state"]) == "EXPIRED":
                raise McpToolError(
                    code="GUEST_TOKEN_EXPIRED", message="接待页已超过 72 小时有效期。"
                )

            # Transition INVITED -> VIEWED on first open
            current_state = str(rec["state"])
            current_version = int(rec["version"])
            if current_state == "INVITED":
                now_iso = utc_now_iso()
                current_state = "VIEWED"
                service.store._conn.execute(
                    "UPDATE mcp_receptions SET state = 'VIEWED', updated_at = ? "
                    "WHERE reception_id = ?",
                    (now_iso, reception_id),
                )
                service.store._conn.commit()

            moment_row = service.store._conn.execute(
                "SELECT * FROM mcp_moments WHERE moment_id = ?",
                (str(rec["moment_id"]),),
            ).fetchone()
            mission_row = service.store._conn.execute(
                "SELECT * FROM mcp_missions WHERE mission_id = ?",
                (str(rec["mission_id"]),),
            ).fetchone()
            owner_acc = service.store.get_auth_user(str(rec["user_id"]))

        owner_name = str(owner_acc.get("name") or "发起方负责人") if owner_acc else "发起方负责人"
        intent_text = str(mission_row["intent"]) if mission_row is not None else ""
        selected_slots = (
            json.loads(str(moment_row["selected_slots_json"])) if moment_row is not None else []
        )
        proposed_slots = (
            json.loads(str(moment_row["proposed_slots_json"])) if moment_row is not None else []
        )
        effective_slots = selected_slots or proposed_slots

        payload: dict[str, Any] = {
            "ok": True,
            "reception_id": reception_id,
            "state": current_state,
            "initiator_public_card": {
                "name": owner_name,
                "intent_summary": intent_text[:120],
            },
            "path_trace": str(moment_row["path_trace"]) if moment_row is not None else "",
            "commercial_overlap": str(moment_row["commercial_overlap"])
            if moment_row is not None
            else "",
            "pre_meeting_blockers": (
                json.loads(str(moment_row["pre_meeting_blockers_json"]))
                if moment_row is not None
                else []
            ),
            "proposed_slots": effective_slots,
            "remaining_turns": int(rec["remaining_turns"]),
            "circuit_broken": bool(rec["circuit_broken"]),
            "qa_history": json.loads(str(rec["qa_history_json"])),
            "mutual_consent": bool(rec["mutual_consent"]),
            "expires_at": str(rec["expires_at"]),
            "version": current_version,
        }
        # Only expose CC intro / commitment after mutual_consent
        if bool(rec["mutual_consent"]):
            payload["cc_intro"] = json.loads(str(rec["cc_intro_json"]))
            payload["commitment_id"] = str(rec["commitment_id"])
            payload["email_thread"] = get_email_thread_snapshot(
                service.store, reception_id=reception_id
            )
        return JSONResponse(status_code=200, content=PublicResponseSanitizer.sanitize(payload))
    except McpToolError as err:
        return err.to_http_response()


@router.post("/api/v1/guest/receptions/{reception_id}/ask", response_model=None)
def ask_guest_reception(
    reception_id: str,
    body: GuestAskRequest,
    request: Request,
    t: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
) -> JSONResponse:
    """Zero-login B-side Q&A calling ``twin_ask_guest_reception`` (<=3 turns + Fail-Closed)."""
    service = get_mcp_service(request)
    try:
        token = _extract_guest_token(authorization, t)
        if body.idempotency_key:
            payload_hash, cached = service._check_idempotency(
                user_id=f"guest:{reception_id}",
                tool_name="guest_ask",
                idempotency_key=body.idempotency_key,
                payload={"reception_id": reception_id, "question": body.question},
            )
            if cached is not None:
                return JSONResponse(status_code=200, content=cached)
        else:
            payload_hash = ""

        res = service.twin_ask_guest_reception(
            args={
                "reception_id": reception_id,
                "guest_token": token,
                "question": body.question,
            }
        )
        out = PublicResponseSanitizer.sanitize({"ok": True, **res})
        if body.idempotency_key:
            service._save_idempotency(
                user_id=f"guest:{reception_id}",
                tool_name="guest_ask",
                idempotency_key=body.idempotency_key,
                payload_hash=payload_hash,
                response=out,
            )
        return JSONResponse(status_code=200, content=out)
    except McpToolError as err:
        return err.to_http_response()


@router.post("/api/v1/guest/receptions/{reception_id}/respond", response_model=None)
def respond_guest_reception(
    reception_id: str,
    body: GuestRespondRequest,
    request: Request,
    t: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
) -> JSONResponse:
    """Zero-login B-side decision: ``want`` unlocks mutual_consent, Boardy CC & commitment_id."""
    service = get_mcp_service(request)
    try:
        token = _extract_guest_token(authorization, t)
        verify_guest_token(token, expected_reception_id=reception_id)

        payload_hash, cached = service._check_idempotency(
            user_id=f"guest:{reception_id}",
            tool_name="guest_respond",
            idempotency_key=body.idempotency_key,
            payload=body.model_dump(exclude={"idempotency_key"}),
        )
        if cached is not None:
            return JSONResponse(status_code=200, content=cached)

        with service.store._lock:
            rec = service.store._conn.execute(
                "SELECT * FROM mcp_receptions WHERE reception_id = ?",
                (reception_id,),
            ).fetchone()
            if rec is None:
                raise McpToolError(code="GUEST_TOKEN_EXPIRED", message="接待页不存在或已失效。")
            if int(rec["expires_ts"]) < int(time.time()):
                raise McpToolError(code="GUEST_TOKEN_EXPIRED", message="接待页已过期。")
            current_version = int(rec["version"])
            if current_version != body.expected_version:
                raise McpToolError(
                    code="VERSION_CONFLICT",
                    message=(
                        f"接待页版本冲突（当前 {current_version}，传入 {body.expected_version}）。"
                    ),
                    data={"current_version": current_version},
                )
            moment_row = service.store._conn.execute(
                "SELECT * FROM mcp_moments WHERE moment_id = ?",
                (str(rec["moment_id"]),),
            ).fetchone()
            mission_row = service.store._conn.execute(
                "SELECT * FROM mcp_missions WHERE mission_id = ?",
                (str(rec["mission_id"]),),
            ).fetchone()

        assert moment_row is not None
        now_iso = utc_now_iso()
        new_version = current_version + 1

        if body.decision == "pass":
            with service.store._lock:
                service.store._conn.execute(
                    """
                    UPDATE mcp_receptions
                    SET state = 'DECLINED', version = ?, updated_at = ?
                    WHERE reception_id = ?
                    """,
                    (new_version, now_iso, reception_id),
                )
                service.store._conn.execute(
                    """
                    UPDATE mcp_moments
                    SET status = 'closed', state = 'closed', version = version + 1, updated_at = ?
                    WHERE moment_id = ?
                    """,
                    (now_iso, str(rec["moment_id"])),
                )
                if body.opt_out_future:
                    service.store._conn.execute(
                        """
                        INSERT OR REPLACE INTO gateway_guest_opt_outs
                            (opaque_peer_id, reception_id, opted_out_at)
                        VALUES (?, ?, ?)
                        """,
                        (str(rec["opaque_peer_id"]), reception_id, now_iso),
                    )
                service.store._conn.commit()
            out = PublicResponseSanitizer.sanitize(
                {
                    "ok": True,
                    "reception_id": reception_id,
                    "state": "DECLINED",
                    "mutual_consent": False,
                    "opt_out_future": body.opt_out_future,
                    "version": new_version,
                }
            )
            service._save_idempotency(
                user_id=f"guest:{reception_id}",
                tool_name="guest_respond",
                idempotency_key=body.idempotency_key,
                payload_hash=payload_hash,
                response=out,
            )
            return JSONResponse(status_code=200, content=out)

        # decision == "want": write mutual_consent, unblind PII, dispatch dual-CC & commitment
        owner_id = str(rec["user_id"])
        owner_acc = service.store.get_auth_user(owner_id)
        owner_profile = get_or_default_profile(service.store, owner_id)
        owner_name = (
            owner_profile["display_name"]
            or (str(owner_acc.get("name") or "") if owner_acc else "")
            or "发起方负责人"
        )
        owner_email = (
            owner_profile["email"]
            or (str(owner_acc.get("email") or "").strip() if owner_acc else "")
            or f"{owner_id}@lokachat.ai"
        )

        peer_card = json.loads(str(moment_row["peer_public_card_json"]))
        peer_vault = json.loads(str(moment_row["peer_vault_json"]))
        peer_name = str(peer_card.get("name") or "受邀负责人")
        peer_company = str(peer_card.get("company") or "")
        peer_email = (body.guest_email or "").strip() or str(peer_vault.get("email") or "")
        blockers = json.loads(str(moment_row["pre_meeting_blockers_json"]))
        slots = json.loads(str(moment_row["selected_slots_json"])) or json.loads(
            str(moment_row["proposed_slots_json"])
        )
        chosen_slot = (body.selected_slot or "").strip() or (slots[0] if slots else "")
        intent_text = str(mission_row["intent"]) if mission_row is not None else ""

        cc_intro = service.provider.dispatch_dual_cc_intro(
            reception_id=reception_id,
            owner_name=owner_name,
            owner_email=owner_email,
            candidate_name=peer_name,
            candidate_email=peer_email,
            intent=intent_text,
            selected_slot=chosen_slot,
            pre_meeting_blockers=blockers,
        )
        if cc_intro.get("thread_id"):
            with service.store._lock:
                service.store._conn.execute(
                    """
                    UPDATE intro_email_threads
                    SET user_id = ?, moment_id = ?, mission_id = ?,
                        twin_name = ?, peer_org = ?
                    WHERE thread_id = ?
                    """,
                    (
                        owner_id,
                        str(rec["moment_id"]),
                        str(rec["mission_id"]),
                        owner_profile["twin_name"] or "我的分身",
                        peer_company,
                        str(cc_intro["thread_id"]),
                    ),
                )
                service.store._conn.commit()

        commitment_id = _new_id("cmt")
        due_default = (datetime.now(UTC) + timedelta(hours=24)).isoformat().replace("+00:00", "Z")
        default_promise = f"与 {peer_name} 完成 20 分钟会面并确认下一步推进节点"

        with service.store._lock:
            service.store._conn.execute(
                """
                INSERT INTO mcp_commitments
                    (commitment_id, reception_id, moment_id, mission_id, user_id,
                     peer_name, peer_company, opaque_peer_id, bet_id, promise_text,
                     due_at, fulfilled, state, version, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 'proposed', 1, ?, ?)
                """,
                (
                    commitment_id,
                    reception_id,
                    str(rec["moment_id"]),
                    str(rec["mission_id"]),
                    owner_id,
                    peer_name,
                    peer_company,
                    str(rec["opaque_peer_id"]),
                    str(moment_row["bet_id"] or ""),
                    default_promise,
                    due_default,
                    now_iso,
                    now_iso,
                ),
            )
            service.store._conn.execute(
                """
                UPDATE mcp_receptions
                SET state = 'CC_INTRO_SENT',
                    selected_slot = ?,
                    mutual_consent = 1,
                    mutual_consent_ts = ?,
                    cc_intro_json = ?,
                    commitment_id = ?,
                    version = ?,
                    updated_at = ?
                WHERE reception_id = ?
                """,
                (
                    chosen_slot,
                    now_iso,
                    json.dumps(cc_intro, ensure_ascii=False),
                    commitment_id,
                    new_version,
                    now_iso,
                    reception_id,
                ),
            )
            service.store._conn.execute(
                """
                UPDATE mcp_moments
                SET status = 'mutual_locked',
                    state = 'mutual_locked',
                    version = version + 1,
                    updated_at = ?
                WHERE moment_id = ?
                """,
                (now_iso, str(rec["moment_id"])),
            )
            service.store._conn.commit()

        unblinded_contacts = {
            "owner": {"name": owner_name, "email": owner_email},
            "peer": {
                "name": peer_name,
                "company": peer_company,
                "email": peer_email,
                "linkedin_url": str(peer_vault.get("linkedin_url") or ""),
            },
        }
        email_thread = get_email_thread_snapshot(service.store, reception_id=reception_id)
        out = PublicResponseSanitizer.sanitize(
            {
                "ok": True,
                "reception_id": reception_id,
                "state": "CC_INTRO_SENT",
                "mutual_consent": True,
                "mutual_consent_ts": now_iso,
                "selected_slot": chosen_slot,
                "unblinded_contacts": unblinded_contacts,
                "cc_intro": cc_intro,
                "email_thread": email_thread,
                "commitment_id": commitment_id,
                "handshake_preview": {
                    "title": "本次会面收口（仅双方可见）",
                    "promise_text": default_promise,
                    "due_at": due_default,
                },
                "version": new_version,
            }
        )
        service._save_idempotency(
            user_id=f"guest:{reception_id}",
            tool_name="guest_respond",
            idempotency_key=body.idempotency_key,
            payload_hash=payload_hash,
            response=out,
        )
        return JSONResponse(status_code=200, content=out)
    except McpToolError as err:
        return err.to_http_response()


# ---------------------------------------------------------------------------
# 3. Frontend Living Concierge Single-Canvas REST Facade (100% mcp_server core)
# ---------------------------------------------------------------------------


class CanvasDelegateRequest(BaseModel):
    intent: str = Field(..., min_length=4, max_length=1000)
    stake: dict[str, Any] | None = None
    boundaries_tighten: dict[str, Any] | None = None
    idempotency_key: str = Field(default_factory=lambda: str(uuid.uuid4()))


class CanvasRefineRequest(BaseModel):
    action: Literal["refine", "cancel"] = "refine"
    delta_text: str | None = None
    idempotency_key: str = Field(default_factory=lambda: str(uuid.uuid4()))
    expected_version: int = Field(..., ge=1)


class CanvasDecideRequest(BaseModel):
    decision: Literal["want", "pass", "pivot"]
    selected_slots: list[str] | None = None
    pivot_hint: str | None = None
    record_consent_ts: int | None = None
    human_assert_token: str
    idempotency_key: str = Field(default_factory=lambda: str(uuid.uuid4()))
    expected_version: int = Field(..., ge=1)


class CanvasCreateReceptionRequest(BaseModel):
    delivery_mode: Literal["email", "human_forward", "web_link"] = "web_link"
    ttl_hours: int = Field(default=72, ge=1, le=72)
    idempotency_key: str = Field(default_factory=lambda: str(uuid.uuid4()))
    expected_version: int = Field(..., ge=1)


class CanvasConfirmFulfillmentRequest(BaseModel):
    stage: Literal["lock_promise", "confirm_24h"]
    promise_text: str | None = None
    due_at: str | None = None
    fulfilled: bool | None = None
    human_assert_token: str
    idempotency_key: str = Field(default_factory=lambda: str(uuid.uuid4()))
    expected_version: int = Field(..., ge=1)


class CanvasUpdateMemoryRequest(BaseModel):
    patch_preferences: dict[str, Any] | None = None
    boundaries: dict[str, Any] | None = None
    opt_out_global: bool | None = None
    idempotency_key: str = Field(default_factory=lambda: str(uuid.uuid4()))
    expected_version: int = Field(..., ge=1)


@router.post("/api/v1/canvas/delegate", response_model=None)
def canvas_delegate(body: CanvasDelegateRequest, request: Request) -> JSONResponse:
    service = get_mcp_service(request)
    user_id, owner_name, _ = resolve_user_context(service.store, request)
    try:
        delegated = service.twin_delegate_mission(
            user_id=user_id,
            owner_name=owner_name,
            args=body.model_dump(exclude_none=True),
        )
        moments_res = service.twin_get_moments(
            user_id=user_id,
            args={"mission_id": delegated["mission_id"], "limit": 3},
        )
        return JSONResponse(
            status_code=200,
            content=PublicResponseSanitizer.sanitize(
                {"ok": True, **delegated, "moments": moments_res["moments"]}
            ),
        )
    except McpToolError as err:
        return err.to_http_response()


@router.get("/api/v1/canvas/missions/{mission_id}", response_model=None)
def canvas_get_mission(
    mission_id: str,
    request: Request,
    limit: int = Query(default=3, ge=1, le=3),
) -> JSONResponse:
    service = get_mcp_service(request)
    user_id, owner_name, _ = resolve_user_context(service.store, request)
    client_surface = resolve_client_surface(request)
    try:
        mission_res = service.read_resource(
            uri=f"lokachat://twin/missions/{mission_id}",
            user_id=user_id,
            owner_name=owner_name,
            client_surface=client_surface,
        )
        moments_res = service.twin_get_moments(
            user_id=user_id,
            args={"mission_id": mission_id, "limit": limit},
        )
        return JSONResponse(
            status_code=200,
            content=PublicResponseSanitizer.sanitize(
                {"ok": True, **mission_res, "moments": moments_res["moments"]}
            ),
        )
    except McpToolError as err:
        return err.to_http_response()


@router.post("/api/v1/canvas/missions/{mission_id}/refine", response_model=None)
def canvas_refine_mission(
    mission_id: str,
    body: CanvasRefineRequest,
    request: Request,
) -> JSONResponse:
    service = get_mcp_service(request)
    user_id, owner_name, _ = resolve_user_context(service.store, request)
    try:
        args = {"mission_id": mission_id, **body.model_dump(exclude_none=True)}
        res = service.twin_refine_intent(user_id=user_id, owner_name=owner_name, args=args)
        return JSONResponse(
            status_code=200, content=PublicResponseSanitizer.sanitize({"ok": True, **res})
        )
    except McpToolError as err:
        return err.to_http_response()


@router.post("/api/v1/canvas/moments/{moment_id}/decide", response_model=None)
def canvas_decide_moment(
    moment_id: str,
    body: CanvasDecideRequest,
    request: Request,
) -> JSONResponse:
    service = get_mcp_service(request)
    user_id, owner_name, _ = resolve_user_context(service.store, request)
    try:
        args = {"moment_id": moment_id, **body.model_dump(exclude_none=True)}
        res = service.twin_decide_match(user_id=user_id, owner_name=owner_name, args=args)
        return JSONResponse(
            status_code=200, content=PublicResponseSanitizer.sanitize({"ok": True, **res})
        )
    except McpToolError as err:
        return err.to_http_response()


@router.post("/api/v1/canvas/moments/{moment_id}/reception", response_model=None)
def canvas_create_reception(
    moment_id: str,
    body: CanvasCreateReceptionRequest,
    request: Request,
) -> JSONResponse:
    service = get_mcp_service(request)
    user_id, owner_name, _ = resolve_user_context(service.store, request)
    try:
        args = {"moment_id": moment_id, **body.model_dump(exclude_none=True)}
        res = service.twin_create_reception(user_id=user_id, owner_name=owner_name, args=args)
        return JSONResponse(
            status_code=200, content=PublicResponseSanitizer.sanitize({"ok": True, **res})
        )
    except McpToolError as err:
        return err.to_http_response()


@router.post("/api/v1/canvas/commitments/{commitment_id}/confirm", response_model=None)
def canvas_confirm_commitment(
    commitment_id: str,
    body: CanvasConfirmFulfillmentRequest,
    request: Request,
) -> JSONResponse:
    service = get_mcp_service(request)
    user_id, _, _ = resolve_user_context(service.store, request)
    client_surface = resolve_client_surface(request)
    try:
        args = {"commitment_id": commitment_id, **body.model_dump(exclude_none=True)}
        res = service.twin_confirm_fulfillment(
            user_id=user_id,
            client_surface=client_surface,
            args=args,
        )
        return JSONResponse(
            status_code=200, content=PublicResponseSanitizer.sanitize({"ok": True, **res})
        )
    except McpToolError as err:
        return err.to_http_response()


@router.get("/api/v1/canvas/memory", response_model=None)
def canvas_get_memory(
    request: Request,
    scope: str = Query(default="all"),
) -> JSONResponse:
    service = get_mcp_service(request)
    user_id, _, _ = resolve_user_context(service.store, request)
    try:
        res = service.twin_get_memory(user_id=user_id, args={"scope": scope})
        return JSONResponse(
            status_code=200, content=PublicResponseSanitizer.sanitize({"ok": True, **res})
        )
    except McpToolError as err:
        return err.to_http_response()


@router.post("/api/v1/canvas/memory", response_model=None)
def canvas_update_memory(
    body: CanvasUpdateMemoryRequest,
    request: Request,
) -> JSONResponse:
    service = get_mcp_service(request)
    user_id, _, _ = resolve_user_context(service.store, request)
    try:
        res = service.twin_update_memory(
            user_id=user_id,
            args=body.model_dump(exclude_none=True),
        )
        return JSONResponse(
            status_code=200, content=PublicResponseSanitizer.sanitize({"ok": True, **res})
        )
    except McpToolError as err:
        return err.to_http_response()


__all__ = [
    "GATEWAY_REPLAY_WINDOW_SECONDS",
    "VALID_ADAPTER_IDS",
    "VALID_CHANNELS",
    "VALID_WEBHOOK_EVENTS",
    "build_signed_webhook_event",
    "build_whatsapp_utility_template",
    "router",
    "sign_gateway_payload",
    "verify_gateway_signature",
]
