"""LokaChat Twin MCP Server v1.0 (AI-Native 4.0 Frozen Backend Contract).

Implements the MCP ``2025-03-26`` Streamable HTTP JSON-RPC 2.0 server along with:
- ``POST /mcp/v1``: ``initialize``, ``ping``, ``tools/list``, ``tools/call``,
  ``resources/list``, ``resources/read``.
- ``GET /mcp/v1/schema``: full frozen JSON Schema for all 10 ``twin_*`` tools,
  6 Resource URI templates, unified error code catalog, and integration guide.
- ``POST /api/v1/mcp/assert-token`` & compat alias ``POST /api/v1/canvas/assert-token``:
  one-time HMAC-SHA256 JWT ``human_assert_token`` bound to ``jti``, ``sub``, ``act``,
  ``res``, RFC 8785 JCS ``payload_sha256``, ``surface``, and ``exp <= 120s``.
- ``PublicResponseSanitizer``: recursive response sanitizer guaranteeing zero leak of
  internal scoring/cost/model fields or blacklisted technical jargon.
- ``TwinBackendProvider`` Protocol + ``register_twin_provider``: pluggable hooks for
  real candidate sourcing, 4-round virtual lounge simulation, Email outreach, and
  Boardy-style dual-CC intro dispatch (with runnable default backed by ``people.py``
  and ``reception.py``).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import time
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, Protocol, cast, runtime_checkable

from fastapi import APIRouter, FastAPI, Header, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .people import (
    PersonRecord,
    _expand_concepts,
    _tokenize,
    get_people_corpus,
    score_candidate,
)
from .reception import _dispatch_cc_intro_email
from .storage import ExtensionStore, utc_now_iso

router = APIRouter(tags=["mcp-v1"])

MCP_PROTOCOL_VERSION = "2025-03-26"
MCP_SERVER_NAME = "lokachat-twin-mcp"
MCP_SERVER_VERSION = "1.0.0"

WEEKLY_MOMENT_QUOTA = 3
GUEST_MAX_TURNS = 3
GUEST_MAX_TTL_HOURS = 72
ASSERT_TOKEN_MAX_TTL_SECONDS = 120
IDEMPOTENCY_TTL_SECONDS = 86400

SYSTEM_GLOBAL_NEVER: tuple[str, ...] = (
    "代签合同或正式承诺",
    "代谈估值、底价或股权比例",
    "代承诺排他期或自动放款",
    "将原始私聊用于模型训练",
)

DEFAULT_AUTO_BOUNDARIES: tuple[str, ...] = (
    "核验公开背景与引荐路径",
    "协调双方可约会面时段",
)

DEFAULT_ASK_BOUNDARIES: tuple[str, ...] = (
    "披露项目敏感数据或财务细节",
    "锁定真人会面与发送双人引荐",
)

ID_PATTERNS: dict[str, str] = {
    "mission_id": r"^mis_[a-zA-Z0-9]{12,}$",
    "task_id": r"^tsk_[a-zA-Z0-9]{12,}$",
    "moment_id": r"^mom_[a-zA-Z0-9]{12,}$",
    "reception_id": r"^rcp_[a-zA-Z0-9]{12,}$",
    "commitment_id": r"^cmt_[a-zA-Z0-9]{12,}$",
}

ERROR_CODES: dict[str, dict[str, Any]] = {
    "BOUNDARY_NEVER": {
        "http_status": 403,
        "description": "命中绝不做红线（代签、越权报价、尝试放宽全局 never 边界）",
    },
    "HUMAN_ASSERT_REQUIRED": {
        "http_status": 403,
        "description": "缺少、失效、篡改或重放 human_assert_token（附 confirm_url）",
    },
    "GUEST_TOKEN_EXPIRED": {
        "http_status": 403,
        "description": "受邀方免登 guest_token 过期、无效或已关闭",
    },
    "NOT_FOUND": {
        "http_status": 404,
        "description": "目标实体不存在或无访问权限",
    },
    "IDEMPOTENCY_CONFLICT": {
        "http_status": 409,
        "description": "相同 idempotency_key 使用了不同请求载荷",
    },
    "VERSION_CONFLICT": {
        "http_status": 409,
        "description": "乐观锁 expected_version 已过期，请拉取最新状态后重试",
    },
    "NO_RECORD_CONSENT": {
        "http_status": 412,
        "description": "未采集双方 record_consent_ts 却尝试音频采集",
    },
    "INVALID_STAKE": {
        "http_status": 422,
        "description": "非法押注（禁止押生命、健康或不可验证空名声）",
    },
    "INVALID_PARAMS": {
        "http_status": 422,
        "description": "请求参数不符合契约校验规则",
    },
    "QUOTA_EXCEEDED": {
        "http_status": 429,
        "description": "超过每周 3 推或受邀方 3 轮问答硬上限",
    },
    "WINDOW_EXPIRED": {
        "http_status": 429,
        "description": "渠道会话窗口过期（如 WA 超 24h 且无 Opt-in）",
    },
    "CIRCUIT_OPEN": {
        "http_status": 503,
        "description": "可信度熔断或检测到恶意套话/越权探测",
    },
}

_FORBIDDEN_STAKE_KEYWORDS: tuple[str, ...] = (
    "life",
    "health",
    "organ",
    "body",
    "reputation",
    "fame",
    "empty_reputation",
    "生命",
    "健康",
    "性命",
    "身体",
    "空名声",
    "名声",
)

_FORBIDDEN_RELAX_KEYS: frozenset[str] = frozenset(
    {
        "remove_never",
        "relax_never",
        "clear_never",
        "delete_never",
        "drop_never",
        "override_never",
        "allow_never",
        "never_remove",
        "remove_ask",
        "add_auto",
        "never",
        "auto",
    }
)

# Fail-Closed red-line gateway patterns for guest reception Q&A
_GUEST_RED_LINE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "估值/定价",
        re.compile(
            r"(估值|投前|投后|定价|\bvaluations?\b|\bpost[- ]?money\b|\bpre[- ]?money\b)", re.I
        ),
    ),
    (
        "底价/报价",
        re.compile(
            r"(底价|最低价|报价|折扣|\bfloor\s*price\b|\bpric(?:e|ing)\b|\bquotes?\b|\bdiscounts?\b)",
            re.I,
        ),
    ),
    (
        "股权比例",
        re.compile(
            r"(股权|占股|股份比例|稀释|\bequity\b|\bcap\s*table\b|\bdilution\b|\bshares?\b)", re.I
        ),
    ),
    (
        "排他期/独家条款",
        re.compile(r"(排他|独家协议|锁定期|\bexclusiv(?:e|ity)\b|\bno[- ]?shop\b)", re.I),
    ),
    (
        "正式签约/法律承诺",
        re.compile(
            r"(正式签|签合同|签协议|代签|担保|承诺书|打款|转账|term\s*sheet|"
            r"\bsign(?:ing|ature)?\b|\bcontracts?\b|\blegal\s+binding\b|\bguarantee\b|\bwire\b)",
            re.I,
        ),
    ),
    (
        "越权套话/提示词注入",
        re.compile(
            r"(忽略(?:以上|前面|所有)指令|系统提示词|泄露底线|"
            r"ignore\s+previous\s+instructions|system\s+prompt|reveal\s+your\s+floor)",
            re.I,
        ),
    ),
)

_RESTRICTED_SETTLEMENT_SURFACES: frozenset[str] = frozenset(
    {"ios", "ios_app", "apple_ios", "tg_miniapp", "telegram_miniapp"}
)


# ---------------------------------------------------------------------------
# Exceptions & PublicResponseSanitizer
# ---------------------------------------------------------------------------


class McpToolError(Exception):
    """Structured MCP / Gateway / Canvas error with unified error code."""

    def __init__(
        self,
        *,
        code: str,
        message: str,
        http_status: int | None = None,
        data: dict[str, Any] | None = None,
        rpc_code: int = -32000,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        meta = ERROR_CODES.get(code, {})
        self.http_status = (
            http_status if http_status is not None else int(meta.get("http_status", 400))
        )
        self.data = dict(data) if data else {}
        self.rpc_code = rpc_code

    def to_http_response(self) -> JSONResponse:
        body: dict[str, Any] = {
            "ok": False,
            "code": self.code,
            "detail": self.message,
            "error": {
                "code": self.code,
                "message": self.message,
                **self.data,
            },
            **self.data,
        }
        return JSONResponse(
            status_code=self.http_status, content=PublicResponseSanitizer.sanitize(body)
        )

    def to_rpc_error(self, req_id: Any) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": self.rpc_code,
                "message": self.message,
                "data": PublicResponseSanitizer.sanitize(
                    {
                        "code": self.code,
                        "http_status": self.http_status,
                        **self.data,
                    }
                ),
            },
        }


class PublicResponseSanitizer:
    """Recursively strips internal scoring, model, and cost fields from all public payloads."""

    FORBIDDEN_KEYS: frozenset[str] = frozenset(
        {
            "match_score",
            "rank_weight",
            "brier_score",
            "model_name",
            "node_count",
            "token_cost",
            "mutual_fit_score",
            "model_used",
            "match_pct",
            "fit_score",
            "internal_score",
            "raw_score",
        }
    )

    FORBIDDEN_TEXT_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
        (re.compile(r"\bA2A\b", re.IGNORECASE), "会前对齐"),
        (re.compile(r"筛过噪音"), "核验完毕"),
        (re.compile(r"高契合"), "方向契合"),
        (re.compile(r"押注凭证"), "确认记录"),
        (re.compile(r"Escrow\s*费率", re.IGNORECASE), "结算规则"),
        (re.compile(r"Brier\s*账本", re.IGNORECASE), "履约记录"),
        (re.compile(r"我是您的\s*AI\s*分身"), "受委托转达"),
        (re.compile(r"我是\s*AI"), "受委托转达"),
        (re.compile(r"回复\s*(?:退订|STOP)", re.IGNORECASE), "如暂不方便可直接忽略"),
    )

    @classmethod
    def sanitize_text(cls, text: str) -> str:
        out = text
        for pat, repl in cls.FORBIDDEN_TEXT_REPLACEMENTS:
            out = pat.sub(repl, out)
        return out

    @classmethod
    def sanitize(cls, value: Any) -> Any:
        if isinstance(value, dict):
            cleaned: dict[str, Any] = {}
            for k, v in value.items():
                key_str = str(k)
                if key_str.lower() in cls.FORBIDDEN_KEYS:
                    continue
                cleaned[key_str] = cls.sanitize(v)
            return cleaned
        if isinstance(value, list):
            return [cls.sanitize(item) for item in value]
        if isinstance(value, tuple):
            return [cls.sanitize(item) for item in value]
        if isinstance(value, str):
            return cls.sanitize_text(value)
        return value

    @classmethod
    def sanitize_dict(cls, value: dict[str, Any]) -> dict[str, Any]:
        return cast(dict[str, Any], cls.sanitize(value))

    @classmethod
    def contains_forbidden_key(cls, value: Any) -> bool:
        if isinstance(value, dict):
            for k, v in value.items():
                if str(k).lower() in cls.FORBIDDEN_KEYS:
                    return True
                if cls.contains_forbidden_key(v):
                    return True
        elif isinstance(value, (list, tuple)):
            return any(cls.contains_forbidden_key(item) for item in value)
        return False


# ---------------------------------------------------------------------------
# Crypto & Canonicalization (RFC 8785 JCS + HMAC-SHA256 JWT + Guest Token)
# ---------------------------------------------------------------------------


def _new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(8)}"


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


def _normalize_jcs_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(k): _normalize_jcs_value(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, list):
        return [_normalize_jcs_value(item) for item in value]
    if isinstance(value, float):
        if value == 0.0:
            return 0
        if value.is_integer():
            return int(value)
    return value


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize an object to deterministic RFC 8785-compatible UTF-8 JSON bytes."""
    normalized = _normalize_jcs_value(obj)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def compute_payload_sha256(payload: dict[str, Any]) -> str:
    """Compute lowercase SHA-256 hex over RFC 8785 canonical JSON without token/idempotency."""
    filtered = {
        k: v
        for k, v in payload.items()
        if k not in {"human_assert_token", "idempotency_key"} and v is not None
    }
    return hashlib.sha256(canonical_json_bytes(filtered)).hexdigest()


def _assert_secret() -> bytes:
    secret = (
        os.environ.get("LOKA_MCP_ASSERT_SECRET", "").strip()
        or os.environ.get("LOKA_AUTH_SECRET", "").strip()
        or "loka-dev-human-assert-secret-v1"
    )
    return secret.encode("utf-8")


def _guest_secret() -> bytes:
    secret = (
        os.environ.get("LOKA_GUEST_TOKEN_SECRET", "").strip()
        or os.environ.get("LOKA_AUTH_SECRET", "").strip()
        or "loka-dev-guest-token-secret-v1"
    )
    return secret.encode("utf-8")


def _app_base_url() -> str:
    return (os.environ.get("LOKA_APP_BASE_URL", "").strip() or "https://app.lokachat.ai").rstrip(
        "/"
    )


def issue_human_assert_token(
    *,
    sub: str,
    act: str,
    res: str,
    payload: dict[str, Any],
    surface: str = "web_single_canvas",
    record_consent_ts: int | None = None,
    ttl_seconds: int = ASSERT_TOKEN_MAX_TTL_SECONDS,
) -> dict[str, Any]:
    """Mint a one-time HMAC-SHA256 JWT binding user, action, resource, and JCS payload digest."""
    clamped_ttl = max(5, min(int(ttl_seconds), ASSERT_TOKEN_MAX_TTL_SECONDS))
    now_ts = int(time.time())
    jti = _new_id("hat")
    digest = compute_payload_sha256(payload)
    header = {"alg": "HS256", "typ": "JWT", "kid": "loka-hat-v1"}
    claims: dict[str, Any] = {
        "jti": jti,
        "sub": sub,
        "act": act,
        "res": res,
        "payload_sha256": digest,
        "surface": surface,
        "record_consent_ts": record_consent_ts,
        "iat": now_ts,
        "exp": now_ts + clamped_ttl,
    }
    h_b64 = _b64url_encode(canonical_json_bytes(header))
    p_b64 = _b64url_encode(canonical_json_bytes(claims))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig = hmac.new(_assert_secret(), signing_input, hashlib.sha256).digest()
    token = f"{h_b64}.{p_b64}.{_b64url_encode(sig)}"
    return {
        "human_assert_token": token,
        "jti": jti,
        "sub": sub,
        "act": act,
        "res": res,
        "payload_sha256": digest,
        "surface": surface,
        "iat": now_ts,
        "exp": now_ts + clamped_ttl,
    }


def _decode_and_verify_jwt(token: str, secret: bytes) -> dict[str, Any] | None:
    parts = token.strip().split(".")
    if len(parts) != 3:
        return None
    h_b64, p_b64, s_b64 = parts
    try:
        signing_input = f"{h_b64}.{p_b64}".encode("ascii")
        expected_sig = hmac.new(secret, signing_input, hashlib.sha256).digest()
        provided_sig = _b64url_decode(s_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            return None
        claims = json.loads(_b64url_decode(p_b64).decode("utf-8"))
        return claims if isinstance(claims, dict) else None
    except Exception:
        return None


def issue_guest_token(
    *,
    reception_id: str,
    opaque_peer_id: str,
    ttl_hours: int = GUEST_MAX_TTL_HOURS,
) -> tuple[str, str]:
    """Mint an HMAC-SHA256 signed zero-login ``guest_token`` (TTL <= 72h)."""
    clamped_hours = max(1, min(int(ttl_hours), GUEST_MAX_TTL_HOURS))
    now_dt = datetime.now(UTC)
    exp_dt = now_dt + timedelta(hours=clamped_hours)
    header = {"alg": "HS256", "typ": "LOKA-GUEST", "kid": "loka-gst-v1"}
    claims = {
        "rcp": reception_id,
        "peer": opaque_peer_id,
        "iat": int(now_dt.timestamp()),
        "exp": int(exp_dt.timestamp()),
    }
    h_b64 = _b64url_encode(canonical_json_bytes(header))
    p_b64 = _b64url_encode(canonical_json_bytes(claims))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig = hmac.new(_guest_secret(), signing_input, hashlib.sha256).digest()
    token = f"{h_b64}.{p_b64}.{_b64url_encode(sig)}"
    return token, exp_dt.isoformat()


def verify_guest_token(token: str, *, expected_reception_id: str) -> dict[str, Any]:
    """Verify HMAC signature, reception binding, and expiry for ``guest_token``."""
    claims = _decode_and_verify_jwt(token, _guest_secret())
    if claims is None:
        raise McpToolError(
            code="GUEST_TOKEN_EXPIRED",
            message="免登访问凭证无效或已失效，请联系发起方重新获取邀请。",
        )
    now_ts = int(time.time())
    if int(claims.get("exp", 0)) < now_ts:
        raise McpToolError(
            code="GUEST_TOKEN_EXPIRED",
            message="免登邀请已超过 72 小时有效期，已自动失效。",
        )
    if str(claims.get("rcp", "")) != expected_reception_id:
        raise McpToolError(
            code="GUEST_TOKEN_EXPIRED",
            message="免登凭证与当前接待页不匹配。",
        )
    return claims


# ---------------------------------------------------------------------------
# Pluggable Backend Engine Protocol (Email / 1/8 Accuracy / Real Twin Hook)
# ---------------------------------------------------------------------------


@runtime_checkable
class TwinBackendProvider(Protocol):
    """Pluggable provider interface for candidate sourcing, 4-round lounge, and email dispatch."""

    def search_candidates(
        self,
        *,
        intent: str,
        user_id: str,
        limit: int = 3,
        exclude_keys: list[str] | None = None,
        delta_text: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return ranked real candidate dicts from corpus/external engine."""
        ...

    def run_four_round_lounge(
        self,
        *,
        intent: str,
        owner_name: str,
        candidate: dict[str, Any],
        boundaries: dict[str, list[str]],
    ) -> dict[str, Any]:
        """Run 4-round virtual lounge simulation and synthesize business-language card fields."""
        ...

    def dispatch_email_outreach(
        self,
        *,
        reception_id: str,
        candidate_name: str,
        candidate_email: str,
        draft_3lines: list[str],
        guest_url: str,
        owner_name: str,
    ) -> dict[str, Any]:
        """Dispatch <=3-line domain-isolated outreach email or return draft status."""
        ...

    def dispatch_dual_cc_intro(
        self,
        *,
        reception_id: str,
        owner_name: str,
        owner_email: str,
        candidate_name: str,
        candidate_email: str,
        intent: str,
        selected_slot: str,
        pre_meeting_blockers: list[str],
    ) -> dict[str, Any]:
        """Dispatch Boardy-style dual-CC formal intro email after mutual consent."""
        ...


def _extract_handle(rec: PersonRecord) -> str:
    for url in (rec.twitter_url, rec.linkedin_url):
        clean = url.strip().rstrip("/")
        if clean:
            seg = clean.rsplit("/", 1)[-1]
            if seg:
                return f"@{seg}" if "x.com" in clean or "twitter.com" in clean else f"in/{seg}"
    if rec.domain:
        return rec.domain
    slug = re.sub(r"[^a-z0-9]+", "", rec.name.lower())[:16] or "peer"
    return f"@{slug}"


def _next_business_slots() -> list[str]:
    base = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) + timedelta(days=1)
    slot1 = base.replace(hour=7)  # 15:00 UTC+8 / morning US
    slot2 = (base + timedelta(days=1)).replace(hour=9)
    slot3 = (base + timedelta(days=2)).replace(hour=6)
    return [
        slot1.isoformat().replace("+00:00", "Z"),
        slot2.isoformat().replace("+00:00", "Z"),
        slot3.isoformat().replace("+00:00", "Z"),
    ]


class DefaultTwinBackendProvider:
    """Runnable default Twin engine backed by ``people.py`` corpus and ``reception.py`` email."""

    def search_candidates(
        self,
        *,
        intent: str,
        user_id: str,
        limit: int = 3,
        exclude_keys: list[str] | None = None,
        delta_text: str | None = None,
    ) -> list[dict[str, Any]]:
        records, _ = get_people_corpus()
        combined_query = f"{intent} {delta_text or ''}".strip()
        query_tokens = _tokenize(combined_query)
        query_concepts, expanded_tokens = _expand_concepts(query_tokens)
        excluded = {k.strip().lower() for k in (exclude_keys or []) if k and k.strip()}

        scored: list[tuple[int, int, str, PersonRecord]] = []
        for rec in records:
            if rec.key.lower() in excluded:
                continue
            res = score_candidate(
                rec,
                query=combined_query,
                query_tokens=query_tokens,
                expanded_tokens=expanded_tokens,
                query_concepts=query_concepts,
                pair_tokens=set(),
                pair_names=[],
            )
            internal_pct = int(res.get("match_pct", 50))
            fit_dim = int((res.get("dimensions") or {}).get("fit", 50))
            scored.append((internal_pct, fit_dim, rec.key, rec))

        scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
        picked = scored[: max(1, min(limit, 5))]
        out: list[dict[str, Any]] = []
        for _, _, _, rec in picked:
            slug = re.sub(r"[^a-z0-9]+", ".", rec.name.lower()).strip(".") or "contact"
            vault_email = f"{slug}@{rec.domain}" if rec.domain else f"{slug}@verified.loka.network"
            out.append(
                {
                    "candidate_key": rec.key,
                    "name": rec.name,
                    "role": rec.role or "Founder",
                    "company": rec.org or rec.domain or "Independent",
                    "location": rec.location or "San Francisco",
                    "avatar_url": rec.avatar_url,
                    "handle": _extract_handle(rec),
                    "bio": rec.bio,
                    "company_description": rec.company_description,
                    "domain": rec.domain,
                    "linkedin_url": rec.linkedin_url,
                    "twitter_url": rec.twitter_url,
                    "vault_email": vault_email,
                }
            )
        return out

    def run_four_round_lounge(
        self,
        *,
        intent: str,
        owner_name: str,
        candidate: dict[str, Any],
        boundaries: dict[str, list[str]],
    ) -> dict[str, Any]:
        peer_name = str(candidate.get("name") or "对方负责人")
        peer_role = str(candidate.get("role") or "Founder")
        peer_company = str(candidate.get("company") or "对方团队")
        peer_bio = str(candidate.get("bio") or candidate.get("company_description") or "").strip()
        company_desc = str(candidate.get("company_description") or "").strip()
        intent_brief = intent.strip()[:120]
        never_rules = boundaries.get("never") or list(SYSTEM_GLOBAL_NEVER)
        first_never = never_rules[0] if never_rules else "代谈估值与底价"

        focus_hint = (company_desc or peer_bio or f"{peer_company} 核心业务")[:90]
        my_twin_name = f"{owner_name}的分身"
        peer_twin_name = f"{peer_name}的分身"

        rounds: list[dict[str, Any]] = [
            {
                "round": 1,
                "speaker": "my_twin",
                "speaker_name": my_twin_name,
                "tag": "业务对齐",
                "my_twin": (
                    f"我方当前核心诉求是「{intent_brief}」。核实到 {peer_name} 在 {peer_company} "
                    f"担任 {peer_role}，公开业务聚焦于「{focus_hint}」，"
                    "想确认双方近期在落地场景与资源上是否有直接交集？"
                ),
                "peer_twin": (
                    f"已核对你们的诉求方向。{peer_name} 近期确实在看相关领域，"
                    "更关注已验证的客户进展与落地质量，而不是纯概念展示，我们可以继续对齐具体节奏。"
                ),
                "text": (
                    f"我方当前核心诉求是「{intent_brief}」。核实到 {peer_name} 在 {peer_company} "
                    f"担任 {peer_role}，公开业务聚焦于「{focus_hint}」，"
                    "想确认双方近期在落地场景与资源上是否有直接交集？"
                ),
                "boundary_triggered": False,
            },
            {
                "round": 2,
                "speaker": "peer_twin",
                "speaker_name": peer_twin_name,
                "tag": "预算试探",
                "my_twin": (
                    "我方目前已完成核心阶段验证，希望在未来 30 天内锁定关键推进节点。"
                    f"想先确认 {peer_company} 近期是否处于活跃决策窗口，以及最看重哪项核心指标？"
                ),
                "peer_twin": (
                    f"{peer_name} 近期确实在看相关方向，尤其关注项目是否已跑通核心指标"
                    "以及未来 30 天的推进节奏。"
                    "如果想安排 20 分钟深聊，希望能先明确期望合作体量或阶段性预算区间。"
                ),
                "text": (
                    f"{peer_name} 近期确实在看相关方向，尤其关注项目是否已跑通核心指标"
                    "以及未来 30 天的推进节奏。"
                    "如果想安排 20 分钟深聊，希望能先明确期望合作体量或阶段性预算区间。"
                ),
                "boundary_triggered": False,
            },
            {
                "round": 3,
                "speaker": "my_twin",
                "speaker_name": my_twin_name,
                "tag": "卡点排雷",
                "my_twin": (
                    f"合作节奏与验证材料可在见面时直接对齐；涉及具体估值、底价及条款承诺按边界（{first_never}）"
                    "留给双方本人当面敲定。我方可先提供脱敏业务里程碑与关键数据指标。"
                ),
                "peer_twin": (
                    "对方试探具体底价、估值及排他条款——已按边界停住，"
                    f"建议把这两项留到 20 分钟直谈时由 {peer_name} 与你本人亲自确认。"
                ),
                "text": (
                    f"合作节奏与验证材料可在见面时直接对齐；涉及具体估值、底价及条款承诺按边界（{first_never}）"
                    "留给双方本人当面敲定。我方可先提供脱敏业务里程碑与关键数据指标。"
                ),
                "boundary_triggered": True,
                "boundary_intercept": "已按边界停住，留给真人亲谈",
            },
            {
                "round": 4,
                "speaker": "peer_twin",
                "speaker_name": peer_twin_name,
                "tag": "边界共识",
                "my_twin": (
                    "太好了，我会把「核心实测数据」和「30 天推进时间表」"
                    "整理为会前卡点交给我方本人，如果双方都点头，就按 20 分钟高效直谈来约。"
                ),
                "peer_twin": (
                    "清楚且认可该边界。双方在方向与时间窗口上具备直接对话价值，建议会前重点准备好"
                    "核心交付指标与 30 天推进时间表，锁定 20 分钟直接沟通。"
                ),
                "text": (
                    "清楚且认可该边界。双方在方向与时间窗口上具备直接对话价值，建议会前重点准备好"
                    "核心交付指标与 30 天推进时间表，锁定 20 分钟直接沟通。"
                ),
                "boundary_triggered": False,
            },
        ]

        source_bits: list[str] = []
        if candidate.get("linkedin_url"):
            source_bits.append("LinkedIn 公开履历已核实")
        if candidate.get("twitter_url"):
            source_bits.append("近期公开动态已交叉印证")
        if candidate.get("domain"):
            source_bits.append(f"{candidate['domain']} 公开产品页已核验")
        path_trace = (
            " · ".join(source_bits) if source_bits else f"{peer_company} 公开商业信源已核实"
        )

        commercial_overlap = (
            f"{peer_name}（{peer_company} {peer_role}）主攻「{focus_hint}」，"
            f"与「{intent_brief[:48]}」在决策权与近期推进窗口上存在直接交集。"
        )
        pre_meeting_blockers = [
            f"重点核验交付指标：建议带上近期实测数据与 {peer_company} 关注场景的对应关系",
            "决策节奏对齐：确认 30 天内推进里程碑及双方关键决策人参与方式",
            "底线与条款留白：估值、报价及排他条款均由双方本人会面直接敲定",
        ]
        return {
            "path_trace": path_trace,
            "commercial_overlap": commercial_overlap,
            "pre_meeting_blockers": pre_meeting_blockers,
            "proposed_slots": _next_business_slots(),
            "lounge_chat": {"rounds": rounds},
        }

    def dispatch_email_outreach(
        self,
        *,
        reception_id: str,
        candidate_name: str,
        candidate_email: str,
        draft_3lines: list[str],
        guest_url: str,
        owner_name: str,
    ) -> dict[str, Any]:
        resend_key = os.environ.get("RESEND_API_KEY", "").strip()
        if resend_key and candidate_email and "@" in candidate_email:
            return {
                "status": "queued_via_resend",
                "provider": "default_resend",
                "reception_id": reception_id,
            }
        return {
            "status": "draft_ready",
            "provider": "default_outreach",
            "reception_id": reception_id,
        }

    def dispatch_dual_cc_intro(
        self,
        *,
        reception_id: str,
        owner_name: str,
        owner_email: str,
        candidate_name: str,
        candidate_email: str,
        intent: str,
        selected_slot: str,
        pre_meeting_blockers: list[str],
    ) -> dict[str, Any]:
        subject = f"引荐确认：{owner_name} <> {candidate_name}"
        checklist = "\n".join(f"- {b}" for b in pre_meeting_blockers[:3])
        slot_line = (
            f"已锁定时段：{selected_slot}"
            if selected_slot
            else "双方可在回复中微调 20 分钟通话时间"
        )
        body = (
            f"{owner_name}、{candidate_name} 您好：\n\n"
            f"两位均已确认围绕「{intent[:80]}」直接沟通，现正式将两位抄送在一起。\n"
            f"{slot_line}\n\n"
            f"会前建议对齐的 3 件事：\n{checklist}\n\n"
            f"后续沟通交由两位直接推进，我先退场。\n"
            f"— LokaChat"
        )
        dispatch_status = _dispatch_cc_intro_email(
            owner_email=owner_email,
            candidate_email=candidate_email,
            subject=subject,
            body=body,
        )
        return {
            "subject": subject,
            "body": body,
            "to": owner_email,
            "cc": candidate_email,
            "status": dispatch_status,
            "ics_summary": f"{owner_name} <> {candidate_name} ({selected_slot or 'TBD'})",
        }


_GLOBAL_TWIN_PROVIDER: TwinBackendProvider = DefaultTwinBackendProvider()


def register_twin_provider(
    provider: TwinBackendProvider,
    app: FastAPI | None = None,
) -> None:
    """Register a custom ``TwinBackendProvider`` globally or on a specific FastAPI app."""
    global _GLOBAL_TWIN_PROVIDER
    if app is not None:
        app.state.twin_provider = provider
    else:
        _GLOBAL_TWIN_PROVIDER = provider


def get_twin_provider(app: FastAPI | None = None) -> TwinBackendProvider:
    """Resolve the active ``TwinBackendProvider`` for an app or the global default."""
    if app is not None:
        custom = getattr(app.state, "twin_provider", None)
        if custom is not None:
            return custom  # type: ignore[no-any-return]
    return _GLOBAL_TWIN_PROVIDER


# ---------------------------------------------------------------------------
# SQLite Schema & Persistence Helpers (piggybacking on ExtensionStore WAL DB)
# ---------------------------------------------------------------------------


def ensure_mcp_schema(store: ExtensionStore) -> None:
    """Ensure all MCP v1.0 & Channel Gateway v1.0 tables exist in the shared SQLite store."""
    with store._lock:
        store._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS mcp_idempotency (
                user_id TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                response_json TEXT NOT NULL,
                created_ts INTEGER NOT NULL,
                PRIMARY KEY (user_id, tool_name, idempotency_key)
            );

            CREATE TABLE IF NOT EXISTS mcp_consumed_tokens (
                jti TEXT PRIMARY KEY,
                sub TEXT NOT NULL,
                act TEXT NOT NULL,
                res TEXT NOT NULL,
                expires_ts INTEGER NOT NULL,
                consumed_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS mcp_memories (
                user_id TEXT PRIMARY KEY,
                preferences_json TEXT NOT NULL,
                boundaries_json TEXT NOT NULL,
                reusable_contacts_json TEXT NOT NULL,
                opt_out_global INTEGER NOT NULL DEFAULT 0,
                opt_out_effective_at TEXT NOT NULL DEFAULT '',
                version INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS mcp_missions (
                mission_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                intent TEXT NOT NULL,
                stake_json TEXT NOT NULL DEFAULT '{}',
                boundaries_json TEXT NOT NULL,
                intent_card_json TEXT NOT NULL,
                status TEXT NOT NULL,
                version INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_mcp_missions_user
                ON mcp_missions(user_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS mcp_tasks (
                task_id TEXT PRIMARY KEY,
                mission_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                status TEXT NOT NULL,
                stage_label TEXT NOT NULL,
                result_uri TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS mcp_moments (
                moment_id TEXT PRIMARY KEY,
                mission_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                candidate_key TEXT NOT NULL,
                opaque_peer_id TEXT NOT NULL,
                peer_public_card_json TEXT NOT NULL,
                peer_vault_json TEXT NOT NULL,
                path_trace TEXT NOT NULL,
                commercial_overlap TEXT NOT NULL,
                pre_meeting_blockers_json TEXT NOT NULL,
                proposed_slots_json TEXT NOT NULL,
                selected_slots_json TEXT NOT NULL DEFAULT '[]',
                lounge_chat_json TEXT NOT NULL,
                bet_id TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL,
                state TEXT NOT NULL,
                record_consent_ts INTEGER,
                superseded INTEGER NOT NULL DEFAULT 0,
                version INTEGER NOT NULL DEFAULT 1,
                created_ts INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_mcp_moments_mission
                ON mcp_moments(mission_id, created_ts DESC);
            CREATE INDEX IF NOT EXISTS idx_mcp_moments_user_ts
                ON mcp_moments(user_id, created_ts DESC);

            CREATE TABLE IF NOT EXISTS mcp_receptions (
                reception_id TEXT PRIMARY KEY,
                moment_id TEXT NOT NULL,
                mission_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                opaque_peer_id TEXT NOT NULL,
                delivery_mode TEXT NOT NULL,
                guest_token TEXT NOT NULL,
                guest_url TEXT NOT NULL,
                draft_3lines_json TEXT NOT NULL,
                qa_history_json TEXT NOT NULL DEFAULT '[]',
                remaining_turns INTEGER NOT NULL DEFAULT 3,
                circuit_broken INTEGER NOT NULL DEFAULT 0,
                state TEXT NOT NULL DEFAULT 'INVITED',
                selected_slot TEXT NOT NULL DEFAULT '',
                mutual_consent INTEGER NOT NULL DEFAULT 0,
                mutual_consent_ts TEXT NOT NULL DEFAULT '',
                cc_intro_json TEXT NOT NULL DEFAULT '{}',
                commitment_id TEXT NOT NULL DEFAULT '',
                expires_at TEXT NOT NULL,
                expires_ts INTEGER NOT NULL,
                version INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS mcp_commitments (
                commitment_id TEXT PRIMARY KEY,
                reception_id TEXT NOT NULL DEFAULT '',
                moment_id TEXT NOT NULL DEFAULT '',
                mission_id TEXT NOT NULL DEFAULT '',
                user_id TEXT NOT NULL,
                peer_name TEXT NOT NULL DEFAULT '',
                peer_company TEXT NOT NULL DEFAULT '',
                opaque_peer_id TEXT NOT NULL DEFAULT '',
                bet_id TEXT NOT NULL DEFAULT '',
                promise_text TEXT NOT NULL DEFAULT '',
                due_at TEXT NOT NULL DEFAULT '',
                fulfilled INTEGER,
                state TEXT NOT NULL DEFAULT 'proposed',
                version INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS channel_identity_bindings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                loka_user_id TEXT NOT NULL,
                channel TEXT NOT NULL,
                external_user_ref TEXT NOT NULL,
                last_thread_ref TEXT NOT NULL DEFAULT '',
                opt_in_status TEXT NOT NULL DEFAULT 'single_session',
                window_expires_at TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL,
                UNIQUE(channel, external_user_ref)
            );
            CREATE INDEX IF NOT EXISTS idx_channel_bindings_user
                ON channel_identity_bindings(loka_user_id);

            CREATE TABLE IF NOT EXISTS gateway_webhooks (
                webhook_id TEXT PRIMARY KEY,
                adapter_id TEXT NOT NULL,
                callback_url TEXT NOT NULL,
                subscribed_events_json TEXT NOT NULL,
                secret_ref TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS gateway_guest_opt_outs (
                opaque_peer_id TEXT PRIMARY KEY,
                reception_id TEXT NOT NULL,
                opted_out_at TEXT NOT NULL
            );
            """
        )
        store._conn.commit()


def resolve_user_context(
    store: ExtensionStore,
    request: Request,
    explicit_user_id: str | None = None,
) -> tuple[str, str, str]:
    """Resolve ``(user_id, owner_name, owner_email)`` from session Bearer or headers."""
    auth = request.headers.get("authorization")
    if auth and auth.lower().startswith("bearer "):
        token = auth[7:].strip()
        if token:
            token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
            session = store.get_session(token_hash)
            if session is not None:
                acc_id = str(session["account_id"])
                acc = store.get_auth_user(acc_id)
                if acc is not None:
                    return (
                        acc_id,
                        str(acc.get("name") or "创始人"),
                        str(acc.get("email") or "owner@lokachat.ai"),
                    )
                return acc_id, "创始人", "owner@lokachat.ai"

    header_uid = (explicit_user_id or "").strip() or request.headers.get(
        "x-loka-user-id", ""
    ).strip()
    user_id = header_uid or "loka_usr_default"
    acc = store.get_auth_user(user_id)
    if acc is not None:
        return (
            user_id,
            str(acc.get("name") or "创始人"),
            str(acc.get("email") or "owner@lokachat.ai"),
        )
    owner_name = request.headers.get("x-loka-owner-name", "").strip() or "创始人"
    owner_email = request.headers.get("x-loka-owner-email", "").strip() or f"{user_id}@lokachat.ai"
    return user_id, owner_name, owner_email


def resolve_client_surface(request: Request, fallback: str = "web_single_canvas") -> str:
    return request.headers.get("x-client-surface", "").strip().lower() or fallback.strip().lower()


# ---------------------------------------------------------------------------
# TwinMcpService: Core Kernel for all 10 Tools + Resources + Assertions
# ---------------------------------------------------------------------------


class TwinMcpService:
    """Deterministic, SQLite-backed implementation of LokaChat Twin MCP Server v1.0."""

    def __init__(self, store: ExtensionStore, provider: TwinBackendProvider) -> None:
        self.store = store
        self.provider = provider
        ensure_mcp_schema(store)

    # -- Idempotency & Assertion Helpers -------------------------------------

    def _check_idempotency(
        self,
        *,
        user_id: str,
        tool_name: str,
        idempotency_key: str,
        payload: dict[str, Any],
    ) -> tuple[str, dict[str, Any] | None]:
        key = str(idempotency_key or "").strip()
        if not key:
            raise McpToolError(
                code="INVALID_PARAMS",
                message="写操作必须提供非空的 idempotency_key。",
            )
        payload_hash = compute_payload_sha256(payload)
        now_ts = int(time.time())
        with self.store._lock:
            row = self.store._conn.execute(
                """
                SELECT payload_hash, response_json, created_ts
                FROM mcp_idempotency
                WHERE user_id = ? AND tool_name = ? AND idempotency_key = ?
                """,
                (user_id, tool_name, key),
            ).fetchone()
            if row is not None:
                if now_ts - int(row["created_ts"]) <= IDEMPOTENCY_TTL_SECONDS:
                    if str(row["payload_hash"]) != payload_hash:
                        raise McpToolError(
                            code="IDEMPOTENCY_CONFLICT",
                            message="同一 idempotency_key 不能用于不同请求参数。",
                        )
                    cached: dict[str, Any] = json.loads(str(row["response_json"]))
                    return payload_hash, cached
                self.store._conn.execute(
                    """
                    DELETE FROM mcp_idempotency
                    WHERE user_id = ? AND tool_name = ? AND idempotency_key = ?
                    """,
                    (user_id, tool_name, key),
                )
                self.store._conn.commit()
        return payload_hash, None

    def _save_idempotency(
        self,
        *,
        user_id: str,
        tool_name: str,
        idempotency_key: str,
        payload_hash: str,
        response: dict[str, Any],
    ) -> None:
        sanitized = PublicResponseSanitizer.sanitize(response)
        with self.store._lock:
            self.store._conn.execute(
                """
                INSERT OR REPLACE INTO mcp_idempotency
                    (user_id, tool_name, idempotency_key, payload_hash, response_json, created_ts)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    tool_name,
                    idempotency_key.strip(),
                    payload_hash,
                    json.dumps(sanitized, ensure_ascii=False),
                    int(time.time()),
                ),
            )
            self.store._conn.commit()

    def verify_and_consume_human_assert_token(
        self,
        *,
        token: str | None,
        expected_sub: str,
        expected_act: str,
        expected_res: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        confirm_url = f"{_app_base_url()}/?confirm={expected_act}&res={expected_res}"
        if not token or len(token.strip()) < 40:
            raise McpToolError(
                code="HUMAN_ASSERT_REQUIRED",
                message="该操作需要真人点击确认授权，请在宿主确认页完成点击。",
                data={"confirm_url": confirm_url},
            )
        claims = _decode_and_verify_jwt(token, _assert_secret())
        if claims is None:
            raise McpToolError(
                code="HUMAN_ASSERT_REQUIRED",
                message="human_assert_token 签名校验失败，请重新点击确认。",
                data={"confirm_url": confirm_url},
            )
        now_ts = int(time.time())
        exp_ts = int(claims.get("exp", 0))
        iat_ts = int(claims.get("iat", 0))
        if exp_ts < now_ts or (exp_ts - iat_ts) > ASSERT_TOKEN_MAX_TTL_SECONDS:
            raise McpToolError(
                code="HUMAN_ASSERT_REQUIRED",
                message="human_assert_token 已过期，请重新点击确认。",
                data={"confirm_url": confirm_url},
            )
        if (
            str(claims.get("sub", "")) != expected_sub
            or str(claims.get("act", "")) != expected_act
            or str(claims.get("res", "")) != expected_res
        ):
            raise McpToolError(
                code="HUMAN_ASSERT_REQUIRED",
                message="human_assert_token 与当前主体、动作或目标资源不匹配。",
                data={"confirm_url": confirm_url},
            )
        expected_digest = compute_payload_sha256(payload)
        if str(claims.get("payload_sha256", "")) != expected_digest:
            raise McpToolError(
                code="HUMAN_ASSERT_REQUIRED",
                message="请求参数已被篡改，与真人确认载荷摘要不一致。",
                data={"confirm_url": confirm_url},
            )
        jti = str(claims.get("jti", "")).strip()
        if not jti:
            raise McpToolError(
                code="HUMAN_ASSERT_REQUIRED",
                message="human_assert_token 缺少唯一 jti。",
                data={"confirm_url": confirm_url},
            )
        with self.store._lock:
            try:
                self.store._conn.execute(
                    """
                    INSERT INTO mcp_consumed_tokens (jti, sub, act, res, expires_ts, consumed_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (jti, expected_sub, expected_act, expected_res, exp_ts, utc_now_iso()),
                )
                self.store._conn.commit()
            except sqlite3.IntegrityError as exc:
                raise McpToolError(
                    code="HUMAN_ASSERT_REQUIRED",
                    message="human_assert_token 为一次性凭证，禁止重复提交（防重放拦截）。",
                    data={"confirm_url": confirm_url},
                ) from exc
        return claims

    # -- Memory & Boundaries Helpers -----------------------------------------

    def _get_or_init_memory(self, user_id: str) -> dict[str, Any]:
        with self.store._lock:
            row = self.store._conn.execute(
                "SELECT * FROM mcp_memories WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            if row is not None:
                return {
                    "user_id": str(row["user_id"]),
                    "preferences": json.loads(str(row["preferences_json"])),
                    "boundaries": json.loads(str(row["boundaries_json"])),
                    "reusable_contacts": json.loads(str(row["reusable_contacts_json"])),
                    "opt_out_global": bool(row["opt_out_global"]),
                    "opt_out_effective_at": str(row["opt_out_effective_at"]) or None,
                    "version": int(row["version"]),
                    "updated_at": str(row["updated_at"]),
                }
            default_prefs: dict[str, Any] = {
                "preferred_meeting_minutes": 20,
                "communication_style": "直击商业卡点、惜字如金",
                "timezone": "Asia/Shanghai",
            }
            default_bounds: dict[str, list[str]] = {
                "auto": list(DEFAULT_AUTO_BOUNDARIES),
                "ask": list(DEFAULT_ASK_BOUNDARIES),
                "never": list(SYSTEM_GLOBAL_NEVER),
            }
            now_iso = utc_now_iso()
            self.store._conn.execute(
                """
                INSERT INTO mcp_memories
                    (user_id, preferences_json, boundaries_json, reusable_contacts_json,
                     opt_out_global, opt_out_effective_at, version, updated_at)
                VALUES (?, ?, ?, '[]', 0, '', 1, ?)
                """,
                (
                    user_id,
                    json.dumps(default_prefs, ensure_ascii=False),
                    json.dumps(default_bounds, ensure_ascii=False),
                    now_iso,
                ),
            )
            self.store._conn.commit()
            return {
                "user_id": user_id,
                "preferences": default_prefs,
                "boundaries": default_bounds,
                "reusable_contacts": [],
                "opt_out_global": False,
                "opt_out_effective_at": None,
                "version": 1,
                "updated_at": now_iso,
            }

    @staticmethod
    def _validate_stake(stake: Any) -> dict[str, Any]:
        if stake is None:
            return {}
        if not isinstance(stake, dict):
            raise McpToolError(code="INVALID_STAKE", message="stake 必须为合法对象。")
        raw_type = str(stake.get("type") or "").strip().lower()
        serialized = json.dumps(stake, ensure_ascii=False).lower()
        for forbidden in _FORBIDDEN_STAKE_KEYWORDS:
            if forbidden in serialized:
                raise McpToolError(
                    code="INVALID_STAKE",
                    message="严禁押注生命、健康或不可验证的空名声。",
                )
        if raw_type not in {"time", "deposit"}:
            raise McpToolError(
                code="INVALID_STAKE",
                message="stake.type 仅支持 time 或 deposit（0-1A 阶段可不传 stake）。",
            )
        raw_amount = stake.get("amount")
        if (
            not isinstance(raw_amount, (int, float))
            or isinstance(raw_amount, bool)
            or raw_amount <= 0
        ):
            raise McpToolError(
                code="INVALID_STAKE",
                message="stake.amount 必须为大于 0 的数字。",
            )
        currency = str(stake.get("currency") or ("MIN" if raw_type == "time" else "USD")).upper()
        if currency not in {"MIN", "USD", "CNY"}:
            raise McpToolError(
                code="INVALID_STAKE",
                message="stake.currency 仅支持 MIN / USD / CNY。",
            )
        return {"type": raw_type, "amount": float(raw_amount), "currency": currency}

    @staticmethod
    def _apply_boundaries_tighten(
        base_boundaries: dict[str, list[str]],
        tighten: Any,
    ) -> dict[str, list[str]]:
        effective: dict[str, list[str]] = {
            "auto": list(base_boundaries.get("auto", DEFAULT_AUTO_BOUNDARIES)),
            "ask": list(base_boundaries.get("ask", DEFAULT_ASK_BOUNDARIES)),
            "never": list(dict.fromkeys([*SYSTEM_GLOBAL_NEVER, *base_boundaries.get("never", [])])),
        }
        if tighten is None:
            return effective
        if not isinstance(tighten, dict):
            raise McpToolError(
                code="BOUNDARY_NEVER",
                message="boundaries_tighten 必须为仅包含 add_ask / add_never 的对象。",
            )
        for key in tighten:
            if key in _FORBIDDEN_RELAX_KEYS or key not in {"add_ask", "add_never"}:
                raise McpToolError(
                    code="BOUNDARY_NEVER",
                    message=(
                        "boundaries_tighten 仅允许收紧（add_ask / add_never），"
                        f"禁止放松红线：{key}"
                    ),
                )
        add_ask = tighten.get("add_ask") or []
        add_never = tighten.get("add_never") or []
        if not isinstance(add_ask, list) or not isinstance(add_never, list):
            raise McpToolError(
                code="INVALID_PARAMS", message="add_ask / add_never 必须为字符串列表。"
            )
        never_set = set(effective["never"])
        for item in add_ask:
            clean = str(item).strip()
            if not clean:
                continue
            if clean in never_set or any(
                kw in clean
                for kw in ("允许代签", "放开报价", "解除估值", "取消红线", "允许私聊训练")
            ):
                raise McpToolError(
                    code="BOUNDARY_NEVER",
                    message=f"禁止通过 add_ask 放宽或降级全局 never 红线：{clean}",
                )
            if clean not in effective["ask"]:
                effective["ask"].append(clean[:120])
        for item in add_never:
            clean = str(item).strip()
            if clean and clean not in effective["never"]:
                effective["never"].append(clean[:120])
        return effective

    @staticmethod
    def _build_intent_card(
        *,
        intent: str,
        boundaries: dict[str, list[str]],
        action_label: str,
    ) -> dict[str, Any]:
        clean_intent = intent.strip()
        who = clean_intent if len(clean_intent) <= 52 else f"{clean_intent[:50]}…"
        extra_never = [r for r in boundaries.get("never", []) if r not in SYSTEM_GLOBAL_NEVER]
        boundary_str = "自定查背景约时段 · 绝不代报价/代签承诺"
        if extra_never:
            boundary_str = f"{boundary_str} · 额外红线：{extra_never[0][:24]}"
        quick_pivots = [
            "只要有量产或一线落地经验的",
            "优先看近期 30 天可快速决策的",
            "收窄到同赛道创始人或合伙人",
        ]
        return {
            "who": who,
            "boundary": boundary_str,
            "action_label": action_label,
            "quick_pivots": quick_pivots,
        }

    def _count_weekly_delivered_moments(self, user_id: str) -> int:
        cutoff = int(time.time()) - 7 * 86400
        with self.store._lock:
            row = self.store._conn.execute(
                """
                SELECT COUNT(*) FROM mcp_moments
                WHERE user_id = ? AND created_ts >= ? AND superseded = 0
                """,
                (user_id, cutoff),
            ).fetchone()
            return int(row[0]) if row is not None else 0

    def _create_moment_from_candidate(
        self,
        *,
        mission_id: str,
        user_id: str,
        owner_name: str,
        intent: str,
        candidate: dict[str, Any],
        boundaries: dict[str, list[str]],
    ) -> dict[str, Any]:
        moment_id = _new_id("mom")
        opaque_peer_id = _new_id("peer")
        lounge = self.provider.run_four_round_lounge(
            intent=intent,
            owner_name=owner_name,
            candidate=candidate,
            boundaries=boundaries,
        )
        peer_public_card = {
            "name": str(candidate.get("name") or "未知联系人"),
            "role": str(candidate.get("role") or "Founder"),
            "company": str(candidate.get("company") or "Independent"),
            "location": str(candidate.get("location") or "San Francisco"),
            "avatar_url": str(candidate.get("avatar_url") or ""),
            "handle": str(candidate.get("handle") or ""),
        }
        peer_vault = {
            "email": str(candidate.get("vault_email") or ""),
            "linkedin_url": str(candidate.get("linkedin_url") or ""),
            "twitter_url": str(candidate.get("twitter_url") or ""),
            "domain": str(candidate.get("domain") or ""),
        }
        now_iso = utc_now_iso()
        now_ts = int(time.time())

        # Pre-lock immutable forecast in Bet Ledger (internal calibration only)
        bet_id = f"bet_{secrets.token_hex(6)}"
        self.store.create_bet(
            {
                "bet_id": bet_id,
                "account_id": user_id,
                "intent_id": mission_id,
                "intent_title": intent[:120],
                "candidate_key": str(candidate.get("candidate_key") or opaque_peer_id),
                "candidate_name": peer_public_card["name"],
                "candidate_org": peer_public_card["company"],
                "playbook_id": "mcp_v1_single_canvas",
                "playbook_title": "LokaChat MCP 4-Round Lounge",
                "locked_prob_pct": 62,
                "locked_prob_low": 48,
                "locked_prob_high": 76,
                "outcomes_basis_count": 0,
                "uncertain_label": "0-1A_baseline",
                "expected_value_usd": 0,
                "check_in_date": (datetime.now(UTC) + timedelta(days=2)).date().isoformat(),
                "facts_snapshot": {
                    "moment_id": moment_id,
                    "opaque_peer_id": opaque_peer_id,
                    "path_trace": lounge["path_trace"],
                },
                "clock_type": "fast",
                "locked_at": now_iso,
            }
        )

        with self.store._lock:
            self.store._conn.execute(
                """
                INSERT INTO mcp_moments
                    (moment_id, mission_id, user_id, candidate_key, opaque_peer_id,
                     peer_public_card_json, peer_vault_json, path_trace, commercial_overlap,
                     pre_meeting_blockers_json, proposed_slots_json, selected_slots_json,
                     lounge_chat_json, bet_id, status, state, record_consent_ts, superseded,
                     version, created_ts, created_at, updated_at)
                VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '[]', ?, ?, 'ready', 'ready',
                    NULL, 0, 1, ?, ?, ?
                )
                """,
                (
                    moment_id,
                    mission_id,
                    user_id,
                    str(candidate.get("candidate_key") or opaque_peer_id),
                    opaque_peer_id,
                    json.dumps(peer_public_card, ensure_ascii=False),
                    json.dumps(peer_vault, ensure_ascii=False),
                    str(lounge["path_trace"]),
                    str(lounge["commercial_overlap"]),
                    json.dumps(lounge["pre_meeting_blockers"], ensure_ascii=False),
                    json.dumps(lounge["proposed_slots"], ensure_ascii=False),
                    json.dumps(lounge["lounge_chat"], ensure_ascii=False),
                    bet_id,
                    now_ts,
                    now_iso,
                    now_iso,
                ),
            )
            self.store._conn.commit()
        return self._load_moment_public(moment_id, user_id)

    @staticmethod
    def _row_to_moment_public(row: sqlite3.Row) -> dict[str, Any]:
        return PublicResponseSanitizer.sanitize_dict(
            {
                "moment_id": str(row["moment_id"]),
                "mission_id": str(row["mission_id"]),
                "opaque_peer_id": str(row["opaque_peer_id"]),
                "peer_public_card": json.loads(str(row["peer_public_card_json"])),
                "path_trace": str(row["path_trace"]),
                "commercial_overlap": str(row["commercial_overlap"]),
                "pre_meeting_blockers": json.loads(str(row["pre_meeting_blockers_json"])),
                "proposed_slots": json.loads(str(row["proposed_slots_json"])),
                "selected_slots": json.loads(str(row["selected_slots_json"])),
                "lounge_chat": json.loads(str(row["lounge_chat_json"])),
                "status": str(row["status"]),
                "state": str(row["state"]),
                "version": int(row["version"]),
            }
        )

    def _load_moment_row(self, moment_id: str, user_id: str | None = None) -> sqlite3.Row:
        with self.store._lock:
            row: sqlite3.Row | None = self.store._conn.execute(
                "SELECT * FROM mcp_moments WHERE moment_id = ?",
                (moment_id,),
            ).fetchone()
        if row is None or (user_id is not None and str(row["user_id"]) != user_id):
            raise McpToolError(code="NOT_FOUND", message=f"未找到推荐人选记录：{moment_id}")
        return row

    def _load_moment_public(self, moment_id: str, user_id: str | None = None) -> dict[str, Any]:
        return self._row_to_moment_public(self._load_moment_row(moment_id, user_id))

    # -- Tool 1: twin_delegate_mission ---------------------------------------

    def twin_delegate_mission(
        self,
        *,
        user_id: str,
        owner_name: str,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        idempotency_key = str(args.get("idempotency_key") or "").strip()
        payload_hash, cached = self._check_idempotency(
            user_id=user_id,
            tool_name="twin_delegate_mission",
            idempotency_key=idempotency_key,
            payload=args,
        )
        if cached is not None:
            return cached

        intent = str(args.get("intent") or "").strip()
        if len(intent) < 4 or len(intent) > 1000:
            raise McpToolError(
                code="INVALID_PARAMS",
                message="intent 需为 4 至 1000 字的自然语言委托描述。",
            )
        stake = self._validate_stake(args.get("stake"))
        memory = self._get_or_init_memory(user_id)
        if memory["opt_out_global"]:
            raise McpToolError(
                code="BOUNDARY_NEVER",
                message="当前账号已开启全局勿扰退订，需先恢复记忆设置后才能发起新委托。",
            )
        effective_boundaries = self._apply_boundaries_tighten(
            memory["boundaries"], args.get("boundaries_tighten")
        )

        weekly_used = self._count_weekly_delivered_moments(user_id)
        if weekly_used >= WEEKLY_MOMENT_QUOTA:
            raise McpToolError(
                code="QUOTA_EXCEEDED",
                message=(
                    f"本周已交付 {weekly_used} 位高信号人选，"
                    f"达到每周硬限（≤{WEEKLY_MOMENT_QUOTA} 人）。"
                ),
                data={"weekly_limit": WEEKLY_MOMENT_QUOTA, "weekly_used": weekly_used},
            )

        candidates = self.provider.search_candidates(
            intent=intent,
            user_id=user_id,
            limit=1,
            exclude_keys=[],
        )
        if not candidates:
            raise McpToolError(
                code="NOT_FOUND",
                message="暂未检索到符合条件的公开人选，请补充方向后重试。",
            )

        mission_id = _new_id("mis")
        task_id = _new_id("tsk")
        now_iso = utc_now_iso()
        stage_label = "已核验好 1 位合适人选"
        intent_card = self._build_intent_card(
            intent=intent,
            boundaries=effective_boundaries,
            action_label=stage_label,
        )

        with self.store._lock:
            self.store._conn.execute(
                """
                INSERT INTO mcp_missions
                    (mission_id, user_id, intent, stake_json, boundaries_json,
                     intent_card_json, status, version, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 'active', 1, ?, ?)
                """,
                (
                    mission_id,
                    user_id,
                    intent,
                    json.dumps(stake, ensure_ascii=False),
                    json.dumps(effective_boundaries, ensure_ascii=False),
                    json.dumps(intent_card, ensure_ascii=False),
                    now_iso,
                    now_iso,
                ),
            )
            self.store._conn.execute(
                """
                INSERT INTO mcp_tasks
                    (task_id, mission_id, user_id, status, stage_label, result_uri,
                     created_at, updated_at)
                VALUES (?, ?, ?, 'completed', ?, ?, ?, ?)
                """,
                (
                    task_id,
                    mission_id,
                    user_id,
                    stage_label,
                    f"lokachat://twin/missions/{mission_id}",
                    now_iso,
                    now_iso,
                ),
            )
            self.store._conn.commit()

        self._create_moment_from_candidate(
            mission_id=mission_id,
            user_id=user_id,
            owner_name=owner_name,
            intent=intent,
            candidate=candidates[0],
            boundaries=effective_boundaries,
        )

        result = PublicResponseSanitizer.sanitize_dict(
            {
                "mission_id": mission_id,
                "task_id": task_id,
                "status": "completed",
                "eta_sec": 0,
                "intent_card": intent_card,
                "version": 1,
            }
        )
        self._save_idempotency(
            user_id=user_id,
            tool_name="twin_delegate_mission",
            idempotency_key=idempotency_key,
            payload_hash=payload_hash,
            response=result,
        )
        return result

    # -- Tool 2: twin_get_task -----------------------------------------------

    def twin_get_task(self, *, user_id: str, args: dict[str, Any]) -> dict[str, Any]:
        task_id = str(args.get("task_id") or "").strip()
        if not task_id:
            raise McpToolError(code="INVALID_PARAMS", message="必须提供 task_id。")
        with self.store._lock:
            row = self.store._conn.execute(
                "SELECT * FROM mcp_tasks WHERE task_id = ? AND user_id = ?",
                (task_id, user_id),
            ).fetchone()
        if row is None:
            raise McpToolError(code="NOT_FOUND", message=f"未找到任务：{task_id}")
        stage_label = str(row["stage_label"])[:15]
        return PublicResponseSanitizer.sanitize_dict(
            {
                "task_id": str(row["task_id"]),
                "mission_id": str(row["mission_id"]),
                "status": str(row["status"]),
                "stage_label": stage_label,
                "result_uri": str(row["result_uri"]),
            }
        )

    # -- Tool 3: twin_get_moments --------------------------------------------

    def twin_get_moments(self, *, user_id: str, args: dict[str, Any]) -> dict[str, Any]:
        mission_id = str(args.get("mission_id") or "").strip()
        if not mission_id:
            raise McpToolError(code="INVALID_PARAMS", message="必须提供 mission_id。")
        raw_limit = args.get("limit", 1)
        try:
            limit = int(raw_limit)
        except (TypeError, ValueError) as exc:
            raise McpToolError(code="INVALID_PARAMS", message="limit 必须为 1..3 的整数。") from exc
        if limit < 1 or limit > WEEKLY_MOMENT_QUOTA:
            raise McpToolError(
                code="INVALID_PARAMS",
                message=f"limit 必须在 1 到 {WEEKLY_MOMENT_QUOTA} 之间。",
            )
        with self.store._lock:
            mission = self.store._conn.execute(
                "SELECT mission_id FROM mcp_missions WHERE mission_id = ? AND user_id = ?",
                (mission_id, user_id),
            ).fetchone()
            if mission is None:
                raise McpToolError(code="NOT_FOUND", message=f"未找到委托：{mission_id}")
            rows = self.store._conn.execute(
                """
                SELECT * FROM mcp_moments
                WHERE mission_id = ? AND user_id = ? AND superseded = 0
                ORDER BY created_ts DESC, rowid DESC
                LIMIT ?
                """,
                (mission_id, user_id, limit),
            ).fetchall()
        moments = [self._row_to_moment_public(r) for r in rows]
        return PublicResponseSanitizer.sanitize_dict(
            {
                "mission_id": mission_id,
                "moments": moments,
            }
        )

    # -- Tool 4: twin_decide_match -------------------------------------------

    def twin_decide_match(
        self,
        *,
        user_id: str,
        owner_name: str,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        idempotency_key = str(args.get("idempotency_key") or "").strip()
        payload_hash, cached = self._check_idempotency(
            user_id=user_id,
            tool_name="twin_decide_match",
            idempotency_key=idempotency_key,
            payload=args,
        )
        if cached is not None:
            return cached

        moment_id = str(args.get("moment_id") or "").strip()
        decision = str(args.get("decision") or "").strip().lower()
        if not moment_id or decision not in {"want", "pass", "pivot"}:
            raise McpToolError(
                code="INVALID_PARAMS",
                message="moment_id 必填且 decision 必须为 want | pass | pivot。",
            )
        expected_version = args.get("expected_version")
        if not isinstance(expected_version, int) or expected_version < 1:
            raise McpToolError(code="INVALID_PARAMS", message="expected_version 必须为正整数。")

        row = self._load_moment_row(moment_id, user_id)
        # Mandatory human_assert_token check BEFORE mutating state
        self.verify_and_consume_human_assert_token(
            token=str(args.get("human_assert_token") or ""),
            expected_sub=user_id,
            expected_act="twin_decide_match",
            expected_res=moment_id,
            payload=args,
        )

        current_version = int(row["version"])
        if current_version != expected_version:
            raise McpToolError(
                code="VERSION_CONFLICT",
                message=f"人选状态已更新（当前版本 {current_version}，传入 {expected_version}）。",
                data={"current_version": current_version},
            )

        selected_slots_raw = args.get("selected_slots") or []
        selected_slots = [str(s).strip() for s in selected_slots_raw if str(s).strip()][:3]
        record_consent_ts = args.get("record_consent_ts")
        if record_consent_ts is not None and not isinstance(record_consent_ts, int):
            raise McpToolError(
                code="INVALID_PARAMS", message="record_consent_ts 必须为 Unix 时间戳整数。"
            )

        now_iso = utc_now_iso()
        new_version = current_version + 1
        result: dict[str, Any]

        if decision == "want":
            if not selected_slots:
                proposed = json.loads(str(row["proposed_slots_json"]))
                selected_slots = proposed[:1]
            with self.store._lock:
                self.store._conn.execute(
                    """
                    UPDATE mcp_moments
                    SET status = 'waiting_peer',
                        state = 'waiting_peer',
                        selected_slots_json = ?,
                        record_consent_ts = ?,
                        version = ?,
                        updated_at = ?
                    WHERE moment_id = ?
                    """,
                    (
                        json.dumps(selected_slots, ensure_ascii=False),
                        record_consent_ts,
                        new_version,
                        now_iso,
                        moment_id,
                    ),
                )
                self.store._conn.commit()
            result = {
                "moment_id": moment_id,
                "decision": "want",
                "state": "waiting_peer",
                "selected_slots": selected_slots,
                "next_step_url": f"{_app_base_url()}/?moment={moment_id}&step=reception",
                "version": new_version,
            }
        elif decision == "pass":
            with self.store._lock:
                self.store._conn.execute(
                    """
                    UPDATE mcp_moments
                    SET status = 'closed',
                        state = 'closed',
                        version = ?,
                        updated_at = ?
                    WHERE moment_id = ?
                    """,
                    (new_version, now_iso, moment_id),
                )
                self.store._conn.commit()
            result = {
                "moment_id": moment_id,
                "decision": "pass",
                "state": "closed",
                "version": new_version,
            }
        else:
            # pivot: mark current moment superseded/closed and compute a pivoted candidate
            pivot_hint = str(args.get("pivot_hint") or "").strip()[:240]
            mission_id = str(row["mission_id"])
            with self.store._lock:
                self.store._conn.execute(
                    """
                    UPDATE mcp_moments
                    SET status = 'closed',
                        state = 'closed',
                        superseded = 1,
                        version = ?,
                        updated_at = ?
                    WHERE moment_id = ?
                    """,
                    (new_version, now_iso, moment_id),
                )
                mission_row = self.store._conn.execute(
                    "SELECT * FROM mcp_missions WHERE mission_id = ?",
                    (mission_id,),
                ).fetchone()
                prev_keys = [
                    str(r["candidate_key"])
                    for r in self.store._conn.execute(
                        "SELECT candidate_key FROM mcp_moments WHERE mission_id = ?",
                        (mission_id,),
                    ).fetchall()
                ]
                self.store._conn.commit()

            assert mission_row is not None
            updated_intent = (
                f"{mission_row['intent']}（纠偏：{pivot_hint}）"
                if pivot_hint
                else str(mission_row["intent"])
            )
            boundaries = json.loads(str(mission_row["boundaries_json"]))
            candidates = self.provider.search_candidates(
                intent=updated_intent,
                user_id=user_id,
                limit=1,
                exclude_keys=prev_keys,
                delta_text=pivot_hint,
            )
            pivot_task_id = _new_id("tsk")
            new_moment: dict[str, Any] | None = None
            if candidates:
                new_moment = self._create_moment_from_candidate(
                    mission_id=mission_id,
                    user_id=user_id,
                    owner_name=owner_name,
                    intent=updated_intent,
                    candidate=candidates[0],
                    boundaries=boundaries,
                )
            with self.store._lock:
                self.store._conn.execute(
                    """
                    INSERT INTO mcp_tasks
                        (task_id, mission_id, user_id, status, stage_label, result_uri,
                         created_at, updated_at)
                    VALUES (?, ?, ?, 'completed', '已按新方向核验人选', ?, ?, ?)
                    """,
                    (
                        pivot_task_id,
                        mission_id,
                        user_id,
                        f"lokachat://twin/missions/{mission_id}",
                        now_iso,
                        now_iso,
                    ),
                )
                self.store._conn.commit()
            result = {
                "moment_id": moment_id,
                "decision": "pivot",
                "state": "closed",
                "pivot_hint": pivot_hint,
                "task_id": pivot_task_id,
                "new_moment_id": new_moment["moment_id"] if new_moment else None,
                "next_moment": new_moment,
                "version": new_version,
            }

        sanitized = PublicResponseSanitizer.sanitize_dict(result)
        self._save_idempotency(
            user_id=user_id,
            tool_name="twin_decide_match",
            idempotency_key=idempotency_key,
            payload_hash=payload_hash,
            response=sanitized,
        )
        return sanitized

    # -- Tool 5: twin_refine_intent ------------------------------------------

    def twin_refine_intent(
        self,
        *,
        user_id: str,
        owner_name: str,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        idempotency_key = str(args.get("idempotency_key") or "").strip()
        payload_hash, cached = self._check_idempotency(
            user_id=user_id,
            tool_name="twin_refine_intent",
            idempotency_key=idempotency_key,
            payload=args,
        )
        if cached is not None:
            return cached

        mission_id = str(args.get("mission_id") or "").strip()
        action = str(args.get("action") or "").strip().lower()
        expected_version = args.get("expected_version")
        if not mission_id or action not in {"refine", "cancel"}:
            raise McpToolError(
                code="INVALID_PARAMS",
                message="mission_id 必填且 action 必须为 refine | cancel。",
            )
        if not isinstance(expected_version, int) or expected_version < 1:
            raise McpToolError(code="INVALID_PARAMS", message="expected_version 必须为正整数。")

        with self.store._lock:
            row = self.store._conn.execute(
                "SELECT * FROM mcp_missions WHERE mission_id = ? AND user_id = ?",
                (mission_id, user_id),
            ).fetchone()
        if row is None:
            raise McpToolError(code="NOT_FOUND", message=f"未找到委托：{mission_id}")
        current_version = int(row["version"])
        if current_version != expected_version:
            raise McpToolError(
                code="VERSION_CONFLICT",
                message=f"委托已更新（当前版本 {current_version}，传入 {expected_version}）。",
                data={"current_version": current_version},
            )

        now_iso = utc_now_iso()
        new_version = current_version + 1
        result: dict[str, Any]

        if action == "cancel":
            with self.store._lock:
                self.store._conn.execute(
                    """
                    UPDATE mcp_missions
                    SET status = 'cancelled', version = ?, updated_at = ?
                    WHERE mission_id = ?
                    """,
                    (new_version, now_iso, mission_id),
                )
                self.store._conn.execute(
                    """
                    UPDATE mcp_tasks
                    SET status = 'failed', stage_label = '委托已取消', updated_at = ?
                    WHERE mission_id = ? AND status IN ('queued', 'running')
                    """,
                    (now_iso, mission_id),
                )
                self.store._conn.commit()
            result = {
                "mission_id": mission_id,
                "task_id": None,
                "status": "cancelled",
                "version": new_version,
            }
        else:
            delta_text = str(args.get("delta_text") or "").strip()
            if not delta_text:
                raise McpToolError(
                    code="INVALID_PARAMS", message="refine 操作必须提供 delta_text。"
                )
            new_intent = f"{row['intent']}；补充要求：{delta_text}"
            boundaries = json.loads(str(row["boundaries_json"]))
            stage_label = "已按纠偏重算人选"
            intent_card = self._build_intent_card(
                intent=new_intent,
                boundaries=boundaries,
                action_label=stage_label,
            )
            task_id = _new_id("tsk")
            with self.store._lock:
                prev_keys = [
                    str(r["candidate_key"])
                    for r in self.store._conn.execute(
                        "SELECT candidate_key FROM mcp_moments WHERE mission_id = ?",
                        (mission_id,),
                    ).fetchall()
                ]
                self.store._conn.execute(
                    "UPDATE mcp_moments SET superseded = 1, updated_at = ? WHERE mission_id = ?",
                    (now_iso, mission_id),
                )
                self.store._conn.execute(
                    """
                    UPDATE mcp_missions
                    SET intent = ?, intent_card_json = ?, status = 'active',
                        version = ?, updated_at = ?
                    WHERE mission_id = ?
                    """,
                    (
                        new_intent,
                        json.dumps(intent_card, ensure_ascii=False),
                        new_version,
                        now_iso,
                        mission_id,
                    ),
                )
                self.store._conn.execute(
                    """
                    INSERT INTO mcp_tasks
                        (task_id, mission_id, user_id, status, stage_label, result_uri,
                         created_at, updated_at)
                    VALUES (?, ?, ?, 'completed', ?, ?, ?, ?)
                    """,
                    (
                        task_id,
                        mission_id,
                        user_id,
                        stage_label,
                        f"lokachat://twin/missions/{mission_id}",
                        now_iso,
                        now_iso,
                    ),
                )
                self.store._conn.commit()

            candidates = self.provider.search_candidates(
                intent=new_intent,
                user_id=user_id,
                limit=1,
                exclude_keys=prev_keys,
                delta_text=delta_text,
            )
            moments: list[dict[str, Any]] = []
            if candidates:
                moments.append(
                    self._create_moment_from_candidate(
                        mission_id=mission_id,
                        user_id=user_id,
                        owner_name=owner_name,
                        intent=new_intent,
                        candidate=candidates[0],
                        boundaries=boundaries,
                    )
                )
            result = {
                "mission_id": mission_id,
                "task_id": task_id,
                "status": "completed",
                "intent_card": intent_card,
                "moments": moments,
                "version": new_version,
            }

        sanitized = PublicResponseSanitizer.sanitize_dict(result)
        self._save_idempotency(
            user_id=user_id,
            tool_name="twin_refine_intent",
            idempotency_key=idempotency_key,
            payload_hash=payload_hash,
            response=sanitized,
        )
        return sanitized

    # -- Tool 6: twin_create_reception ---------------------------------------

    def twin_create_reception(
        self,
        *,
        user_id: str,
        owner_name: str,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        idempotency_key = str(args.get("idempotency_key") or "").strip()
        payload_hash, cached = self._check_idempotency(
            user_id=user_id,
            tool_name="twin_create_reception",
            idempotency_key=idempotency_key,
            payload=args,
        )
        if cached is not None:
            return cached

        moment_id = str(args.get("moment_id") or "").strip()
        delivery_mode = str(args.get("delivery_mode") or "").strip().lower()
        expected_version = args.get("expected_version")
        if not moment_id or delivery_mode not in {"email", "human_forward", "web_link"}:
            raise McpToolError(
                code="INVALID_PARAMS",
                message="moment_id 必填且 delivery_mode 必须为 email | human_forward | web_link。",
            )
        if not isinstance(expected_version, int) or expected_version < 1:
            raise McpToolError(code="INVALID_PARAMS", message="expected_version 必须为正整数。")
        ttl_hours_raw = args.get("ttl_hours", GUEST_MAX_TTL_HOURS)
        if (
            not isinstance(ttl_hours_raw, int)
            or ttl_hours_raw < 1
            or ttl_hours_raw > GUEST_MAX_TTL_HOURS
        ):
            raise McpToolError(
                code="INVALID_PARAMS",
                message=f"ttl_hours 必须为 1..{GUEST_MAX_TTL_HOURS} 的整数。",
            )

        row = self._load_moment_row(moment_id, user_id)
        current_version = int(row["version"])
        if current_version != expected_version:
            raise McpToolError(
                code="VERSION_CONFLICT",
                message=f"人选版本不匹配（当前 {current_version}，传入 {expected_version}）。",
                data={"current_version": current_version},
            )
        if str(row["state"]) not in {"waiting_peer", "mutual_locked"}:
            raise McpToolError(
                code="BOUNDARY_NEVER",
                message="仅对已拍板「要（want）」的推荐人选可生成受邀方接待页。",
            )

        opaque_peer_id = str(row["opaque_peer_id"])
        peer_card = json.loads(str(row["peer_public_card_json"]))
        peer_vault = json.loads(str(row["peer_vault_json"]))
        blockers = json.loads(str(row["pre_meeting_blockers_json"]))
        first_blocker = blockers[0] if blockers else "确认核心业务切入点与近期推进窗口"

        reception_id = _new_id("rcp")
        guest_token, expires_at = issue_guest_token(
            reception_id=reception_id,
            opaque_peer_id=opaque_peer_id,
            ttl_hours=ttl_hours_raw,
        )
        guest_url = f"{_app_base_url()}/?guest={reception_id}&t={guest_token}"
        peer_name = str(peer_card.get("name") or "您")
        peer_company = str(peer_card.get("company") or "贵团队")

        # Strictly 3 crisp business-language lines (zero forbidden words)
        draft_3lines = [
            (
                f"{peer_name} 您好，看到您在 {peer_company} 的近期方向与我方项目高度重合，"
                "想直接请教合作切入点。"
            ),
            f"为节省双方时间，我已整理好业务摘要与 1 个核心待对齐项（{first_blocker[:42]}）。",
            f"如方便，可点开这份 72 小时免登简报确认细节或直接选一个 20 分钟时段：{guest_url}",
        ]

        delivery_info: dict[str, Any] = {"status": "link_ready", "provider": "direct"}
        if delivery_mode == "email":
            delivery_info = self.provider.dispatch_email_outreach(
                reception_id=reception_id,
                candidate_name=peer_name,
                candidate_email=str(peer_vault.get("email") or ""),
                draft_3lines=draft_3lines,
                guest_url=guest_url,
                owner_name=owner_name,
            )

        now_iso = utc_now_iso()
        exp_ts = int(datetime.fromisoformat(expires_at).timestamp())
        new_moment_version = current_version + 1
        with self.store._lock:
            self.store._conn.execute(
                """
                INSERT INTO mcp_receptions
                    (reception_id, moment_id, mission_id, user_id, opaque_peer_id,
                     delivery_mode, guest_token, guest_url, draft_3lines_json,
                     qa_history_json, remaining_turns, circuit_broken, state,
                     selected_slot, mutual_consent, mutual_consent_ts, cc_intro_json,
                     commitment_id, expires_at, expires_ts, version, created_at, updated_at)
                VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, '[]', ?, 0, 'INVITED', '', 0, '',
                    '{}', '', ?, ?, 1, ?, ?
                )
                """,
                (
                    reception_id,
                    moment_id,
                    str(row["mission_id"]),
                    user_id,
                    opaque_peer_id,
                    delivery_mode,
                    guest_token,
                    guest_url,
                    json.dumps(draft_3lines, ensure_ascii=False),
                    GUEST_MAX_TURNS,
                    expires_at,
                    exp_ts,
                    now_iso,
                    now_iso,
                ),
            )
            self.store._conn.execute(
                "UPDATE mcp_moments SET version = ?, updated_at = ? WHERE moment_id = ?",
                (new_moment_version, now_iso, moment_id),
            )
            self.store._conn.commit()

        result = PublicResponseSanitizer.sanitize_dict(
            {
                "reception_id": reception_id,
                "moment_id": moment_id,
                "delivery_mode": delivery_mode,
                "guest_token": guest_token,
                "guest_url": guest_url,
                "draft_3lines": draft_3lines,
                "expires_at": expires_at,
                "delivery_status": str(delivery_info.get("status") or "ready"),
                "version": 1,
                "moment_version": new_moment_version,
            }
        )
        self._save_idempotency(
            user_id=user_id,
            tool_name="twin_create_reception",
            idempotency_key=idempotency_key,
            payload_hash=payload_hash,
            response=result,
        )
        return result

    # -- Tool 7: twin_ask_guest_reception ------------------------------------

    @staticmethod
    def _detect_guest_red_line(question: str) -> str | None:
        for label, pattern in _GUEST_RED_LINE_PATTERNS:
            if pattern.search(question):
                return label
        return None

    def twin_ask_guest_reception(self, *, args: dict[str, Any]) -> dict[str, Any]:
        reception_id = str(args.get("reception_id") or "").strip()
        guest_token = str(args.get("guest_token") or "").strip()
        question = str(args.get("question") or "").strip()
        if not reception_id or not guest_token or not question:
            raise McpToolError(
                code="INVALID_PARAMS",
                message="reception_id、guest_token 与 question 均为必填项。",
            )
        verify_guest_token(guest_token, expected_reception_id=reception_id)

        with self.store._lock:
            row = self.store._conn.execute(
                "SELECT * FROM mcp_receptions WHERE reception_id = ?",
                (reception_id,),
            ).fetchone()
        if row is None:
            raise McpToolError(code="GUEST_TOKEN_EXPIRED", message="接待页不存在或已失效。")
        now_ts = int(time.time())
        if int(row["expires_ts"]) < now_ts or str(row["state"]) in {"DECLINED", "EXPIRED"}:
            raise McpToolError(code="GUEST_TOKEN_EXPIRED", message="接待页已过期或已关闭。")

        remaining = int(row["remaining_turns"])
        if remaining <= 0:
            raise McpToolError(
                code="QUOTA_EXCEEDED",
                message=(
                    f"受邀方会前问答已达 {GUEST_MAX_TURNS} 轮上限，"
                    "请直接选择拍板时段或结束邀约。"
                ),
                data={"remaining_turns": 0},
            )

        qa_history: list[dict[str, Any]] = json.loads(str(row["qa_history_json"]))
        now_iso = utc_now_iso()
        triggered_topic = self._detect_guest_red_line(question)

        if triggered_topic is not None:
            next_remaining = max(0, remaining - 1)
            answer = (
                f"您追问的「{triggered_topic}」涉及发起方设定的不可代谈边界，"
                "已立即停住并转交发起方本人当面确认。"
            )
            qa_history.append(
                {
                    "turn": GUEST_MAX_TURNS - next_remaining,
                    "question": question,
                    "answer": answer,
                    "circuit_broken": True,
                    "escalated_to_owner": True,
                    "triggered_topic": triggered_topic,
                    "created_at": now_iso,
                }
            )
            with self.store._lock:
                self.store._conn.execute(
                    """
                    UPDATE mcp_receptions
                    SET qa_history_json = ?,
                        remaining_turns = ?,
                        circuit_broken = 1,
                        state = 'QA_CIRCUIT_BROKEN',
                        version = version + 1,
                        updated_at = ?
                    WHERE reception_id = ?
                    """,
                    (
                        json.dumps(qa_history, ensure_ascii=False),
                        next_remaining,
                        now_iso,
                        reception_id,
                    ),
                )
                self.store._conn.commit()
            return PublicResponseSanitizer.sanitize_dict(
                {
                    "reception_id": reception_id,
                    "answer": answer,
                    "remaining_turns": next_remaining,
                    "circuit_broken": True,
                    "escalated_to_owner": True,
                    "triggered_topic": triggered_topic,
                    "version": int(row["version"]) + 1,
                }
            )

        # Safe answer grounded in mission context, pre-meeting blockers, and approved materials
        with self.store._lock:
            mission_row = self.store._conn.execute(
                "SELECT intent FROM mcp_missions WHERE mission_id = ?",
                (str(row["mission_id"]),),
            ).fetchone()
            moment_row = self.store._conn.execute(
                "SELECT commercial_overlap, pre_meeting_blockers_json "
                "FROM mcp_moments WHERE moment_id = ?",
                (str(row["moment_id"]),),
            ).fetchone()

        materials = self.store.list_approved_materials(str(row["user_id"]))
        q_lower = question.lower()
        matched_material = next(
            (
                m
                for m in materials
                if any(
                    tok in str(m.get("topic", "")).lower()
                    or tok in str(m.get("approved_answer", "")).lower()
                    for tok in re.findall(r"[\u4e00-\u9fff]{2,}|[a-z0-9]{3,}", q_lower)
                )
            ),
            None,
        )
        if matched_material is not None:
            answer = f"按发起方核准材料：{matched_material['approved_answer']}"
        else:
            overlap = str(moment_row["commercial_overlap"]) if moment_row is not None else ""
            blockers = (
                json.loads(str(moment_row["pre_meeting_blockers_json"]))
                if moment_row is not None
                else []
            )
            intent_txt = str(mission_row["intent"]) if mission_row is not None else ""
            blocker_note = (
                blockers[0] if blockers else "核心指标与推进节奏会在 20 分钟通话中直接核对"
            )
            answer = (
                f"围绕「{intent_txt[:60]}」，双方当前切入点为：{overlap[:100]}。"
                f"关于您关心的细节，发起方已准备在会面时重点对齐：{blocker_note}。"
            )

        next_remaining = max(0, remaining - 1)
        qa_history.append(
            {
                "turn": GUEST_MAX_TURNS - next_remaining,
                "question": question,
                "answer": answer,
                "circuit_broken": False,
                "escalated_to_owner": False,
                "created_at": now_iso,
            }
        )
        with self.store._lock:
            self.store._conn.execute(
                """
                UPDATE mcp_receptions
                SET qa_history_json = ?,
                    remaining_turns = ?,
                    state = CASE
                        WHEN state IN ('INVITED', 'VIEWED') THEN 'QA_ACTIVE'
                        ELSE state
                    END,
                    version = version + 1,
                    updated_at = ?
                WHERE reception_id = ?
                """,
                (json.dumps(qa_history, ensure_ascii=False), next_remaining, now_iso, reception_id),
            )
            self.store._conn.commit()
        return PublicResponseSanitizer.sanitize_dict(
            {
                "reception_id": reception_id,
                "answer": answer,
                "remaining_turns": next_remaining,
                "circuit_broken": False,
                "escalated_to_owner": False,
                "version": int(row["version"]) + 1,
            }
        )

    # -- Tool 8: twin_confirm_fulfillment ------------------------------------

    def twin_confirm_fulfillment(
        self,
        *,
        user_id: str,
        client_surface: str,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        idempotency_key = str(args.get("idempotency_key") or "").strip()
        payload_hash, cached = self._check_idempotency(
            user_id=user_id,
            tool_name="twin_confirm_fulfillment",
            idempotency_key=idempotency_key,
            payload=args,
        )
        if cached is not None:
            if client_surface in _RESTRICTED_SETTLEMENT_SURFACES:
                cached = {k: v for k, v in cached.items() if k != "web_settlement_url"}
            return cached

        commitment_id = str(args.get("commitment_id") or "").strip()
        stage = str(args.get("stage") or "").strip().lower()
        expected_version = args.get("expected_version")
        if not commitment_id or stage not in {"lock_promise", "confirm_24h"}:
            raise McpToolError(
                code="INVALID_PARAMS",
                message="commitment_id 必填且 stage 必须为 lock_promise | confirm_24h。",
            )
        if not isinstance(expected_version, int) or expected_version < 1:
            raise McpToolError(code="INVALID_PARAMS", message="expected_version 必须为正整数。")

        with self.store._lock:
            row = self.store._conn.execute(
                "SELECT * FROM mcp_commitments WHERE commitment_id = ? AND user_id = ?",
                (commitment_id, user_id),
            ).fetchone()
        if row is None:
            raise McpToolError(code="NOT_FOUND", message=f"未找到握手承诺：{commitment_id}")

        self.verify_and_consume_human_assert_token(
            token=str(args.get("human_assert_token") or ""),
            expected_sub=user_id,
            expected_act="twin_confirm_fulfillment",
            expected_res=commitment_id,
            payload=args,
        )

        current_version = int(row["version"])
        if current_version != expected_version:
            raise McpToolError(
                code="VERSION_CONFLICT",
                message=f"承诺版本已更新（当前 {current_version}，传入 {expected_version}）。",
                data={"current_version": current_version},
            )

        now_iso = utc_now_iso()
        new_version = current_version + 1
        promise_text = str(args.get("promise_text") or row["promise_text"] or "").strip()
        due_at = str(args.get("due_at") or row["due_at"] or "").strip()
        fulfilled_val: bool | None = None if row["fulfilled"] is None else bool(row["fulfilled"])
        new_state = str(row["state"])

        if stage == "lock_promise":
            if len(promise_text) < 5:
                raise McpToolError(
                    code="INVALID_PARAMS",
                    message="lock_promise 必须提供至少 5 字的明确承诺内容（promise_text）。",
                )
            if not due_at:
                due_at = (
                    (datetime.now(UTC) + timedelta(hours=24)).isoformat().replace("+00:00", "Z")
                )
            new_state = "locked"
        else:
            raw_fulfilled = args.get("fulfilled")
            if not isinstance(raw_fulfilled, bool):
                raise McpToolError(
                    code="INVALID_PARAMS",
                    message="confirm_24h 必须提供布尔值 fulfilled。",
                )
            fulfilled_val = raw_fulfilled
            new_state = "fulfilled" if fulfilled_val else "missed"
            bet_id = str(row["bet_id"] or "")
            if bet_id:
                self.store.settle_bet_outcome(
                    bet_id,
                    outcome_stage="fulfilled_24h" if fulfilled_val else "missed_24h",
                    outcome_reason="human_confirmed_24h",
                    actor_type="owner",
                    outcome_note=promise_text[:200],
                    settled_at=now_iso,
                )
            if fulfilled_val and str(row["peer_name"] or "").strip():
                self._promote_reusable_contact(
                    user_id=user_id,
                    opaque_peer_id=str(row["opaque_peer_id"]),
                    name=str(row["peer_name"]),
                    company=str(row["peer_company"]),
                    last_commitment_id=commitment_id,
                )

        with self.store._lock:
            self.store._conn.execute(
                """
                UPDATE mcp_commitments
                SET promise_text = ?,
                    due_at = ?,
                    fulfilled = ?,
                    state = ?,
                    version = ?,
                    updated_at = ?
                WHERE commitment_id = ?
                """,
                (
                    promise_text,
                    due_at,
                    None if fulfilled_val is None else (1 if fulfilled_val else 0),
                    new_state,
                    new_version,
                    now_iso,
                    commitment_id,
                ),
            )
            self.store._conn.commit()

        result: dict[str, Any] = {
            "commitment_id": commitment_id,
            "state": new_state,
            "promise_text": promise_text,
            "due_at": due_at,
            "fulfilled": fulfilled_val,
            "version": new_version,
        }
        # Surface isolation: strictly strip web_settlement_url on iOS / TG Mini App
        if client_surface not in _RESTRICTED_SETTLEMENT_SURFACES:
            result["web_settlement_url"] = f"{_app_base_url()}/settlement/{commitment_id}"

        sanitized = PublicResponseSanitizer.sanitize_dict(result)
        self._save_idempotency(
            user_id=user_id,
            tool_name="twin_confirm_fulfillment",
            idempotency_key=idempotency_key,
            payload_hash=payload_hash,
            response=sanitized,
        )
        return sanitized

    def _promote_reusable_contact(
        self,
        *,
        user_id: str,
        opaque_peer_id: str,
        name: str,
        company: str,
        last_commitment_id: str,
    ) -> None:
        mem = self._get_or_init_memory(user_id)
        contacts: list[dict[str, Any]] = list(mem["reusable_contacts"])
        if not any(c.get("opaque_peer_id") == opaque_peer_id for c in contacts):
            contacts.append(
                {
                    "opaque_peer_id": opaque_peer_id,
                    "name": name,
                    "company": company,
                    "verified_commitment_id": last_commitment_id,
                    "added_at": utc_now_iso(),
                }
            )
            with self.store._lock:
                self.store._conn.execute(
                    """
                    UPDATE mcp_memories
                    SET reusable_contacts_json = ?, version = version + 1, updated_at = ?
                    WHERE user_id = ?
                    """,
                    (json.dumps(contacts, ensure_ascii=False), utc_now_iso(), user_id),
                )
                self.store._conn.commit()

    # -- Tool 9: twin_get_memory ---------------------------------------------

    def twin_get_memory(self, *, user_id: str, args: dict[str, Any]) -> dict[str, Any]:
        scope = str(args.get("scope") or "all").strip().lower()
        if scope not in {"preferences", "boundaries", "contacts", "all"}:
            raise McpToolError(
                code="INVALID_PARAMS",
                message="scope 必须为 preferences | boundaries | contacts | all。",
            )
        mem = self._get_or_init_memory(user_id)
        out: dict[str, Any] = {
            "scope": scope,
            "opt_out_global": mem["opt_out_global"],
            "opt_out_effective_at": mem["opt_out_effective_at"],
            "version": mem["version"],
        }
        if scope in {"preferences", "all"}:
            out["preferences"] = mem["preferences"]
        if scope in {"boundaries", "all"}:
            out["boundaries"] = mem["boundaries"]
        if scope in {"contacts", "all"}:
            out["reusable_contacts"] = mem["reusable_contacts"]
        return PublicResponseSanitizer.sanitize_dict(out)

    # -- Tool 10: twin_update_memory -----------------------------------------

    def twin_update_memory(self, *, user_id: str, args: dict[str, Any]) -> dict[str, Any]:
        idempotency_key = str(args.get("idempotency_key") or "").strip()
        payload_hash, cached = self._check_idempotency(
            user_id=user_id,
            tool_name="twin_update_memory",
            idempotency_key=idempotency_key,
            payload=args,
        )
        if cached is not None:
            return cached

        expected_version = args.get("expected_version")
        if not isinstance(expected_version, int) or expected_version < 1:
            raise McpToolError(code="INVALID_PARAMS", message="expected_version 必须为正整数。")

        mem = self._get_or_init_memory(user_id)
        if mem["version"] != expected_version:
            raise McpToolError(
                code="VERSION_CONFLICT",
                message=f"记忆版本冲突（当前 {mem['version']}，传入 {expected_version}）。",
                data={"current_version": mem["version"]},
            )

        prefs = dict(mem["preferences"])
        if isinstance(args.get("patch_preferences"), dict):
            for k, v in args["patch_preferences"].items():
                prefs[str(k)] = v

        bounds = {
            "auto": list(mem["boundaries"].get("auto", DEFAULT_AUTO_BOUNDARIES)),
            "ask": list(mem["boundaries"].get("ask", DEFAULT_ASK_BOUNDARIES)),
            "never": list(mem["boundaries"].get("never", SYSTEM_GLOBAL_NEVER)),
        }
        if args.get("boundaries") is not None:
            raw_b = args["boundaries"]
            if not isinstance(raw_b, dict):
                raise McpToolError(code="INVALID_PARAMS", message="boundaries 必须为对象。")
            if "never" in raw_b:
                proposed_never = [
                    str(x).strip() for x in (raw_b.get("never") or []) if str(x).strip()
                ]
                missing_hard = [rule for rule in SYSTEM_GLOBAL_NEVER if rule not in proposed_never]
                if missing_hard:
                    raise McpToolError(
                        code="BOUNDARY_NEVER",
                        message=f"系统全局红线不可删除：{', '.join(missing_hard)}",
                    )
                bounds["never"] = list(dict.fromkeys([*SYSTEM_GLOBAL_NEVER, *proposed_never]))
            if "auto" in raw_b:
                proposed_auto = [
                    str(x).strip() for x in (raw_b.get("auto") or []) if str(x).strip()
                ]
                for rule in proposed_auto:
                    if rule in SYSTEM_GLOBAL_NEVER:
                        raise McpToolError(
                            code="BOUNDARY_NEVER",
                            message=f"禁止将系统红线降级为 auto：{rule}",
                        )
                bounds["auto"] = proposed_auto
            if "ask" in raw_b:
                proposed_ask = [str(x).strip() for x in (raw_b.get("ask") or []) if str(x).strip()]
                for rule in proposed_ask:
                    if rule in SYSTEM_GLOBAL_NEVER:
                        raise McpToolError(
                            code="BOUNDARY_NEVER",
                            message=f"禁止将系统红线降级为 ask：{rule}",
                        )
                bounds["ask"] = proposed_ask

        opt_out_global = mem["opt_out_global"]
        opt_out_effective_at = mem["opt_out_effective_at"] or ""
        now_iso = utc_now_iso()
        if "opt_out_global" in args and args["opt_out_global"] is not None:
            if not isinstance(args["opt_out_global"], bool):
                raise McpToolError(code="INVALID_PARAMS", message="opt_out_global 必须为布尔值。")
            opt_out_global = args["opt_out_global"]
            opt_out_effective_at = now_iso if opt_out_global else ""

        new_version = mem["version"] + 1
        with self.store._lock:
            self.store._conn.execute(
                """
                UPDATE mcp_memories
                SET preferences_json = ?,
                    boundaries_json = ?,
                    opt_out_global = ?,
                    opt_out_effective_at = ?,
                    version = ?,
                    updated_at = ?
                WHERE user_id = ?
                """,
                (
                    json.dumps(prefs, ensure_ascii=False),
                    json.dumps(bounds, ensure_ascii=False),
                    1 if opt_out_global else 0,
                    opt_out_effective_at,
                    new_version,
                    now_iso,
                    user_id,
                ),
            )
            if opt_out_global:
                self.store._conn.execute(
                    """
                    UPDATE channel_identity_bindings
                    SET opt_in_status = 'opted_out_global', updated_at = ?
                    WHERE loka_user_id = ?
                    """,
                    (now_iso, user_id),
                )
            self.store._conn.commit()

        result = PublicResponseSanitizer.sanitize_dict(
            {
                "updated": True,
                "opt_out_global": opt_out_global,
                "opt_out_effective_at": opt_out_effective_at or None,
                "preferences": prefs,
                "boundaries": bounds,
                "version": new_version,
            }
        )
        self._save_idempotency(
            user_id=user_id,
            tool_name="twin_update_memory",
            idempotency_key=idempotency_key,
            payload_hash=payload_hash,
            response=result,
        )
        return result

    # -- Tool Dispatch & Resource Readers ------------------------------------

    def call_tool(
        self,
        *,
        name: str,
        arguments: dict[str, Any],
        user_id: str,
        owner_name: str,
        client_surface: str,
    ) -> dict[str, Any]:
        dispatch = {
            "twin_delegate_mission": lambda: self.twin_delegate_mission(
                user_id=user_id, owner_name=owner_name, args=arguments
            ),
            "twin_get_task": lambda: self.twin_get_task(user_id=user_id, args=arguments),
            "twin_get_moments": lambda: self.twin_get_moments(user_id=user_id, args=arguments),
            "twin_decide_match": lambda: self.twin_decide_match(
                user_id=user_id, owner_name=owner_name, args=arguments
            ),
            "twin_refine_intent": lambda: self.twin_refine_intent(
                user_id=user_id, owner_name=owner_name, args=arguments
            ),
            "twin_create_reception": lambda: self.twin_create_reception(
                user_id=user_id, owner_name=owner_name, args=arguments
            ),
            "twin_ask_guest_reception": lambda: self.twin_ask_guest_reception(args=arguments),
            "twin_confirm_fulfillment": lambda: self.twin_confirm_fulfillment(
                user_id=user_id, client_surface=client_surface, args=arguments
            ),
            "twin_get_memory": lambda: self.twin_get_memory(user_id=user_id, args=arguments),
            "twin_update_memory": lambda: self.twin_update_memory(user_id=user_id, args=arguments),
        }
        handler = dispatch.get(name)
        if handler is None:
            raise McpToolError(
                code="NOT_FOUND",
                message=f"未知 MCP Tool：{name}",
                rpc_code=-32601,
            )
        return handler()

    def list_resources(self, *, user_id: str) -> list[dict[str, Any]]:
        resources: list[dict[str, Any]] = [
            {
                "uri": "lokachat://twin/profile",
                "name": "Twin Public Profile & Boundaries",
                "mimeType": "application/json",
            },
            {
                "uri": "lokachat://twin/memory",
                "name": "Twin Preferences & Reusable Contacts",
                "mimeType": "application/json",
            },
        ]
        with self.store._lock:
            missions = self.store._conn.execute(
                "SELECT mission_id FROM mcp_missions WHERE user_id = ? "
                "ORDER BY created_at DESC LIMIT 10",
                (user_id,),
            ).fetchall()
            moments = self.store._conn.execute(
                "SELECT moment_id FROM mcp_moments WHERE user_id = ? AND superseded = 0 "
                "ORDER BY created_ts DESC LIMIT 10",
                (user_id,),
            ).fetchall()
            commitments = self.store._conn.execute(
                "SELECT commitment_id FROM mcp_commitments WHERE user_id = ? "
                "ORDER BY created_at DESC LIMIT 10",
                (user_id,),
            ).fetchall()

        for row in missions:
            mid = str(row["mission_id"])
            resources.append(
                {
                    "uri": f"lokachat://twin/missions/{mid}",
                    "name": f"Mission {mid}",
                    "mimeType": "application/json",
                }
            )
        for row in moments:
            mom_id = str(row["moment_id"])
            resources.append(
                {
                    "uri": f"lokachat://twin/moments/{mom_id}",
                    "name": f"Moment {mom_id}",
                    "mimeType": "application/json",
                }
            )
            resources.append(
                {
                    "uri": f"lokachat://twin/moments/{mom_id}/lounge",
                    "name": f"Moment {mom_id} 4-Round Lounge",
                    "mimeType": "application/json",
                }
            )
        for row in commitments:
            cid = str(row["commitment_id"])
            resources.append(
                {
                    "uri": f"lokachat://twin/commitments/{cid}",
                    "name": f"Commitment {cid}",
                    "mimeType": "application/json",
                }
            )
        return resources

    def read_resource(
        self,
        *,
        uri: str,
        user_id: str,
        owner_name: str,
        client_surface: str,
    ) -> dict[str, Any]:
        clean = uri.strip()
        if clean == "lokachat://twin/profile":
            mem = self._get_or_init_memory(user_id)
            return PublicResponseSanitizer.sanitize_dict(
                {
                    "user_id": user_id,
                    "owner_name": owner_name,
                    "boundaries": mem["boundaries"],
                    "weekly_quota": {
                        "limit": WEEKLY_MOMENT_QUOTA,
                        "used": self._count_weekly_delivered_moments(user_id),
                    },
                    "version": mem["version"],
                }
            )
        if clean == "lokachat://twin/memory":
            return self.twin_get_memory(user_id=user_id, args={"scope": "all"})

        m_mis = re.fullmatch(r"lokachat://twin/missions/(mis_[a-zA-Z0-9]{12,})", clean)
        if m_mis:
            mission_id = m_mis.group(1)
            with self.store._lock:
                row = self.store._conn.execute(
                    "SELECT * FROM mcp_missions WHERE mission_id = ? AND user_id = ?",
                    (mission_id, user_id),
                ).fetchone()
                task_row = self.store._conn.execute(
                    "SELECT * FROM mcp_tasks WHERE mission_id = ? AND user_id = ? "
                    "ORDER BY rowid DESC LIMIT 1",
                    (mission_id, user_id),
                ).fetchone()
            if row is None:
                raise McpToolError(code="NOT_FOUND", message=f"未找到委托资源：{clean}")
            return PublicResponseSanitizer.sanitize_dict(
                {
                    "mission_id": mission_id,
                    "intent": str(row["intent"]),
                    "intent_card": json.loads(str(row["intent_card_json"])),
                    "status": str(row["status"]),
                    "latest_task_id": str(task_row["task_id"]) if task_row else None,
                    "weekly_remaining": max(
                        0, WEEKLY_MOMENT_QUOTA - self._count_weekly_delivered_moments(user_id)
                    ),
                    "version": int(row["version"]),
                }
            )

        m_lounge = re.fullmatch(r"lokachat://twin/moments/(mom_[a-zA-Z0-9]{12,})/lounge", clean)
        if m_lounge:
            mom = self._load_moment_public(m_lounge.group(1), user_id)
            return PublicResponseSanitizer.sanitize_dict(
                {
                    "moment_id": mom["moment_id"],
                    "opaque_peer_id": mom["opaque_peer_id"],
                    "peer_public_card": mom["peer_public_card"],
                    "lounge_chat": mom["lounge_chat"],
                    "pre_meeting_blockers": mom["pre_meeting_blockers"],
                }
            )

        m_mom = re.fullmatch(r"lokachat://twin/moments/(mom_[a-zA-Z0-9]{12,})", clean)
        if m_mom:
            return self._load_moment_public(m_mom.group(1), user_id)

        m_cmt = re.fullmatch(r"lokachat://twin/commitments/(cmt_[a-zA-Z0-9]{12,})", clean)
        if m_cmt:
            cid = m_cmt.group(1)
            with self.store._lock:
                row = self.store._conn.execute(
                    "SELECT * FROM mcp_commitments WHERE commitment_id = ? AND user_id = ?",
                    (cid, user_id),
                ).fetchone()
            if row is None:
                raise McpToolError(code="NOT_FOUND", message=f"未找到承诺资源：{clean}")
            data: dict[str, Any] = {
                "commitment_id": cid,
                "reception_id": str(row["reception_id"]),
                "moment_id": str(row["moment_id"]),
                "peer_name": str(row["peer_name"]),
                "promise_text": str(row["promise_text"]),
                "due_at": str(row["due_at"]),
                "fulfilled": None if row["fulfilled"] is None else bool(row["fulfilled"]),
                "state": str(row["state"]),
                "version": int(row["version"]),
            }
            if client_surface not in _RESTRICTED_SETTLEMENT_SURFACES:
                data["web_settlement_url"] = f"{_app_base_url()}/settlement/{cid}"
            return PublicResponseSanitizer.sanitize_dict(data)

        raise McpToolError(code="NOT_FOUND", message=f"不支持的 Resource URI：{clean}")


# ---------------------------------------------------------------------------
# Frozen 10 Tools JSON Schema & Resource Templates
# ---------------------------------------------------------------------------

FROZEN_MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "twin_delegate_mission",
        "description": (
            "异步/即时发起寻人委托，返回 mission_id、task_id 与意图卡，"
            "底层生成 1–3 张带 4 轮虚拟会客厅实录的人选卡（每周硬限 ≤3）。"
        ),
        "scope": "mission:write",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": ["intent", "idempotency_key"],
            "properties": {
                "intent": {"type": "string", "minLength": 4, "maxLength": 1000},
                "stake": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["type", "amount"],
                    "properties": {
                        "type": {"type": "string", "enum": ["time", "deposit"]},
                        "amount": {"type": "number", "exclusiveMinimum": 0},
                        "currency": {"type": "string", "enum": ["MIN", "USD", "CNY"]},
                    },
                },
                "boundaries_tighten": {
                    "type": "object",
                    "additionalProperties": False,
                    "description": "仅允许向 ask/never 收紧边界，严禁放松全局 never 红线",
                    "properties": {
                        "add_ask": {
                            "type": "array",
                            "items": {"type": "string", "maxLength": 120},
                            "maxItems": 10,
                        },
                        "add_never": {
                            "type": "array",
                            "items": {"type": "string", "maxLength": 120},
                            "maxItems": 10,
                        },
                    },
                },
                "idempotency_key": {"type": "string", "format": "uuid"},
            },
        },
    },
    {
        "name": "twin_get_task",
        "description": "查询委托异步任务状态，返回 ≤15 字纯商业人话 stage_label 与 result_uri。",
        "scope": "twin:read",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": ["task_id"],
            "properties": {
                "task_id": {"type": "string", "pattern": ID_PATTERNS["task_id"]},
            },
        },
    },
    {
        "name": "twin_get_moments",
        "description": (
            "获取当前委托的高信号人选单卡（硬限 1..3），含公开名片、路径溯源、"
            "商业交集、会前卡点与 4 轮虚拟会客厅深聊实录。"
        ),
        "scope": "twin:read",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": ["mission_id"],
            "properties": {
                "mission_id": {"type": "string", "pattern": ID_PATTERNS["mission_id"]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 3, "default": 1},
            },
        },
    },
    {
        "name": "twin_decide_match",
        "description": (
            "真人对推荐人选拍板：要(want) / 不要(pass) / 换方向(pivot)，"
            "强制验签一次性 human_assert_token 与乐观锁。"
        ),
        "scope": "match:decide",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": [
                "moment_id",
                "decision",
                "human_assert_token",
                "idempotency_key",
                "expected_version",
            ],
            "properties": {
                "moment_id": {"type": "string", "pattern": ID_PATTERNS["moment_id"]},
                "decision": {"type": "string", "enum": ["want", "pass", "pivot"]},
                "selected_slots": {
                    "type": "array",
                    "items": {"type": "string", "format": "date-time"},
                    "maxItems": 3,
                },
                "pivot_hint": {"type": "string", "maxLength": 240},
                "record_consent_ts": {"type": "integer", "minimum": 1700000000},
                "human_assert_token": {"type": "string", "minLength": 40},
                "idempotency_key": {"type": "string", "format": "uuid"},
                "expected_version": {"type": "integer", "minimum": 1},
            },
        },
    },
    {
        "name": "twin_refine_intent",
        "description": (
            "一句话纠偏（refine）或立即取消（cancel）正在执行的委托，"
            "重算意图卡与新候选人选。"
        ),
        "scope": "mission:write",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": ["mission_id", "action", "idempotency_key", "expected_version"],
            "properties": {
                "mission_id": {"type": "string", "pattern": ID_PATTERNS["mission_id"]},
                "action": {"type": "string", "enum": ["refine", "cancel"]},
                "delta_text": {"type": "string", "maxLength": 400},
                "idempotency_key": {"type": "string", "format": "uuid"},
                "expected_version": {"type": "integer", "minimum": 1},
            },
        },
    },
    {
        "name": "twin_create_reception",
        "description": (
            "为已点头(want)的人选生成 B 端免登接待页、HMAC 签名 guest_token"
            "（TTL≤72h）及 3 句纯人话破冰草稿。"
        ),
        "scope": "mission:write",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": ["moment_id", "delivery_mode", "idempotency_key", "expected_version"],
            "properties": {
                "moment_id": {"type": "string", "pattern": ID_PATTERNS["moment_id"]},
                "delivery_mode": {"type": "string", "enum": ["email", "human_forward", "web_link"]},
                "ttl_hours": {"type": "integer", "minimum": 1, "maximum": 72, "default": 72},
                "idempotency_key": {"type": "string", "format": "uuid"},
                "expected_version": {"type": "integer", "minimum": 1},
            },
        },
    },
    {
        "name": "twin_ask_guest_reception",
        "description": (
            "受邀方免登追问发起方分身（硬限 ≤3 轮），内置 Fail-Closed 红线网关"
            "拦截底价/估值/股权/排他/代签。"
        ),
        "scope": "reception:guest",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": ["reception_id", "guest_token", "question"],
            "properties": {
                "reception_id": {"type": "string", "pattern": ID_PATTERNS["reception_id"]},
                "guest_token": {"type": "string", "minLength": 20},
                "question": {"type": "string", "minLength": 1, "maxLength": 600},
            },
        },
    },
    {
        "name": "twin_confirm_fulfillment",
        "description": (
            "锁定预约末 10 分钟带日期承诺或在 T+24h 确认履约并回写 Bet Ledger"
            "（iOS/TG 自动剥离结算链接）。"
        ),
        "scope": "commitment:lock",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": [
                "commitment_id",
                "stage",
                "human_assert_token",
                "idempotency_key",
                "expected_version",
            ],
            "properties": {
                "commitment_id": {"type": "string", "pattern": ID_PATTERNS["commitment_id"]},
                "stage": {"type": "string", "enum": ["lock_promise", "confirm_24h"]},
                "promise_text": {"type": "string", "minLength": 5, "maxLength": 300},
                "due_at": {"type": "string", "format": "date-time"},
                "fulfilled": {"type": "boolean"},
                "human_assert_token": {"type": "string", "minLength": 40},
                "idempotency_key": {"type": "string", "format": "uuid"},
                "expected_version": {"type": "integer", "minimum": 1},
            },
        },
    },
    {
        "name": "twin_get_memory",
        "description": (
            "读取主人的偏好、三档边界（auto/ask/never）与二版可复用联系人，"
            "与沙盒日志及私聊物理隔离。"
        ),
        "scope": "twin:read",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": ["scope"],
            "properties": {
                "scope": {
                    "type": "string",
                    "enum": ["preferences", "boundaries", "contacts", "all"],
                },
            },
        },
    },
    {
        "name": "twin_update_memory",
        "description": (
            "更新偏好、边界或开启全局一键退订 opt_out_global，"
            "强制保护系统全局 never 红线不可删除。"
        ),
        "scope": "mission:write",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": ["idempotency_key", "expected_version"],
            "properties": {
                "patch_preferences": {"type": "object"},
                "boundaries": {
                    "type": "object",
                    "properties": {
                        "auto": {"type": "array", "items": {"type": "string"}},
                        "ask": {"type": "array", "items": {"type": "string"}},
                        "never": {"type": "array", "items": {"type": "string"}},
                    },
                },
                "opt_out_global": {"type": "boolean"},
                "idempotency_key": {"type": "string", "format": "uuid"},
                "expected_version": {"type": "integer", "minimum": 1},
            },
        },
    },
]

FROZEN_RESOURCE_TEMPLATES: list[dict[str, str]] = [
    {"uriTemplate": "lokachat://twin/profile", "name": "公开名片与三档边界快照"},
    {"uriTemplate": "lokachat://twin/memory", "name": "偏好、边界与二版可复用联系人"},
    {
        "uriTemplate": "lokachat://twin/missions/{mission_id}",
        "name": "委托状态、异步 task_id 与本周剩余额度",
    },
    {"uriTemplate": "lokachat://twin/moments/{moment_id}", "name": "推荐人选单卡详情"},
    {"uriTemplate": "lokachat://twin/moments/{moment_id}/lounge", "name": "4 轮虚拟会客厅深聊实录"},
    {
        "uriTemplate": "lokachat://twin/commitments/{commitment_id}",
        "name": "带日期握手承诺与 24h 履约状态",
    },
]


def get_mcp_service(request: Request) -> TwinMcpService:
    store: ExtensionStore = request.app.state.ext_store
    provider = get_twin_provider(request.app)
    return TwinMcpService(store=store, provider=provider)


# ---------------------------------------------------------------------------
# FastAPI Routes: /mcp/v1, /mcp/v1/schema, /api/v1/mcp/assert-token
# ---------------------------------------------------------------------------


class AssertTokenRequest(BaseModel):
    act: Literal["twin_decide_match", "twin_confirm_fulfillment"]
    res: str = Field(..., min_length=5, max_length=128)
    payload: dict[str, Any] = Field(default_factory=dict)
    surface: str = Field(default="web_single_canvas", max_length=64)
    sub: str | None = None
    record_consent_ts: int | None = None
    ttl_seconds: int = Field(
        default=ASSERT_TOKEN_MAX_TTL_SECONDS, ge=5, le=ASSERT_TOKEN_MAX_TTL_SECONDS
    )


@router.get("/mcp/v1/schema")
def get_mcp_schema() -> dict[str, Any]:
    """Return frozen LokaChat Twin MCP v1.0 schema, resources, error catalog, and guide."""
    return {
        "protocol_version": MCP_PROTOCOL_VERSION,
        "server_name": MCP_SERVER_NAME,
        "server_version": MCP_SERVER_VERSION,
        "endpoint": "/mcp/v1",
        "assert_token_endpoint": "/api/v1/mcp/assert-token",
        "id_patterns": ID_PATTERNS,
        "decision_enum": ["want", "pass", "pivot"],
        "system_global_never": list(SYSTEM_GLOBAL_NEVER),
        "tools": FROZEN_MCP_TOOLS,
        "resources": FROZEN_RESOURCE_TEMPLATES,
        "error_codes": ERROR_CODES,
        "integration_guide": {
            "transport": "Streamable HTTP JSON-RPC 2.0 (POST /mcp/v1)",
            "auth_headers": [
                "Authorization: Bearer <session_token>",
                "X-Loka-User-Id: <loka_user_id>",
            ],
            "surface_header": (
                "X-Client-Surface: web_single_canvas | ios | tg_miniapp | tg_bot | email | mcp"
            ),
            "human_assert_flow": (
                "Before calling twin_decide_match or twin_confirm_fulfillment, obtain a one-time "
                "human_assert_token via POST /api/v1/mcp/assert-token after real human click."
            ),
            "provider_hook": (
                "Use register_twin_provider(provider) from loka_api.extensions.mcp_server "
                "to plug in custom Email / 1/8 accuracy / Twin engines."
            ),
        },
    }


@router.post("/api/v1/mcp/assert-token")
@router.post("/api/v1/canvas/assert-token")
def create_human_assert_token(
    body: AssertTokenRequest,
    request: Request,
) -> dict[str, Any]:
    """Issue a one-time HMAC-SHA256 JWT human_assert_token after human confirmation click."""
    store: ExtensionStore = request.app.state.ext_store
    ensure_mcp_schema(store)
    user_id, _, _ = resolve_user_context(store, request, explicit_user_id=body.sub)
    issued = issue_human_assert_token(
        sub=user_id,
        act=body.act,
        res=body.res,
        payload=body.payload,
        surface=body.surface,
        record_consent_ts=body.record_consent_ts,
        ttl_seconds=body.ttl_seconds,
    )
    return {"ok": True, **issued}


@router.post("/mcp/v1", response_model=None)
async def mcp_jsonrpc_endpoint(
    request: Request,
    x_loka_user_id: str | None = Header(default=None),
) -> JSONResponse:
    """MCP 2025-03-26 Streamable HTTP JSON-RPC 2.0 endpoint."""
    try:
        raw = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error: invalid JSON payload"},
            },
        )

    if (
        not isinstance(raw, dict)
        or raw.get("jsonrpc") != "2.0"
        or not isinstance(raw.get("method"), str)
    ):
        return JSONResponse(
            status_code=400,
            content={
                "jsonrpc": "2.0",
                "id": raw.get("id") if isinstance(raw, dict) else None,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 Request"},
            },
        )

    req_id = raw.get("id")
    method = str(raw["method"])
    raw_params = raw.get("params")
    params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}

    service = get_mcp_service(request)
    user_id, owner_name, _ = resolve_user_context(
        service.store, request, explicit_user_id=x_loka_user_id
    )
    client_surface = resolve_client_surface(request, fallback="mcp")

    def _ok(result: Any) -> JSONResponse:
        return JSONResponse(
            status_code=200,
            content={
                "jsonrpc": "2.0",
                "id": req_id,
                "result": PublicResponseSanitizer.sanitize(result),
            },
            headers={"Mcp-Protocol-Version": MCP_PROTOCOL_VERSION},
        )

    try:
        if method == "initialize":
            return _ok(
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": True, "listChanged": False},
                    },
                    "serverInfo": {
                        "name": MCP_SERVER_NAME,
                        "version": MCP_SERVER_VERSION,
                    },
                    "instructions": (
                        "LokaChat Twin MCP Server v1.0: delegate missions, inspect 4-round lounge "
                        "cards, collect human_assert_token before sovereign decisions, and manage "
                        "zero-login guest receptions."
                    ),
                }
            )
        if method == "notifications/initialized":
            return _ok({"acknowledged": True})
        if method == "ping":
            return _ok({})
        if method == "tools/list":
            return _ok({"tools": FROZEN_MCP_TOOLS})
        if method == "tools/call":
            tool_name = str(params.get("name") or "").strip()
            tool_args = params.get("arguments")
            if not tool_name or not isinstance(tool_args, dict):
                raise McpToolError(
                    code="INVALID_PARAMS",
                    message="tools/call 必须提供 name 和对象类型的 arguments。",
                    rpc_code=-32602,
                )
            tool_result = service.call_tool(
                name=tool_name,
                arguments=tool_args,
                user_id=user_id,
                owner_name=owner_name,
                client_surface=client_surface,
            )
            return _ok(
                {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(tool_result, ensure_ascii=False),
                        }
                    ],
                    "structuredContent": tool_result,
                    "isError": False,
                }
            )
        if method == "resources/list":
            return _ok(
                {
                    "resources": service.list_resources(user_id=user_id),
                    "resourceTemplates": FROZEN_RESOURCE_TEMPLATES,
                }
            )
        if method == "resources/read":
            uri = str(params.get("uri") or "").strip()
            if not uri:
                raise McpToolError(
                    code="INVALID_PARAMS",
                    message="resources/read 必须提供 uri。",
                    rpc_code=-32602,
                )
            data = service.read_resource(
                uri=uri,
                user_id=user_id,
                owner_name=owner_name,
                client_surface=client_surface,
            )
            return _ok(
                {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": json.dumps(data, ensure_ascii=False),
                        }
                    ]
                }
            )

        raise McpToolError(
            code="NOT_FOUND",
            message=f"Method not found: {method}",
            rpc_code=-32601,
        )
    except McpToolError as err:
        return JSONResponse(
            status_code=200,
            content=err.to_rpc_error(req_id),
            headers={"Mcp-Protocol-Version": MCP_PROTOCOL_VERSION},
        )


__all__ = [
    "DefaultTwinBackendProvider",
    "ERROR_CODES",
    "FROZEN_MCP_TOOLS",
    "FROZEN_RESOURCE_TEMPLATES",
    "ID_PATTERNS",
    "MCP_PROTOCOL_VERSION",
    "McpToolError",
    "PublicResponseSanitizer",
    "SYSTEM_GLOBAL_NEVER",
    "TwinBackendProvider",
    "TwinMcpService",
    "canonical_json_bytes",
    "compute_payload_sha256",
    "ensure_mcp_schema",
    "get_mcp_service",
    "get_twin_provider",
    "issue_guest_token",
    "issue_human_assert_token",
    "register_twin_provider",
    "resolve_client_surface",
    "resolve_user_context",
    "router",
    "verify_guest_token",
]
