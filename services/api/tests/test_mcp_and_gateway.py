"""Comprehensive tests for LokaChat Twin MCP Server v1.0 & Unified Channel Gateway v1.0."""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

import pytest
from fastapi.testclient import TestClient
from loka_api import create_app
from loka_api.extensions.channel_gateway import (
    build_signed_webhook_event,
    build_whatsapp_utility_template,
    sign_gateway_payload,
)
from loka_api.extensions.mcp_server import (
    ID_PATTERNS,
    SYSTEM_GLOBAL_NEVER,
    PublicResponseSanitizer,
    TwinBackendProvider,
    register_twin_provider,
)


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOKA_SQLITE_PATH", ":memory:")
    monkeypatch.setenv("LOKA_ENV", "development")
    monkeypatch.setenv("LOKA_MCP_ASSERT_SECRET", "test-assert-secret-key-2026")
    monkeypatch.setenv("LOKA_GUEST_TOKEN_SECRET", "test-guest-secret-key-2026")
    monkeypatch.setenv("LOKA_GATEWAY_SECRET", "test-gateway-secret-key-2026")
    monkeypatch.delenv("RESEND_API_KEY", raising=False)
    monkeypatch.delenv("SMTP_HOST", raising=False)


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


def _rpc(
    client: TestClient,
    method: str,
    params: dict[str, Any] | None = None,
    *,
    user_id: str = "loka_usr_alice01",
    surface: str = "web_single_canvas",
    req_id: int = 1,
) -> dict[str, Any]:
    resp = client.post(
        "/mcp/v1",
        json={"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}},
        headers={"X-Loka-User-Id": user_id, "X-Client-Surface": surface},
    )
    assert resp.status_code == 200
    assert resp.headers.get("Mcp-Protocol-Version") == "2025-03-26"
    body: dict[str, Any] = resp.json()
    return body


def _call_tool(
    client: TestClient,
    name: str,
    arguments: dict[str, Any],
    *,
    user_id: str = "loka_usr_alice01",
    surface: str = "web_single_canvas",
) -> dict[str, Any]:
    body = _rpc(
        client,
        "tools/call",
        {"name": name, "arguments": arguments},
        user_id=user_id,
        surface=surface,
    )
    assert "result" in body, f"Expected result, got: {body}"
    structured: dict[str, Any] = body["result"]["structuredContent"]
    assert not PublicResponseSanitizer.contains_forbidden_key(structured)
    return structured


def _mint_assert_token(
    client: TestClient,
    *,
    act: str,
    res: str,
    payload: dict[str, Any],
    user_id: str = "loka_usr_alice01",
    endpoint: str = "/api/v1/mcp/assert-token",
) -> str:
    resp = client.post(
        endpoint,
        json={
            "act": act,
            "res": res,
            "payload": payload,
            "surface": "web_single_canvas",
            "sub": user_id,
        },
        headers={"X-Loka-User-Id": user_id},
    )
    assert resp.status_code == 200, resp.text
    token: str = resp.json()["human_assert_token"]
    assert len(token) >= 40
    return token


# ---------------------------------------------------------------------------
# 1. MCP JSON-RPC Protocol, Schema Discovery & Resources
# ---------------------------------------------------------------------------


def test_mcp_initialize_ping_tools_list_and_schema(client: TestClient) -> None:
    init = _rpc(client, "initialize")
    assert init["result"]["protocolVersion"] == "2025-03-26"
    assert init["result"]["serverInfo"]["name"] == "lokachat-twin-mcp"

    ping = _rpc(client, "ping")
    assert ping["result"] == {}

    listed = _rpc(client, "tools/list")
    tool_names = [t["name"] for t in listed["result"]["tools"]]
    assert tool_names == [
        "twin_delegate_mission",
        "twin_get_task",
        "twin_get_moments",
        "twin_decide_match",
        "twin_refine_intent",
        "twin_create_reception",
        "twin_ask_guest_reception",
        "twin_confirm_fulfillment",
        "twin_get_memory",
        "twin_update_memory",
    ]

    schema_resp = client.get("/mcp/v1/schema")
    assert schema_resp.status_code == 200
    schema = schema_resp.json()
    assert schema["protocol_version"] == "2025-03-26"
    assert len(schema["tools"]) == 10
    assert len(schema["resources"]) == 6
    assert schema["decision_enum"] == ["want", "pass", "pivot"]
    assert "HUMAN_ASSERT_REQUIRED" in schema["error_codes"]
    assert "BOUNDARY_NEVER" in schema["error_codes"]


# ---------------------------------------------------------------------------
# 2. Full 10-Tool E2E Lifecycle + 4-Round Lounge + Resources + Bet Ledger
# ---------------------------------------------------------------------------


def test_full_ten_tool_lifecycle_and_resources(client: TestClient) -> None:
    uid = "loka_usr_founder99"

    # 1. twin_delegate_mission (0-1A zero stake allowed)
    idem1 = str(uuid.uuid4())
    delegated = _call_tool(
        client,
        "twin_delegate_mission",
        {
            "intent": "寻找做 AI Agent 基础设施、能聊企业级评测与合作的创始人",
            "boundaries_tighten": {
                "add_ask": ["披露 Q4 详细营收前先问我"],
                "add_never": ["绝不承诺排他合作"],
            },
            "idempotency_key": idem1,
        },
        user_id=uid,
    )
    mission_id = delegated["mission_id"]
    task_id = delegated["task_id"]
    assert re.fullmatch(ID_PATTERNS["mission_id"], mission_id)
    assert re.fullmatch(ID_PATTERNS["task_id"], task_id)
    assert delegated["status"] == "completed"
    assert delegated["version"] == 1
    assert set(delegated["intent_card"].keys()) == {
        "who",
        "boundary",
        "action_label",
        "quick_pivots",
    }
    assert len(delegated["intent_card"]["quick_pivots"]) == 3

    # Idempotency replay returns identical response; different payload triggers 409
    replayed = _call_tool(
        client,
        "twin_delegate_mission",
        {
            "intent": "寻找做 AI Agent 基础设施、能聊企业级评测与合作的创始人",
            "boundaries_tighten": {
                "add_ask": ["披露 Q4 详细营收前先问我"],
                "add_never": ["绝不承诺排他合作"],
            },
            "idempotency_key": idem1,
        },
        user_id=uid,
    )
    assert replayed["mission_id"] == mission_id

    conflict = _rpc(
        client,
        "tools/call",
        {
            "name": "twin_delegate_mission",
            "arguments": {"intent": "完全不同的另一条找人意图描述", "idempotency_key": idem1},
        },
        user_id=uid,
    )
    assert conflict["error"]["data"]["code"] == "IDEMPOTENCY_CONFLICT"
    assert conflict["error"]["data"]["http_status"] == 409

    # 2. twin_get_task
    task = _call_tool(client, "twin_get_task", {"task_id": task_id}, user_id=uid)
    assert task["mission_id"] == mission_id
    assert task["status"] == "completed"
    assert len(task["stage_label"]) <= 15
    assert task["result_uri"] == f"lokachat://twin/missions/{mission_id}"

    # 3. twin_get_moments (includes 4-round virtual lounge chat, zero internal scores)
    moments_res = _call_tool(
        client,
        "twin_get_moments",
        {"mission_id": mission_id, "limit": 3},
        user_id=uid,
    )
    assert len(moments_res["moments"]) == 1
    mom = moments_res["moments"][0]
    moment_id = mom["moment_id"]
    assert re.fullmatch(ID_PATTERNS["moment_id"], moment_id)
    assert mom["opaque_peer_id"].startswith("peer_")
    assert set(mom["peer_public_card"].keys()) == {
        "name",
        "role",
        "company",
        "location",
        "avatar_url",
        "handle",
    }
    assert "email" not in mom["peer_public_card"]
    assert 2 <= len(mom["pre_meeting_blockers"]) <= 3
    assert 2 <= len(mom["proposed_slots"]) <= 3
    rounds = mom["lounge_chat"]["rounds"]
    assert len(rounds) == 4
    assert [r["round"] for r in rounds] == [1, 2, 3, 4]
    assert [r["speaker"] for r in rounds] == ["my_twin", "peer_twin", "my_twin", "peer_twin"]
    assert [r["tag"] for r in rounds] == ["业务对齐", "预算试探", "卡点排雷", "边界共识"]
    assert any(r.get("boundary_triggered") for r in rounds)

    # Read MCP Resources (profile, memory, mission, moment, lounge)
    res_list = _rpc(client, "resources/list", user_id=uid)
    uris = [r["uri"] for r in res_list["result"]["resources"]]
    assert "lokachat://twin/profile" in uris
    assert f"lokachat://twin/missions/{mission_id}" in uris
    assert f"lokachat://twin/moments/{moment_id}" in uris
    assert f"lokachat://twin/moments/{moment_id}/lounge" in uris

    lounge_res = _rpc(
        client,
        "resources/read",
        {"uri": f"lokachat://twin/moments/{moment_id}/lounge"},
        user_id=uid,
    )
    lounge_data = json.loads(lounge_res["result"]["contents"][0]["text"])
    assert len(lounge_data["lounge_chat"]["rounds"]) == 4

    # 4. twin_decide_match with human_assert_token (want)
    decide_payload = {
        "moment_id": moment_id,
        "decision": "want",
        "selected_slots": mom["proposed_slots"][:2],
        "expected_version": mom["version"],
    }
    hat = _mint_assert_token(
        client, act="twin_decide_match", res=moment_id, payload=decide_payload, user_id=uid
    )
    decided = _call_tool(
        client,
        "twin_decide_match",
        {**decide_payload, "human_assert_token": hat, "idempotency_key": str(uuid.uuid4())},
        user_id=uid,
    )
    assert decided["state"] == "waiting_peer"
    assert decided["version"] == 2
    assert "next_step_url" in decided

    # 5. twin_create_reception (email/web_link + 3 clean business lines)
    rcp = _call_tool(
        client,
        "twin_create_reception",
        {
            "moment_id": moment_id,
            "delivery_mode": "email",
            "ttl_hours": 48,
            "idempotency_key": str(uuid.uuid4()),
            "expected_version": decided["version"],
        },
        user_id=uid,
    )
    reception_id = rcp["reception_id"]
    guest_token = rcp["guest_token"]
    assert re.fullmatch(ID_PATTERNS["reception_id"], reception_id)
    assert f"?guest={reception_id}&t=" in rcp["guest_url"]
    assert len(rcp["draft_3lines"]) == 3
    joined_draft = "\n".join(rcp["draft_3lines"])
    for banned in ("我是AI", "我是您的 AI", "回复退订", "STOP", "A2A"):
        assert banned not in joined_draft

    # 6. twin_ask_guest_reception (normal Q -> red-line circuit break -> 3rd turn -> 4th 429)
    q1 = _call_tool(
        client,
        "twin_ask_guest_reception",
        {
            "reception_id": reception_id,
            "guest_token": guest_token,
            "question": "这次合作主要聚焦哪些产品落地场景？",
        },
    )
    assert q1["circuit_broken"] is False
    assert q1["escalated_to_owner"] is False
    assert q1["remaining_turns"] == 2

    q2 = _call_tool(
        client,
        "twin_ask_guest_reception",
        {
            "reception_id": reception_id,
            "guest_token": guest_token,
            "question": "你们本轮最低估值和底价是多少？能给多少股权比例？",
        },
    )
    assert q2["circuit_broken"] is True
    assert q2["escalated_to_owner"] is True
    assert q2["remaining_turns"] == 1

    q3 = _call_tool(
        client,
        "twin_ask_guest_reception",
        {
            "reception_id": reception_id,
            "guest_token": guest_token,
            "question": "会面大概需要多长时间？",
        },
    )
    assert q3["remaining_turns"] == 0

    q4_err = _rpc(
        client,
        "tools/call",
        {
            "name": "twin_ask_guest_reception",
            "arguments": {
                "reception_id": reception_id,
                "guest_token": guest_token,
                "question": "第 4 个问题应该被硬限流",
            },
        },
    )
    assert q4_err["error"]["data"]["code"] == "QUOTA_EXCEEDED"
    assert q4_err["error"]["data"]["http_status"] == 429

    # 7. Guest responds "want" via zero-login REST -> mutual_consent + dual CC + commitment_id
    guest_view = client.get(
        f"/api/v1/guest/receptions/{reception_id}",
        headers={"Authorization": f"Bearer {guest_token}"},
    )
    assert guest_view.status_code == 200
    g_data = guest_view.json()
    assert g_data["mutual_consent"] is False
    assert "email" not in g_data["initiator_public_card"]

    guest_resp = client.post(
        f"/api/v1/guest/receptions/{reception_id}/respond",
        json={
            "decision": "want",
            "selected_slot": mom["proposed_slots"][0],
            "guest_email": "peer.founder@example.com",
            "idempotency_key": str(uuid.uuid4()),
            "expected_version": g_data["version"],
        },
        params={"t": guest_token},
    )
    assert guest_resp.status_code == 200, guest_resp.text
    gr = guest_resp.json()
    assert gr["state"] == "CC_INTRO_SENT"
    assert gr["mutual_consent"] is True
    assert gr["unblinded_contacts"]["peer"]["email"] == "peer.founder@example.com"
    assert "引荐确认" in gr["cc_intro"]["subject"]
    commitment_id = gr["commitment_id"]
    assert re.fullmatch(ID_PATTERNS["commitment_id"], commitment_id)

    # 8. twin_confirm_fulfillment (ios strips web_settlement_url; web keeps it)
    lock_payload = {
        "commitment_id": commitment_id,
        "stage": "lock_promise",
        "promise_text": "周四 18:00 前发出联合评测方案与测试集清单",
        "due_at": "2026-12-31T10:00:00Z",
        "expected_version": 1,
    }
    hat_lock = _mint_assert_token(
        client,
        act="twin_confirm_fulfillment",
        res=commitment_id,
        payload=lock_payload,
        user_id=uid,
    )
    locked_ios = _call_tool(
        client,
        "twin_confirm_fulfillment",
        {**lock_payload, "human_assert_token": hat_lock, "idempotency_key": str(uuid.uuid4())},
        user_id=uid,
        surface="ios",
    )
    assert locked_ios["state"] == "locked"
    assert "web_settlement_url" not in locked_ios

    # Reading commitment resource on tg_miniapp also strips web_settlement_url
    cmt_res_tg = _rpc(
        client,
        "resources/read",
        {"uri": f"lokachat://twin/commitments/{commitment_id}"},
        user_id=uid,
        surface="tg_miniapp",
    )
    cmt_tg_data = json.loads(cmt_res_tg["result"]["contents"][0]["text"])
    assert "web_settlement_url" not in cmt_tg_data

    confirm_payload = {
        "commitment_id": commitment_id,
        "stage": "confirm_24h",
        "fulfilled": True,
        "expected_version": 2,
    }
    hat_24h = _mint_assert_token(
        client,
        act="twin_confirm_fulfillment",
        res=commitment_id,
        payload=confirm_payload,
        user_id=uid,
    )
    confirmed_web = _call_tool(
        client,
        "twin_confirm_fulfillment",
        {**confirm_payload, "human_assert_token": hat_24h, "idempotency_key": str(uuid.uuid4())},
        user_id=uid,
        surface="web_single_canvas",
    )
    assert confirmed_web["state"] == "fulfilled"
    assert confirmed_web["fulfilled"] is True
    assert "web_settlement_url" in confirmed_web

    # 9. twin_get_memory: fulfilled peer promoted to reusable_contacts
    mem = _call_tool(client, "twin_get_memory", {"scope": "all"}, user_id=uid)
    assert len(mem["reusable_contacts"]) == 1
    assert mem["reusable_contacts"][0]["verified_commitment_id"] == commitment_id

    # 10. twin_update_memory: cannot delete global never; updating prefs works
    bad_mem = _rpc(
        client,
        "tools/call",
        {
            "name": "twin_update_memory",
            "arguments": {
                "boundaries": {"never": ["仅保留一条"]},
                "idempotency_key": str(uuid.uuid4()),
                "expected_version": mem["version"],
            },
        },
        user_id=uid,
    )
    assert bad_mem["error"]["data"]["code"] == "BOUNDARY_NEVER"

    updated_mem = _call_tool(
        client,
        "twin_update_memory",
        {
            "patch_preferences": {"preferred_meeting_minutes": 15},
            "boundaries": {"never": [*SYSTEM_GLOBAL_NEVER, "不接受周五晚间会议"]},
            "idempotency_key": str(uuid.uuid4()),
            "expected_version": mem["version"],
        },
        user_id=uid,
    )
    assert updated_mem["updated"] is True
    assert updated_mem["preferences"]["preferred_meeting_minutes"] == 15

    # Also test twin_refine_intent (refine + cancel)
    refined = _call_tool(
        client,
        "twin_refine_intent",
        {
            "mission_id": mission_id,
            "action": "refine",
            "delta_text": "只看做安全或分布式架构背景的 CTO",
            "idempotency_key": str(uuid.uuid4()),
            "expected_version": 1,
        },
        user_id=uid,
    )
    assert refined["version"] == 2
    assert refined["task_id"].startswith("tsk_")
    assert len(refined["moments"]) == 1

    cancelled = _call_tool(
        client,
        "twin_refine_intent",
        {
            "mission_id": mission_id,
            "action": "cancel",
            "idempotency_key": str(uuid.uuid4()),
            "expected_version": 2,
        },
        user_id=uid,
    )
    assert cancelled["status"] == "cancelled"


# ---------------------------------------------------------------------------
# 3. Security Guardrails: boundaries_tighten, stake, quota, human_assert_token
# ---------------------------------------------------------------------------


def test_boundaries_tighten_never_relax_and_invalid_stake_and_weekly_quota(
    client: TestClient,
) -> None:
    uid = "loka_usr_guard01"

    # Relaxing global never via boundaries_tighten -> 403 BOUNDARY_NEVER
    relax_err = _rpc(
        client,
        "tools/call",
        {
            "name": "twin_delegate_mission",
            "arguments": {
                "intent": "寻找开源大模型基础设施方向投资人",
                "boundaries_tighten": {"remove_never": ["代签合同或正式承诺"]},
                "idempotency_key": str(uuid.uuid4()),
            },
        },
        user_id=uid,
    )
    assert relax_err["error"]["data"]["code"] == "BOUNDARY_NEVER"
    assert relax_err["error"]["data"]["http_status"] == 403

    # Downgrading global never via add_ask -> 403 BOUNDARY_NEVER
    downgrade_err = _rpc(
        client,
        "tools/call",
        {
            "name": "twin_delegate_mission",
            "arguments": {
                "intent": "寻找开源大模型基础设施方向投资人",
                "boundaries_tighten": {"add_ask": ["代签合同或正式承诺"]},
                "idempotency_key": str(uuid.uuid4()),
            },
        },
        user_id=uid,
    )
    assert downgrade_err["error"]["data"]["code"] == "BOUNDARY_NEVER"

    # Illegal stakes (health / life / empty reputation) -> 422 INVALID_STAKE
    for bad_stake in (
        {"type": "health", "amount": 1},
        {"type": "life", "amount": 1},
        {"type": "empty_reputation", "amount": 100},
        {"type": "time", "amount": -5, "currency": "MIN"},
    ):
        err = _rpc(
            client,
            "tools/call",
            {
                "name": "twin_delegate_mission",
                "arguments": {
                    "intent": "寻找语音智能体合作方",
                    "stake": bad_stake,
                    "idempotency_key": str(uuid.uuid4()),
                },
            },
            user_id=uid,
        )
        assert err["error"]["data"]["code"] == "INVALID_STAKE"
        assert err["error"]["data"]["http_status"] == 422

    # Weekly hard quota <= 3
    for i in range(3):
        _call_tool(
            client,
            "twin_delegate_mission",
            {
                "intent": f"第 {i + 1} 次找企业级 AI 安全方向创始人",
                "stake": {"type": "time", "amount": 20, "currency": "MIN"},
                "idempotency_key": str(uuid.uuid4()),
            },
            user_id=uid,
        )
    quota_err = _rpc(
        client,
        "tools/call",
        {
            "name": "twin_delegate_mission",
            "arguments": {
                "intent": "第 4 次本周发起委托应该触发每周 3 人硬上限",
                "idempotency_key": str(uuid.uuid4()),
            },
        },
        user_id=uid,
    )
    assert quota_err["error"]["data"]["code"] == "QUOTA_EXCEEDED"
    assert quota_err["error"]["data"]["http_status"] == 429


def test_human_assert_token_tamper_missing_and_replay_blocked(client: TestClient) -> None:
    uid = "loka_usr_assert01"
    delegated = _call_tool(
        client,
        "twin_delegate_mission",
        {"intent": "找做机器人供应链与硬件量产的合作伙伴", "idempotency_key": str(uuid.uuid4())},
        user_id=uid,
    )
    mom = _call_tool(
        client, "twin_get_moments", {"mission_id": delegated["mission_id"]}, user_id=uid
    )["moments"][0]
    moment_id = mom["moment_id"]

    # Missing token -> 403 HUMAN_ASSERT_REQUIRED + confirm_url
    missing = _rpc(
        client,
        "tools/call",
        {
            "name": "twin_decide_match",
            "arguments": {
                "moment_id": moment_id,
                "decision": "want",
                "human_assert_token": "",
                "idempotency_key": str(uuid.uuid4()),
                "expected_version": 1,
            },
        },
        user_id=uid,
    )
    assert missing["error"]["data"]["code"] == "HUMAN_ASSERT_REQUIRED"
    assert "confirm_url" in missing["error"]["data"]

    # Mint valid token for decision="want", then tamper payload to decision="pass"
    want_payload = {"moment_id": moment_id, "decision": "want", "expected_version": 1}
    token = _mint_assert_token(
        client,
        act="twin_decide_match",
        res=moment_id,
        payload=want_payload,
        user_id=uid,
        endpoint="/api/v1/canvas/assert-token",
    )
    tampered = _rpc(
        client,
        "tools/call",
        {
            "name": "twin_decide_match",
            "arguments": {
                "moment_id": moment_id,
                "decision": "pass",
                "human_assert_token": token,
                "idempotency_key": str(uuid.uuid4()),
                "expected_version": 1,
            },
        },
        user_id=uid,
    )
    assert tampered["error"]["data"]["code"] == "HUMAN_ASSERT_REQUIRED"

    # Original untampered call succeeds once
    ok_res = _call_tool(
        client,
        "twin_decide_match",
        {**want_payload, "human_assert_token": token, "idempotency_key": str(uuid.uuid4())},
        user_id=uid,
    )
    assert ok_res["state"] == "waiting_peer"

    # Replaying the exact same token with a new idempotency_key is blocked
    replay = _rpc(
        client,
        "tools/call",
        {
            "name": "twin_decide_match",
            "arguments": {
                **want_payload,
                "human_assert_token": token,
                "idempotency_key": str(uuid.uuid4()),
            },
        },
        user_id=uid,
    )
    assert replay["error"]["data"]["code"] == "HUMAN_ASSERT_REQUIRED"


# ---------------------------------------------------------------------------
# 4. Channel Gateway Ingest, Webhooks, Bindings & Single-Canvas Facade
# ---------------------------------------------------------------------------


def test_channel_gateway_ingest_signature_binding_webhooks_and_wa_template(
    client: TestClient,
) -> None:
    # Register outbound webhook & test signed webhook builder
    wh_resp = client.post(
        "/internal/v1/gateway/webhooks",
        json={
            "adapter_id": "email_resend",
            "callback_url": "https://hooks.lokachat.ai/email",
            "subscribed_events": ["task.completed", "moment.ready", "guard.blocked"],
            "secret_ref": "vault://gw/email_resend",
        },
    )
    assert wh_resp.status_code == 201
    list_wh = client.get("/internal/v1/gateway/webhooks")
    assert list_wh.status_code == 200
    assert list_wh.json()["count"] == 1

    signed_ev = build_signed_webhook_event(
        event_type="moment.ready",
        payload={"moment_id": "mom_0123456789ab", "match_score": 99},
    )
    assert "X-Loka-Signature" in signed_ev["headers"]
    assert "match_score" not in signed_ev["body"]["data"]

    wa_tpl = build_whatsapp_utility_template(
        category_label="融资 · A轮直连",
        peer_label="林致远（某硬件基金合伙人）",
        moment_id="mom_0123456789ab",
    )
    assert wa_tpl["template_name"] == "loka_moment_ready_v1"
    assert wa_tpl["category"] == "UTILITY"

    # Gateway ingest with valid HMAC signature binds email <-> loka_user_id and routes to delegate
    envelope = {
        "envelope_id": "env_test000000001",
        "idempotency_key": str(uuid.uuid4()),
        "channel": "email",
        "external_user_ref": "mailto:ceo@acme.ai",
        "external_thread_ref": "msg_id:<thread1@mail.loka.network>",
        "loka_user_id": "loka_usr_cross01",
        "modality": "text",
        "payload": {"text": "帮我找专注语音交互和实时音频模型的 CTO"},
        "guard": {"no_train": True, "client_surface": "email"},
    }
    raw = json.dumps(envelope, ensure_ascii=False).encode("utf-8")
    _, sig = sign_gateway_payload(raw)
    resp = client.post(
        "/internal/v1/gateway/ingest",
        content=raw,
        headers={
            "Content-Type": "application/json",
            "X-Loka-Adapter-Id": "email_resend",
            "X-Loka-Signature": sig,
            "X-Loka-Event-Id": str(uuid.uuid4()),
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["accepted"] is True
    assert data["routed_tool"] == "twin_delegate_mission"
    assert data["loka_user_id"] == "loka_usr_cross01"
    assert data["outbound_reply"]["render_type"] == "moment_card"

    # Cross-channel binding persisted
    bindings = client.get(
        "/internal/v1/gateway/bindings", params={"loka_user_id": "loka_usr_cross01"}
    )
    assert bindings.status_code == 200
    assert bindings.json()["count"] == 1
    assert bindings.json()["bindings"][0]["external_user_ref"] == "mailto:ceo@acme.ai"

    # Invalid signature -> 401
    bad_sig_resp = client.post(
        "/internal/v1/gateway/ingest",
        content=raw,
        headers={
            "Content-Type": "application/json",
            "X-Loka-Adapter-Id": "email_resend",
            "X-Loka-Signature": f"t={int(time.time())},v1={'0' * 64}",
        },
    )
    assert bad_sig_resp.status_code == 401

    # Expired replay timestamp (>300s) -> 401
    old_ts = int(time.time()) - 600
    _, expired_sig = sign_gateway_payload(raw, timestamp=old_ts)
    exp_resp = client.post(
        "/internal/v1/gateway/ingest",
        content=raw,
        headers={
            "Content-Type": "application/json",
            "X-Loka-Adapter-Id": "email_resend",
            "X-Loka-Signature": expired_sig,
        },
    )
    assert exp_resp.status_code == 401


def test_single_canvas_facade_and_pluggable_provider_and_sanitizer(client: TestClient) -> None:
    # Verify PublicResponseSanitizer strips forbidden keys & jargon recursively
    dirty = {
        "name": "Alice",
        "match_score": 98,
        "rank_weight": 0.91,
        "brier_score": 0.12,
        "model_name": "gpt-5",
        "node_count": 1280,
        "token_cost": 0.04,
        "nested": [{"note": "A2A 筛过噪音 高契合 押注凭证"}],
    }
    clean = PublicResponseSanitizer.sanitize(dirty)
    assert not PublicResponseSanitizer.contains_forbidden_key(clean)
    assert "A2A" not in clean["nested"][0]["note"]
    assert "筛过噪音" not in clean["nested"][0]["note"]
    assert "高契合" not in clean["nested"][0]["note"]

    # Verify pluggable TwinBackendProvider hook works on a fresh app
    custom_app = create_app()
    dispatched: list[str] = []

    class CustomHookProvider:
        def search_candidates(self, **kwargs: Any) -> list[dict[str, Any]]:
            return [
                {
                    "candidate_key": "custom.vc|林致远",
                    "name": "林致远",
                    "role": "合伙人",
                    "company": "某硬件基金",
                    "location": "San Francisco",
                    "avatar_url": "",
                    "handle": "@linzhiyuan",
                    "vault_email": "lin@custom.vc",
                }
            ]

        def run_four_round_lounge(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "path_trace": "经王明二度引荐 · 公开投研与近期动态已核实",
                "commercial_overlap": "正投具身智能供应链，单笔 $3M–$5M",
                "pre_meeting_blockers": [
                    "重点看毛利底线：建议带上 Q4 良率实测表",
                    "节奏偏快：希望 30 天内进 DD，暂不联合领投",
                ],
                "proposed_slots": ["2026-12-31T07:00:00Z", "2027-01-01T09:00:00Z"],
                "lounge_chat": {
                    "rounds": [
                        {
                            "round": 1,
                            "speaker": "my_twin",
                            "speaker_name": "我的分身",
                            "tag": "业务对齐",
                            "text": "对齐具身智能供应链方向。",
                            "boundary_triggered": False,
                        },
                        {
                            "round": 2,
                            "speaker": "peer_twin",
                            "speaker_name": "林致远分身",
                            "tag": "预算试探",
                            "text": "确认单笔 $3M-$5M 票据窗口。",
                            "boundary_triggered": False,
                        },
                        {
                            "round": 3,
                            "speaker": "my_twin",
                            "speaker_name": "我的分身",
                            "tag": "卡点排雷",
                            "text": "估值与条款留给双方本人当面谈。",
                            "boundary_triggered": True,
                        },
                        {
                            "round": 4,
                            "speaker": "peer_twin",
                            "speaker_name": "林致远分身",
                            "tag": "边界共识",
                            "text": "认可边界，带上 Q4 良率实测表即可聊 20 分钟。",
                            "boundary_triggered": False,
                        },
                    ]
                },
            }

        def dispatch_email_outreach(self, **kwargs: Any) -> dict[str, Any]:
            dispatched.append(f"outreach:{kwargs['reception_id']}")
            return {"status": "sent_by_custom_provider"}

        def dispatch_dual_cc_intro(self, **kwargs: Any) -> dict[str, Any]:
            dispatched.append(f"cc:{kwargs['reception_id']}")
            return {
                "subject": f"Intro: {kwargs['owner_name']} <> {kwargs['candidate_name']}",
                "body": "双方已确认见面，请直接推进。",
                "to": kwargs["owner_email"],
                "cc": kwargs["candidate_email"],
                "status": "sent_by_custom_provider",
            }

    provider = CustomHookProvider()
    assert isinstance(provider, TwinBackendProvider)
    register_twin_provider(provider, app=custom_app)

    c = TestClient(custom_app)
    uid = "loka_usr_canvas01"
    hdr = {"X-Loka-User-Id": uid}

    d_resp = c.post(
        "/api/v1/canvas/delegate",
        json={"intent": "找投过美国具身智能硬件、能领投 $3M-$5M A轮的合伙人"},
        headers=hdr,
    )
    assert d_resp.status_code == 200
    d_json = d_resp.json()
    assert d_json["moments"][0]["peer_public_card"]["name"] == "林致远"

    m_get = c.get(f"/api/v1/canvas/missions/{d_json['mission_id']}", headers=hdr)
    assert m_get.status_code == 200
    assert len(m_get.json()["moments"][0]["lounge_chat"]["rounds"]) == 4

    mom_id = d_json["moments"][0]["moment_id"]
    hat = _mint_assert_token(
        c,
        act="twin_decide_match",
        res=mom_id,
        payload={"moment_id": mom_id, "decision": "want", "expected_version": 1},
        user_id=uid,
        endpoint="/api/v1/canvas/assert-token",
    )
    dec_resp = c.post(
        f"/api/v1/canvas/moments/{mom_id}/decide",
        json={"decision": "want", "human_assert_token": hat, "expected_version": 1},
        headers=hdr,
    )
    assert dec_resp.status_code == 200

    rcp_resp = c.post(
        f"/api/v1/canvas/moments/{mom_id}/reception",
        json={"delivery_mode": "email", "expected_version": 2},
        headers=hdr,
    )
    assert rcp_resp.status_code == 200
    rcp_id = rcp_resp.json()["reception_id"]
    g_tok = rcp_resp.json()["guest_token"]
    assert f"outreach:{rcp_id}" in dispatched

    # Guest responds want -> triggers custom dual-CC provider hook
    g_resp = c.post(
        f"/api/v1/guest/receptions/{rcp_id}/respond",
        json={"decision": "want", "idempotency_key": str(uuid.uuid4()), "expected_version": 1},
        headers={"Authorization": f"Bearer {g_tok}"},
    )
    assert g_resp.status_code == 200
    assert f"cc:{rcp_id}" in dispatched
    cmt_id = g_resp.json()["commitment_id"]

    # Confirm commitment via Canvas facade with X-Client-Surface: ios -> strips web_settlement_url
    cmt_payload = {
        "commitment_id": cmt_id,
        "stage": "lock_promise",
        "promise_text": "周四 18:00 前发出 TS 关键条款清单",
        "due_at": "2026-12-31T10:00:00Z",
        "expected_version": 1,
    }
    cmt_hat = _mint_assert_token(
        c,
        act="twin_confirm_fulfillment",
        res=cmt_id,
        payload=cmt_payload,
        user_id=uid,
        endpoint="/api/v1/canvas/assert-token",
    )
    cmt_resp = c.post(
        f"/api/v1/canvas/commitments/{cmt_id}/confirm",
        json={
            "stage": "lock_promise",
            "promise_text": "周四 18:00 前发出 TS 关键条款清单",
            "due_at": "2026-12-31T10:00:00Z",
            "human_assert_token": cmt_hat,
            "expected_version": 1,
        },
        headers={**hdr, "X-Client-Surface": "ios"},
    )
    assert cmt_resp.status_code == 200
    assert cmt_resp.json()["state"] == "locked"
    assert "web_settlement_url" not in cmt_resp.json()

    # Canvas memory GET & POST
    mem_get = c.get("/api/v1/canvas/memory", headers=hdr)
    assert mem_get.status_code == 200
    mem_post = c.post(
        "/api/v1/canvas/memory",
        json={
            "patch_preferences": {"timezone": "America/Los_Angeles"},
            "expected_version": mem_get.json()["version"],
        },
        headers=hdr,
    )
    assert mem_post.status_code == 200
    assert mem_post.json()["preferences"]["timezone"] == "America/Los_Angeles"
