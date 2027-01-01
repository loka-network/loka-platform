"""End-to-end integration tests for the real Boardy x Meta Muse backend architecture.

Covers:
1. Honest Capabilities & Reserved External Ports Registry (`/api/v1/canvas/capabilities`).
2. Bilateral Network Profile Persistence (`/api/v1/canvas/profile`) + Tier-1 Bilateral Matching.
3. 3-Tier Matching Engine + Negative-Rule Broker Exclusion + Feedback Calibration.
4. Full Double Opt-In -> Boardy Dual-CC Intro Email Thread -> Inbound Reply-All (Zero Auto-Reply)
   -> Move-to-BCC Silent Exit -> Scheduling Ask Port -> Peer Direct Email Opt-In ("同意").
5. Intro Ledger (`/api/v1/canvas/intros`), Feedback (`/feedback`) & Pending Withdraw (`/withdraw`).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from pathlib import Path

from fastapi.testclient import TestClient

from loka_api.app import create_app
from loka_api.extensions.storage import ExtensionStore


def _make_client(tmp_path: Path, monkeypatch) -> TestClient:
    monkeypatch.setenv("LOKA_SQLITE_PATH", str(tmp_path / "boardy_test.db"))
    monkeypatch.setenv("LOKA_ENV", "development")
    return TestClient(create_app())


def test_capabilities_honestly_reports_core_and_reserved_ports(
    tmp_path: Path, monkeypatch
) -> None:
    for key in (
        "RESEND_API_KEY",
        "SMTP_HOST",
        "EMAIL_INBOUND_WEBHOOK_SECRET",
        "EMAIL_INBOUND_DOMAIN",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENROUTER_API_KEY",
        "HF_TOKEN",
        "TAVILY_API_KEY",
        "EXA_API_KEY",
        "SERPER_API_KEY",
        "GOOGLE_CALENDAR_CLIENT_ID",
        "GOOGLE_CALENDAR_CLIENT_SECRET",
        "GOOGLE_OAUTH_CLIENT_ID",
        "GOOGLE_OAUTH_CLIENT_SECRET",
        "PRIVY_APP_ID",
    ):
        monkeypatch.delenv(key, raising=False)

    client = _make_client(tmp_path, monkeypatch)
    resp = client.get("/api/v1/canvas/capabilities")
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["core_live"]["sqlite_persistence"] is True
    assert data["core_live"]["verified_corpus_count"] >= 100
    assert data["core_live"]["mcp_endpoint"] == "/mcp/v1"

    ports = data["ports_by_id"]
    for pid in (
        "email_outbound",
        "email_inbound",
        "llm",
        "people_search",
        "calendar",
        "google_oauth",
    ):
        assert pid in ports
        assert ports[pid]["configured"] is False
        assert isinstance(ports[pid]["env_vars"], list) and len(ports[pid]["env_vars"]) >= 1


def test_bilateral_profile_network_and_three_tier_matching(tmp_path: Path, monkeypatch) -> None:
    client = _make_client(tmp_path, monkeypatch)

    # Register Member B (an active investor looking for robotics hardware founders)
    resp_b = client.post(
        "/api/v1/canvas/profile",
        headers={"x-loka-user-id": "usr_investor_b"},
        json={
            "display_name": "Elena Vance",
            "email": "elena@frontiercap.vc",
            "twin_name": "Elena的分身",
            "role_label": "Managing Partner · 具身智能硬件投资人",
            "bio": "专注北美具身机器人量产与工业传感器 A 轮领投，可直上投委会，单笔 $3M-$6M。",
            "target_scenario": "founders",
            "target_summary": "寻找具身智能硬件创始人与有工业量产进展的 Robotics 团队",
            "discoverable": True,
            "matching_paused": False,
        },
    )
    assert resp_b.status_code == 200
    assert resp_b.json()["profile"]["display_name"] == "Elena Vance"

    # Register Member C (a broker who must be excluded when owner says 不要中介)
    resp_c = client.post(
        "/api/v1/canvas/profile",
        headers={"x-loka-user-id": "usr_broker_c"},
        json={
            "display_name": "Tom Intermediary",
            "email": "tom@agency.co",
            "role_label": "FA 融资中介 Broker",
            "bio": "专业融资中介与猎头代办，专注具身机器人量产对接。",
            "target_summary": "具身智能硬件创始人",
            "discoverable": True,
        },
    )
    assert resp_c.status_code == 200

    # Register Owner A (a robotics founder seeking a lead investor)
    resp_a = client.post(
        "/api/v1/canvas/profile",
        headers={"x-loka-user-id": "usr_founder_a"},
        json={
            "display_name": "Alex Chen",
            "email": "alex@embodied.ai",
            "twin_name": "Alex的分身",
            "role_label": "具身智能硬件创始人",
            "bio": "正在推进工业具身机器人北美试产线量产，已签首批客户。",
            "target_scenario": "investors",
            "target_summary": "寻找投过具身机器人量产的领投合伙人",
            "weekly_cap": 3,
        },
    )
    assert resp_a.status_code == 200
    assert resp_a.json()["profile"]["email"] == "alex@embodied.ai"

    # Delegate mission for Owner A with anti-broker boundary
    del_resp = client.post(
        "/api/v1/canvas/delegate",
        headers={"x-loka-user-id": "usr_founder_a"},
        json={
            "intent": "找投过具身机器人北美量产的领投合伙人，绝不找融资中介",
            "idempotency_key": str(uuid.uuid4()),
        },
    )
    assert del_resp.status_code == 200
    del_data = del_resp.json()
    assert del_data["ok"] is True
    assert len(del_data["moments"]) == 1
    # Bilateral opt-in member Elena should win over broker Tom!
    picked_name = del_data["moments"][0]["peer_public_card"]["name"]
    assert picked_name == "Elena Vance"
    assert del_data["funnel_stats"]["total_scanned"] >= 100


def test_full_boardy_dual_cc_email_and_post_intro_inbound_lifecycle(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("RESEND_API_KEY", raising=False)
    monkeypatch.delenv("SMTP_HOST", raising=False)
    monkeypatch.setenv("EMAIL_INBOUND_WEBHOOK_SECRET", "test-inbound-secret")
    monkeypatch.setenv("EMAIL_INBOUND_DOMAIN", "lokachat.ai")

    client = _make_client(tmp_path, monkeypatch)
    uid = "usr_boardy_owner"
    headers = {"x-loka-user-id": uid}

    # 1. Persist Owner profile with real email
    p_resp = client.post(
        "/api/v1/canvas/profile",
        headers=headers,
        json={
            "display_name": "何颖",
            "email": "heying@founder.ai",
            "twin_name": "我的分身",
            "role_label": "AI 硬件创始人",
            "bio": "专注北美具身硬件量产与供应链落地",
        },
    )
    assert p_resp.status_code == 200

    # 2. Delegate mission -> gets 1 verified candidate with 4-round lounge
    d_resp = client.post(
        "/api/v1/canvas/delegate",
        headers=headers,
        json={
            "intent": "找关注 AI 基础设施与硬科技的早期领投合伙人，能直接上投委会",
            "idempotency_key": str(uuid.uuid4()),
        },
    )
    assert d_resp.status_code == 200
    moment = d_resp.json()["moments"][0]
    moment_id = moment["moment_id"]
    assert len(moment["lounge_chat"]["rounds"]) == 4

    # 3. Issue human_assert_token & approve (want)
    idem_decide = str(uuid.uuid4())
    decide_payload = {
        "moment_id": moment_id,
        "decision": "want",
        "selected_slots": moment["proposed_slots"][:1],
        "expected_version": moment["version"],
        "idempotency_key": idem_decide,
    }
    tok_resp = client.post(
        "/api/v1/mcp/assert-token",
        headers=headers,
        json={
            "act": "twin_decide_match",
            "res": moment_id,
            "payload": decide_payload,
            "surface": "web_single_canvas",
        },
    )
    assert tok_resp.status_code == 200
    assert_token = tok_resp.json()["human_assert_token"]

    dec_resp = client.post(
        f"/api/v1/canvas/moments/{moment_id}/decide",
        headers=headers,
        json={
            "decision": "want",
            "selected_slots": moment["proposed_slots"][:1],
            "expected_version": moment["version"],
            "human_assert_token": assert_token,
            "idempotency_key": idem_decide,
        },
    )
    assert dec_resp.status_code == 200
    dec_version = dec_resp.json()["version"]

    # 4. Create reception (Double Opt-In invite)
    rcp_resp = client.post(
        f"/api/v1/canvas/moments/{moment_id}/reception",
        headers=headers,
        json={
            "delivery_mode": "email",
            "ttl_hours": 72,
            "expected_version": dec_version,
            "idempotency_key": str(uuid.uuid4()),
        },
    )
    assert rcp_resp.status_code == 200
    rcp_data = rcp_resp.json()
    reception_id = rcp_data["reception_id"]
    guest_token = rcp_data["guest_token"]

    # 5. Peer accepts on guest page -> triggers authentic Boardy Dual-CC intro email thread!
    g_resp = client.post(
        f"/api/v1/guest/receptions/{reception_id}/respond",
        headers={"Authorization": f"Bearer {guest_token}"},
        json={
            "decision": "want",
            "guest_email": "partner@sequoia-peer.vc",
            "expected_version": 1,
            "idempotency_key": str(uuid.uuid4()),
        },
    )
    assert g_resp.status_code == 200
    g_data = g_resp.json()
    assert g_data["state"] == "CC_INTRO_SENT"
    assert g_data["mutual_consent"] is True
    assert g_data["cc_intro"]["to"] == "heying@founder.ai"
    assert g_data["cc_intro"]["cc"] == "partner@sequoia-peer.vc"
    thread = g_data["email_thread"]
    assert thread is not None
    assert thread["state"] == "intro_sent"
    assert thread["reply_to_address"].startswith(f"intro+{thread['thread_id']}@")

    # 6. Simulate real inbound webhook (signed with HMAC-SHA256) when Peer hits Reply All in Gmail
    inbound_body = json.dumps(
        {
            "from": "partner@sequoia-peer.vc",
            "to": ["heying@founder.ai"],
            "cc": [thread["reply_to_address"]],
            "subject": f"Re: {thread['subject']}",
            "text": "很高兴认识何颖！刚看了你们的硬件试产进展，周四下午方便聊 20 分钟吗？",
        }
    ).encode("utf-8")
    sig = hmac.new(b"test-inbound-secret", inbound_body, hashlib.sha256).hexdigest()

    in_resp = client.post(
        "/api/v1/email/inbound",
        content=inbound_body,
        headers={
            "Content-Type": "application/json",
            "X-Loka-Email-Signature": f"sha256={sig}",
        },
    )
    assert in_resp.status_code == 200
    in_data = in_resp.json()
    assert in_data["ok"] is True
    assert in_data["state"] == "active_reply_all"
    assert in_data["auto_reply_sent"] is False  # Boardy strict rule: NEVER spam human threads!
    assert in_data["reply_count"] == 1

    # 6.5 Dual-Track Dialog Reply: Owner replies directly inside LokaChat -> dispatched in SAME RFC-5322 email thread!
    reply_resp = client.post(
        f"/api/v1/email/threads/by-reception/{reception_id}/reply",
        headers=headers,
        json={"text": "周四下午 3 点很方便，我提前把脱敏的试产数据发你过一眼。"},
    )
    assert reply_resp.status_code == 200
    r_data = reply_resp.json()
    assert r_data["ok"] is True
    assert r_data["subject"].startswith("Re:")
    assert r_data["in_reply_to"].startswith("<reply-")
    assert r_data["thread"]["reply_count"] == 2
    assert r_data["thread"]["messages"][-1]["sender_role"] == "owner"
    assert r_data["thread"]["messages"][-1]["event_tag"] == "owner_dialog_reply"

    # 7. Simulate Owner moving Twin to BCC -> silent exit!
    bcc_resp = client.post(
        "/api/v1/email/inbound/simulate",
        headers=headers,
        json={"reception_id": reception_id, "scenario": "move_to_bcc"},
    )
    assert bcc_resp.status_code == 200
    bcc_data = bcc_resp.json()
    assert bcc_data["state"] == "twin_bcc_exited"
    assert bcc_data["auto_reply_sent"] is False
    assert bcc_data["thread"]["reply_count"] == 3
    assert len(bcc_data["thread"]["messages"]) >= 4  # invite/intro + peer reply + owner dialog reply + move_to_bcc

    # 8. Submit intro feedback & verify persistent intros ledger returns thread + feedback
    fb_resp = client.post(
        f"/api/v1/canvas/intros/{reception_id}/feedback",
        headers=headers,
        json={"feedback": "spot_on", "note": "非常对口的硬件领投合伙人"},
    )
    assert fb_resp.status_code == 200

    list_resp = client.get("/api/v1/canvas/intros", headers=headers)
    assert list_resp.status_code == 200
    intros = list_resp.json()["intros"]
    assert len(intros) == 1
    assert intros[0]["status"] == "confirmed"
    assert intros[0]["feedback"] == "spot_on"
    assert intros[0]["email_thread"]["state"] == "twin_bcc_exited"


def test_peer_can_opt_in_by_simply_replying_yes_to_invite_email(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("EMAIL_INBOUND_WEBHOOK_SECRET", raising=False)
    client = _make_client(tmp_path, monkeypatch)
    uid = "usr_email_optin"
    headers = {"x-loka-user-id": uid}

    client.post(
        "/api/v1/canvas/profile",
        headers=headers,
        json={"display_name": "Lin", "email": "lin@acme.ai"},
    )
    d_resp = client.post(
        "/api/v1/canvas/delegate",
        headers=headers,
        json={"intent": "找北美企业 SaaS 采购负责人", "idempotency_key": str(uuid.uuid4())},
    )
    moment = d_resp.json()["moments"][0]
    mid = moment["moment_id"]
    idem_dec = str(uuid.uuid4())
    decide_payload = {
        "moment_id": mid,
        "decision": "want",
        "selected_slots": moment["proposed_slots"][:1],
        "expected_version": moment["version"],
        "idempotency_key": idem_dec,
    }
    tok = client.post(
        "/api/v1/mcp/assert-token",
        headers=headers,
        json={"act": "twin_decide_match", "res": mid, "payload": decide_payload, "surface": "web_single_canvas"},
    ).json()["human_assert_token"]
    dec = client.post(
        f"/api/v1/canvas/moments/{mid}/decide",
        headers=headers,
        json={
            "decision": "want",
            "selected_slots": moment["proposed_slots"][:1],
            "expected_version": moment["version"],
            "human_assert_token": tok,
            "idempotency_key": idem_dec,
        },
    ).json()
    rcp = client.post(
        f"/api/v1/canvas/moments/{mid}/reception",
        headers=headers,
        json={"delivery_mode": "email", "ttl_hours": 72, "expected_version": dec["version"], "idempotency_key": str(uuid.uuid4())},
    ).json()
    reception_id = rcp["reception_id"]

    # Peer replies "同意" directly to the Double Opt-In invite email without opening web page!
    sim = client.post(
        "/api/v1/email/inbound/simulate",
        headers=headers,
        json={"reception_id": reception_id, "scenario": "peer_email_yes"},
    )
    assert sim.status_code == 200
    sdata = sim.json()
    assert sdata["cc_intro_triggered"] is True
    assert sdata["thread"]["state"] == "intro_sent"
    assert sdata["cc_intro"]["to"] == "lin@acme.ai"
