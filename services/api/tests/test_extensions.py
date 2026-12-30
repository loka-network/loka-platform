"""Automated tests for Loka Platform API extensions (people, nostr, calls, CORS)."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from loka_api import create_app


@pytest.fixture(autouse=True)
def isolated_test_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every unit test isolated in :memory: SQLite with no ambient provider keys."""
    monkeypatch.setenv("LOKA_SQLITE_PATH", ":memory:")
    monkeypatch.setenv("LOKA_ENV", "development")
    for var in (
        "LOKA_DB_PATH",
        "LOKA_APP_BASE_URL",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENROUTER_API_KEY",
        "DEEPSEEK_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "HF_TOKEN",
        "TAVILY_API_KEY",
        "SERPER_API_KEY",
        "BRAVE_API_KEY",
        "GITHUB_TOKEN",
        "ELEVENLABS_API_KEY",
        "RESEND_API_KEY",
        "SMTP_HOST",
        "SMTP_USER",
        "SMTP_PASS",
        "LOKA_SMTP_HOST",
        "LOKA_SMTP_USER",
        "LOKA_SMTP_PASS",
        "PRIVY_APP_ID",
        "PRIVY_CLIENT_ID",
        "PRIVY_APP_SECRET",
        "TWILIO_ACCOUNT_SID",
        "TWILIO_AUTH_TOKEN",
        "TWILIO_FROM_NUMBER",
        "TWILIO_MESSAGING_SERVICE_SID",
        "VONAGE_API_KEY",
        "VONAGE_API_SECRET",
        "VONAGE_FROM",
        "SMS_WEBHOOK_URL",
        "SMS_WEBHOOK_TOKEN",
        "LOKA_STRICT_SMS",
        "LOKA_ALLOW_DEV_OTP",
    ):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


def _make_nip01_event(
    *,
    pubkey: str,
    created_at: int,
    kind: int,
    tags: list[list[str]],
    content: str,
    sig: str = "deadbeef" * 16,
    meta: dict[str, Any] | None = None,
    tamper_id: bool = False,
) -> dict[str, Any]:
    serialized = json.dumps(
        [0, pubkey, created_at, kind, tags, content],
        separators=(",", ":"),
        ensure_ascii=False,
    )
    event_id = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    if tamper_id:
        event_id = "0" * 64
    payload: dict[str, Any] = {
        "id": event_id,
        "pubkey": pubkey,
        "created_at": created_at,
        "kind": kind,
        "tags": tags,
        "content": content,
        "sig": sig,
    }
    if meta is not None:
        payload["meta"] = meta
    return payload


# ---------------------------------------------------------------------------
# 1. Core contract regression + CORS
# ---------------------------------------------------------------------------


def test_core_health_and_compile_intact(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["ontology_version"] == "demo-v1"

    compiled = client.post(
        "/compile",
        json={"query_id": "ext-q1", "task_type": "counterfactual", "targets": ["GDP"]},
    )
    assert compiled.status_code == 200
    assert compiled.json()["query_id"] == "ext-q1"


def test_cors_allows_local_frontend_origins(client: TestClient) -> None:
    resp = client.options(
        "/api/v1/people",
        headers={
            "Origin": "http://127.0.0.1:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type, Authorization",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") in {"*", "http://127.0.0.1:5173"}


# ---------------------------------------------------------------------------
# 2. People corpus & explainable evidence scoring engine
# ---------------------------------------------------------------------------


def test_people_list_loads_real_corpus_and_filters(client: TestClient) -> None:
    resp = client.get("/api/v1/people", params={"limit": 10})
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_corpus"] >= 29
    assert data["count"] == 10
    assert len(data["people"]) == 10

    first = data["people"][0]
    for field in ("key", "name", "role", "org", "avatar_url", "bio", "tags"):
        assert field in first
    if first["avatar_url"]:
        assert first["avatar_url"].startswith("/portraits/")
        assert first["avatar_url"].endswith(".jpg")

    filtered = client.get("/api/v1/people", params={"q": "Anchorhead", "limit": 5})
    assert filtered.status_code == 200
    f_data = filtered.json()
    assert f_data["count"] >= 1
    assert any(p["org"] == "Anchorhead" for p in f_data["people"])


def test_people_fallback_29_when_corpus_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from loka_api.extensions import people as people_mod

    monkeypatch.setenv("LOKA_CORPUS_DIR", str(tmp_path / "does-not-exist"))
    monkeypatch.setattr(people_mod, "BUNDLED_PEOPLE_INDEX", tmp_path / "no-bundled.json")
    monkeypatch.setattr(people_mod, "DEFAULT_CORPUS_DIR", tmp_path / "no-default-dir")
    c = TestClient(create_app())
    resp = c.get("/api/v1/people", params={"limit": 50})
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_corpus"] == 29
    assert data["count"] == 29
    assert all(p["avatar_url"].startswith("/portraits/") for p in data["people"])


def test_people_search_multidimensional_scoring_and_sorting(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/people/search",
        json={
            "query": "AI agents security observability infrastructure",
            "pair_keys": ["anchorhead.ai|Perbhat Kumar"],
            "limit": 8,
            "offset": 0,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["query"] == "AI agents security observability infrastructure"
    assert body["total_corpus"] >= 29
    candidates = body["candidates"]
    assert len(candidates) == 8

    # Verify strict descending match_pct ordering and complete explainable fields
    scores = [c["match_pct"] for c in candidates]
    assert scores == sorted(scores, reverse=True)

    for cand in candidates:
        assert cand["key"] != "anchorhead.ai|Perbhat Kumar"
        assert 0 <= cand["match_pct"] <= 100
        assert cand["total_checks"] == 10
        assert 0 <= cand["passed_checks"] <= 10
        dims = cand["dimensions"]
        assert set(dims.keys()) == {
            "fit",
            "role_proof",
            "work_proof",
            "source_breadth",
            "contactability",
        }
        assert all(0 <= v <= 100 for v in dims.values())
        assert isinstance(cand["reasons"], list) and len(cand["reasons"]) >= 1

    # Verify Chinese bilingual query expansion works cleanly
    zh_resp = client.post(
        "/api/v1/people/search",
        json={"query": "语音 智能体 创始人", "limit": 5},
    )
    assert zh_resp.status_code == 200
    assert len(zh_resp.json()["candidates"]) == 5


# ---------------------------------------------------------------------------
# 3. Nostr NIP-01 encrypted event verification, dedupe, query & clear
# ---------------------------------------------------------------------------


def test_nostr_events_nip01_sha256_verification_and_lifecycle(client: TestClient) -> None:
    pubkey_a = "a" * 64
    pubkey_b = "b" * 64
    ciphertext_1 = "nip44:v2:opaque-base64-payload-never-decrypted-1"
    ciphertext_2 = "nip44:v2:opaque-base64-payload-never-decrypted-2"

    ev_valid = _make_nip01_event(
        pubkey=pubkey_a,
        created_at=1766650000,
        kind=4,
        tags=[["room", "room-alpha"], ["p", pubkey_b]],
        content=ciphertext_1,
        meta={"room_id": "room-alpha"},
    )
    ev_newer = _make_nip01_event(
        pubkey=pubkey_b,
        created_at=1766650100,
        kind=1059,
        tags=[["d", "room-alpha"]],
        content=ciphertext_2,
    )
    ev_tampered = _make_nip01_event(
        pubkey=pubkey_a,
        created_at=1766650050,
        kind=4,
        tags=[["room", "room-beta"]],
        content="nip44:v2:tampered-id",
        tamper_id=True,
    )

    # 1. Valid event verified as True
    r1 = client.post("/api/v1/nostr/events", json=ev_valid)
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["ok"] is True
    assert b1["event_id"] == ev_valid["id"]
    assert b1["id_verified"] is True
    assert b1["total_stored"] == 1
    assert b1["stored_at"]

    # 2. Deduplication on repeat submission
    r1_dup = client.post("/api/v1/nostr/events", json=ev_valid)
    assert r1_dup.status_code == 200
    assert r1_dup.json()["total_stored"] == 1

    # 3. Newer event & tampered event
    r2 = client.post("/api/v1/nostr/events", json=ev_newer)
    assert r2.status_code == 200
    assert r2.json()["id_verified"] is True
    assert r2.json()["total_stored"] == 2

    r3 = client.post("/api/v1/nostr/events", json=ev_tampered)
    assert r3.status_code == 200
    assert r3.json()["id_verified"] is False
    assert r3.json()["total_stored"] == 3

    # 4. Query by room_id in reverse chronological order, ciphertext untouched
    q_room = client.get("/api/v1/nostr/events", params={"room_id": "room-alpha"})
    assert q_room.status_code == 200
    room_body = q_room.json()
    assert room_body["count"] == 2
    assert [e["id"] for e in room_body["events"]] == [ev_newer["id"], ev_valid["id"]]
    assert room_body["events"][1]["content"] == ciphertext_1

    # 5. Query by pubkey & kind
    q_pk = client.get("/api/v1/nostr/events", params={"pubkey": pubkey_a, "kind": 4})
    assert q_pk.status_code == 200
    assert q_pk.json()["count"] == 2

    # 6. Clear all stored events
    cleared = client.delete("/api/v1/nostr/events")
    assert cleared.status_code == 200
    assert cleared.json()["ok"] is True
    assert cleared.json()["deleted"] == 3

    after = client.get("/api/v1/nostr/events")
    assert after.status_code == 200
    assert after.json() == {"count": 0, "events": []}


def test_nostr_optional_sqlite_persistence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "loka_ext.sqlite3"
    monkeypatch.setenv("LOKA_SQLITE_PATH", str(db_file))

    ev = _make_nip01_event(
        pubkey="c" * 64,
        created_at=1766650200,
        kind=4,
        tags=[["room", "room-persist"]],
        content="nip44:v2:persisted-ciphertext",
    )
    c1 = TestClient(create_app())
    resp = c1.post("/api/v1/nostr/events", json=ev)
    assert resp.status_code == 200
    assert resp.json()["id_verified"] is True

    # Fresh app instance pointing to same SQLite file recovers the event
    c2 = TestClient(create_app())
    listed = c2.get("/api/v1/nostr/events", params={"room_id": "room-persist"})
    assert listed.status_code == 200
    assert listed.json()["count"] == 1
    assert listed.json()["events"][0]["content"] == "nip44:v2:persisted-ciphertext"


# ---------------------------------------------------------------------------
# 4. Real-time incoming call signaling ("有人拉我") + SSE broadcast
# ---------------------------------------------------------------------------


def test_calls_invite_pending_accept_decline_cancel_end_flow(client: TestClient) -> None:
    # 1. Invite -> appears in pending
    inv1 = client.post(
        "/api/v1/calls/invite",
        json={
            "caller_key": "anchorhead.ai|Perbhat Kumar",
            "caller_name": "Perbhat Kumar",
            "caller_role": "Founder/CEO",
            "caller_org": "Anchorhead",
            "avatar_url": "/portraits/b6f7f0ca3eac76ce.jpg",
            "callee_id": "me",
            "idea_id": "idea-42",
            "topic": "Agent eval benchmark sync",
            "ttl_seconds": 45,
        },
    )
    assert inv1.status_code == 200
    b1 = inv1.json()
    assert b1["ok"] is True
    assert b1["status"] == "ringing"
    call_id_1 = b1["call_id"]

    pending = client.get("/api/v1/calls/pending", params={"user_id": "me"})
    assert pending.status_code == 200
    assert pending.json()["count"] == 1
    assert pending.json()["calls"][0]["call_id"] == call_id_1

    # 2. Accept -> leaves pending -> then end
    acc = client.post(f"/api/v1/calls/{call_id_1}/accept")
    assert acc.status_code == 200
    assert acc.json()["status"] == "accepted"

    pending_after = client.get("/api/v1/calls/pending", params={"user_id": "me"})
    assert pending_after.status_code == 200
    assert pending_after.json()["count"] == 0

    ended = client.post(f"/api/v1/calls/{call_id_1}/end")
    assert ended.status_code == 200
    assert ended.json()["status"] == "ended"

    # Terminal call cannot transition again
    again = client.post(f"/api/v1/calls/{call_id_1}/accept")
    assert again.status_code == 409

    # 3. Decline flow
    inv2 = client.post(
        "/api/v1/calls/invite",
        json={
            "caller_key": "mastra.ai|Abhi Aiyer",
            "caller_name": "Abhi Aiyer",
            "caller_role": "Founder/CTO",
            "caller_org": "Mastra",
            "callee_id": "me",
            "topic": "TypeScript agent runtime deep-dive",
        },
    )
    call_id_2 = inv2.json()["call_id"]
    dec = client.post(f"/api/v1/calls/{call_id_2}/decline")
    assert dec.status_code == 200
    assert dec.json()["status"] == "declined"

    # 4. Cancel flow + 404 on unknown call
    inv3 = client.post(
        "/api/v1/calls/invite",
        json={
            "caller_key": "formal.ai|Mokhtar Bacha",
            "caller_name": "Mokhtar Bacha",
            "callee_id": "me",
            "topic": "MCP gateway least-privilege design",
        },
    )
    call_id_3 = inv3.json()["call_id"]
    can = client.post(f"/api/v1/calls/{call_id_3}/cancel")
    assert can.status_code == 200
    assert can.json()["status"] == "cancelled"

    missing = client.post("/api/v1/calls/call_missing/accept")
    assert missing.status_code == 404


def test_calls_sse_realtime_broadcast() -> None:
    """Verify SSE stream emits ``connected`` and pushes ``call.incoming`` / ``call.accepted``."""
    import httpx

    app = create_app()

    async def _run_sse_scenario() -> list[tuple[str, dict[str, Any]]]:
        received: list[tuple[str, dict[str, Any]]] = []
        connected_evt = asyncio.Event()
        done_evt = asyncio.Event()
        headers_seen: dict[str, str] = {}
        disconnect_gate = asyncio.Event()

        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/api/v1/calls/stream/me",
            "raw_path": b"/api/v1/calls/stream/me",
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            await disconnect_gate.wait()
            return {"type": "http.disconnect"}

        buffer = ""

        async def send(message: dict[str, Any]) -> None:
            nonlocal buffer
            if message["type"] == "http.response.start":
                for k, v in message.get("headers", []):
                    headers_seen[k.decode("latin-1").lower()] = v.decode("latin-1")
            elif message["type"] == "http.response.body":
                chunk = message.get("body", b"").decode("utf-8")
                buffer += chunk
                while "\n\n" in buffer:
                    frame, buffer = buffer.split("\n\n", 1)
                    ev_name = ""
                    ev_data = ""
                    for line in frame.splitlines():
                        if line.startswith("event:"):
                            ev_name = line.split(":", 1)[1].strip()
                        elif line.startswith("data:"):
                            ev_data = line.split(":", 1)[1].strip()
                    if ev_name and ev_data:
                        received.append((ev_name, json.loads(ev_data)))
                        if ev_name == "connected":
                            connected_evt.set()
                        if len(received) >= 3:
                            done_evt.set()
                            disconnect_gate.set()

        sse_task = asyncio.create_task(app(scope, receive, send))
        await asyncio.wait_for(connected_evt.wait(), timeout=3.0)
        assert headers_seen.get("content-type", "").startswith("text/event-stream")

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            inv = await ac.post(
                "/api/v1/calls/invite",
                json={
                    "caller_key": "anchorhead.ai|Perbhat Kumar",
                    "caller_name": "Perbhat Kumar",
                    "caller_role": "Founder/CEO",
                    "caller_org": "Anchorhead",
                    "callee_id": "me",
                    "topic": "Live SSE ring test",
                },
            )
            assert inv.status_code == 200
            assert inv.json()["delivered_subscribers"] == 1
            call_id = inv.json()["call_id"]

            acc = await ac.post(f"/api/v1/calls/{call_id}/accept")
            assert acc.status_code == 200

        await asyncio.wait_for(done_evt.wait(), timeout=3.0)
        await asyncio.wait_for(sse_task, timeout=3.0)
        assert app.state.call_broker.subscriber_count("me") == 0
        return received

    events = asyncio.run(_run_sse_scenario())
    assert [name for name, _ in events] == ["connected", "call.incoming", "call.accepted"]
    assert events[0][1]["user_id"] == "me"
    assert events[1][1]["caller_name"] == "Perbhat Kumar"
    assert events[1][1]["status"] == "ringing"
    assert events[2][1]["status"] == "accepted"


# ---------------------------------------------------------------------------
# 5. Auth registration flow & 1:1 twin naming persistence
# ---------------------------------------------------------------------------


def test_auth_send_verify_twin_and_me_flow(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LOKA_SMTP_HOST", raising=False)

    # 1. Send code in local dev preview mode (HMAC-SHA256 stored, never plaintext)
    send_resp = client.post("/api/v1/auth/send-code", json={"email": "Alice.Wang@Example.com"})
    assert send_resp.status_code == 200
    send_body = send_resp.json()
    assert send_body["ok"] is True
    assert send_body["email"] == "alice.wang@example.com"
    assert send_body["delivery_status"] == "dev_mode_no_email_provider"
    assert send_body["delivery_mode"] == "dev_preview"
    dev_code = send_body["dev_code"]
    assert len(dev_code) == 6 and dev_code.isdigit()
    stored_code = client.app.state.ext_store.get_auth_code("alice.wang@example.com")  # type: ignore[union-attr]
    assert stored_code is not None
    assert stored_code["code_hash"] != dev_code
    assert len(stored_code["code_hash"]) == 64

    # 2. Wrong code rejected while active code exists
    wrong_code = "000000" if dev_code != "000000" else "999999"
    bad_resp = client.post(
        "/api/v1/auth/verify",
        json={"email": "alice.wang@example.com", "code": wrong_code},
    )
    assert bad_resp.status_code == 400

    # 3. Valid code verifies, marks code used, creates user profile & issues Bearer token
    ver_resp = client.post(
        "/api/v1/auth/verify",
        json={"email": "alice.wang@example.com", "code": dev_code},
    )
    assert ver_resp.status_code == 200
    ver_body = ver_resp.json()
    assert ver_body["ok"] is True
    assert ver_body["token"]
    assert ver_body["token_type"] == "bearer"
    user = ver_body["user"]
    assert user["user_id"].startswith("usr_")
    assert user["account_id"] == user["user_id"]
    assert user["email"] == "alice.wang@example.com"
    assert user["name"] == "Alice Wang"
    assert user["twin_name"] == ""
    assert user["onboarded"] is False
    assert user["created_at"]
    used_code = client.app.state.ext_store.get_auth_code("alice.wang@example.com")  # type: ignore[union-attr]
    assert used_code is not None and used_code["used"] is True

    # Replay of used OTP is rejected
    replay_resp = client.post(
        "/api/v1/auth/verify",
        json={"email": "alice.wang@example.com", "code": dev_code},
    )
    assert replay_resp.status_code == 400

    # Bearer token works on /api/v1/auth/me
    me_bearer = client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {ver_body['token']}"},
    )
    assert me_bearer.status_code == 200
    assert me_bearer.json()["user"]["account_id"] == user["account_id"]

    # 4. Twin name validation (empty & >24 chars rejected)
    bad_empty = client.put(
        "/api/v1/auth/twin",
        json={"user_id": user["user_id"], "twin_name": "   "},
    )
    assert bad_empty.status_code == 422

    bad_long = client.put(
        "/api/v1/auth/twin",
        json={"user_id": user["user_id"], "twin_name": "x" * 25},
    )
    assert bad_long.status_code == 422

    # 5. Persist twin name & mark onboarded
    twin_resp = client.put(
        "/api/v1/auth/twin",
        json={"user_id": user["user_id"], "twin_name": "Nora Prime"},
    )
    assert twin_resp.status_code == 200
    twin_user = twin_resp.json()["user"]
    assert twin_user["twin_name"] == "Nora Prime"
    assert twin_user["onboarded"] is True

    # 6. GET /api/v1/auth/me returns persisted profile; unknown returns 404
    me_resp = client.get("/api/v1/auth/me", params={"user_id": user["user_id"]})
    assert me_resp.status_code == 200
    assert me_resp.json()["ok"] is True
    assert me_resp.json()["user"]["twin_name"] == "Nora Prime"
    assert me_resp.json()["user"]["onboarded"] is True

    missing_resp = client.get("/api/v1/auth/me", params={"user_id": "usr_does_not_exist"})
    assert missing_resp.status_code == 404


def test_auth_dev_verify_without_prior_send_and_sqlite_persistence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "auth_ext.sqlite3"
    monkeypatch.setenv("LOKA_SQLITE_PATH", str(db_file))
    monkeypatch.delenv("LOKA_SMTP_HOST", raising=False)

    c1 = TestClient(create_app())
    # Dev mode accepts any valid 6-digit code even if send-code wasn't called first
    ver = c1.post(
        "/api/v1/auth/verify",
        json={"email": "builder@loka.chat", "code": "123456"},
    )
    assert ver.status_code == 200
    uid = ver.json()["user"]["user_id"]

    upd = c1.put(
        "/api/v1/auth/twin",
        json={"user_id": uid, "twin_name": "Nova"},
    )
    assert upd.status_code == 200

    # Reload from SQLite in a fresh app instance
    c2 = TestClient(create_app())
    me = c2.get("/api/v1/auth/me", params={"user_id": uid})
    assert me.status_code == 200
    assert me.json()["user"]["twin_name"] == "Nova"
    assert me.json()["user"]["onboarded"] is True


def test_auth_smtp_delivery_and_graceful_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import smtplib

    sent_messages: list[Any] = []

    class FakeSMTP:
        def __init__(self, host: str, port: int, timeout: int = 8) -> None:
            self.host = host
            self.port = port

        def __enter__(self) -> FakeSMTP:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def starttls(self) -> None:
            return None

        def login(self, user: str, password: str) -> None:
            return None

        def send_message(self, msg: Any) -> None:
            sent_messages.append(msg)

    monkeypatch.setenv("LOKA_SMTP_HOST", "smtp.example.test")
    monkeypatch.setenv("LOKA_SMTP_USER", "bot@example.test")
    monkeypatch.setenv("LOKA_SMTP_PASS", "secret")
    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)

    c = TestClient(create_app())
    r_ok = c.post("/api/v1/auth/send-code", json={"email": "founder@example.test"})
    assert r_ok.status_code == 200
    assert r_ok.json()["delivery_mode"] == "smtp"
    assert "dev_code" not in r_ok.json()
    assert len(sent_messages) == 1

    # In SMTP mode, verifying without a sent code is rejected
    r_no_code = c.post(
        "/api/v1/auth/verify",
        json={"email": "unrequested@example.test", "code": "654321"},
    )
    assert r_no_code.status_code == 400


# ---------------------------------------------------------------------------
# 6. Automated email invites (queued relay + dedupe + SMTP path)
# ---------------------------------------------------------------------------


def test_invites_queued_relay_dedupe_and_query(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "invites_ext.sqlite3"
    monkeypatch.setenv("LOKA_SQLITE_PATH", str(db_file))
    monkeypatch.delenv("LOKA_SMTP_HOST", raising=False)
    monkeypatch.delenv("LOKA_SMTP_USER", raising=False)
    monkeypatch.delenv("LOKA_SMTP_PASS", raising=False)

    c1 = TestClient(create_app())
    payload = {
        "room_id": "room-ai-sec",
        "topic": "Agent sandbox & eval benchmarks",
        "sender_name": "Alice",
        "twin_name": "Nora",
        "join_url": "https://app.loka.chat/rooms/room-ai-sec",
        "recipients": [
            {
                "key": "anchorhead.ai|Perbhat Kumar",
                "name": "Perbhat Kumar",
                "role": "Founder/CEO",
                "org": "Anchorhead",
            },
            {
                "key": "mastra.ai|Abhi Aiyer",
                "name": "Abhi Aiyer",
                "role": "Founder/CTO",
                "org": "Mastra",
                "email": "abhi@mastra.ai",
            },
        ],
    }

    r1 = c1.post("/api/v1/invites/email", json=payload)
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["ok"] is True
    assert b1["sent_count"] == 2
    assert b1["delivery_status"] == "queued_provider_unconfigured"
    assert b1["delivery_mode"] == "queued_provider_unconfigured"
    assert len(b1["invites"]) == 2

    first, second = b1["invites"]
    assert first["recipient_email"] == "perbhat.kumar@anchorhead.ai"
    assert first["email_inferred"] is True
    assert first["delivery_status"] == "queued_provider_unconfigured"
    assert first["status"] == "queued"
    assert first["accept_token"]
    assert first["subject"]
    assert first["body_preview"]
    assert first["join_url"] == "https://app.loka.chat/rooms/room-ai-sec"
    assert first["sent_at"]
    assert first["deduplicated"] is False

    assert second["recipient_email"] == "abhi@mastra.ai"
    assert second["email_inferred"] is False

    # Repeat submission for same (room_id, recipient.key) is deduplicated
    r2 = c1.post("/api/v1/invites/email", json=payload)
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["sent_count"] == 0
    assert all(inv["deduplicated"] is True for inv in b2["invites"])

    # Another room can still invite the same person
    other_room = dict(payload, room_id="room-second")
    r3 = c1.post("/api/v1/invites/email", json=other_room)
    assert r3.status_code == 200
    assert r3.json()["sent_count"] == 2

    # Query by room_id and all across a fresh app backed by SQLite
    c2 = TestClient(create_app())
    q_room = c2.get("/api/v1/invites/email", params={"room_id": "room-ai-sec"})
    assert q_room.status_code == 200
    assert q_room.json()["count"] == 2

    q_all = c2.get("/api/v1/invites/email")
    assert q_all.status_code == 200
    assert q_all.json()["count"] == 4


def test_invites_smtp_success_and_graceful_degradation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import smtplib

    delivered_to: list[str] = []

    class FakeSMTP:
        def __init__(self, host: str, port: int, timeout: int = 8) -> None:
            pass

        def __enter__(self) -> FakeSMTP:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def starttls(self) -> None:
            return None

        def login(self, user: str, password: str) -> None:
            return None

        def send_message(self, msg: Any) -> None:
            delivered_to.append(str(msg["To"]))

    monkeypatch.setenv("LOKA_SMTP_HOST", "smtp.example.test")
    monkeypatch.setenv("LOKA_SMTP_USER", "relay@example.test")
    monkeypatch.setenv("LOKA_SMTP_PASS", "pw")
    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)

    c = TestClient(create_app())
    ok_resp = c.post(
        "/api/v1/invites/email",
        json={
            "room_id": "room-smtp-ok",
            "topic": "Live collaboration",
            "sender_name": "Alice",
            "twin_name": "Nora",
            "recipients": [
                {
                    "key": "anchorhead.ai|Perbhat Kumar",
                    "name": "Perbhat Kumar",
                    "email": "perbhat@anchorhead.ai",
                }
            ],
        },
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["delivery_mode"] == "smtp"
    assert ok_resp.json()["sent_count"] == 1
    assert delivered_to == ["perbhat@anchorhead.ai"]

    # Simulate SMTP failure -> gracefully degrades to queued_relay without 500
    class BrokenSMTP(FakeSMTP):
        def send_message(self, msg: Any) -> None:
            raise OSError("SMTP connection refused")

    monkeypatch.setattr(smtplib, "SMTP", BrokenSMTP)
    fb_resp = c.post(
        "/api/v1/invites/email",
        json={
            "room_id": "room-smtp-fallback",
            "topic": "Fallback test",
            "sender_name": "Alice",
            "twin_name": "Nora",
            "recipients": [
                {
                    "key": "formal.ai|Mokhtar Bacha",
                    "name": "Mokhtar Bacha",
                    "org": "Formal",
                }
            ],
        },
    )
    assert fb_resp.status_code == 200
    fb_body = fb_resp.json()
    assert fb_body["delivery_status"] == "queued_provider_error"
    assert fb_body["delivery_mode"] == "queued_provider_error"
    assert fb_body["sent_count"] == 1
    assert "SMTP connection refused" in fb_body["invites"][0]["smtp_error"]


def test_invites_analyze_corpus_enrichment_and_three_persona_routing(
    client: TestClient,
) -> None:
    # 1. AI/tech builder enriched directly from real 2,180+ corpus -> X DM (64-76%) wins
    r_ai = client.post(
        "/api/v1/invites/analyze",
        json={
            "key": "anchorhead.ai|Perbhat Kumar",
            "name": "Perbhat Kumar",
            "topic": "Deterministic agent eval sandboxes under real load",
            "join_url": "https://app.loka.chat/rooms/eval-room",
            "sender_name": "Alice",
        },
    )
    assert r_ai.status_code == 200
    ai = r_ai.json()
    assert ai["ok"] is True
    assert ai["recipient"]["corpus_enriched"] is True
    assert ai["recipient"]["linkedin_url"].startswith("https://www.linkedin.com/")
    assert ai["recipient"]["twitter_url"].startswith("https://x.com/")
    assert ai["recipient"]["domain"] == "anchorhead.ai"
    assert ai["recipient"]["bio"]
    assert ai["recipient"]["category"]
    assert ai["persona"] == "ai_tech_builder"
    assert ai["track"] == "frontiers"
    assert ai["best_channel"] == "x"
    assert ai["dual_send_email_fallback"] is True

    ch_ai = ai["channels"]
    assert ch_ai == sorted(
        ch_ai,
        key=lambda c: (c["available"], c["reach_rate_pct"]),
        reverse=True,
    )
    assert ch_ai[0]["channel"] == "x"
    assert 64 <= ch_ai[0]["reach_rate_pct"] <= 76
    assert ch_ai[0]["available"] is True
    assert ch_ai[0]["handle"].startswith("@")

    # 2. Academic / Biotech persona -> Direct Email (64-75%) wins + humanity track
    r_bio = client.post(
        "/api/v1/invites/analyze",
        json={
            "name": "Dr. Maya Lin",
            "role": "Professor & Chief Medical Officer",
            "org": "Stanford Clinical Bio Lab",
            "domain": "stanford.edu",
            "email": "mlin@stanford.edu",
            "linkedin_url": "https://www.linkedin.com/in/maya-lin-md",
            "twitter_url": "https://x.com/mayalinmd",
            "topic": "Clinical trial adverse event adjudication",
            "join_url": "https://app.loka.chat/rooms/clinical-sync",
            "sender_name": "Alice",
        },
    )
    assert r_bio.status_code == 200
    bio = r_bio.json()
    assert bio["persona"] == "academic_biotech"
    assert bio["track"] == "humanity"
    assert bio["best_channel"] == "email"
    assert bio["dual_send_email_fallback"] is False
    assert bio["channels"][0]["channel"] == "email"
    assert 64 <= bio["channels"][0]["reach_rate_pct"] <= 75
    assert bio["subject"].startswith("Clinical snag:")

    # 3. Enterprise GTM persona with LinkedIn -> LinkedIn DM (58-68%) wins
    r_gtm = client.post(
        "/api/v1/invites/analyze",
        json={
            "name": "Jordan Patel",
            "role": "VP Sales & Enterprise GTM",
            "org": "Meridian Supply",
            "domain": "meridiansupply.com",
            "linkedin_url": "https://www.linkedin.com/in/jordan-patel-gtm",
            "twitter_url": "https://x.com/jpatelgtm",
            "topic": "Enterprise procurement agent rollout",
            "join_url": "https://app.loka.chat/rooms/gtm-room",
            "sender_name": "Alice",
        },
    )
    assert r_gtm.status_code == 200
    gtm = r_gtm.json()
    assert gtm["persona"] == "enterprise_gtm"
    assert gtm["best_channel"] == "linkedin"
    assert gtm["dual_send_email_fallback"] is True
    assert gtm["channels"][0]["channel"] == "linkedin"
    assert 58 <= gtm["channels"][0]["reach_rate_pct"] <= 68


def test_invites_missing_channel_hard_cap_and_peer_copy_contracts(
    client: TestClient,
) -> None:
    # Missing X for AI builder -> X capped <= 10%, Email takes over
    r_no_x = client.post(
        "/api/v1/invites/analyze",
        json={
            "name": "Elena Novak",
            "role": "Founder/CTO",
            "org": "PulseVoice",
            "domain": "pulsevoice.ai",
            "linkedin_url": "https://www.linkedin.com/in/elena-novak",
            "topic": "Real-time voice turn-taking & lipsync quality!",
            "join_url": "https://app.loka.chat/rooms/voice-craft",
            "sender_name": "Alice!",
        },
    )
    assert r_no_x.status_code == 200
    no_x = r_no_x.json()
    assert no_x["track"] == "creation"
    x_entry = next(c for c in no_x["channels"] if c["channel"] == "x")
    assert x_entry["available"] is False
    assert x_entry["reach_rate_pct"] <= 10
    assert no_x["best_channel"] == "email"

    # Missing LinkedIn & email domain -> both capped <= 10%, only X available
    r_only_x = client.post(
        "/api/v1/invites/analyze",
        json={
            "name": "Samir Rao",
            "role": "VP Sales & Enterprise GTM",
            "twitter_url": "https://x.com/samirrao",
            "topic": "Enterprise security review workflow",
            "join_url": "https://app.loka.chat/rooms/sec-review",
            "sender_name": "Alice",
        },
    )
    assert r_only_x.status_code == 200
    only_x = r_only_x.json()
    li_entry = next(c for c in only_x["channels"] if c["channel"] == "linkedin")
    em_entry = next(c for c in only_x["channels"] if c["channel"] == "email")
    assert li_entry["available"] is False and li_entry["reach_rate_pct"] <= 10
    assert em_entry["available"] is False and em_entry["reach_rate_pct"] <= 10
    assert only_x["best_channel"] == "x"
    assert only_x["dual_send_email_fallback"] is False

    # Verify strict Silicon Valley peer copywriting rules across tracks
    for resp_json in (no_x, only_x):
        subject = resp_json["subject"]
        body = resp_json["body_preview"]
        x_dm = resp_json["x_dm"]
        li_dm = resp_json["linkedin_dm"]

        assert len(subject) <= 52
        assert "!" not in subject and "！" not in subject
        assert "!" not in body and "！" not in body
        assert "!" not in x_dm and "！" not in x_dm
        assert "!" not in li_dm and "！" not in li_dm

        paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
        assert len(paragraphs) == 3
        word_count = len(body.split())
        assert 65 <= word_count <= 85
        assert "Zero deck, zero pitch — drop in for 3 minutes or leave one sharp note:" in body
        assert len(x_dm) <= 240
        assert len(li_dm) <= 280

    # Verify /api/v1/invites/email returns enriched multi-channel payload
    r_email = client.post(
        "/api/v1/invites/email",
        json={
            "room_id": "room-enriched-check",
            "topic": "Agent evals & sandbox boundaries",
            "sender_name": "Alice",
            "twin_name": "Nora",
            "recipients": [
                {
                    "key": "anchorhead.ai|Perbhat Kumar",
                    "name": "Perbhat Kumar",
                }
            ],
        },
    )
    assert r_email.status_code == 200
    inv = r_email.json()["invites"][0]
    for field in (
        "best_channel",
        "persona",
        "dual_send_email_fallback",
        "channels",
        "subject",
        "body_preview",
        "x_dm",
        "x_url",
        "linkedin_dm",
        "linkedin_url",
        "mailto_url",
    ):
        assert field in inv
    assert inv["best_channel"] == "x"
    assert inv["x_url"].startswith("https://x.com/")
    assert inv["linkedin_url"].startswith("https://www.linkedin.com/")
    assert inv["mailto_url"].startswith("mailto:perbhat.kumar@anchorhead.ai?")
    assert inv["follow_up_status"] == "outreach_active"
    assert inv["follow_up_cadence"] == "Auto follow-up in 4h via best channel + email"
    assert inv["joined_at"] is None
    assert len(inv["subject"]) <= 52
    assert 65 <= len(inv["body_preview"].split()) <= 85
    assert "!" not in inv["subject"] and "!" not in inv["body_preview"]


def test_invite_confirm_join_triggers_call_incoming_sse() -> None:
    """Confirming an invite updates follow_up_status and rings the user via CallBroker SSE."""
    import httpx

    app = create_app()

    async def _run_confirm_join_flow() -> tuple[dict[str, Any], list[tuple[str, dict[str, Any]]]]:
        received: list[tuple[str, dict[str, Any]]] = []
        connected_evt = asyncio.Event()
        done_evt = asyncio.Event()
        disconnect_gate = asyncio.Event()

        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/api/v1/calls/stream/me",
            "raw_path": b"/api/v1/calls/stream/me",
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 12346),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            await disconnect_gate.wait()
            return {"type": "http.disconnect"}

        buffer = ""

        async def send(message: dict[str, Any]) -> None:
            nonlocal buffer
            if message["type"] == "http.response.body":
                buffer += message.get("body", b"").decode("utf-8")
                while "\n\n" in buffer:
                    frame, buffer = buffer.split("\n\n", 1)
                    ev_name = ""
                    ev_data = ""
                    for line in frame.splitlines():
                        if line.startswith("event:"):
                            ev_name = line.split(":", 1)[1].strip()
                        elif line.startswith("data:"):
                            ev_data = line.split(":", 1)[1].strip()
                    if ev_name and ev_data:
                        received.append((ev_name, json.loads(ev_data)))
                        if ev_name == "connected":
                            connected_evt.set()
                        if len(received) >= 2:
                            done_evt.set()
                            disconnect_gate.set()

        sse_task = asyncio.create_task(app(scope, receive, send))
        await asyncio.wait_for(connected_evt.wait(), timeout=3.0)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            inv_resp = await ac.post(
                "/api/v1/invites/email",
                json={
                    "room_id": "room-ring-close-loop",
                    "topic": "Agent eval harness deep dive",
                    "sender_name": "Alice",
                    "twin_name": "Nora",
                    "recipients": [
                        {
                            "key": "anchorhead.ai|Perbhat Kumar",
                            "name": "Perbhat Kumar",
                        }
                    ],
                },
            )
            assert inv_resp.status_code == 200
            invite_id = inv_resp.json()["invites"][0]["invite_id"]
            assert inv_resp.json()["invites"][0]["follow_up_status"] == "outreach_active"
            assert inv_resp.json()["invites"][0]["joined_at"] is None

            confirm_resp = await ac.post(f"/api/v1/invites/{invite_id}/confirm-join")
            assert confirm_resp.status_code == 200
            confirm_body = confirm_resp.json()

            pending_resp = await ac.get("/api/v1/calls/pending", params={"user_id": "me"})
            assert pending_resp.status_code == 200
            assert pending_resp.json()["count"] == 1
            assert pending_resp.json()["calls"][0]["call_id"] == confirm_body["call"]["call_id"]

            missing_resp = await ac.post("/api/v1/invites/inv_missing/confirm-join")
            assert missing_resp.status_code == 404

        await asyncio.wait_for(done_evt.wait(), timeout=3.0)
        await asyncio.wait_for(sse_task, timeout=3.0)
        return confirm_body, received

    body, events = asyncio.run(_run_confirm_join_flow())
    assert body["ok"] is True
    assert body["sse_delivered"] == 1
    assert body["invite"]["follow_up_status"] == "joined"
    assert body["invite"]["joined_at"]
    assert body["call"]["status"] == "ringing"
    assert body["call"]["caller_name"] == "Perbhat Kumar"
    assert body["call"]["topic"] == "Agent eval harness deep dive"
    assert body["call"]["room_id"] == "room-ring-close-loop"

    assert [name for name, _ in events] == ["connected", "call.incoming"]
    assert events[1][1]["call_id"] == body["call"]["call_id"]
    assert events[1][1]["caller_name"] == "Perbhat Kumar"
    assert events[1][1]["topic"] == "Agent eval harness deep dive"
    assert events[1][1]["status"] == "ringing"


# ---------------------------------------------------------------------------
# 7. Twin training library (dedupe, reverse chronological, counts & SQLite)
# ---------------------------------------------------------------------------


def test_twin_training_ingest_dedupe_ordering_and_sqlite_persistence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "training_ext.sqlite3"
    monkeypatch.setenv("LOKA_SQLITE_PATH", str(db_file))

    c1 = TestClient(create_app())
    batch1 = {
        "user_id": "me",
        "twin_name": "Nora",
        "room_id": "room-eval-01",
        "topic": "Agent security boundaries",
        "mode": "builders",
        "entries": [
            {
                "source": "user",
                "speaker": "Alice",
                "conclusion": "Prefer least-privilege MCP tokens per tool call.",
                "raw_text": "We should scope every MCP tool with least privilege.",
            },
            {
                "source": "twin",
                "speaker": "Nora",
                "conclusion": "Run deterministic replay benchmarks before production rollout.",
            },
            {
                "source": "agent",
                "speaker": "Perbhat Twin",
                "conclusion": "Pair sandbox isolation with audit logs on tool invocations.",
            },
        ],
    }

    r1 = c1.post("/api/v1/twin/training", json=batch1)
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["ok"] is True
    assert b1["added"] == 3
    assert b1["total_memories"] == 3
    assert len(b1["entries"]) == 3
    # Reverse chronological order (most recently inserted entry first)
    assert b1["entries"][0]["source"] == "agent"
    assert b1["entries"][-1]["source"] == "user"

    # Repeat same payload -> deduplicated, 0 added
    r_dup = c1.post("/api/v1/twin/training", json=batch1)
    assert r_dup.status_code == 200
    assert r_dup.json()["added"] == 0
    assert r_dup.json()["total_memories"] == 3

    # Add one new user conclusion -> becomes newest entry
    r2 = c1.post(
        "/api/v1/twin/training",
        json={
            "user_id": "me",
            "twin_name": "Nora",
            "room_id": "room-eval-02",
            "topic": "Voice latency budget",
            "mode": "builders",
            "entries": [
                {
                    "source": "user",
                    "speaker": "Alice",
                    "conclusion": "Target sub-400ms turn-taking latency for voice rooms.",
                }
            ],
        },
    )
    assert r2.status_code == 200
    assert r2.json()["added"] == 1
    assert r2.json()["total_memories"] == 4
    assert r2.json()["entries"][0]["room_id"] == "room-eval-02"

    # Fresh app backed by same SQLite recovers counts and ordering
    c2 = TestClient(create_app())
    got = c2.get("/api/v1/twin/training", params={"user_id": "me", "limit": 2})
    assert got.status_code == 200
    g_body = got.json()
    assert g_body["ok"] is True
    assert g_body["total_memories"] == 4
    assert g_body["user_conclusions"] == 2
    assert g_body["twin_conclusions"] == 2
    assert len(g_body["entries"]) == 2
    assert g_body["entries"][0]["room_id"] == "room-eval-02"


# ---------------------------------------------------------------------------
# 8. GitHub celebrity persona & flagship open-source AI agents aggregator
# ---------------------------------------------------------------------------


def test_github_agents_aggregator(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.error
    import urllib.request

    # 1. Full snapshot return & schema contract (both /api/v1/agents and /api/v1/agents/github)
    all_resp = client.get("/api/v1/agents")
    assert all_resp.status_code == 200
    body = all_resp.json()
    assert body["ok"] is True
    assert body["total"] == 46
    assert body["count"] == 46
    assert body["counts_by_category"] == {
        "legend": 9,
        "titan": 11,
        "github_agent": 26,
    }
    gh_alias = client.get("/api/v1/agents/github")
    assert gh_alias.status_code == 200
    assert gh_alias.json()["total"] == 46

    ids = [a["id"] for a in body["agents"]]
    keys = [a["key"] for a in body["agents"]]
    assert len(ids) == len(set(ids))
    assert len(keys) == len(set(keys))
    for expected_id in (
        "andrej-karpathy",
        "charles-darwin",
        "daniel-kahneman",
        "sigmund-freud",
        "mrbeast",
        "nuwa-skill-distiller",
        "agency-ai-engineer",
        "agency-backend-architect",
        "agency-investment-researcher",
        "agency-statistician",
        "agency-ux-architect",
        "agency-product-manager",
        "agency-research-synthesist",
        "agency-security-architect",
        "agency-clinical-evidence",
        "agency-nexus-strategy",
    ):
        assert expected_id in ids

    by_id = {a["id"]: a for a in body["agents"]}
    assert by_id["andrej-karpathy"]["github_repo"] == "alchaincyf/karpathy-skill"
    assert by_id["andrej-karpathy"]["upstream_skill_url"].endswith(
        "/karpathy-skill/master/SKILL.md"
    )
    assert by_id["charles-darwin"]["stars"] == 7_449
    assert by_id["nuwa-skill-distiller"]["stars"] == 41_242
    assert by_id["agency-ai-engineer"]["upstream_skill_url"].endswith(
        "engineering/engineering-ai-engineer.md"
    )

    required_fields = (
        "key",
        "id",
        "name",
        "short",
        "category",
        "role",
        "org",
        "domain",
        "bio",
        "avatar_url",
        "github_repo",
        "github_url",
        "stars",
        "stars_display",
        "tags",
    )
    for agent in body["agents"]:
        for field in required_fields:
            assert field in agent
        assert agent["github_url"] == f"https://github.com/{agent['github_repo']}"
        assert agent["stars_display"].endswith("★")
        assert isinstance(agent["tags"], list) and len(agent["tags"]) >= 1

    # 2. Category filtering
    for cat, expected in (("legend", 9), ("titan", 11), ("github_agent", 26)):
        r_cat = client.get("/api/v1/agents/github", params={"category": cat})
        assert r_cat.status_code == 200
        c_body = r_cat.json()
        assert c_body["count"] == expected
        assert all(item["category"] == cat for item in c_body["agents"])

    # 3. Keyword search: buffett, openclaw, einstein
    r_buffett = client.get("/api/v1/agents/github", params={"q": "buffett"})
    assert r_buffett.status_code == 200
    buffett_ids = {item["id"] for item in r_buffett.json()["agents"]}
    assert "warren-buffett" in buffett_ids
    assert "ai-hedge-fund" in buffett_ids

    r_openclaw = client.get("/api/v1/agents/github", params={"q": "openclaw"})
    assert r_openclaw.status_code == 200
    oc_agents = r_openclaw.json()["agents"]
    assert len(oc_agents) == 1
    assert oc_agents[0]["github_repo"] == "openclaw/openclaw"
    assert oc_agents[0]["stars"] == 396_779

    r_einstein = client.get("/api/v1/agents/github", params={"q": "einstein"})
    assert r_einstein.status_code == 200
    ein_agents = r_einstein.json()["agents"]
    assert len(ein_agents) == 1
    assert ein_agents[0]["category"] == "legend"
    assert ein_agents[0]["github_repo"] == "kisszpy/Einstein"

    # 4. refresh=true gracefully falls back to snapshot on GitHub network failure (never 500)
    def _boom(*args: object, **kwargs: object) -> object:
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", _boom)
    r_refresh = client.get("/api/v1/agents/github", params={"refresh": "true", "q": "openclaw"})
    assert r_refresh.status_code == 200
    assert r_refresh.json()["ok"] is True
    assert r_refresh.json()["refreshed"] is False
    assert r_refresh.json()["agents"][0]["stars"] == 396_779


# ---------------------------------------------------------------------------
# 9. Production-grade persistence, real W(q,t) rooms, honest LLM/TTS 503,
#    Trust Passport ledger, twin permissions, Resend invites & WebRTC signals
# ---------------------------------------------------------------------------


def test_sqlite_wal_restart_persistence_across_create_app(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "loka_studio.db"
    monkeypatch.setenv("LOKA_SQLITE_PATH", str(db_path))

    app1 = create_app()
    assert app1.state.ext_store.journal_mode == "wal"
    c1 = TestClient(app1)

    # Create account + session + twin name
    code = c1.post("/api/v1/auth/send-code", json={"email": "prod@loka.chat"}).json()["dev_code"]
    ver = c1.post(
        "/api/v1/auth/verify",
        json={"email": "prod@loka.chat", "code": code, "nostr_pubkey": "a" * 64},
    ).json()
    token = ver["token"]
    account_id = ver["user"]["account_id"]
    c1.put(
        "/api/v1/auth/twin",
        headers={"Authorization": f"Bearer {token}"},
        json={"twin_name": "Athena"},
    )

    # Save twin permissions
    perm_resp = c1.put(
        "/api/v1/twin/permissions",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "scopes": {"calendar_readonly": True, "github_readonly": True},
            "actions": {"auto_find_peers": True},
        },
    )
    assert perm_resp.status_code == 200

    # Create room + commitment
    room_resp = c1.post(
        "/api/v1/rooms",
        json={
            "account_id": account_id,
            "topic": "Persistent WAL room compilation",
            "twin_name": "Athena",
            "participants": [{"name": "Perbhat Kumar", "role": "Founder/CEO", "org": "Anchorhead"}],
        },
    )
    assert room_resp.status_code == 200
    room_id = room_resp.json()["room"]["room_id"]

    cmt_resp = c1.post(
        "/api/v1/passport/commitments",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "counterparty": "Anchorhead Labs",
            "amount_usd": 2000,
            "criterion": "Deliver benchmark suite PR",
            "due_date": "2026-12-31",
            "predicted_prob": 0.9,
        },
    )
    assert cmt_resp.status_code == 200

    # Simulate process restart with a brand new create_app() against the same SQLite WAL file
    app2 = create_app()
    c2 = TestClient(app2)

    me = c2.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["user"]["twin_name"] == "Athena"
    assert me.json()["user"]["nostr_pubkey"] == "a" * 64

    perms = c2.get("/api/v1/twin/permissions", headers={"Authorization": f"Bearer {token}"})
    assert perms.status_code == 200
    assert perms.json()["scopes"]["calendar_readonly"] is True
    assert perms.json()["scopes"]["github_readonly"] is True
    assert perms.json()["scopes"]["email_readonly"] is False
    assert perms.json()["actions"]["auto_find_peers"] is True
    assert perms.json()["actions"]["auto_sign_commitments"] is False

    room_loaded = c2.get(f"/api/v1/rooms/{room_id}")
    assert room_loaded.status_code == 200
    assert room_loaded.json()["room"]["topic"] == "Persistent WAL room compilation"
    assert len(room_loaded.json()["room"]["world_manifest_hash"]) == 64

    passport_loaded = c2.get(
        "/api/v1/passport/me",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert passport_loaded.status_code == 200
    assert passport_loaded.json()["passport"]["total_commitments"] == 1
    assert passport_loaded.json()["passport"]["open_commitments"] == 1


def test_rooms_compile_real_wqt_from_ontology_and_end_lifecycle(client: TestClient) -> None:
    created = client.post(
        "/api/v1/rooms",
        json={
            "account_id": "me",
            "idea_id": "idea-99",
            "topic": "Agent sandbox latency vs isolation",
            "twin_name": "Nora",
            "user_name": "Alice",
            "participants": [
                {
                    "key": "anchorhead.ai|Perbhat Kumar",
                    "name": "Perbhat Kumar",
                    "org": "Anchorhead",
                },
                {"key": "github:agent|openclaw", "name": "OpenClaw", "kind": "agent"},
            ],
        },
    )
    assert created.status_code == 200
    body = created.json()
    assert body["ok"] is True
    room = body["room"]
    assert room["status"] == "active"
    assert len(room["world_manifest_hash"]) == 64

    wqt = room["world_model"]["wqt"]
    derived = room["world_model"]["derived"]
    assert derived["entity_count"] >= 4
    assert derived["relation_count"] >= 5
    assert wqt["scenario_id"].startswith("scn-")
    assert wqt["manifest"]["omega_version"]
    assert wqt["manifest"]["state_snapshot_hash"]
    assert len(wqt["causal_slice"]) >= 1

    listed = client.get("/api/v1/rooms", params={"account_id": "me"})
    assert listed.status_code == 200
    assert listed.json()["count"] == 1

    ended = client.post(f"/api/v1/rooms/{room['room_id']}/end")
    assert ended.status_code == 200
    assert ended.json()["room"]["status"] == "ended"
    assert ended.json()["room"]["ended_at"] is not None


def test_llm_gateway_honest_503_when_unconfigured_and_real_byok_turn(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from loka_api.extensions import llm_gateway

    # Point Ollama probe to an unreachable address so test never depends on host Ollama
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")

    # 1. /api/v1/system/integrations honestly reports unconfigured live services
    integ = client.get("/api/v1/system/integrations")
    assert integ.status_code == 200
    ib = integ.json()
    assert ib["database"]["ok"] is True
    assert ib["database"]["engine"] == "sqlite_wal"
    assert ib["world_compiler"]["ok"] is True
    assert ib["llm"]["configured"] is False
    assert ib["llm"]["active_provider"] is None
    assert ib["email"]["configured"] is False
    assert ib["tts"]["configured"] is False
    assert ib["webrtc_signaling"]["mode"] == "sse_sdp_ice"
    assert "wss://relay.damus.io" in ib["nostr_relays"]

    # 2. /api/v1/chat/turn returns honest 503 LLM_NOT_CONFIGURED (never canned fake text)
    r503 = client.post(
        "/api/v1/chat/turn",
        json={
            "room_id": "room-no-llm",
            "speaker_name": "Nora",
            "topic": "Sandbox boundary",
            "user_message": "What should we benchmark first?",
        },
    )
    assert r503.status_code == 503
    assert r503.json()["ok"] is False
    assert r503.json()["code"] == "LLM_NOT_CONFIGURED"

    # 3. /api/v1/voice/tts returns honest 503 TTS_NOT_CONFIGURED
    tts503 = client.post("/api/v1/voice/tts", json={"text": "Hello room", "voice": "alloy"})
    assert tts503.status_code == 503
    assert tts503.json()["code"] == "TTS_NOT_CONFIGURED"

    # 4. With BYOK key, /api/v1/chat/turn injects W(q,t) + twin_training and persists messages
    room = client.post(
        "/api/v1/rooms",
        json={"account_id": "me", "topic": "Deterministic agent evals", "twin_name": "Nora"},
    ).json()["room"]
    client.post(
        "/api/v1/twin/training",
        json={
            "user_id": "me",
            "room_id": room["room_id"],
            "topic": "Deterministic agent evals",
            "entries": [
                {
                    "source": "user",
                    "speaker": "Alice",
                    "conclusion": "Always gate tool execution on replayable traces.",
                }
            ],
        },
    )

    captured_requests: list[dict[str, Any]] = []

    class FakeResp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "choices": [
                    {
                        "message": {
                            "content": "Start by replaying 50 production tool traces in isolation."
                        }
                    }
                ]
            }

    class FakeAsyncClient:
        def __init__(self, timeout: float = 45.0) -> None:
            self.timeout = timeout

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def post(
            self,
            url: str,
            headers: dict[str, str] | None = None,
            json: dict[str, Any] | None = None,
            params: dict[str, str] | None = None,
        ) -> FakeResp:
            captured_requests.append({"url": url, "headers": headers or {}, "json": json or {}})
            return FakeResp()

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    _ = llm_gateway

    ok_turn = client.post(
        "/api/v1/chat/turn",
        json={
            "room_id": room["room_id"],
            "account_id": "me",
            "speaker_key": "twin:nora",
            "speaker_name": "Nora",
            "speaker_role": "1:1 Personal Twin",
            "topic": "Deterministic agent evals",
            "user_message": "Where should we start our eval suite?",
            "provider": "openai_compatible",
            "api_key": "sk-ephemeral-byok-secret",
            "base_url": "https://api.example.test/v1",
            "model": "gpt-4o-mini",
        },
    )
    assert ok_turn.status_code == 200
    tb = ok_turn.json()
    assert tb["ok"] is True
    assert tb["provider"] == "openai_compatible"
    assert tb["model"] == "gpt-4o-mini"
    assert "replaying 50 production tool traces" in tb["reply_message"]["content"]

    # System prompt grounded in real W(q,t) + twin_training
    sys_prompt = captured_requests[0]["json"]["messages"][0]["content"]
    assert "Compiled Scenario World Model W(q,t)" in sys_prompt
    assert "Always gate tool execution on replayable traces." in sys_prompt

    # Both turns persisted in SQLite room_messages (and BYOK key is never stored)
    loaded_room = client.get(f"/api/v1/rooms/{room['room_id']}").json()
    assert len(loaded_room["messages"]) == 2
    assert "sk-ephemeral-byok-secret" not in json.dumps(loaded_room)


def test_passport_starts_honestly_at_zero_and_tiers_up_and_down(client: TestClient) -> None:
    # 1. Brand-new user starts strictly at 0 fulfilled, $0 volume, Tier 0, $5,000 base limit
    initial = client.get("/api/v1/passport/me", params={"account_id": "fresh-user"}).json()
    p0 = initial["passport"]
    assert p0["fulfilled_count"] == 0
    assert p0["verified_volume_usd"] == 0.0
    assert p0["unique_counterparties"] == 0
    assert p0["tier"] == 0
    assert p0["credit_limit_usd"] == 5000.0
    assert p0["single_tx_cap_usd"] == 0.0
    assert p0["brier_score"] is None

    # 2. First verified on-time commitment -> Tier 1 ($15,000), single_tx_cap <= 30% volume
    c1 = client.post(
        "/api/v1/passport/commitments",
        json={
            "account_id": "fresh-user",
            "counterparty": "Anchorhead",
            "amount_usd": 10000,
            "criterion": "Deliver eval harness",
            "due_date": "2026-12-30",
            "predicted_prob": 0.9,
        },
    ).json()["commitment"]
    assert c1["prev_hash"] == "0" * 64
    open_digest = c1["digest_sha256"]

    v1 = client.post(
        f"/api/v1/passport/commitments/{c1['commitment_id']}/verify",
        json={"status": "fulfilled_on_time"},
    ).json()
    assert v1["commitment"]["digest_sha256"] != open_digest
    p1 = v1["passport"]
    assert p1["tier"] == 1
    assert p1["credit_limit_usd"] == 15000.0
    assert p1["verified_volume_usd"] == 10000.0
    assert p1["single_tx_cap_usd"] == 3000.0  # 30% of $10,000

    # 3. 4 more consecutive on-time fulfillments (streak=5) -> Tier 2 ($30,000)
    prev_digest = v1["commitment"]["digest_sha256"]
    for i in range(4):
        ci = client.post(
            "/api/v1/passport/commitments",
            json={
                "account_id": "fresh-user",
                "counterparty": f"Peer-{i}",
                "amount_usd": 5000,
                "criterion": f"Milestone {i}",
                "due_date": "2026-12-31",
                "predicted_prob": 0.95,
            },
        ).json()["commitment"]
        assert ci["prev_hash"] == prev_digest
        vi = client.post(
            f"/api/v1/passport/commitments/{ci['commitment_id']}/verify",
            json={"status": "fulfilled_on_time"},
        ).json()
        prev_digest = vi["commitment"]["digest_sha256"]

    p5 = client.get("/api/v1/passport/me", params={"account_id": "fresh-user"}).json()["passport"]
    assert p5["fulfilled_on_time_count"] == 5
    assert p5["on_time_streak"] == 5
    assert p5["tier"] == 2
    assert p5["credit_limit_usd"] == 30000.0
    assert p5["single_tx_cap_usd"] == 9000.0  # 30% of $30,000

    # 4. 1 default drops 2 tiers (Tier 2 -> Tier 0, $5,000) and resets streak
    c_def = client.post(
        "/api/v1/passport/commitments",
        json={
            "account_id": "fresh-user",
            "counterparty": "DefaultPeer",
            "amount_usd": 2000,
            "criterion": "Missed delivery",
            "due_date": "2026-12-31",
            "predicted_prob": 0.8,
        },
    ).json()["commitment"]
    v_def = client.post(
        f"/api/v1/passport/commitments/{c_def['commitment_id']}/verify",
        json={"status": "defaulted"},
    ).json()["passport"]
    assert v_def["tier"] == 0
    assert v_def["credit_limit_usd"] == 5000.0
    assert v_def["on_time_streak"] == 0
    assert v_def["defaulted_count"] == 1


def test_invite_accept_token_and_resend_live_delivery(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    sent_payloads: list[dict[str, Any]] = []

    class FakeResendResp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

    def fake_post(
        url: str,
        headers: dict[str, str] | None = None,
        json: dict[str, Any] | None = None,
        timeout: float = 10.0,
    ) -> FakeResendResp:
        sent_payloads.append({"url": url, "json": json or {}})
        return FakeResendResp()

    monkeypatch.setenv("RESEND_API_KEY", "re_live_test_key")
    monkeypatch.setattr(httpx, "post", fake_post)

    inv_resp = client.post(
        "/api/v1/invites/email",
        json={
            "room_id": "room-resend",
            "topic": "Agent security evals",
            "sender_name": "Alice",
            "twin_name": "Nora",
            "recipients": [
                {
                    "key": "anchorhead.ai|Perbhat Kumar",
                    "name": "Perbhat Kumar",
                    "email": "perbhat@anchorhead.ai",
                }
            ],
        },
    )
    assert inv_resp.status_code == 200
    body = inv_resp.json()
    assert body["delivery_status"] == "sent_via_resend"
    assert len(sent_payloads) == 1
    assert sent_payloads[0]["url"] == "https://api.resend.com/emails"

    inv = body["invites"][0]
    bad_tok = client.post(
        f"/api/v1/invites/{inv['invite_id']}/accept",
        json={"accept_token": "wrong-token"},
    )
    assert bad_tok.status_code == 403

    good_tok = client.post(
        f"/api/v1/invites/{inv['invite_id']}/accept",
        json={"accept_token": inv["accept_token"]},
    )
    assert good_tok.status_code == 200
    assert good_tok.json()["invite"]["follow_up_status"] == "joined"
    assert good_tok.json()["call"]["status"] == "ringing"


def test_webrtc_call_signaling_persisted_and_sse_broadcast() -> None:
    """WebRTC SDP/ICE signals persist to SQLite and push real-time ``call.signal`` over SSE."""
    import httpx

    app = create_app()

    async def _run_signal_flow() -> tuple[list[tuple[str, dict[str, Any]]], list[dict[str, Any]]]:
        received: list[tuple[str, dict[str, Any]]] = []
        connected_evt = asyncio.Event()
        done_evt = asyncio.Event()
        disconnect_gate = asyncio.Event()

        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/api/v1/calls/stream/me",
            "raw_path": b"/api/v1/calls/stream/me",
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 12347),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            await disconnect_gate.wait()
            return {"type": "http.disconnect"}

        buffer = ""

        async def send(message: dict[str, Any]) -> None:
            nonlocal buffer
            if message["type"] == "http.response.body":
                buffer += message.get("body", b"").decode("utf-8")
                while "\n\n" in buffer:
                    frame, buffer = buffer.split("\n\n", 1)
                    ev_name = ""
                    ev_data = ""
                    for line in frame.splitlines():
                        if line.startswith("event:"):
                            ev_name = line.split(":", 1)[1].strip()
                        elif line.startswith("data:"):
                            ev_data = line.split(":", 1)[1].strip()
                    if ev_name and ev_data:
                        received.append((ev_name, json.loads(ev_data)))
                        if ev_name == "connected":
                            connected_evt.set()
                        if len(received) >= 4:
                            done_evt.set()
                            disconnect_gate.set()

        sse_task = asyncio.create_task(app(scope, receive, send))
        await asyncio.wait_for(connected_evt.wait(), timeout=3.0)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            inv = await ac.post(
                "/api/v1/calls/invite",
                json={
                    "caller_key": "peer-webrtc",
                    "caller_name": "Perbhat Kumar",
                    "callee_id": "me",
                    "topic": "WebRTC voice sync",
                },
            )
            call_id = inv.json()["call_id"]

            s1 = await ac.post(
                f"/api/v1/calls/{call_id}/signal",
                json={
                    "sender_id": "peer-webrtc",
                    "signal_type": "offer",
                    "payload": {"sdp": "v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\n", "type": "offer"},
                },
            )
            assert s1.status_code == 200
            assert s1.json()["delivered_subscribers"] == 1

            s2 = await ac.post(
                f"/api/v1/calls/{call_id}/signal",
                json={
                    "sender_id": "peer-webrtc",
                    "signal_type": "ice",
                    "payload": {
                        "candidate": "candidate:1 1 UDP 2122252543 10.0.0.1 54321 typ host"
                    },
                },
            )
            assert s2.status_code == 200

            listed = await ac.get(f"/api/v1/calls/{call_id}/signals")
            assert listed.status_code == 200
            persisted_signals = listed.json()["signals"]

        await asyncio.wait_for(done_evt.wait(), timeout=3.0)
        await asyncio.wait_for(sse_task, timeout=3.0)
        return received, persisted_signals

    events, signals = asyncio.run(_run_signal_flow())
    assert [name for name, _ in events] == [
        "connected",
        "call.incoming",
        "call.signal",
        "call.signal",
    ]
    assert events[2][1]["signal_type"] == "offer"
    assert events[3][1]["signal_type"] == "ice"
    assert len(signals) == 2
    assert [s["seq"] for s in signals] == [1, 2]


# ---------------------------------------------------------------------------
# 10. Real upstream SKILL.md/AGENT.md, HF weights, SSRF guard & external agents
# ---------------------------------------------------------------------------


def test_external_agents_crud_and_ssrf_guard(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import httpx
    from loka_api.extensions import agents as agents_mod

    db_file = tmp_path / "external_agents.db"
    monkeypatch.setenv("LOKA_SQLITE_PATH", str(db_file))
    agents_mod._UPSTREAM_SOURCE_CACHE.clear()

    c = TestClient(create_app())

    # 1. Verify real upstream SKILL.md / AGENT.md and HuggingFace weights metadata in catalog
    catalog = c.get("/api/v1/agents/github").json()["agents"]
    by_id = {a["id"]: a for a in catalog}

    assert by_id["steve-jobs"]["runtime_type"] == "github_skill"
    assert (
        by_id["steve-jobs"]["upstream_skill_url"]
        == "https://raw.githubusercontent.com/alchaincyf/steve-jobs-skill/main/SKILL.md"
    )
    assert (
        by_id["elon-musk"]["upstream_skill_url"]
        == "https://raw.githubusercontent.com/alchaincyf/elon-musk-skill/main/SKILL.md"
    )
    assert by_id["elon-musk"]["hf_model_id"] == "mradermacher/Llama3-ElonMusk-v1-GGUF"
    assert by_id["charlie-munger"]["upstream_skill_url"].endswith("/munger-skill/main/SKILL.md")
    assert by_id["warren-buffett"]["upstream_skill_url"].endswith("/agent/AGENT.md")
    assert (
        by_id["warren-buffett"]["hf_model_id"]
        == "shivaprasadks/Llama-3.2-3B-Buffett-Reasoning-v1-GGUF"
    )
    assert by_id["richard-feynman"]["hf_model_id"] == "prithivMLmods/Feynman-Grpo-Exp-GGUF"
    assert by_id["paul-graham"]["hf_model_id"] == (
        "dhruvsangani/Meta-Llma-3.2-3B-Instruct-Paul-Graham-GGUF"
    )
    assert by_id["naval-ravikant"]["upstream_skill_url"].endswith("expert-naval/SKILL.md")
    assert by_id["agency-agents"]["upstream_skill_url"].endswith(
        "engineering-frontend-developer.md"
    )
    assert by_id["albert-einstein"]["runtime_type"] == "hf_weights"
    assert by_id["albert-einstein"]["hf_model_id"] == "Weyaxi/Einstein-v6.1-Llama3-8B"
    assert (
        by_id["albert-einstein"]["hf_url"]
        == "https://huggingface.co/Weyaxi/Einstein-v6.1-Llama3-8B"
    )
    assert by_id["donald-trump"]["hf_model_id"] == "BumBelDumBel/TRUMP"

    # 2. SSRF guard strictly blocks non-allowlisted hosts & non-HTTPS schemes
    for bad_url in (
        "http://127.0.0.1:8080/internal",
        "http://169.254.169.254/latest/meta-data/",
        "https://evil.example.com/SKILL.md",
        "http://raw.githubusercontent.com/alchaincyf/steve-jobs-skill/main/SKILL.md",
    ):
        bad_resp = c.get("/api/v1/agents/source", params={"url": bad_url})
        assert bad_resp.status_code == 400

    # 3. Allowlisted upstream SKILL.md and ElizaOS character.json fetch & parse
    skill_md = (
        "---\nname: steve-jobs\n---\n# Steve Jobs Product Discipline\n"
        "Say no to 1,000 good ideas so the one great product ships cleanly."
    )
    eliza_json = json.dumps(
        {
            "name": "ElizaOracle",
            "system": "Speak with crisp quantitative rigor.",
            "bio": ["Autonomous crypto & AI researcher"],
            "style": {"chat": ["Concise", "Evidence-backed"]},
        }
    )

    class FakeSourceResp:
        def __init__(self, body: str) -> None:
            self.status_code = 200
            self.headers: dict[str, str] = {}
            self.content = body.encode("utf-8")

        def raise_for_status(self) -> None:
            return None

    class FakeSourceClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> FakeSourceClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def get(self, url: str, headers: dict[str, str] | None = None) -> FakeSourceResp:
            if url.endswith(".json"):
                return FakeSourceResp(eliza_json)
            return FakeSourceResp(skill_md)

    monkeypatch.setattr(httpx, "AsyncClient", FakeSourceClient)

    src_md = c.get(
        "/api/v1/agents/source",
        params={
            "url": "https://raw.githubusercontent.com/alchaincyf/steve-jobs-skill/main/SKILL.md"
        },
    )
    assert src_md.status_code == 200
    sb = src_md.json()
    assert sb["ok"] is True
    assert sb["format"] == "skill_markdown"
    assert sb["chars"] == len(skill_md)
    assert "Steve Jobs Product Discipline" in sb["parsed_system_prompt"]
    assert "---" not in sb["parsed_system_prompt"]

    src_json = c.get(
        "/api/v1/agents/source",
        params={"url": "https://raw.githubusercontent.com/elizaOS/eliza/main/character.json"},
    )
    assert src_json.status_code == 200
    assert src_json.json()["format"] == "eliza_character_json"
    assert "Character Name: ElizaOracle" in src_json.json()["parsed_system_prompt"]

    # 4. Custom external agent CRUD (endpoint, github_skill, hf_model) + secret redaction + SQLite
    r_ep = c.post(
        "/api/v1/agents/custom",
        json={
            "account_id": "me",
            "name": "My OpenClaw Daemon",
            "mode": "endpoint",
            "endpoint_url": "https://agent.example.test/v1",
            "endpoint_protocol": "openai_compatible",
            "secret_key": "sk-top-secret-never-return",
            "model": "openclaw-pro",
        },
    )
    assert r_ep.status_code == 200
    ep_agent = r_ep.json()["agent"]
    assert ep_agent["has_secret"] is True
    assert "secret_key" not in ep_agent
    assert "sk-top-secret-never-return" not in json.dumps(ep_agent)

    r_sk = c.post(
        "/api/v1/agents/custom",
        json={
            "account_id": "me",
            "name": "Custom Munger Skill",
            "mode": "github_skill",
            "upstream_skill_url": (
                "https://raw.githubusercontent.com/alchaincyf/munger-skill/main/SKILL.md"
            ),
        },
    )
    assert r_sk.status_code == 200

    # SSRF rejected on github_skill registration too
    r_bad_sk = c.post(
        "/api/v1/agents/custom",
        json={
            "account_id": "me",
            "name": "Evil Skill",
            "mode": "github_skill",
            "upstream_skill_url": "https://evil.example.com/SKILL.md",
        },
    )
    assert r_bad_sk.status_code == 400

    r_hf = c.post(
        "/api/v1/agents/custom",
        json={
            "account_id": "me",
            "name": "Einstein HF Weights",
            "mode": "hf_model",
            "hf_model_id": "Weyaxi/Einstein-v6.1-Llama3-8B",
        },
    )
    assert r_hf.status_code == 200

    # Reload via fresh create_app() to verify SQLite persistence & secret redaction
    c2 = TestClient(create_app())
    listed = c2.get("/api/v1/agents/custom", params={"account_id": "me"})
    assert listed.status_code == 200
    assert listed.json()["count"] == 3
    assert "sk-top-secret-never-return" not in json.dumps(listed.json())

    del_resp = c2.delete(f"/api/v1/agents/custom/{ep_agent['agent_id']}")
    assert del_resp.status_code == 200
    assert c2.get("/api/v1/agents/custom", params={"account_id": "me"}).json()["count"] == 2
    assert c2.delete("/api/v1/agents/custom/ext_missing").status_code == 404


def test_chat_turn_external_agent_endpoint_and_skill_loading(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from loka_api.extensions import agents as agents_mod

    agents_mod._UPSTREAM_SOURCE_CACHE.clear()
    captured: list[dict[str, Any]] = []

    authentic_jobs_skill = (
        "# Authentic Steve Jobs Upstream Skill\n"
        "Focus means saying no to the hundred other good ideas that exist. "
        "Start with the customer experience and work backwards to the technology."
    )

    class MockHTTPResp:
        def __init__(self, *, json_data: Any = None, raw_text: str = "") -> None:
            self.status_code = 200
            self.headers: dict[str, str] = {}
            self._json = json_data
            self.content = raw_text.encode("utf-8")

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Any:
            return self._json

    class MockAsyncClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> MockAsyncClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def get(self, url: str, headers: dict[str, str] | None = None) -> MockHTTPResp:
            captured.append({"method": "GET", "url": url})
            return MockHTTPResp(raw_text=authentic_jobs_skill)

        async def post(
            self,
            url: str,
            headers: dict[str, str] | None = None,
            json: dict[str, Any] | None = None,
            params: dict[str, str] | None = None,
        ) -> MockHTTPResp:
            captured.append({"method": "POST", "url": url, "headers": headers or {}, "json": json})
            if url.endswith("/message"):
                return MockHTTPResp(json_data=[{"text": "ElizaOS live daemon reply: ship it."}])
            if "router.huggingface.co" in url:
                return MockHTTPResp(
                    json_data={
                        "choices": [
                            {
                                "message": {
                                    "content": (
                                        "HF Einstein model: test the boundary condition first."
                                    )
                                }
                            }
                        ]
                    }
                )
            if "agent.live.test" in url:
                return MockHTTPResp(
                    json_data={
                        "model": "openclaw-daemon-v2",
                        "choices": [
                            {"message": {"content": "Live external OpenClaw agent response."}}
                        ],
                    }
                )
            return MockHTTPResp(
                json_data={
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "Cut three menus and make the voice room start in one click."
                                )
                            }
                        }
                    ]
                }
            )

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    # A. Direct forwarding to a registered external OpenAI-compatible agent endpoint
    reg_ep = client.post(
        "/api/v1/agents/custom",
        json={
            "account_id": "me",
            "name": "Live OpenClaw Agent",
            "mode": "endpoint",
            "endpoint_url": "https://agent.live.test/v1",
            "endpoint_protocol": "openai_compatible",
            "secret_key": "ext-secret-123",
            "model": "openclaw-daemon-v2",
        },
    ).json()["agent"]

    turn_ext = client.post(
        "/api/v1/chat/turn",
        json={
            "room_id": "room-ext-agent",
            "account_id": "me",
            "speaker_key": reg_ep["key"],
            "speaker_name": "Live OpenClaw Agent",
            "user_message": "Run the repo audit.",
        },
    )
    assert turn_ext.status_code == 200
    eb = turn_ext.json()
    assert eb["ok"] is True
    assert eb["provider"] == "external_agent"
    assert eb["model"] == "openclaw-daemon-v2"
    assert eb["reply_message"]["content"] == "Live external OpenClaw agent response."
    assert any(
        c["method"] == "POST"
        and c["url"] == "https://agent.live.test/v1/chat/completions"
        and c["headers"].get("Authorization") == "Bearer ext-secret-123"
        for c in captured
    )

    # A2. Direct forwarding to an ElizaOS /message external endpoint
    turn_eliza = client.post(
        "/api/v1/chat/turn",
        json={
            "room_id": "room-ext-agent",
            "account_id": "me",
            "speaker_name": "Eliza Bot",
            "user_message": "Status check?",
            "external_endpoint_url": "https://eliza.live.test/agents/alpha/message",
            "external_endpoint_protocol": "elizaos",
        },
    )
    assert turn_eliza.status_code == 200
    assert turn_eliza.json()["provider"] == "external_agent"
    assert "ElizaOS live daemon reply" in turn_eliza.json()["reply_message"]["content"]

    # B. Built-in Steve Jobs agent auto-fetches upstream SKILL.md as authentic System Prompt
    turn_skill = client.post(
        "/api/v1/chat/turn",
        json={
            "room_id": "room-jobs-skill",
            "account_id": "me",
            "speaker_key": "github:titan|steve-jobs",
            "speaker_name": "Steve Jobs",
            "topic": "Onboarding simplicity",
            "user_message": "Should we add 5 configuration tabs on first launch?",
            "provider": "openai",
            "api_key": "sk-test-byok",
            "model": "gpt-4o-mini",
        },
    )
    assert turn_skill.status_code == 200
    sb = turn_skill.json()
    assert sb["ok"] is True
    assert (
        sb["agent_source_url"]
        == "https://raw.githubusercontent.com/alchaincyf/steve-jobs-skill/main/SKILL.md"
    )
    assert sb["agent_source_chars"] == len(authentic_jobs_skill)
    openai_post = next(
        c for c in captured if c["method"] == "POST" and "api.openai.com" in c["url"]
    )
    sys_msg = openai_post["json"]["messages"][0]["content"]
    assert "Authentic Steve Jobs Upstream Skill" in sys_msg
    assert "Start with the customer experience" in sys_msg

    # C. HuggingFace Router provider invokes real HF fine-tuned model ID
    turn_hf = client.post(
        "/api/v1/chat/turn",
        json={
            "room_id": "room-hf-einstein",
            "account_id": "me",
            "speaker_key": "github:legend|albert-einstein",
            "speaker_name": "Albert Einstein",
            "user_message": "Explain invariance simply.",
            "provider": "huggingface",
            "api_key": "hf_test_token",
        },
    )
    assert turn_hf.status_code == 200
    hb = turn_hf.json()
    assert hb["provider"] == "huggingface"
    assert hb["model"] == "Weyaxi/Einstein-v6.1-Llama3-8B"
    assert "HF Einstein model" in hb["reply_message"]["content"]


# ---------------------------------------------------------------------------
# 11. Real-time room SSE messaging + Whisper STT + OpenAI Realtime Voice
# ---------------------------------------------------------------------------


def test_room_messages_persistence_and_sse_realtime_broadcast() -> None:
    """POST /api/v1/rooms/{room_id}/messages persists to SQLite and streams over SSE."""
    import httpx

    app = create_app()

    async def _run_room_sse() -> tuple[dict[str, Any], list[tuple[str, dict[str, Any]]], list[Any]]:
        received: list[tuple[str, dict[str, Any]]] = []
        connected_evt = asyncio.Event()
        done_evt = asyncio.Event()
        disconnect_gate = asyncio.Event()

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            # Unknown room returns 404
            missing = await ac.post(
                "/api/v1/rooms/room_nonexistent/messages",
                json={"speaker_name": "Alice", "speaker_role": "human", "text": "Hello"},
            )
            assert missing.status_code == 404

            created = await ac.post(
                "/api/v1/rooms",
                json={
                    "account_id": "me",
                    "topic": "Live multi-human room SSE",
                    "twin_name": "Nora",
                },
            )
            assert created.status_code == 200
            room_id = created.json()["room"]["room_id"]

            scope: dict[str, Any] = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": f"/api/v1/rooms/{room_id}/stream",
                "raw_path": f"/api/v1/rooms/{room_id}/stream".encode(),
                "query_string": b"",
                "headers": [],
                "client": ("127.0.0.1", 12348),
                "server": ("testserver", 80),
            }

            async def receive() -> dict[str, Any]:
                await disconnect_gate.wait()
                return {"type": "http.disconnect"}

            buffer = ""

            async def send(message: dict[str, Any]) -> None:
                nonlocal buffer
                if message["type"] == "http.response.body":
                    buffer += message.get("body", b"").decode("utf-8")
                    while "\n\n" in buffer:
                        frame, buffer = buffer.split("\n\n", 1)
                        ev_name = ""
                        ev_data = ""
                        for line in frame.splitlines():
                            if line.startswith("event:"):
                                ev_name = line.split(":", 1)[1].strip()
                            elif line.startswith("data:"):
                                ev_data = line.split(":", 1)[1].strip()
                        if ev_name and ev_data:
                            received.append((ev_name, json.loads(ev_data)))
                            if ev_name == "connected":
                                connected_evt.set()
                            if len(received) >= 2:
                                done_evt.set()
                                disconnect_gate.set()

            sse_task = asyncio.create_task(app(scope, receive, send))
            await asyncio.wait_for(connected_evt.wait(), timeout=3.0)

            posted = await ac.post(
                f"/api/v1/rooms/{room_id}/messages",
                json={
                    "speaker_name": "Alice",
                    "speaker_role": "human",
                    "text": "Let's test causal graph convergence live.",
                    "participant_id": "usr_alice",
                    "nostr_event_id": "evt_123",
                },
            )
            assert posted.status_code == 200
            posted_body = posted.json()

            room_get = await ac.get(f"/api/v1/rooms/{room_id}")
            assert room_get.status_code == 200
            persisted_msgs = room_get.json()["messages"]

            await asyncio.wait_for(done_evt.wait(), timeout=3.0)
            await asyncio.wait_for(sse_task, timeout=3.0)
            assert app.state.room_broker.subscriber_count(room_id) == 0
            return posted_body, received, persisted_msgs

    posted_body, events, persisted_msgs = asyncio.run(_run_room_sse())
    assert posted_body["ok"] is True
    assert posted_body["delivered_subscribers"] == 1
    assert [name for name, _ in events] == ["connected", "room.message"]
    assert events[1][1]["sender_name"] == "Alice"
    assert events[1][1]["content"] == "Let's test causal graph convergence live."
    assert len(persisted_msgs) == 1
    assert persisted_msgs[0]["nostr_event_id"] == "evt_123"


def test_voice_stt_and_realtime_session_honest_503_and_mocked_live_proxy(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")

    # 1. Integrations truthfully reports stt_ready=False & realtime_voice_ready=False without key
    integ0 = client.get("/api/v1/system/integrations").json()
    assert integ0["stt_ready"] is False
    assert integ0["realtime_voice_ready"] is False

    # 2. Honest 503 when unconfigured
    stt_503 = client.post(
        "/api/v1/voice/stt",
        files={"file": ("clip.webm", b"fake-audio-bytes", "audio/webm")},
        data={"language": "en", "model": "whisper-1"},
    )
    assert stt_503.status_code == 503
    assert stt_503.json()["code"] == "STT_NOT_CONFIGURED"

    rt_503 = client.post(
        "/api/v1/voice/realtime-session",
        json={"voice": "alloy", "instructions": "Be concise."},
    )
    assert rt_503.status_code == 503
    assert rt_503.json()["code"] == "REALTIME_NOT_CONFIGURED"

    # 3. With key configured + mocked httpx.AsyncClient, both proxy cleanly
    captured_calls: list[dict[str, Any]] = []

    class FakeVoiceResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self.status_code = 200
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._payload

    class FakeVoiceClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> FakeVoiceClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def post(
            self,
            url: str,
            headers: dict[str, str] | None = None,
            data: dict[str, str] | None = None,
            files: dict[str, Any] | None = None,
            json: dict[str, Any] | None = None,
        ) -> FakeVoiceResp:
            captured_calls.append(
                {
                    "url": url,
                    "headers": headers or {},
                    "data": data,
                    "files": files,
                    "json": json,
                }
            )
            if "transcriptions" in url:
                return FakeVoiceResp({"text": "Ship the real world model room today."})
            return FakeVoiceResp(
                {
                    "id": "sess_live_001",
                    "model": "gpt-4o-realtime-preview-2024-12-17",
                    "voice": "verse",
                    "client_secret": {"value": "ek_ephemeral_token_123", "expires_at": 1999999999},
                }
            )

    monkeypatch.setattr(httpx, "AsyncClient", FakeVoiceClient)

    stt_ok = client.post(
        "/api/v1/voice/stt",
        headers={"X-OpenAI-API-Key": "sk-byok-whisper-key"},
        files={"file": ("voice.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
        data={"language": "zh", "model": "whisper-1"},
    )
    assert stt_ok.status_code == 200
    assert stt_ok.json() == {
        "ok": True,
        "text": "Ship the real world model room today.",
        "model": "whisper-1",
        "provider": "openai_whisper",
    }
    assert captured_calls[0]["url"] == "https://api.openai.com/v1/audio/transcriptions"
    assert captured_calls[0]["headers"]["Authorization"] == "Bearer sk-byok-whisper-key"
    assert captured_calls[0]["data"] == {"model": "whisper-1", "language": "zh"}
    assert captured_calls[0]["files"]["file"][0] == "voice.wav"
    assert captured_calls[0]["files"]["file"][1] == b"RIFF0000WAVEfmt "

    rt_ok = client.post(
        "/api/v1/voice/realtime-session",
        json={
            "voice": "verse",
            "instructions": "Speak like a crisp peer founder.",
            "api_key": "sk-byok-realtime-key",
        },
    )
    assert rt_ok.status_code == 200
    assert rt_ok.json()["id"] == "sess_live_001"
    assert rt_ok.json()["client_secret"]["value"] == "ek_ephemeral_token_123"
    assert captured_calls[1]["url"] == "https://api.openai.com/v1/realtime/sessions"
    assert captured_calls[1]["json"]["voice"] == "verse"

    # 4. Integrations truthfully reports stt_ready=True & realtime_voice_ready=True when env set
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-live-key")
    integ1 = client.get("/api/v1/system/integrations").json()
    assert integ1["stt_ready"] is True
    assert integ1["realtime_voice_ready"] is True

    # 5. P2 hardening: OPENAI_BASE_URL respected, .m4a MIME inferred, >25MB rejected with 413
    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example.test/v1")
    stt_m4a = client.post(
        "/api/v1/voice/stt",
        headers={"X-OpenAI-API-Key": "sk-byok-whisper-key"},
        files={"file": ("memo.m4a", b"m4a-bytes", "text/plain")},
    )
    assert stt_m4a.status_code == 200
    assert captured_calls[-1]["url"] == "https://proxy.example.test/v1/audio/transcriptions"
    assert captured_calls[-1]["files"]["file"][2] == "audio/m4a"

    rt_proxy = client.post(
        "/api/v1/voice/realtime-session",
        json={"api_key": "sk-byok-realtime-key"},
    )
    assert rt_proxy.status_code == 200
    assert captured_calls[-1]["url"] == "https://proxy.example.test/v1/realtime/sessions"

    oversize = client.post(
        "/api/v1/voice/stt",
        headers={
            "X-OpenAI-API-Key": "sk-byok-whisper-key",
            "Content-Length": str(26 * 1024 * 1024),
        },
        content=b"",
    )
    assert oversize.status_code == 413


def test_audit_p0_p1_fixes_schema_aliases_stream_404_skill_resolver_and_legends(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import httpx
    from loka_api.extensions import agents as agents_mod

    # 1. [P1-4] GET /api/v1/rooms/nonexistent/stream returns 404
    missing_stream = client.get("/api/v1/rooms/nonexistent/stream")
    assert missing_stream.status_code == 404

    # 2. [P0-3] POST /api/v1/rooms/{id}/messages accepts BOTH {speaker_name, text}
    #    AND {sender_name, content, role, sender_key}
    room_id = client.post(
        "/api/v1/rooms",
        json={"account_id": "me", "topic": "Schema dual compatibility", "twin_name": "Nora"},
    ).json()["room"]["room_id"]

    r_legacy = client.post(
        f"/api/v1/rooms/{room_id}/messages",
        json={"speaker_name": "Alice", "speaker_role": "human", "text": "Hello from convention A"},
    )
    assert r_legacy.status_code == 200
    m_a = r_legacy.json()["message"]
    assert m_a["id"] == m_a["message_id"]
    assert m_a["sender_name"] == "Alice"
    assert m_a["content"] == "Hello from convention A"

    r_canonical = client.post(
        f"/api/v1/rooms/{room_id}/messages",
        json={
            "sender_name": "Bob",
            "sender_key": "usr_bob",
            "role": "user",
            "content": "Hello from convention B",
            "nostr_event_id": "evt_bob",
        },
    )
    assert r_canonical.status_code == 200
    m_b = r_canonical.json()["message"]
    assert m_b["id"] == m_b["message_id"]
    assert m_b["sender_key"] == "usr_bob"
    assert m_b["sender_name"] == "Bob"
    assert m_b["role"] == "user"
    assert m_b["content"] == "Hello from convention B"
    assert m_b["nostr_event_id"] == "evt_bob"

    # Missing both speaker/sender or text/content -> 422
    r_bad = client.post(f"/api/v1/rooms/{room_id}/messages", json={"role": "user"})
    assert r_bad.status_code == 422

    # 3. [P1-2] resolve_builtin_agent matches legend:feynman, karpathy, titan:jobs, etc.
    feynman = agents_mod.resolve_builtin_agent("legend:feynman")
    assert feynman is not None
    assert feynman.id == "richard-feynman"
    assert feynman.upstream_skill_url.endswith("expert-feynman/SKILL.md")

    karpathy = agents_mod.resolve_builtin_agent("karpathy")
    assert karpathy is not None
    assert karpathy.id == "andrej-karpathy"
    assert karpathy.upstream_skill_url.endswith("karpathy-skill/master/SKILL.md")

    jobs = agents_mod.resolve_builtin_agent("titan:jobs")
    assert jobs is not None and jobs.id == "steve-jobs"

    # 4. [P0-4] persist_user_message=False skips duplicate user message persistence & returns IDs
    agents_mod._UPSTREAM_SOURCE_CACHE.clear()

    class MockTurnResp:
        def __init__(self, *, text_body: str = "", json_body: Any = None) -> None:
            self.status_code = 200
            self.headers: dict[str, str] = {}
            self.content = text_body.encode("utf-8")
            self._json = json_body

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Any:
            return self._json

    class MockTurnClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> MockTurnClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def get(self, url: str, headers: dict[str, str] | None = None) -> MockTurnResp:
            return MockTurnResp(text_body="# Feynman Skill\nExplain it without jargon.")

        async def post(
            self,
            url: str,
            headers: dict[str, str] | None = None,
            json: dict[str, Any] | None = None,
            params: dict[str, str] | None = None,
        ) -> MockTurnResp:
            return MockTurnResp(
                json_body={"choices": [{"message": {"content": "Check the first principles."}}]}
            )

    monkeypatch.setattr(httpx, "AsyncClient", MockTurnClient)

    before_count = len(client.get(f"/api/v1/rooms/{room_id}").json()["messages"])
    relay_turn = client.post(
        "/api/v1/chat/turn",
        json={
            "room_id": room_id,
            "account_id": "me",
            "speaker_key": "legend:feynman",
            "speaker_name": "Richard Feynman",
            "user_message": "[Internal Relay Prompt] Respond to the previous agent.",
            "persist_user_message": False,
            "provider": "openai",
            "api_key": "sk-relay-byok",
        },
    )
    assert relay_turn.status_code == 200
    rb = relay_turn.json()
    assert rb["user_message"] is None
    assert rb["user_message_id"] is None
    assert rb["assistant_message_id"] == rb["reply_message"]["message_id"]
    assert rb["message_id"] == rb["assistant_message_id"]
    assert rb["agent_source_url"].endswith("expert-feynman/SKILL.md")

    after_msgs = client.get(f"/api/v1/rooms/{room_id}").json()["messages"]
    assert len(after_msgs) == before_count + 1
    assert after_msgs[-1]["role"] == "assistant"
    assert after_msgs[-1]["content"] == "Check the first principles."

    # 5. [P1-1] /legends static mount returns HTTP 200
    default_legends = Path(
        "/Users/apple/.gemini/antigravity/scratch/lokachat-frontend/public/legends"
    )
    if (default_legends / "karpathy.jpg").is_file():
        leg_resp = client.get("/legends/karpathy.jpg")
        assert leg_resp.status_code == 200
    else:
        fake_legends = tmp_path / "legends"
        fake_legends.mkdir()
        (fake_legends / "karpathy.jpg").write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")
        monkeypatch.setenv("LOKA_LEGENDS_DIR", str(fake_legends))
        c_leg = TestClient(create_app())
        leg_resp = c_leg.get("/legends/karpathy.jpg")
        assert leg_resp.status_code == 200
        assert leg_resp.content.startswith(b"\xff\xd8\xff")


def test_portable_bundled_people_loka_db_path_and_invite_defaults_and_llm_copy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import httpx
    from loka_api.extensions import people as people_mod
    from loka_api.extensions.storage import ExtensionStore

    # 1. Portable bundled people-index.json loads >= 2,170 founders even when LOKA_CORPUS_DIR empty
    empty_dir = tmp_path / "empty_corpus"
    empty_dir.mkdir()
    monkeypatch.setenv("LOKA_CORPUS_DIR", str(empty_dir))
    monkeypatch.setattr(people_mod, "DEFAULT_CORPUS_DIR", tmp_path / "no-local-dev-dir")
    c = TestClient(create_app())
    resp = c.get("/api/v1/people", params={"limit": 5})
    assert resp.status_code == 200
    assert resp.json()["total_corpus"] >= 2170

    # Bundled /legends portrait serves HTTP 200 without LOKA_LEGENDS_DIR
    monkeypatch.delenv("LOKA_LEGENDS_DIR", raising=False)
    leg_resp = c.get("/legends/karpathy.jpg")
    assert leg_resp.status_code == 200

    # 2. LOKA_DB_PATH env var is respected by ExtensionStore when LOKA_SQLITE_PATH is unset
    db_via_alias = tmp_path / "alias_dir" / "studio_alias.db"
    monkeypatch.delenv("LOKA_SQLITE_PATH", raising=False)
    monkeypatch.setenv("LOKA_DB_PATH", str(db_via_alias))
    store = ExtensionStore()
    try:
        assert store.sqlite_path == str(db_via_alias)
        assert store.journal_mode == "wal"
        assert db_via_alias.is_file()
    finally:
        store.close()
    monkeypatch.setenv("LOKA_SQLITE_PATH", ":memory:")

    # 3. invites.py default join_url uses yinghe-cmyk.github.io/lokachat-twin-demo/studio
    #    and always produces a valid URL-encoded mailto_url (even without direct email)
    an_no_email = c.post(
        "/api/v1/invites/analyze",
        json={
            "name": "Samir Rao",
            "role": "VP Sales & Enterprise GTM",
            "twitter_url": "https://x.com/samirrao",
            "topic": "Enterprise security review",
            "room_id": "room-portable",
            "sender_name": "Alice",
        },
    )
    assert an_no_email.status_code == 200
    ab = an_no_email.json()
    assert ab["join_url"] == (
        "https://yinghe-cmyk.github.io/lokachat-twin-demo/studio/?room=room-portable"
    )
    assert ab["mailto_url"].startswith("mailto:?subject=")
    assert "&body=" in ab["mailto_url"]
    assert ab["copy"]["copy_source"] == "template"

    # 4. Optional live LLM outreach copywriting evolves with attempt_number and falls back cleanly
    class FakeLLMResp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            llm_body = (
                "Perbhat, circling back briefly on our Anchorhead thread.\n\n"
                "One unresolved benchmark edge case came up in the room.\n\n"
                "Drop one sharp note here: "
                "https://yinghe-cmyk.github.io/lokachat-twin-demo/studio/rooms/room-llm"
            )
            payload_json = json.dumps(
                {
                    "subject": "Follow-up on agent evals — Anchorhead take?",
                    "body": llm_body,
                }
            )
            return {"choices": [{"message": {"content": payload_json}}]}

    monkeypatch.setattr(httpx, "post", lambda *a, **kw: FakeLLMResp())
    an_llm = c.post(
        "/api/v1/invites/analyze",
        json={
            "key": "anchorhead.ai|Perbhat Kumar",
            "name": "Perbhat Kumar",
            "topic": "Deterministic agent evals",
            "room_id": "room-llm",
            "attempt_number": 2,
            "llm_api_key": "sk-outreach-byok",
        },
    )
    assert an_llm.status_code == 200
    lb = an_llm.json()
    assert lb["copy"]["copy_source"] == "llm"
    assert lb["copy"]["llm_provider"] == "openai"
    assert "Follow-up on agent evals" in lb["subject"]
    assert "!" not in lb["subject"] and "!" not in lb["body_preview"]
    assert lb["mailto_url"].startswith("mailto:perbhat.kumar@anchorhead.ai?subject=")


# ---------------------------------------------------------------------------
# 12. Privy unified identity sync + :8780 Account Server compatibility routes
# ---------------------------------------------------------------------------


def _make_unsigned_test_jwt(claims: dict[str, Any]) -> str:
    import base64

    def _b64(obj: dict[str, Any]) -> str:
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    return f"{_b64({'alg': 'ES256', 'typ': 'JWT'})}.{_b64(claims)}.sig_placeholder"


def test_privy_sync_and_account_compat_contract(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "privy_unified.db"
    monkeypatch.setenv("LOKA_SQLITE_PATH", str(db_file))
    c = TestClient(create_app())

    # 1. GET /api/config honestly reports ready=False when PRIVY_APP_ID is unset
    cfg0 = c.get("/api/config")
    assert cfg0.status_code == 200
    assert cfg0.json() == {"appId": "", "clientId": "", "ready": False}

    monkeypatch.setenv("PRIVY_APP_ID", "cl_privy_app_123")
    monkeypatch.setenv("PRIVY_CLIENT_ID", "client_privy_456")
    cfg1 = c.get("/api/config")
    assert cfg1.status_code == 200
    assert cfg1.json() == {
        "appId": "cl_privy_app_123",
        "clientId": "client_privy_456",
        "ready": True,
    }

    # 2. Missing auth on /api/me & /api/companion -> 401 SESSION_INVALID_OR_EXPIRED
    assert c.get("/api/me").status_code == 401
    assert c.get("/api/me").json() == {"error": "SESSION_INVALID_OR_EXPIRED"}
    assert c.get("/api/companion").status_code == 401
    assert c.get("/api/companion").json() == {"error": "SESSION_INVALID_OR_EXPIRED"}

    # 3. POST /api/v1/auth/privy-sync validation, idempotency, wallet persistence, JWT verification
    assert c.post("/api/v1/auth/privy-sync", json={"privy_user_id": "   "}).status_code == 400

    sync1 = c.post(
        "/api/v1/auth/privy-sync",
        json={
            "privy_user_id": "did:privy:user_alpha_001",
            "email": "Founder@Privy.Test",
            "wallet_address": "0xAbCd1234567890efABcd1234567890EFabcd1234",
            "nostr_npub": "npub1testkey",
        },
    )
    assert sync1.status_code == 200
    b1 = sync1.json()
    assert b1["ok"] is True
    assert b1["privy_verified"] is False
    assert b1["session_token"]
    account_id = b1["account"]["account_id"]
    assert b1["account"]["wallet_address"] == "0xAbCd1234567890efABcd1234567890EFabcd1234"
    assert b1["account"]["privy_user_id"] == "did:privy:user_alpha_001"

    # Re-sync with matching Privy JWT maps to exact same account_id and sets privy_verified=True
    valid_jwt = _make_unsigned_test_jwt(
        {
            "sub": "did:privy:user_alpha_001",
            "aud": "cl_privy_app_123",
            "exp": 4_102_444_800,
        }
    )
    sync2 = c.post(
        "/api/v1/auth/privy-sync",
        json={
            "privy_user_id": "did:privy:user_alpha_001",
            "access_token": valid_jwt,
        },
    )
    assert sync2.status_code == 200
    b2 = sync2.json()
    assert b2["privy_verified"] is True
    assert b2["account"]["account_id"] == account_id
    assert b2["account"]["wallet_address"] == "0xAbCd1234567890efABcd1234567890EFabcd1234"

    token = b2["session_token"]
    auth_headers = {"Authorization": f"Bearer {token}"}

    # 4. GET / PUT /api/me exact Account contract
    me0 = c.get("/api/me", headers=auth_headers)
    assert me0.status_code == 200
    assert me0.json() == {
        "id": account_id,
        "email": "founder@privy.test",
        "profile": None,
        "wallets": [{"address": "0xAbCd1234567890efABcd1234567890EFabcd1234"}],
    }

    me1 = c.put("/api/me", headers=auth_headers, json={"username": "alice_founder"})
    assert me1.status_code == 200
    assert me1.json() == {
        "id": account_id,
        "email": "founder@privy.test",
        "profile": {"username": "alice_founder"},
        "wallets": [{"address": "0xAbCd1234567890efABcd1234567890EFabcd1234"}],
    }

    # 5. GET / PUT /api/companion exact Companion contract (and preserves wallet across restart)
    comp0 = c.get("/api/companion", headers=auth_headers)
    assert comp0.status_code == 200
    assert comp0.json() == {"companion": None}

    comp1 = c.put("/api/companion", headers=auth_headers, json={"name": "Nora"})
    assert comp1.status_code == 200
    c_data = comp1.json()["companion"]
    assert c_data["ai_id"].startswith("ai_")
    assert c_data["name"] == "Nora"
    assert c_data["appearance"] == "orb-monochrome"
    assert c_data["created_at"]
    assert c_data["updated_at"]

    # Fresh app instance recovers everything via both session token and Privy JWT
    c2 = TestClient(create_app())
    me_jwt = c2.get("/api/me", headers={"Authorization": f"Bearer {valid_jwt}"})
    assert me_jwt.status_code == 200
    assert me_jwt.json()["id"] == account_id
    assert me_jwt.json()["profile"] == {"username": "alice_founder"}
    assert me_jwt.json()["wallets"] == [{"address": "0xAbCd1234567890efABcd1234567890EFabcd1234"}]

    comp_after = c2.get("/api/companion", headers=auth_headers)
    assert comp_after.status_code == 200
    assert comp_after.json()["companion"]["name"] == "Nora"


def test_verification_fixes_followup_copy_get_search_stt_413_and_route_aliases(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test for real-world verification fixes across 6 subsystems."""
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")

    # 1. GET /api/v1/people/search?q=...&limit=5 works identically to POST
    r_search = client.get(
        "/api/v1/people/search",
        params={"q": "AI agent security founder", "limit": 5},
    )
    assert r_search.status_code == 200
    sbody = r_search.json()
    assert sbody["total_corpus"] >= 2174
    assert len(sbody["candidates"]) == 5
    assert "match_pct" in sbody["candidates"][0]
    assert sbody["candidates"][0]["reasons"]

    # 2. Invites: studio ?room= default join_url, copy_source, GET /api/v1/invites,
    #    and attempt_number=2 follow-up copy evolution + SQLite persistence
    inv1_resp = client.post(
        "/api/v1/invites/email",
        json={
            "room_id": "room-followup-verify",
            "topic": "Agent sandbox verification",
            "sender_name": "Alice",
            "twin_name": "Nora",
            "recipients": [
                {
                    "key": "anchorhead.ai|Perbhat Kumar",
                    "name": "Perbhat Kumar",
                }
            ],
        },
    )
    assert inv1_resp.status_code == 200
    inv1 = inv1_resp.json()["invites"][0]
    assert inv1["join_url"] == (
        "https://yinghe-cmyk.github.io/lokachat-twin-demo/studio/?room=room-followup-verify"
    )
    assert inv1["copy_source"] == "template"
    assert inv1["attempt_number"] == 1
    assert inv1["delivery_status"] == "queued_provider_unconfigured"

    list_root = client.get("/api/v1/invites", params={"room_id": "room-followup-verify"})
    assert list_root.status_code == 200
    assert list_root.json()["count"] == 1

    # Explicit follow-up attempt_number=2 evolves copy & persists
    inv2_resp = client.post(
        "/api/v1/invites/email",
        json={
            "room_id": "room-followup-verify",
            "topic": "Agent sandbox verification",
            "sender_name": "Alice",
            "twin_name": "Nora",
            "attempt_number": 2,
            "recipients": [
                {
                    "key": "anchorhead.ai|Perbhat Kumar",
                    "name": "Perbhat Kumar",
                }
            ],
        },
    )
    assert inv2_resp.status_code == 200
    assert inv2_resp.json()["sent_count"] == 1
    inv2 = inv2_resp.json()["invites"][0]
    assert inv2["deduplicated"] is False
    assert inv2["attempt_number"] == 2
    assert inv2["subject"] != inv1["subject"]
    assert inv2["body_preview"] != inv1["body_preview"]
    assert "!" not in inv2["subject"] and "!" not in inv2["body_preview"]

    persisted = client.get("/api/v1/invites", params={"room_id": "room-followup-verify"}).json()
    assert persisted["invites"][0]["attempt_number"] == 2

    # 3. Voice STT rejects >25MB with 413 even when OPENAI_API_KEY is unconfigured
    oversize_no_key = client.post(
        "/api/v1/voice/stt",
        headers={"Content-Length": str(26 * 1024 * 1024)},
        content=b"",
    )
    assert oversize_no_key.status_code == 413

    # 4. System integrations exposes consistent top-level readiness booleans
    integ = client.get("/api/v1/system/integrations").json()
    for flag in ("llm_ready", "tts_ready", "stt_ready", "realtime_voice_ready", "email_ready"):
        assert flag in integ and integ[flag] is False

    # 5. Route aliases: GET /api/v1/passport, POST /api/v1/calls, and Nostr ["r", room_id] tag
    p_alias = client.get("/api/v1/passport", params={"account_id": "alias-user"})
    assert p_alias.status_code == 200
    assert p_alias.json()["passport"]["tier"] == 0

    c_alias = client.post(
        "/api/v1/calls",
        json={"caller_name": "Peer", "callee_id": "alias-user", "topic": "Alias check"},
    )
    assert c_alias.status_code == 200
    assert c_alias.json()["status"] == "ringing"

    ev_pubkey = "b" * 64
    ev_ts = 1766700000
    ev_tags = [["r", "room-nostr-r-tag"]]
    ev_content = "opaque-ciphertext"
    ev_id = hashlib.sha256(
        json.dumps([0, ev_pubkey, ev_ts, 4, ev_tags, ev_content], separators=(",", ":")).encode()
    ).hexdigest()
    assert (
        client.post(
            "/api/v1/nostr/events",
            json={
                "id": ev_id,
                "pubkey": ev_pubkey,
                "created_at": ev_ts,
                "kind": 4,
                "tags": ev_tags,
                "content": ev_content,
            },
        ).status_code
        == 200
    )
    r_nostr = client.get("/api/v1/nostr/events", params={"room_id": "room-nostr-r-tag"})
    assert r_nostr.status_code == 200
    assert r_nostr.json()["count"] == 1


# ---------------------------------------------------------------------------
# 13. 1000x Boardy Intent Amplifier, Multi-Platform People Hunter & Matchmaker
# ---------------------------------------------------------------------------


def test_people_amplify_intent_heuristic_and_live_llm(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    # 1. Heuristic fallback when no LLM API key is configured
    r_heur = client.post(
        "/api/v1/people/amplify-intent",
        json={
            "raw_intent": "Find AI agent observability founders for a technical design partnership",
            "user_context": "Building real-time voice evals for multi-agent teams",
            "twin_name": "Nora",
            "deal_goal": "Design partner pilot + co-marketing",
        },
    )
    assert r_heur.status_code == 200
    hd = r_heur.json()
    assert hd["ok"] is True
    assert hd["amplified_by"] == "heuristic"
    assert hd["model_used"] == ""
    assert hd["headline"]
    assert hd["target_persona"]
    assert hd["deal_thesis"]
    assert 3 <= len(hd["must_have_signals"]) <= 5
    assert 2 <= len(hd["deal_breakers"]) <= 3
    assert len(hd["keywords"]) >= 3
    assert set(hd["platform_queries"].keys()) == {"x", "linkedin", "reddit", "github"}
    assert set(hd["xray_urls"].keys()) == {"x", "linkedin", "reddit", "github"}
    assert hd["xray_urls"]["x"].startswith("https://x.com/search?")
    assert hd["xray_urls"]["linkedin"].startswith("https://www.linkedin.com/search/results/people/")
    assert hd["xray_urls"]["reddit"].startswith("https://www.reddit.com/search/?")
    assert hd["xray_urls"]["github"].startswith("https://github.com/search?")

    # 2. Live LLM amplification via BYOK header
    class FakeAmplifyResp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            content = json.dumps(
                {
                    "headline": "AI Agent Observability & Eval Founders",
                    "target_persona": "Seed-to-Series-A CTOs shipping production LLM eval infra",
                    "deal_thesis": "Co-build deterministic voice-agent eval benchmarks",
                    "must_have_signals": [
                        "Shipped production agent tracing or eval SDK",
                        "Active open-source repo or developer docs",
                        "Hands-on technical founder or CTO",
                    ],
                    "deal_breakers": [
                        "Consulting agency without own product",
                        "No production LLM telemetry experience",
                    ],
                    "keywords": ["agent", "observability", "evals", "tracing", "mcp"],
                    "platform_queries": {
                        "x": "agent observability evals founder",
                        "linkedin": "LLM observability CTO Founder",
                        "reddit": "agent evaluation production tracing",
                        "github": "llm observability evals",
                    },
                }
            )
            return {"choices": [{"message": {"content": content}}]}

    monkeypatch.setattr(httpx, "post", lambda *a, **kw: FakeAmplifyResp())
    r_llm = client.post(
        "/api/v1/people/amplify-intent",
        headers={"X-DeepSeek-API-Key": "sk-ds-test-key"},
        json={
            "raw_intent": "Find AI agent observability founders",
            "twin_name": "Nora",
        },
    )
    assert r_llm.status_code == 200
    ld = r_llm.json()
    assert ld["amplified_by"] == "llm"
    assert ld["model_used"] == "deepseek/deepseek-chat"
    assert ld["headline"] == "AI Agent Observability & Eval Founders"
    assert len(ld["must_have_signals"]) == 3
    assert len(ld["deal_breakers"]) == 2
    assert "agent+observability" in ld["xray_urls"]["x"]


def test_people_hunt_corpus_pagination_exclude_and_mocked_live_sources(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    # 1. Fast path with live_web=False: corpus pagination + exclude_keys dedup
    p1 = client.post(
        "/api/v1/people/hunt",
        json={
            "query": "AI agents infrastructure",
            "platforms": ["corpus", "github", "reddit"],
            "limit": 6,
            "page": 1,
            "live_web": False,
        },
    )
    assert p1.status_code == 200
    b1 = p1.json()
    assert b1["page"] == 1
    assert b1["total_corpus"] >= 29
    assert len(b1["candidates"]) == 6
    assert b1["has_more"] is True
    assert b1["source_status"]["corpus"] == "ok"
    assert b1["source_status"]["github"] == "disabled"
    assert b1["source_status"]["reddit"] == "disabled"
    assert all(c["source_platform"] == "corpus" for c in b1["candidates"])
    assert all(c["discovery_mode"] == "verified_corpus" for c in b1["candidates"])
    keys_p1 = [c["key"] for c in b1["candidates"]]

    p2 = client.post(
        "/api/v1/people/hunt",
        json={
            "query": "AI agents infrastructure",
            "platforms": ["corpus"],
            "limit": 6,
            "page": 2,
            "exclude_keys": keys_p1,
            "live_web": False,
        },
    )
    assert p2.status_code == 200
    b2 = p2.json()
    assert len(b2["candidates"]) == 6
    keys_p2 = [c["key"] for c in b2["candidates"]]
    assert set(keys_p1).isdisjoint(set(keys_p2))

    # 2. Mocked live GitHub + Reddit + X/LinkedIn (Tavily) concurrent sourcing & dedup
    class FakeHTTPResp:
        def __init__(self, status_code: int, json_data: Any = None, text: str = "") -> None:
            self.status_code = status_code
            self._json = json_data
            self.text = text

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError(
                    "mock error",
                    request=httpx.Request("GET", "https://mock.local"),
                    response=httpx.Response(self.status_code),
                )

        def json(self) -> Any:
            return self._json

    def fake_get(url: str, *args: Any, **kwargs: Any) -> FakeHTTPResp:
        if url == "https://api.github.com/search/users":
            return FakeHTTPResp(
                200,
                {
                    "items": [
                        {"login": "evalbuilder", "html_url": "https://github.com/evalbuilder"},
                    ]
                },
            )
        if url == "https://api.github.com/users/evalbuilder":
            return FakeHTTPResp(
                200,
                {
                    "login": "evalbuilder",
                    "name": "Maya Lin",
                    "bio": "Building deterministic AI agent eval harnesses and MCP sandboxes",
                    "company": "@EvalForge",
                    "location": "San Francisco",
                    "avatar_url": "https://avatars.githubusercontent.com/u/12345",
                    "html_url": "https://github.com/evalbuilder",
                    "blog": "https://evalforge.dev",
                    "twitter_username": "mayalin_ai",
                    "email": "maya@evalforge.dev",
                    "followers": 840,
                    "public_repos": 42,
                },
            )
        if url == "https://www.reddit.com/search.json":
            return FakeHTTPResp(
                200,
                {
                    "data": {
                        "children": [
                            {
                                "data": {
                                    "author": "[deleted]",
                                    "title": "Removed",
                                    "subreddit": "AI",
                                }
                            },
                            {
                                "data": {
                                    "author": "AutoModerator",
                                    "title": "Weekly thread",
                                    "subreddit": "LocalLLaMA",
                                }
                            },
                            {
                                "data": {
                                    "author": "helper_bot",
                                    "title": "Bot summary",
                                    "subreddit": "LocalLLaMA",
                                }
                            },
                            {
                                "data": {
                                    "author": "agent_architect_sf",
                                    "subreddit": "LocalLLaMA",
                                    "title": (
                                        "Shipping production multi-agent evals with "
                                        "sub-200ms latency"
                                    ),
                                    "selftext": (
                                        "We benchmarked 400 agent runs in Docker sandboxes."
                                    ),
                                    "permalink": "/r/LocalLLaMA/comments/abc123/agent_evals/",
                                }
                            },
                        ]
                    }
                },
            )
        return FakeHTTPResp(404, {})

    def fake_post(url: str, *args: Any, **kwargs: Any) -> FakeHTTPResp:
        if url == "https://api.tavily.com/search":
            q = str((kwargs.get("json") or {}).get("query", ""))
            if "site:x.com" in q:
                return FakeHTTPResp(
                    200,
                    {
                        "results": [
                            # Duplicate X handle with GitHub user -> should be deduplicated
                            {
                                "url": "https://x.com/mayalin_ai",
                                "title": "Maya Lin (@mayalin_ai) / X",
                                "content": "Founder at EvalForge building agent evals",
                            },
                            {
                                "url": "https://x.com/soren_agents",
                                "title": "Soren Vance (@soren_agents) / X",
                                "content": "Co-founder shipping autonomous voice agent infra.",
                            },
                        ]
                    },
                )
            if "site:linkedin.com/in" in q:
                return FakeHTTPResp(
                    200,
                    {
                        "results": [
                            {
                                "url": "https://www.linkedin.com/in/elena-korsak-ai",
                                "title": "Elena Korsak - CTO - VectorMesh | LinkedIn",
                                "content": "Building enterprise AI agent observability pipelines.",
                            }
                        ]
                    },
                )
        return FakeHTTPResp(404, {})

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(httpx, "post", fake_post)

    live_resp = client.post(
        "/api/v1/people/hunt",
        headers={"X-Tavily-API-Key": "tvly-test-key"},
        json={
            "query": "AI agent evals",
            "platforms": ["corpus", "github", "reddit", "x", "linkedin"],
            "limit": 15,
            "page": 1,
            "live_web": True,
        },
    )
    assert live_resp.status_code == 200
    lb = live_resp.json()
    assert lb["source_status"] == {
        "corpus": "ok",
        "github": "ok",
        "reddit": "ok",
        "x": "ok",
        "linkedin": "ok",
    }
    by_key = {c["key"]: c for c in lb["candidates"]}

    # GitHub live hydration verified
    assert "github:evalbuilder" in by_key
    gh_cand = by_key["github:evalbuilder"]
    assert gh_cand["name"] == "Maya Lin"
    assert gh_cand["org"] == "EvalForge"
    assert gh_cand["domain"] == "evalforge.dev"
    assert gh_cand["github_url"] == "https://github.com/evalbuilder"
    assert gh_cand["twitter_url"] == "https://x.com/mayalin_ai"
    assert gh_cand["email"] == "maya@evalforge.dev"
    assert gh_cand["source_platform"] == "github"
    assert gh_cand["discovery_mode"] == "live_api"

    # Reddit live author extracted & deleted/AutoModerator/bots skipped
    assert "reddit:agent_architect_sf" in by_key
    rd_cand = by_key["reddit:agent_architect_sf"]
    assert rd_cand["reddit_url"] == "https://www.reddit.com/user/agent_architect_sf"
    assert "r/LocalLLaMA" in rd_cand["bio"]
    assert "abc123" in rd_cand["evidence_snippet"]
    assert rd_cand["source_platform"] == "reddit"
    assert rd_cand["discovery_mode"] == "live_api"
    assert not any(k.startswith("reddit:automoderator") for k in by_key)
    assert not any(k.startswith("reddit:helper_bot") for k in by_key)

    # Live X + LinkedIn extracted and duplicate @mayalin_ai deduplicated
    assert "x:soren_agents" in by_key
    assert by_key["x:soren_agents"]["discovery_mode"] == "live_web"
    assert "x:mayalin_ai" not in by_key  # deduplicated against GitHub candidate's twitter_url
    assert "linkedin:elena-korsak-ai" in by_key
    assert by_key["linkedin:elena-korsak-ai"]["linkedin_url"] == (
        "https://www.linkedin.com/in/elena-korsak-ai"
    )
    assert lb["counts_by_platform"]["github"] == 1
    assert lb["counts_by_platform"]["reddit"] == 1
    assert lb["counts_by_platform"]["x"] >= 1
    assert lb["counts_by_platform"]["linkedin"] >= 1


def test_matchmaker_prechat_honest_unconfigured_and_live_orderbook_persistence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import httpx

    db_file = tmp_path / "matchmaker_orderbook.db"
    monkeypatch.setenv("LOKA_SQLITE_PATH", str(db_file))
    c1 = TestClient(create_app())

    my_twin = {
        "name": "Nora",
        "owner_name": "Alice",
        "bio": "Founder building real-time multi-agent voice rooms",
        "offer": "Production eval dataset + co-launch distribution",
        "criteria": "Hands-on technical founder shipping production agent infra",
    }
    cand_strong = {
        "key": "anchorhead.ai|Perbhat Kumar",
        "name": "Perbhat Kumar",
        "role": "Founder/CEO",
        "org": "Anchorhead",
        "bio": "Building custom evals for AI product teams.",
        "company_description": "Domain-expert custom evals for agent teams.",
        "twitter_url": "https://x.com/perbhatk",
        "linkedin_url": "https://www.linkedin.com/in/perbhat",
        "domain": "anchorhead.ai",
        "source_platform": "corpus",
    }

    # 1. Zero-Fake strict check: unconfigured LLM returns HTTP 200 with requires_api_key=True
    unconf = c1.post(
        "/api/v1/matchmaker/prechat",
        json={
            "intent": "Find an evals founder for design partnership",
            "deal_goal": "Shared benchmark launch",
            "my_twin": my_twin,
            "candidate": cand_strong,
            "rounds": 4,
        },
    )
    assert unconf.status_code == 200
    ub = unconf.json()
    assert ub["ok"] is False
    assert ub["requires_api_key"] is True
    assert ub["mode"] == "unconfigured"
    assert ub["turns"] == []
    assert ub["assessment"] is None

    unconf_batch = c1.post(
        "/api/v1/matchmaker/batch-prechat",
        json={
            "intent": "Find an evals founder",
            "my_twin": my_twin,
            "candidates": [cand_strong],
        },
    )
    assert unconf_batch.status_code == 200
    assert unconf_batch.json()["requires_api_key"] is True
    assert unconf_batch.json()["orderbook"] == []

    # 2. Mocked live LLM for 4-round Twin-to-Twin prechat + synthesis + SQLite persistence
    def fake_llm_post(url: str, *args: Any, **kwargs: Any) -> Any:
        body = kwargs.get("json") or {}
        messages = body.get("messages") or []
        sys_msg = str(messages[0].get("content", "")) if messages else ""
        user_msg = str(messages[-1].get("content", "")) if messages else ""

        class Resp:
            status_code = 200

            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict[str, Any]:
                if "Deal Matchmaker Evaluator" in sys_msg:
                    if "LowFit" in user_msg:
                        score, verdict = 34, "pass"
                    elif "MidFit" in user_msg:
                        score, verdict = 68, "worth_exploring"
                    else:
                        score, verdict = 91, "strong_match"
                    payload = {
                        "mutual_fit_score": score,
                        "verdict": verdict,
                        "synergy_summary": (
                            "Direct overlap on deterministic voice-agent eval benchmarks."
                        ),
                        "objections_resolved": ["Confirmed low-friction 15-min technical scope."],
                        "open_questions": ["Exact latency budget for live voice traces?"],
                        "recommended_channel": "x",
                        "warm_intro_subject": "Alice <> Perbhat — eval benchmark sync",
                        "warm_intro_email": (
                            "Hi Perbhat, Nora and your Twin aligned on a 15-min "
                            "eval benchmark test."
                        ),
                        "warm_intro_x_dm": (
                            "Perbhat — our Twins aligned on deterministic voice-agent evals."
                        ),
                        "warm_intro_linkedin_dm": (
                            "Hi Perbhat, our Twins surfaced strong overlap on custom agent evals."
                        ),
                        "warm_intro_reddit_dm": (
                            "Hey Perbhat, our Twins checked overlap on custom agent evals."
                        ),
                    }
                    return {"choices": [{"message": {"content": json.dumps(payload)}}]}
                if "Round 1 opening" in user_msg:
                    return {
                        "choices": [
                            {
                                "message": {
                                    "content": (
                                        "Alice is shipping multi-agent voice rooms; would a "
                                        "shared eval trace dataset help Anchorhead?"
                                    )
                                }
                            }
                        ]
                    }
                if "Round 2 response" in user_msg:
                    return {
                        "choices": [
                            {
                                "message": {
                                    "content": (
                                        "Only worth 15 minutes if real production traces are ready."
                                    )
                                }
                            }
                        ]
                    }
                if "Round 3 follow-up" in user_msg:
                    return {
                        "choices": [
                            {
                                "message": {
                                    "content": (
                                        "We already have 500 anonymized voice failure traces ready."
                                    )
                                }
                            }
                        ]
                    }
                return {
                    "choices": [
                        {
                            "message": {
                                "content": "Strong match — best channel is a concise X DM."
                            }
                        }
                    ]
                }

        return Resp()

    monkeypatch.setattr(httpx, "post", fake_llm_post)

    live_pre = c1.post(
        "/api/v1/matchmaker/prechat",
        headers={"X-OpenAI-API-Key": "sk-test-matchmaker"},
        json={
            "intent": "Find an evals founder for design partnership",
            "deal_goal": "Shared benchmark launch",
            "my_twin": my_twin,
            "candidate": cand_strong,
            "rounds": 4,
            "room_url": "https://loka.chat/rooms/eval-sync",
        },
    )
    assert live_pre.status_code == 200
    pb = live_pre.json()
    assert pb["ok"] is True
    assert pb["requires_api_key"] is False
    assert pb["mode"] == "live_llm"
    assert pb["session_id"].startswith("pre_")
    assert pb["model_used"] == "openai/gpt-4o-mini"
    assert len(pb["turns"]) == 4
    assert [t["speaker"] for t in pb["turns"]] == [
        "my_twin",
        "target_twin",
        "my_twin",
        "target_twin",
    ]
    assert [t["round"] for t in pb["turns"]] == [1, 2, 3, 4]
    assess = pb["assessment"]
    assert assess["mutual_fit_score"] == 91
    assert assess["verdict"] == "strong_match"
    assert assess["recommended_channel"] == "x"
    assert assess["objections_resolved"]
    assert assess["open_questions"]
    for field in (
        "synergy_summary",
        "warm_intro_subject",
        "warm_intro_email",
        "warm_intro_x_dm",
        "warm_intro_linkedin_dm",
        "warm_intro_reddit_dm",
    ):
        assert assess[field]

    # 3. Batch prechat concurrent Deal Match Orderbook sorting (Strong Match -> Worth -> Pass)
    cand_low = {
        "key": "low.io|LowFit Operator",
        "name": "LowFit Operator",
        "role": "Advisor",
        "org": "LowCorp",
        "email": "low@low.io",
        "source_platform": "linkedin",
    }
    cand_mid = {
        "key": "mid.ai|MidFit Builder",
        "name": "MidFit Builder",
        "role": "CTO",
        "org": "MidLab",
        "linkedin_url": "https://www.linkedin.com/in/midfit",
        "source_platform": "github",
    }
    batch_resp = c1.post(
        "/api/v1/matchmaker/batch-prechat",
        headers={"X-OpenAI-API-Key": "sk-test-matchmaker"},
        json={
            "intent": "Find an evals design partner",
            "my_twin": my_twin,
            "candidates": [cand_low, cand_mid, cand_strong],
            "rounds": 2,
        },
    )
    assert batch_resp.status_code == 200
    bb = batch_resp.json()
    assert bb["ok"] is True
    assert bb["requires_api_key"] is False
    assert bb["total"] == 3
    assert bb["strong_matches"] == 1
    orderbook = bb["orderbook"]
    assert [e["assessment"]["mutual_fit_score"] for e in orderbook] == [91, 68, 34]
    assert [e["assessment"]["verdict"] for e in orderbook] == [
        "strong_match",
        "worth_exploring",
        "pass",
    ]
    # Channel fallback check: cand_mid only has linkedin_url, so recommended_channel falls back
    assert orderbook[1]["assessment"]["recommended_channel"] == "linkedin"
    # cand_low only has email, so recommended_channel falls back to email
    assert orderbook[2]["assessment"]["recommended_channel"] == "email"

    # 4. GET /api/v1/matchmaker/sessions persists across process restarts (SQLite WAL)
    c2 = TestClient(create_app())
    sess_resp = c2.get("/api/v1/matchmaker/sessions", params={"limit": 10})
    assert sess_resp.status_code == 200
    sb = sess_resp.json()
    assert sb["ok"] is True
    assert sb["count"] == 4  # 1 single prechat + 3 from batch-prechat
    assert len(sb["sessions"]) == 4
    # Verify newest-first ordering
    timestamps = [s["created_at"] for s in sb["sessions"]]
    assert timestamps == sorted(timestamps, reverse=True)


def test_audit_fixes_defensive_profiles_graph_alias_short_queries_and_ollama_headers(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from loka_api.extensions.llm_gateway import resolve_llm_from_headers

    # 1. resolve_llm_from_headers supports ollama without requiring an API key
    ollama_target = resolve_llm_from_headers({"X-LLM-Provider": "ollama"})
    assert ollama_target is not None
    assert ollama_target[0] == "ollama"
    assert ollama_target[1] == ""
    assert ollama_target[2] == "http://127.0.0.1:11434/v1"
    assert ollama_target[3]

    # 2. "graph" platform alias maps cleanly to "corpus" AND consecutive exclude_keys
    #    never skips unseen items (indices 6..9) when page increments
    all_12 = client.post(
        "/api/v1/people/hunt",
        json={
            "query": "AI agents",
            "platforms": ["graph"],
            "limit": 12,
            "page": 1,
            "live_web": False,
        },
    )
    assert all_12.status_code == 200
    all_keys = [c["key"] for c in all_12.json()["candidates"]]
    assert len(all_keys) == 12
    assert all_12.json()["source_status"]["corpus"] == "ok"

    # Simulate partial exclude (only first 4 items) on page=2: must return starting at index 4!
    partial_p2 = client.post(
        "/api/v1/people/hunt",
        json={
            "query": "AI agents",
            "platforms": ["graph"],
            "limit": 4,
            "page": 2,
            "exclude_keys": all_keys[:4],
            "live_web": False,
        },
    )
    assert partial_p2.status_code == 200
    p2_keys = [c["key"] for c in partial_p2.json()["candidates"]]
    assert p2_keys == all_keys[4:8]

    # 3. Long 12-word intent query is distilled to 2-3 sharpest keywords for GitHub & Reddit
    captured_queries: dict[str, str] = {}

    class FakeResp:
        status_code = 200

        def json(self) -> dict[str, Any]:
            return {"items": [], "data": {"children": []}}

    def fake_get(url: str, *args: Any, **kwargs: Any) -> FakeResp:
        params = kwargs.get("params") or {}
        if "api.github.com/search/users" in url:
            captured_queries["github"] = str(params.get("q", ""))
        elif "reddit.com/search.json" in url:
            captured_queries["reddit"] = str(params.get("q", ""))
        return FakeResp()

    monkeypatch.setattr(httpx, "get", fake_get)
    long_q = (
        "Find experienced SaaS fintech startup founders building real-time "
        "payments infrastructure for a technical design partnership"
    )
    r_long = client.post(
        "/api/v1/people/hunt",
        json={"query": long_q, "platforms": ["github", "reddit"], "limit": 6, "live_web": True},
    )
    assert r_long.status_code == 200
    assert 1 <= len(captured_queries["github"].split()) <= 3
    assert 1 <= len(captured_queries["reddit"].split()) <= 3

    # 4. Defensive MyTwinProfile (omitted/empty owner_name) + CandidateProfile (organization alias,
    #    None social URLs) + turns include both `content` and `message`
    class FakeOllamaResp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "mutual_fit_score": 82,
                                    "verdict": "strong_match",
                                    "synergy_summary": "Strong fintech payments overlap.",
                                    "recommended_channel": "email",
                                }
                            )
                        }
                    }
                ]
            }

    monkeypatch.setattr(httpx, "post", lambda *a, **kw: FakeOllamaResp())
    r_def = client.post(
        "/api/v1/matchmaker/prechat",
        headers={"X-LLM-Provider": "ollama", "X-LLM-Model": "llama3.2"},
        json={
            "intent": "Payments design partner",
            "my_twin": {"name": "Nora", "owner_name": ""},
            "candidate": {
                "key": "pay.dev|Sam",
                "name": "Sam",
                "organization": "PayFlow",
                "twitter_url": None,
                "linkedin_url": None,
                "reddit_url": None,
                "github_url": None,
                "email": "sam@pay.dev",
            },
            "rounds": 2,
        },
    )
    assert r_def.status_code == 200
    db = r_def.json()
    assert db["ok"] is True
    assert db["my_twin"]["owner_name"] == "Founder"
    assert db["candidate"]["org"] == "PayFlow"
    assert db["candidate"]["twitter_url"] == ""
    assert len(db["turns"]) == 2
    assert all(
        "content" in t and "message" in t and t["content"] == t["message"] for t in db["turns"]
    )


def test_people_hunt_100x_swarm_fanout_repo_owners_and_report(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    gh_user_calls: list[str] = []
    gh_repo_calls: list[str] = []
    reddit_calls: list[str] = []
    tavily_calls: list[str] = []

    class FakeResp:
        def __init__(self, status_code: int, payload: Any) -> None:
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Any:
            return self._payload

    def fake_get(url: str, *args: Any, **kwargs: Any) -> FakeResp:
        params = kwargs.get("params") or {}
        q = str(params.get("q", ""))
        if url == "https://api.github.com/search/users":
            gh_user_calls.append(q)
            if len(gh_user_calls) == 1:
                return FakeResp(200, {"items": [{"login": "voicefounder1"}]})
            return FakeResp(200, {"items": [{"login": "voicebuilder2"}]})
        if url == "https://api.github.com/search/repositories":
            gh_repo_calls.append(q)
            return FakeResp(
                200,
                {
                    "items": [
                        {
                            "full_name": "repoowner3/voice-eval-kit",
                            "stargazers_count": 2400,
                            "description": "Deterministic voice agent evals",
                            "owner": {"login": "repoowner3", "type": "User"},
                        },
                        {
                            "full_name": "someorg/ignored-org-repo",
                            "stargazers_count": 5000,
                            "owner": {"login": "someorg", "type": "Organization"},
                        },
                    ]
                },
            )
        if url.startswith("https://api.github.com/users/"):
            login = url.rsplit("/", 1)[-1]
            return FakeResp(
                200,
                {
                    "login": login,
                    "name": f"Dev {login}",
                    "bio": f"Shipping voice AI agents ({login})",
                    "company": f"@{login}Labs",
                    "html_url": f"https://github.com/{login}",
                    "avatar_url": f"https://avatars.githubusercontent.com/{login}",
                    "blog": f"https://{login}.dev",
                    "twitter_username": f"{login}_x",
                    "followers": 420,
                    "public_repos": 18,
                },
            )
        if url == "https://www.reddit.com/search.json":
            reddit_calls.append(q)
            idx = len(reddit_calls)
            return FakeResp(
                200,
                {
                    "data": {
                        "children": [
                            {
                                "data": {
                                    "author": f"reddit_builder_{idx}",
                                    "subreddit": "LocalLLaMA",
                                    "title": f"Voice agent latency tips #{idx}",
                                    "selftext": "Real benchmarks from production calls.",
                                    "permalink": f"/r/LocalLLaMA/comments/t{idx}/voice/",
                                }
                            }
                        ]
                    }
                },
            )
        return FakeResp(404, {})

    def fake_post(url: str, *args: Any, **kwargs: Any) -> FakeResp:
        if url == "https://api.tavily.com/search":
            q = str((kwargs.get("json") or {}).get("query", ""))
            tavily_calls.append(q)
            idx = len(tavily_calls)
            if "site:x.com" in q:
                return FakeResp(
                    200,
                    {
                        "results": [
                            {
                                "url": f"https://x.com/xbuilder_{idx}",
                                "title": f"X Builder {idx} (@xbuilder_{idx}) / X",
                                "content": "Building real-time AI voice agents.",
                            }
                        ]
                    },
                )
            if "site:linkedin.com/in" in q:
                return FakeResp(
                    200,
                    {
                        "results": [
                            {
                                "url": f"https://www.linkedin.com/in/li-builder-{idx}",
                                "title": f"LI Builder {idx} - Founder - VoiceLab | LinkedIn",
                                "content": "Scaling enterprise voice AI pipelines.",
                            }
                        ]
                    },
                )
        return FakeResp(404, {})

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(httpx, "post", fake_post)

    resp = client.post(
        "/api/v1/people/hunt",
        headers={"X-Tavily-API-Key": "tvly-swarm-100x"},
        json={
            "query": "AI voice agents",
            "platforms": ["corpus", "x", "linkedin", "reddit", "github"],
            "limit": 12,
            "page": 1,
            "live_web": True,
            "swarm_mode": "100x",
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    # Auto-scaled limit in 100x mode returns up to 40+ candidates
    assert len(body["candidates"]) >= 29
    by_key = {c["key"]: c for c in body["candidates"]}

    # GitHub 100x fan-out ran both user searches AND repo owner harvesting (skipping Organization)
    assert len(gh_user_calls) == 2
    assert len(gh_repo_calls) == 1
    assert "github:voicefounder1" in by_key
    assert "github:voicebuilder2" in by_key
    assert "github:repoowner3" in by_key
    assert "github:someorg" not in by_key
    assert "voice-eval-kit" in by_key["github:repoowner3"]["evidence_snippet"]
    assert by_key["github:repoowner3"]["twitter_url"] == "https://x.com/repoowner3_x"

    # Reddit & X/LinkedIn ran multi-angle fan-out queries
    assert len(reddit_calls) >= 2
    assert len(tavily_calls) >= 4

    # Verify transparent swarm_report schema & telemetry
    sr = body["swarm_report"]
    assert sr["mode"] == "100x"
    assert sr["queries_executed"] >= 10
    assert sr["candidates_scanned"] >= body["total_corpus"]
    assert sr["candidates_returned"] == len(body["candidates"])

    rc = sr["reachable_channels"]
    assert set(rc.keys()) == {"x", "linkedin", "github", "reddit", "email_domain"}
    assert rc["github"] >= 3
    assert rc["reddit"] >= 2
    assert rc["x"] >= 3
    assert rc["linkedin"] >= 2

    matrix = sr["platform_matrix"]
    assert len(matrix) == 16  # 4 angles x 4 platforms in 100x mode
    assert {m["platform"] for m in matrix} == {"x", "linkedin", "reddit", "github"}
    for row in matrix:
        for field in (
            "platform",
            "label",
            "angle",
            "query",
            "url",
            "reachable_count",
            "live_hits",
            "status",
        ):
            assert field in row
        assert row["url"].startswith("https://")


def test_matchmaker_double_opt_in_decisions_and_3_stage_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import httpx

    db_file = tmp_path / "pipeline_opt_in.db"
    monkeypatch.setenv("LOKA_SQLITE_PATH", str(db_file))
    c1 = TestClient(create_app())

    class FakeLLMResp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "mutual_fit_score": 86,
                                    "verdict": "strong_match",
                                    "synergy_summary": "High alignment on agentic voice workflows.",
                                    "recommended_channel": "x",
                                }
                            )
                        }
                    }
                ]
            }

    monkeypatch.setattr(httpx, "post", lambda *a, **kw: FakeLLMResp())

    my_twin = {"name": "Nora", "owner_name": "Alice"}
    batch = c1.post(
        "/api/v1/matchmaker/batch-prechat",
        headers={"X-OpenAI-API-Key": "sk-pipeline-test"},
        json={
            "intent": "Find voice agent founders",
            "my_twin": my_twin,
            "candidates": [
                {
                    "key": "cand1.ai|Alpha",
                    "name": "Alpha",
                    "org": "AlphaAI",
                    "twitter_url": "https://x.com/alpha_ai",
                },
                {
                    "key": "cand2.ai|Beta",
                    "name": "Beta",
                    "org": "BetaAI",
                    "linkedin_url": "https://www.linkedin.com/in/beta-ai",
                },
                {
                    "key": "cand3.ai|Gamma",
                    "name": "Gamma",
                    "org": "GammaAI",
                    "email": "gamma@cand3.ai",
                },
            ],
            "rounds": 2,
        },
    )
    assert batch.status_code == 200
    orderbook = batch.json()["orderbook"]
    assert len(orderbook) == 3
    assert all(entry["decision_status"] == "pending_review" for entry in orderbook)

    sid_a = orderbook[0]["session_id"]
    sid_b = orderbook[1]["session_id"]
    sid_c = orderbook[2]["session_id"]

    # Initial 3-stage pipeline: all 3 awaiting_decision
    p0 = c1.get("/api/v1/matchmaker/pipeline").json()
    assert p0["ok"] is True
    assert p0["counts"] == {
        "awaiting_decision": 3,
        "matched_connected": 0,
        "passed": 0,
        "total": 3,
    }

    # 1. Approve sid_a via alias "approve" -> "approved", then move to "connected" w/ outreach_sent
    d1 = c1.post(
        f"/api/v1/matchmaker/sessions/{sid_a}/decision",
        json={"decision": "approve", "channel": "x", "note": "Great eval overlap"},
    )
    assert d1.status_code == 200
    s1 = d1.json()["session"]
    assert s1["decision_status"] == "approved"
    assert s1["approved_channel"] == "x"
    assert s1["decision_note"] == "Great eval overlap"
    assert s1["outreach_sent_at"] == ""

    d2 = c1.post(
        f"/api/v1/matchmaker/sessions/{sid_a}/decision",
        json={"decision": "connect", "outreach_sent": True},
    )
    assert d2.status_code == 200
    s2 = d2.json()["session"]
    assert s2["decision_status"] == "connected"
    assert s2["approved_channel"] == "x"  # preserved from prior approval
    assert s2["outreach_sent_at"] != ""

    # 2. Pass sid_b via alias "pass" -> "passed"
    d3 = c1.post(
        f"/api/v1/matchmaker/sessions/{sid_b}/decision",
        json={"decision": "pass", "note": "Wrong stage"},
    )
    assert d3.status_code == 200
    assert d3.json()["session"]["decision_status"] == "passed"

    # 3. Unknown session -> 404; invalid decision -> 400
    missing = c1.post(
        "/api/v1/matchmaker/sessions/pre_nonexistent/decision",
        json={"decision": "approved"},
    )
    assert missing.status_code == 404

    bad_dec = c1.post(
        f"/api/v1/matchmaker/sessions/{sid_c}/decision",
        json={"decision": "unknown_status"},
    )
    assert bad_dec.status_code == 400

    # 4. Reload fresh app on same SQLite DB and verify 3-stage pipeline persistence
    c2 = TestClient(create_app())
    p1 = c2.get("/api/v1/matchmaker/pipeline", params={"limit": 50}).json()
    assert p1["ok"] is True
    assert p1["counts"] == {
        "awaiting_decision": 1,
        "matched_connected": 1,
        "passed": 1,
        "total": 3,
    }
    assert [s["session_id"] for s in p1["awaiting_decision"]] == [sid_c]
    assert [s["session_id"] for s in p1["matched_connected"]] == [sid_a]
    assert p1["matched_connected"][0]["decision_status"] == "connected"
    assert p1["matched_connected"][0]["approved_channel"] == "x"
    assert [s["session_id"] for s in p1["passed"]] == [sid_b]


def test_auth_sms_otp_send_verify_twilio_strict_and_replay_protection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import httpx

    db_file = tmp_path / "sms_auth.db"
    monkeypatch.setenv("LOKA_SQLITE_PATH", str(db_file))
    c1 = TestClient(create_app())

    # 1. Invalid email or invalid phone rejected with 422
    bad_email = c1.post(
        "/api/v1/auth/send-sms-code",
        json={"email": "not-an-email", "phone": "+1 415-555-1234"},
    )
    assert bad_email.status_code == 422

    bad_phone = c1.post(
        "/api/v1/auth/send-sms-code",
        json={"email": "founder@loka.chat", "phone": "abc-123"},
    )
    assert bad_phone.status_code == 422

    # 2. Local dev_fallback when no SMS gateway configured (supports country_code + local digits)
    dev_send = c1.post(
        "/api/v1/auth/send-sms-code",
        json={
            "email": "Founder.SMS@Loka.Chat",
            "phone": "138-0013-8000",
            "country_code": "+86",
        },
    )
    assert dev_send.status_code == 200
    sb = dev_send.json()
    assert sb["ok"] is True
    assert sb["email"] == "founder.sms@loka.chat"
    assert sb["phone"] == "+8613800138000"
    assert sb["delivery_status"] == "dev_fallback"
    assert sb["provider"] == "local_dev"
    assert sb["expires_in"] == 600
    dev_code = sb["dev_code"]
    assert isinstance(dev_code, str) and len(dev_code) == 6 and dev_code.isdigit()

    # 3. Wrong code returns 400 and increments attempt counter in SQLite
    wrong_code = "000000" if dev_code != "000000" else "999999"
    bad_verify = c1.post(
        "/api/v1/auth/verify-sms-code",
        json={
            "email": "founder.sms@loka.chat",
            "phone": "13800138000",
            "country_code": "+86",
            "code": wrong_code,
        },
    )
    assert bad_verify.status_code == 400
    latest_otp = c1.app.state.ext_store.get_latest_sms_otp("+8613800138000")  # type: ignore[union-attr]
    assert latest_otp is not None
    assert latest_otp["attempts"] == 1
    assert latest_otp["consumed"] is False

    # 4. Correct code verifies, consumes OTP, persists email+phone+phone_verified, issues Bearer
    ok_verify = c1.post(
        "/api/v1/auth/verify-sms-code",
        json={
            "email": "founder.sms@loka.chat",
            "phone": "+86 138 0013 8000",
            "code": dev_code,
            "nostr_pubkey": "npub1smsverified",
        },
    )
    assert ok_verify.status_code == 200
    vb = ok_verify.json()
    assert vb["ok"] is True
    assert vb["session_token"]
    acc = vb["account"]
    assert acc["email"] == "founder.sms@loka.chat"
    assert acc["phone"] == "+8613800138000"
    assert acc["phone_verified"] is True
    assert acc["phone_verified_at"]
    assert acc["nostr_pubkey"] == "npub1smsverified"

    # Replay of consumed SMS OTP is strictly blocked
    replay = c1.post(
        "/api/v1/auth/verify-sms-code",
        json={
            "email": "founder.sms@loka.chat",
            "phone": "+8613800138000",
            "code": dev_code,
        },
    )
    assert replay.status_code == 400

    # Reload fresh app on SQLite and confirm Bearer session returns persisted phone_verified
    c2 = TestClient(create_app())
    me = c2.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {vb['session_token']}"},
    )
    assert me.status_code == 200
    assert me.json()["user"]["phone"] == "+8613800138000"
    assert me.json()["user"]["phone_verified"] is True

    # 5. LOKA_STRICT_SMS=1 returns honest HTTP 503 when no SMS gateway is configured
    monkeypatch.setenv("LOKA_STRICT_SMS", "1")
    strict_resp = c2.post(
        "/api/v1/auth/send-sms-code",
        json={"email": "strict@loka.chat", "phone": "+1 415-555-9999"},
    )
    assert strict_resp.status_code == 503
    assert strict_resp.json()["delivery_status"] == "sms_provider_not_configured"
    monkeypatch.delenv("LOKA_STRICT_SMS", raising=False)

    # 6. Mocked Twilio SMS delivery hides dev_code (None) and sends real form payload
    twilio_calls: list[dict[str, Any]] = []

    class FakeTwilioResp:
        status_code = 201

        def raise_for_status(self) -> None:
            return None

    def fake_twilio_post(url: str, *args: Any, **kwargs: Any) -> FakeTwilioResp:
        twilio_calls.append({"url": url, "auth": kwargs.get("auth"), "data": kwargs.get("data")})
        return FakeTwilioResp()

    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC_TEST_SID")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "twilio-secret-token")
    monkeypatch.setenv("TWILIO_FROM_NUMBER", "+14155550000")
    monkeypatch.setattr(httpx, "post", fake_twilio_post)

    tw_send = c2.post(
        "/api/v1/auth/send-sms-code",
        json={"email": "carrier@loka.chat", "phone": "+1 (415) 555-1234"},
    )
    assert tw_send.status_code == 200
    twb = tw_send.json()
    assert twb["ok"] is True
    assert twb["delivery_status"] == "sent"
    assert twb["provider"] == "twilio"
    assert twb["dev_code"] is None
    assert len(twilio_calls) == 1
    assert twilio_calls[0]["url"] == (
        "https://api.twilio.com/2010-04-01/Accounts/AC_TEST_SID/Messages.json"
    )
    assert twilio_calls[0]["data"]["To"] == "+14155551234"
    assert twilio_calls[0]["data"]["From"] == "+14155550000"
    assert "[LokaChat]" in twilio_calls[0]["data"]["Body"]


# ---------------------------------------------------------------------------
# 16. Intent Card Axiom Interventions & 5-Person Calibration Trial
# ---------------------------------------------------------------------------


def test_intent_interventions_seven_categories_far_direction_and_filtering(
    client: TestClient,
) -> None:
    expected_categories = {
        "change_person",
        "change_order",
        "change_terms",
        "change_story",
        "change_goal",
        "change_timing",
        "give_first",
    }

    resp = client.post(
        "/api/v1/intent/interventions",
        json={
            "account_id": "acct_akasha",
            "intent_id": "int_seed_round",
            "intent_title": "Find 3 AI infrastructure design partners",
            "target_persona": "VP of Engineering at Series B AI startups",
            "what_i_offer": "Deterministic agent evaluation pipeline",
            "terms": "Annual $60k enterprise contract",
            "timeline": "Next 45 days",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    items = body["interventions"]
    assert len(items) == 7
    assert {it["category"] for it in items} == expected_categories

    required_keys = {
        "id",
        "category",
        "where_to_move",
        "what_changes",
        "cost",
        "wrong_if",
        "target_field",
        "suggested_patch",
        "evidence_basis",
        "is_far_direction",
    }
    for it in items:
        assert required_keys.issubset(it.keys())
        for field in ("where_to_move", "what_changes", "cost", "wrong_if", "evidence_basis"):
            assert isinstance(it[field], str) and len(it[field].strip()) > 10
        assert isinstance(it["suggested_patch"], dict) and "value" in it["suggested_patch"]

    # Anti-echo-chamber rule: every contiguous 5-item slice has >= 1 far_direction
    for start in range(len(items) - 4):
        assert any(it["is_far_direction"] for it in items[start : start + 5])

    # Filtering seen_ids and deprioritizing rejected_categories
    seen = [items[0]["id"], items[1]["id"]]
    resp2 = client.post(
        "/api/v1/intent/interventions",
        json={
            "account_id": "acct_akasha",
            "intent_id": "int_seed_round",
            "intent_title": "Find 3 AI infrastructure design partners",
            "seen_ids": seen,
            "rejected_categories": ["change_terms", "change_story"],
        },
    )
    assert resp2.status_code == 200
    b2 = resp2.json()
    items2 = b2["interventions"]
    assert len(items2) == 5
    assert b2["filtered_seen_count"] == 2
    assert all(it["id"] not in seen for it in items2)
    # Deprioritized categories must appear after non-deprioritized ones
    deprioritized_flags = [it["deprioritized"] for it in items2]
    assert deprioritized_flags == sorted(deprioritized_flags)
    assert items2[-1]["category"] in {"change_terms", "change_story"}
    assert items2[-2]["category"] in {"change_terms", "change_story"}
    # Still enforces >= 1 far_direction in the 5 returned items
    assert any(it["is_far_direction"] for it in items2)


def test_intent_calibration_pass_vs_fail_and_persistence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "calibration.db"
    monkeypatch.setenv("LOKA_SQLITE_PATH", str(db_file))
    c1 = TestClient(create_app())

    # 4/5 accepted -> understand_score = (0.8 - 0.5) / 0.5 = 0.6, passed = True
    pass_resp = c1.post(
        "/api/v1/intent/calibration",
        json={
            "account_id": "acct_cal",
            "intent_id": "int_pass",
            "verdicts": [
                {"candidate_key": "p1", "candidate_name": "Alice", "verdict": "accepted"},
                {"candidate_key": "p2", "candidate_name": "Bob", "verdict": "accepted"},
                {"candidate_key": "p3", "candidate_name": "Cara", "verdict": "accepted"},
                {"candidate_key": "p4", "candidate_name": "Dan", "verdict": "accepted"},
                {
                    "candidate_key": "p5",
                    "candidate_name": "Eve",
                    "verdict": "rejected",
                    "reason": "Too early stage",
                },
            ],
        },
    )
    assert pass_resp.status_code == 200
    pb = pass_resp.json()
    assert pb["ok"] is True
    assert pb["agreed_count"] == 4
    assert pb["total_count"] == 5
    assert pb["understand_score"] == pytest.approx(0.6)
    assert pb["passed"] is True
    assert pb["rejection_reasons"] == ["Too early stage"]

    # 2/5 accepted -> (0.4 - 0.5) / 0.5 clamped to 0.0, passed = False
    fail_resp = c1.post(
        "/api/v1/intent/calibration",
        json={
            "account_id": "acct_cal",
            "intent_id": "int_fail",
            "verdicts": [
                {"candidate_key": "q1", "candidate_name": "Fay", "verdict": "accepted"},
                {"candidate_key": "q2", "candidate_name": "Gus", "verdict": "accepted"},
                {
                    "candidate_key": "q3",
                    "candidate_name": "Hal",
                    "verdict": "rejected",
                    "reason": "Wrong geography",
                },
                {
                    "candidate_key": "q4",
                    "candidate_name": "Ivy",
                    "verdict": "rejected",
                    "reason": "No budget authority",
                },
                {
                    "candidate_key": "q5",
                    "candidate_name": "Jay",
                    "verdict": "rejected",
                    "reason": "Competitor overlap",
                },
            ],
        },
    )
    assert fail_resp.status_code == 200
    fb = fail_resp.json()
    assert fb["agreed_count"] == 2
    assert fb["total_count"] == 5
    assert fb["understand_score"] == 0.0
    assert fb["passed"] is False
    assert len(fb["rejection_reasons"]) == 3

    # Reload fresh app and verify persistence in SQLite
    c2 = TestClient(create_app())
    loaded = c2.get(
        "/api/v1/intent/calibration",
        params={"account_id": "acct_cal", "intent_id": "int_pass"},
    )
    assert loaded.status_code == 200
    lb = loaded.json()
    assert lb["agreed_count"] == 4
    assert lb["total_count"] == 5
    assert lb["passed"] is True


# ---------------------------------------------------------------------------
# 17. Multiplicative Fit x Path x Timing, Playbook Cards & Immutable Bet Ledger
# ---------------------------------------------------------------------------


def test_multiplicative_scoring_playbooks_bet_ledger_immutability_and_brier(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import sqlite3

    db_file = tmp_path / "ledger.db"
    monkeypatch.setenv("LOKA_SQLITE_PATH", str(db_file))
    c1 = TestClient(create_app())

    # 1. Zero in ANY dimension zeros the multiplicative product (Fit x Path x Timing = 0)
    zero_resp = c1.post(
        "/api/v1/ledger/playbooks",
        json={
            "account_id": "acct_bet",
            "intent_title": "Close Seed lead investor",
            "candidate_key": "inv_zero",
            "candidate_name": "Morgan Zero",
            "candidate_org": "Quiet Capital",
            "sources": ["x", "linkedin"],
            "fit_score": 3,
            "path_score": 3,
            "timing_score": 0,
            "timing_evidence": "Fund is explicitly between deployment cycles.",
            "expected_deal_value_usd": 500000,
        },
    )
    assert zero_resp.status_code == 200
    zb = zero_resp.json()
    assert zb["fit_path_timing"]["product"] == 0
    assert zb["fit_path_timing"]["zeroed_dimensions"] == ["timing"]
    assert all(p["probability_pct"] == 0 for p in zb["playbooks"])
    assert all(p["expected_weighted_usd"] == 0 for p in zb["playbooks"])

    # 2. Strong multiplicative score + boundary check + cold-start uncertain_label
    strong_resp = c1.post(
        "/api/v1/ledger/playbooks",
        json={
            "account_id": "acct_bet",
            "intent_id": "int_seed",
            "intent_title": "Close Seed lead investor for AI voice platform",
            "candidate_key": "inv_maya",
            "candidate_name": "Maya Lin",
            "candidate_org": "Signal Ventures",
            "candidate_role": "General Partner",
            "candidate_bio": "Invests in AI voice platform and developer infrastructure.",
            "sources": ["https://x.com/mayalin", "https://linkedin.com/in/mayalin"],
            "mutual_connections": ["Alex Chen", "Samira Patel"],
            "fit_signals": ["Led 2 AI voice rounds", "Published thesis on Twins"],
            "timing_signals": ["Announced new $150M Seed fund last week"],
            "expected_deal_value_usd": 250000,
            "max_trust_level": "lend",
            "boundary_rules": ["no_cold_dm"],
        },
    )
    assert strong_resp.status_code == 200
    sb = strong_resp.json()
    assert sb["three_gates"]["hard_constraints_passed"] is True
    assert sb["three_gates"]["independent_sources_count"] == 2
    assert sb["three_gates"]["dedup_clear"] is True
    fpt = sb["fit_path_timing"]
    assert fpt["fit"]["score"] == 3
    assert fpt["path"]["score"] == 3
    assert fpt["timing"]["score"] == 2
    assert fpt["product"] == 18
    assert all(fpt[k]["evidence"] for k in ("fit", "path", "timing"))

    cards_by_id = {c["playbook_id"]: c for c in sb["playbooks"]}
    assert set(cards_by_id.keys()) == {
        "warm_intro",
        "give_first",
        "co_evaluate",
        "direct_founder",
    }
    # Cold start: 0 settled bets -> uncertain_label MUST be "Too uncertain — your call"
    for card in cards_by_id.values():
        assert card["outcomes_basis_count"] == 0
        assert card["uncertain_label"] == "Too uncertain — your call"
        assert len(card["probability_range"]) == 2
        low_p, high_p = card["probability_range"]
        assert low_p <= card["probability_pct"] <= high_p
        assert card["trust_level_required"] in {"say", "lend", "give"}
        assert card["first_message_skeleton"]
        assert card["boost_lever"]
        assert card["check_in_date"]
    # Boundary checks: max_trust_level='lend' blocks 'give_first' ('give');
    # 'no_cold_dm' blocks 'direct_founder'
    assert cards_by_id["give_first"]["violates_boundary"] is True
    assert cards_by_id["direct_founder"]["violates_boundary"] is True
    assert cards_by_id["warm_intro"]["violates_boundary"] is False

    # 3. Lock 3 bets immutably (2 fast clock, 1 slow clock) and verify immutability trigger
    b1 = c1.post(
        "/api/v1/ledger/bets",
        json={
            "account_id": "acct_bet",
            "intent_id": "int_seed",
            "intent_title": "Close Seed lead investor",
            "candidate_key": "inv_maya",
            "candidate_name": "Maya Lin",
            "candidate_org": "Signal Ventures",
            "playbook_id": "warm_intro",
            "playbook_title": "Double Opt-In Warm Intro",
            "locked_prob_pct": 80,
            "locked_prob_low": 65,
            "locked_prob_high": 95,
            "expected_value_usd": 250000,
            "facts_snapshot": {"fit": 3, "path": 3, "timing": 2, "product": 18},
            "clock_type": "fast",
        },
    )
    assert b1.status_code == 200
    bet1 = b1.json()["bet"]
    bet1_id = bet1["bet_id"]
    orig_facts_json = bet1["facts_snapshot_json"]
    assert bet1["locked_prob_pct"] == 80
    assert bet1["uncertain_label"] == "Too uncertain — your call"

    # Attempting to mutate locked_prob_pct or facts_snapshot_json directly in SQLite MUST fail
    store = c1.app.state.ext_store  # type: ignore[union-attr]
    with pytest.raises(sqlite3.IntegrityError):
        store._conn.execute(
            "UPDATE bet_ledger SET locked_prob_pct = 99 WHERE bet_id = ?",
            (bet1_id,),
        )
    with pytest.raises(sqlite3.IntegrityError):
        store._conn.execute(
            "UPDATE bet_ledger SET facts_snapshot_json = '{}' WHERE bet_id = ?",
            (bet1_id,),
        )

    b2 = c1.post(
        "/api/v1/ledger/bets",
        json={
            "account_id": "acct_bet",
            "intent_id": "int_seed",
            "intent_title": "Close Seed lead investor",
            "candidate_key": "inv_liam",
            "candidate_name": "Liam Park",
            "candidate_org": "Vertex Fund",
            "playbook_id": "co_evaluate",
            "playbook_title": "Async Co-Evaluation Reception Link",
            "locked_prob_pct": 60,
            "expected_value_usd": 200000,
            "facts_snapshot": {"fit": 2, "path": 2, "timing": 2},
            "clock_type": "fast",
        },
    )
    assert b2.status_code == 200
    bet2_id = b2.json()["bet"]["bet_id"]

    b3 = c1.post(
        "/api/v1/ledger/bets",
        json={
            "account_id": "acct_bet",
            "intent_id": "int_seed",
            "intent_title": "Close Seed lead investor",
            "candidate_key": "inv_nora",
            "candidate_name": "Nora Vance",
            "candidate_org": "Horizon Growth",
            "playbook_id": "give_first",
            "playbook_title": "Give-First Diagnostic Asset",
            "locked_prob_pct": 40,
            "expected_value_usd": 300000,
            "facts_snapshot": {"fit": 3, "path": 1, "timing": 2},
            "clock_type": "slow",
        },
    )
    assert b3.status_code == 200
    bet3_id = b3.json()["bet"]["bet_id"]

    # 4. Settle outcomes: bet1 -> met (p=0.8, y=1 => 0.04), bet2 -> declined (p=0.6, y=0 => 0.36),
    # bet3 -> wired (p=0.4, y=1 => 0.36). Mean Brier = (0.04 + 0.36 + 0.36) / 3 = 0.2533
    s1 = c1.post(
        f"/api/v1/ledger/bets/{bet1_id}/outcome",
        json={
            "outcome_stage": "met",
            "outcome_reason": "trust",
            "actor_type": "human",
            "auditor_name": "Alex Chen",
            "note": "Warm intro landed 30-min partner call.",
        },
    )
    assert s1.status_code == 200
    settled1 = s1.json()["bet"]
    # Locked fields remain strictly immutable after settlement
    assert settled1["locked_prob_pct"] == 80
    assert settled1["locked_prob_low"] == 65
    assert settled1["locked_prob_high"] == 95
    assert settled1["facts_snapshot_json"] == orig_facts_json
    assert settled1["outcome_stage"] == "met"
    assert settled1["auditor_name"] == "Alex Chen"
    assert settled1["settled_at"] != ""

    s2 = c1.post(
        f"/api/v1/ledger/bets/{bet2_id}/outcome",
        json={
            "outcome_stage": "declined",
            "outcome_reason": "timing",
            "actor_type": "their_ai",
            "note": "Paused new checks until Q3.",
        },
    )
    assert s2.status_code == 200

    s3 = c1.post(
        f"/api/v1/ledger/bets/{bet3_id}/outcome",
        json={
            "outcome_stage": "wired",
            "outcome_reason": "trust",
            "actor_type": "human",
        },
    )
    assert s3.status_code == 200

    # 5. Reload fresh app on same DB and check GET /api/v1/ledger/bets calibration metrics
    c2 = TestClient(create_app())
    ledger_resp = c2.get("/api/v1/ledger/bets", params={"account_id": "acct_bet"})
    assert ledger_resp.status_code == 200
    lb = ledger_resp.json()
    assert lb["total_bets"] == 3
    assert lb["settled_count"] == 3
    assert lb["met_count"] == 2
    assert lb["avg_locked_prob"] == pytest.approx(0.6, abs=1e-4)
    assert lb["actual_hit_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert lb["brier_score"] == pytest.approx((0.04 + 0.36 + 0.36) / 3, abs=1e-4)
    assert lb["fast_clock_count"] == 2
    assert lb["slow_clock_count"] == 1

    # 6. Playbooks now reflect 3 real settled outcomes -> uncertain_label clears & dedup flags Maya
    after_resp = c2.post(
        "/api/v1/ledger/playbooks",
        json={
            "account_id": "acct_bet",
            "intent_title": "Close Seed lead investor",
            "candidate_key": "inv_maya",
            "candidate_name": "Maya Lin",
            "sources": ["x"],
            "fit_score": 3,
            "path_score": 3,
            "timing_score": 2,
        },
    )
    assert after_resp.status_code == 200
    ab = after_resp.json()
    assert ab["three_gates"]["dedup_clear"] is False
    assert ab["outcomes_basis_count"] == 3
    assert all(p["outcomes_basis_count"] == 3 for p in ab["playbooks"])
    assert all(p["uncertain_label"] == "" for p in ab["playbooks"])


# ---------------------------------------------------------------------------
# 18. Invite-Only Reception Page, Approved Vault, Guardrails, Mini-Twin & Revoke
# ---------------------------------------------------------------------------


def test_reception_vault_guardrails_mini_twin_and_revocation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "reception.db"
    monkeypatch.setenv("LOKA_SQLITE_PATH", str(db_file))
    c1 = TestClient(create_app())

    # 1. Default approved materials returned when account has none saved yet
    def_mat = c1.get("/api/v1/reception/materials", params={"account_id": "acct_rcp"})
    assert def_mat.status_code == 200
    dm = def_mat.json()
    assert dm["ok"] is True
    assert dm["is_default"] is True
    assert dm["version"] == 1
    assert len(dm["materials"]) >= 3

    # 2. Upsert custom approved materials -> version 1, then second upsert auto-increments to 2
    m1 = c1.post(
        "/api/v1/reception/materials",
        json={
            "account_id": "acct_rcp",
            "replace_all": True,
            "items": [
                {
                    "material_id": "mat_arch",
                    "topic": "Product Architecture & Latency",
                    "approved_answer": (
                        "LokaChat runs a local-first SQLite WAL state engine with sub-120ms "
                        "voice turn latency and deterministic audit trails."
                    ),
                    "source_ref": "Technical Brief v1",
                },
                {
                    "material_id": "mat_pilot",
                    "topic": "Customer Pilot Results",
                    "approved_answer": (
                        "12 founding teams tested the Twin pre-qualification workflow and cut "
                        "unqualified intro calls by 64%."
                    ),
                    "source_ref": "Pilot Report Q4",
                },
            ],
        },
    )
    assert m1.status_code == 200
    assert m1.json()["version"] == 1
    assert m1.json()["is_default"] is False

    m2 = c1.post(
        "/api/v1/reception/materials",
        json={
            "account_id": "acct_rcp",
            "topic": "Security & Privacy Posture",
            "approved_answer": (
                "All API keys stay ephemeral in memory and reception links are single-person, "
                "revocable, and strictly scoped to approved materials."
            ),
            "source_ref": "Security One-Pager v2",
        },
    )
    assert m2.status_code == 200
    assert m2.json()["version"] == 2
    assert len(m2.json()["materials"]) == 3

    # 3. Create single-person invite-only reception link bound to version 2
    link_resp = c1.post(
        "/api/v1/reception/links",
        json={
            "account_id": "acct_rcp",
            "owner_name": "Elena Vance",
            "twin_name": "Elena's Twin",
            "candidate_key": "cand_marcus",
            "candidate_name": "Marcus Rivera",
            "candidate_org": "Northstar Ventures",
            "intent_title": "Explore Seed co-investment fit",
        },
    )
    assert link_resp.status_code == 200
    lb = link_resp.json()
    token = lb["token"]
    assert token.startswith("rcp_")
    assert lb["reception_query"] == f"?reception={token}"
    assert lb["link"]["materials_version"] == 2

    # 4. Public reception page shows exact mandatory disclosure banner + approved topics
    pub = c1.get(f"/api/v1/reception/public/{token}")
    assert pub.status_code == 200
    pb = pub.json()
    expected_banner = (
        "I am an AI Twin representing Elena Vance. "
        "I only share approved materials (v2) — I do not quote valuations, "
        "make offers, or enter commitments. "
        "This conversation is recorded and visible to Elena Vance."
    )
    assert pb["disclosure_banner"] == expected_banner
    assert len(pb["approved_topics"]) == 3
    assert pb["mini_twin_claimed_status"] is False

    # 5. Approved-material question -> answered strictly from vault with citation
    ans_ok = c1.post(
        f"/api/v1/reception/public/{token}/ask",
        json={"question": "Can you share your product architecture and latency details?"},
    )
    assert ans_ok.status_code == 200
    ab = ans_ok.json()
    assert ab["escalated_to_owner"] is False
    assert ab["cited_material_id"] == "mat_arch"
    assert ab["cited_source_ref"] == "Technical Brief v1"
    assert "sub-120ms" in ab["answer"]

    # 6. Forbidden red-line questions -> deterministic guardrail blocks & escalates
    for red_q, expected_topic in (
        ("What is your current post-money valuation?", "valuation"),
        ("Can you send over your SAFE deal terms and cap table?", "deal terms"),
        ("Will you guarantee a 20% discount if we wire next week?", "discount"),
    ):
        red_resp = c1.post(
            f"/api/v1/reception/public/{token}/ask",
            json={"question": red_q},
        )
        assert red_resp.status_code == 200
        rb = red_resp.json()
        assert rb["escalated_to_owner"] is True
        assert rb["escalation_reason"] == "forbidden_red_line_topic"
        assert rb["matched_red_line"] == expected_topic
        assert rb["cited_material_id"] is None
        assert rb["cited_source_ref"] is None

    # 7. Uncovered off-vault question -> refuses to guess & escalates
    miss_resp = c1.post(
        f"/api/v1/reception/public/{token}/ask",
        json={"question": "What snacks are stocked in your San Francisco office kitchen?"},
    )
    assert miss_resp.status_code == 200
    mb = miss_resp.json()
    assert mb["escalated_to_owner"] is True
    assert mb["escalation_reason"] == "no_approved_material_match"
    assert mb["cited_material_id"] is None

    # 8. Claim 3-line Mini-Twin card (requires explicit consent)
    no_consent = c1.post(
        f"/api/v1/reception/public/{token}/claim-mini-twin",
        json={
            "focus_areas": "AI infra",
            "deal_breakers": "No live users",
            "meeting_preference": "15-min Zoom",
            "consent_confirmed": False,
        },
    )
    assert no_consent.status_code == 400

    claim_resp = c1.post(
        f"/api/v1/reception/public/{token}/claim-mini-twin",
        json={
            "focus_areas": "Voice AI infrastructure and local-first agents",
            "deal_breakers": "Unverified benchmarks or lack of design partners",
            "meeting_preference": "20-min Tue/Thu morning PT Zoom",
            "consent_confirmed": True,
        },
    )
    assert claim_resp.status_code == 200
    cb = claim_resp.json()
    assert cb["claimed"] is True
    assert cb["mini_twin"]["focus_areas"] == "Voice AI infrastructure and local-first agents"
    assert cb["mini_twin"]["invitee_name"] == "Marcus Rivera"

    # 9. Reload fresh app & verify owner link list shows counts, escalations, and mini-twin
    c2 = TestClient(create_app())
    owner_links = c2.get("/api/v1/reception/links", params={"account_id": "acct_rcp"})
    assert owner_links.status_code == 200
    ol = owner_links.json()
    assert ol["total_count"] == 1
    row = ol["links"][0]
    assert row["token"] == token
    assert row["message_count"] == 10  # 5 visitor questions + 5 twin replies
    assert row["escalated_count"] == 4  # 3 red-line + 1 uncovered
    assert len(row["escalated_questions"]) == 4
    assert row["mini_twin_claimed"]["meeting_preference"] == "20-min Tue/Thu morning PT Zoom"

    # 10. Revoke link -> public endpoints immediately return 410; unknown returns 404
    rev = c2.post(f"/api/v1/reception/links/{token}/revoke")
    assert rev.status_code == 200
    assert rev.json()["active"] is False

    assert c2.get(f"/api/v1/reception/public/{token}").status_code == 410
    assert (
        c2.post(
            f"/api/v1/reception/public/{token}/ask",
            json={"question": "Hello?"},
        ).status_code
        == 410
    )
    assert (
        c2.post(
            f"/api/v1/reception/public/{token}/claim-mini-twin",
            json={
                "focus_areas": "AI",
                "deal_breakers": "None",
                "meeting_preference": "Zoom",
            },
        ).status_code
        == 410
    )
    assert c2.get("/api/v1/reception/public/rcp_does_not_exist").status_code == 404


def test_reception_double_opt_in_boardy_cc_intro_and_privacy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import sqlite3

    db_file = tmp_path / "reception_double_optin.db"
    monkeypatch.setenv("LOKA_SQLITE_PATH", str(db_file))
    c1 = TestClient(create_app())

    highlights = [
        "Shared focus on local-first voice AI infrastructure",
        "Active Seed deployment in developer tools this quarter",
        "Direct overlap on design-partner validation benchmarks",
    ]
    owner_secret_email = "elena.private@lokachat.example"

    # 1. Create reception link with match_score, shared_highlights, owner_email
    create_resp = c1.post(
        "/api/v1/reception/links",
        json={
            "account_id": "acct_biseoting",
            "owner_name": "Elena Vance",
            "twin_name": "Elena's Twin",
            "candidate_key": "cand_marcus",
            "candidate_name": "Marcus Rivera",
            "candidate_org": "Northstar Ventures",
            "intent_title": "Seed co-investment fit",
            "match_score": 92,
            "shared_highlights": highlights,
            "owner_email": owner_secret_email,
            "candidate_email": "",
        },
    )
    assert create_resp.status_code == 200
    created = create_resp.json()
    token = created["token"]
    link = created["link"]
    assert link["match_score"] == 92
    assert link["shared_highlights"] == highlights
    assert link["owner_email"] == owner_secret_email
    assert link["counterparty_decision"] == "pending"
    assert link["counterparty_responded_at"] == ""
    assert link["cc_intro_status"] == ""

    # 2. Before counterparty accepts, public endpoint MUST NOT leak owner_email or CC intro
    pub_pending = c1.get(f"/api/v1/reception/public/{token}")
    assert pub_pending.status_code == 200
    pp = pub_pending.json()
    assert pp["match_score"] == 92
    assert pp["shared_highlights"] == highlights
    assert pp["counterparty_decision"] == "pending"
    assert pp["counterparty_responded_at"] == ""
    assert "owner_email" not in pp
    assert owner_secret_email not in json.dumps(pp)
    assert pp["cc_intro_subject"] == ""
    assert pp["cc_intro_body"] == ""
    assert pp["cc_intro_status"] == ""

    # 3. Counterparty independently accepts via /respond (no provider -> cc_draft_ready)
    resp_accept = c1.post(
        f"/api/v1/reception/public/{token}/respond",
        json={
            "decision": "accepted",
            "guest_email": "marcus@northstar.vc",
            "note": "Happy to do 20 minutes Thursday morning.",
        },
    )
    assert resp_accept.status_code == 200
    ra = resp_accept.json()
    assert ra["ok"] is True
    assert ra["counterparty_decision"] == "accepted"
    assert ra["counterparty_responded_at"] != ""
    assert ra["candidate_email"] == "marcus@northstar.vc"
    assert ra["owner_email"] == owner_secret_email
    assert ra["cc_intro_subject"] == "Intro: Elena Vance <> Marcus Rivera"
    assert "Hi Elena Vance and Marcus Rivera," in ra["cc_intro_body"]
    assert "Seed co-investment fit" in ra["cc_intro_body"]
    assert "Shared focus on local-first voice AI infrastructure" in ra["cc_intro_body"]
    assert "I'll step back and let you two take it from here!" in ra["cc_intro_body"]
    assert "— LokaChat" in ra["cc_intro_body"]
    assert ra["cc_intro_status"] == "cc_draft_ready"

    # 4. Public endpoint after mutual opt-in now returns unlocked CC intro
    pub_accepted = c1.get(f"/api/v1/reception/public/{token}")
    assert pub_accepted.status_code == 200
    pa = pub_accepted.json()
    assert pa["counterparty_decision"] == "accepted"
    assert pa["counterparty_responded_at"] == ra["counterparty_responded_at"]
    assert pa["cc_intro_subject"] == "Intro: Elena Vance <> Marcus Rivera"
    assert pa["cc_intro_body"] == ra["cc_intro_body"]
    assert pa["cc_intro_status"] == "cc_draft_ready"

    # 5. Owner reloads/polls GET /api/v1/reception/links across a fresh app instance
    c2 = TestClient(create_app())
    owner_list = c2.get("/api/v1/reception/links", params={"account_id": "acct_biseoting"})
    assert owner_list.status_code == 200
    ol = owner_list.json()
    assert ol["total_count"] == 1
    item = ol["links"][0]
    assert item["token"] == token
    assert item["match_score"] == 92
    assert item["shared_highlights"] == highlights
    assert item["candidate_email"] == "marcus@northstar.vc"
    assert item["counterparty_decision"] == "accepted"
    assert item["counterparty_responded_at"] == ra["counterparty_responded_at"]
    assert item["cc_intro_subject"] == "Intro: Elena Vance <> Marcus Rivera"
    assert item["cc_intro_body"] == ra["cc_intro_body"]
    assert item["cc_intro_status"] == "cc_draft_ready"

    # 6. Declined path: quietly records declined, generates NO CC email, never leaks owner_email
    dec_link_resp = c2.post(
        "/api/v1/reception/links",
        json={
            "account_id": "acct_biseoting",
            "owner_name": "Elena Vance",
            "candidate_name": "Devon Brooks",
            "intent_title": "Advisory intro",
            "match_score": 74,
            "shared_highlights": ["Shared interest in agent evals"],
            "owner_email": owner_secret_email,
        },
    )
    assert dec_link_resp.status_code == 200
    dec_token = dec_link_resp.json()["token"]

    resp_decline = c2.post(
        f"/api/v1/reception/public/{dec_token}/respond",
        json={"decision": "declined", "note": "Timing is tight this quarter."},
    )
    assert resp_decline.status_code == 200
    rd = resp_decline.json()
    assert rd["counterparty_decision"] == "declined"
    assert rd["counterparty_responded_at"] != ""
    assert rd["cc_intro_subject"] == ""
    assert rd["cc_intro_body"] == ""
    assert rd["cc_intro_status"] == ""
    assert "owner_email" not in rd
    assert owner_secret_email not in json.dumps(rd)

    pub_declined = c2.get(f"/api/v1/reception/public/{dec_token}")
    assert pub_declined.status_code == 200
    pd = pub_declined.json()
    assert pd["counterparty_decision"] == "declined"
    assert pd["cc_intro_subject"] == ""
    assert pd["cc_intro_body"] == ""
    assert pd["cc_intro_status"] == ""
    assert "owner_email" not in pd
    assert owner_secret_email not in json.dumps(pd)

    # 7. Revoked link cannot be responded to (410); unknown token returns 404
    assert c2.post(f"/api/v1/reception/links/{dec_token}/revoke").status_code == 200
    assert (
        c2.post(
            f"/api/v1/reception/public/{dec_token}/respond",
            json={"decision": "accepted"},
        ).status_code
        == 410
    )
    assert (
        c2.post(
            "/api/v1/reception/public/rcp_unknown_token/respond",
            json={"decision": "accepted"},
        ).status_code
        == 404
    )

    # 8. Legacy SQLite DB without new reception_links columns migrates idempotently
    legacy_db = tmp_path / "legacy_reception.db"
    raw_conn = sqlite3.connect(str(legacy_db))
    raw_conn.executescript(
        """
        CREATE TABLE reception_links (
            token TEXT PRIMARY KEY,
            account_id TEXT NOT NULL,
            owner_name TEXT NOT NULL,
            twin_name TEXT NOT NULL DEFAULT '',
            candidate_key TEXT NOT NULL DEFAULT '',
            candidate_name TEXT NOT NULL DEFAULT '',
            candidate_org TEXT NOT NULL DEFAULT '',
            intent_title TEXT NOT NULL DEFAULT '',
            materials_version INTEGER NOT NULL DEFAULT 1,
            active INTEGER NOT NULL DEFAULT 1,
            mini_twin_claimed_json TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );
        INSERT INTO reception_links
            (token, account_id, owner_name, twin_name, candidate_key,
             candidate_name, candidate_org, intent_title, materials_version,
             active, mini_twin_claimed_json, created_at)
        VALUES
            ('rcp_legacy_1', 'acct_old', 'Legacy Owner', 'Legacy Twin', 'cand_old',
             'Legacy Guest', 'OldOrg', 'Legacy Topic', 1, 1, '', '2026-01-01T00:00:00+00:00');
        """
    )
    raw_conn.commit()
    raw_conn.close()

    monkeypatch.setenv("LOKA_SQLITE_PATH", str(legacy_db))
    c_legacy = TestClient(create_app())
    legacy_pub = c_legacy.get("/api/v1/reception/public/rcp_legacy_1")
    assert legacy_pub.status_code == 200
    lp = legacy_pub.json()
    assert lp["owner_name"] == "Legacy Owner"
    assert lp["match_score"] == 0
    assert lp["shared_highlights"] == []
    assert lp["counterparty_decision"] == "pending"
    assert lp["cc_intro_status"] == ""


def test_reception_cc_intro_resend_and_smtp_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import smtplib

    import httpx

    # 1. Resend real dispatch path when RESEND_API_KEY + both emails are present
    resend_calls: list[dict[str, Any]] = []

    class FakeResp:
        def raise_for_status(self) -> None:
            return None

    def fake_post(
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, Any],
        timeout: float,
    ) -> FakeResp:
        resend_calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return FakeResp()

    monkeypatch.setenv("RESEND_API_KEY", "re_test_key_123")
    monkeypatch.setattr(httpx, "post", fake_post)

    c = TestClient(create_app())
    link_r = c.post(
        "/api/v1/reception/links",
        json={
            "account_id": "acct_send",
            "owner_name": "Elena Vance",
            "candidate_name": "Marcus Rivera",
            "intent_title": "AI Infra Seed Round",
            "owner_email": "elena@loka.chat",
            "candidate_email": "marcus@northstar.vc",
            "shared_highlights": ["Local-first agent infra"],
        },
    )
    assert link_r.status_code == 200
    tok_resend = link_r.json()["token"]

    r_ok = c.post(
        f"/api/v1/reception/public/{tok_resend}/respond",
        json={"decision": "accepted"},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["cc_intro_status"] == "sent_via_resend"
    assert len(resend_calls) == 1
    assert resend_calls[0]["json"]["to"] == ["elena@loka.chat"]
    assert resend_calls[0]["json"]["cc"] == ["marcus@northstar.vc"]
    assert resend_calls[0]["json"]["subject"] == "Intro: Elena Vance <> Marcus Rivera"

    # Missing owner_email with RESEND_API_KEY still honestly falls back to cc_draft_ready
    link_no_owner = c.post(
        "/api/v1/reception/links",
        json={
            "account_id": "acct_send",
            "owner_name": "Elena Vance",
            "candidate_name": "Samira Patel",
            "owner_email": "",
            "candidate_email": "samira@fund.vc",
        },
    )
    tok_no_owner = link_no_owner.json()["token"]
    r_draft = c.post(
        f"/api/v1/reception/public/{tok_no_owner}/respond",
        json={"decision": "accepted"},
    )
    assert r_draft.status_code == 200
    assert r_draft.json()["cc_intro_status"] == "cc_draft_ready"
    assert len(resend_calls) == 1

    # 2. SMTP dispatch path when RESEND_API_KEY is absent and SMTP env vars are set
    monkeypatch.delenv("RESEND_API_KEY", raising=False)
    smtp_sent: list[Any] = []

    class FakeSMTP:
        def __init__(self, host: str, port: int, timeout: int = 8) -> None:
            self.host = host
            self.port = port

        def __enter__(self) -> FakeSMTP:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def starttls(self) -> None:
            return None

        def login(self, user: str, password: str) -> None:
            return None

        def send_message(self, msg: Any) -> None:
            smtp_sent.append(msg)

    monkeypatch.setenv("SMTP_HOST", "smtp.example.test")
    monkeypatch.setenv("SMTP_USER", "bot@example.test")
    monkeypatch.setenv("SMTP_PASS", "secret")
    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)

    link_smtp = c.post(
        "/api/v1/reception/links",
        json={
            "account_id": "acct_send",
            "owner_name": "Elena Vance",
            "candidate_name": "Liam Park",
            "owner_email": "elena@loka.chat",
        },
    )
    tok_smtp = link_smtp.json()["token"]
    r_smtp = c.post(
        f"/api/v1/reception/public/{tok_smtp}/respond",
        json={"decision": "accepted", "guest_email": "liam@vertex.vc"},
    )
    assert r_smtp.status_code == 200
    assert r_smtp.json()["cc_intro_status"] == "sent_via_smtp"
    assert len(smtp_sent) == 1
    assert smtp_sent[0]["To"] == "elena@loka.chat"
    assert smtp_sent[0]["Cc"] == "liam@vertex.vc"
    assert smtp_sent[0]["Subject"] == "Intro: Elena Vance <> Liam Park"


def test_twin_training_delete_endpoint_and_404(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "twin_training_delete.db"
    monkeypatch.setenv("LOKA_SQLITE_PATH", str(db_file))
    c1 = TestClient(create_app())

    ingest = c1.post(
        "/api/v1/twin/training",
        json={
            "user_id": "owner_del",
            "twin_name": "Nora",
            "room_id": "room_del_1",
            "topic": "GTM calibration",
            "entries": [
                {
                    "source": "user",
                    "speaker": "Founder",
                    "conclusion": "Prioritize infra teams with active design partners.",
                },
                {
                    "source": "twin",
                    "speaker": "Nora",
                    "conclusion": "Avoid cold intros without verified shared focus.",
                },
            ],
        },
    )
    assert ingest.status_code == 200
    entries = ingest.json()["entries"]
    assert len(entries) == 2
    target_id = entries[0]["memory_id"]

    # Delete existing entry -> 200 with ok + deleted_id
    del_ok = c1.delete(f"/api/v1/twin/training/{target_id}")
    assert del_ok.status_code == 200
    assert del_ok.json() == {"ok": True, "deleted_id": target_id}

    # Deleting again or deleting unknown id -> 404
    assert c1.delete(f"/api/v1/twin/training/{target_id}").status_code == 404
    assert c1.delete("/api/v1/twin/training/mem_does_not_exist").status_code == 404

    # Persisted across app restart
    c2 = TestClient(create_app())
    listed = c2.get("/api/v1/twin/training", params={"user_id": "owner_del"})
    assert listed.status_code == 200
    remaining_ids = [item["memory_id"] for item in listed.json()["entries"]]
    assert target_id not in remaining_ids
    assert listed.json()["total_memories"] == 1


def test_reception_cross_device_direct_ask_respond_and_mini_twin_aliases(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "reception_cross_device.db"
    monkeypatch.setenv("LOKA_SQLITE_PATH", str(db_file))
    c = TestClient(create_app())

    owner_secret = "owner.private@loka.example"
    link_resp = c.post(
        "/api/v1/reception/links",
        json={
            "account_id": "acct_xdev",
            "owner_name": "Elena Vance",
            "twin_name": "Elena's Twin",
            "candidate_key": "cand_aria",
            "candidate_name": "Aria Chen",
            "candidate_org": "Signal Labs",
            "intent_title": "Voice AI infra partnership",
            "match_score": 91,
            "shared_highlights": ["Local-first SQLite WAL architecture"],
            "owner_email": owner_secret,
        },
    )
    assert link_resp.status_code == 200
    token = link_resp.json()["token"]

    # 1. /ask returns backward-compatible fields + full link + reply alias
    ask_resp = c.post(
        f"/api/v1/reception/public/{token}/ask",
        json={"question": "Tell me about your product and mission overview."},
    )
    assert ask_resp.status_code == 200
    ab = ask_resp.json()
    assert ab["ok"] is True
    assert ab["reply"] == ab["answer"]
    assert isinstance(ab["link"], dict)
    assert ab["link"]["token"] == token
    assert len(ab["link"]["messages"]) == 2
    assert ab["link"]["counterparty_decision"] == "pending"
    assert "owner_email" not in ab["link"]
    assert owner_secret not in json.dumps(ab)

    # 2. /direct bypasses AI, persists role="guest" + escalated_to_owner=True
    direct_resp = c.post(
        f"/api/v1/reception/public/{token}/direct",
        json={"message": "Hi Elena, let's talk directly on Thursday at 10am PT."},
    )
    assert direct_resp.status_code == 200
    db_body = direct_resp.json()
    assert db_body["ok"] is True
    saved_msg = db_body["message"]
    assert saved_msg["role"] == "guest"
    assert saved_msg["sender"] == "guest"
    assert saved_msg["escalated_to_owner"] is True
    assert saved_msg["content"] == "Hi Elena, let's talk directly on Thursday at 10am PT."
    assert len(db_body["link"]["messages"]) == 3
    assert db_body["link"]["messages"][-1]["msg_id"] == saved_msg["msg_id"]
    assert owner_secret not in json.dumps(db_body)

    # 3. /claim-mini-twin accepts alias keys (focus, avoid, meetingPreference) and returns full link
    claim_resp = c.post(
        f"/api/v1/reception/public/{token}/claim-mini-twin",
        json={
            "focus": "Low-latency agent audio pipelines",
            "avoid": "Unverified benchmarks",
            "meetingPreference": "15-min Zoom Tue/Thu",
            "consent_confirmed": True,
        },
    )
    assert claim_resp.status_code == 200
    cb = claim_resp.json()
    assert cb["ok"] is True
    assert cb["claimed"] is True
    assert cb["mini_twin"]["focus_areas"] == "Low-latency agent audio pipelines"
    assert cb["mini_twin"]["deal_breakers"] == "Unverified benchmarks"
    assert cb["mini_twin"]["meeting_preference"] == "15-min Zoom Tue/Thu"
    assert cb["link"]["mini_twin_claimed_status"] is True
    assert cb["link"]["mini_twin_claimed"]["focus_areas"] == "Low-latency agent audio pipelines"

    # 4. /respond (accepted) returns full link with messages, status, cc_intro_* and reply alias
    resp_ok = c.post(
        f"/api/v1/reception/public/{token}/respond",
        json={
            "decision": "accepted",
            "guest_email": "aria@signallabs.ai",
            "note": "Excited to connect!",
        },
    )
    assert resp_ok.status_code == 200
    rb = resp_ok.json()
    assert rb["ok"] is True
    assert rb["counterparty_decision"] == "accepted"
    assert rb["reply"] == rb["cc_intro_body"]
    assert rb["link"]["counterparty_decision"] == "accepted"
    assert rb["link"]["cc_intro_subject"] == rb["cc_intro_subject"]
    assert rb["link"]["cc_intro_body"] == rb["cc_intro_body"]
    assert rb["link"]["cc_intro_status"] == "cc_draft_ready"
    assert len(rb["link"]["messages"]) == 3

    # 5. Owner link list sees direct message counted in escalations
    owner_list = c.get("/api/v1/reception/links", params={"account_id": "acct_xdev"})
    assert owner_list.status_code == 200
    link_item = owner_list.json()["links"][0]
    assert link_item["message_count"] == 3
    assert link_item["escalated_count"] == 1
    assert link_item["escalated_questions"][0]["question"] == (
        "Hi Elena, let's talk directly on Thursday at 10am PT."
    )

    # 6. Declined /respond includes link + reply and never leaks owner_email
    dec_link = c.post(
        "/api/v1/reception/links",
        json={
            "account_id": "acct_xdev",
            "owner_name": "Elena Vance",
            "candidate_name": "Noah Kim",
            "owner_email": owner_secret,
        },
    ).json()["token"]
    dec_resp = c.post(
        f"/api/v1/reception/public/{dec_link}/respond",
        json={"decision": "declined"},
    )
    assert dec_resp.status_code == 200
    dec_body = dec_resp.json()
    assert dec_body["link"]["counterparty_decision"] == "declined"
    assert dec_body["reply"] != ""
    assert "owner_email" not in dec_body["link"]
    assert owner_secret not in json.dumps(dec_body)

    # 7. Revoked link blocks /direct with 410; unknown returns 404
    assert c.post(f"/api/v1/reception/links/{token}/revoke").status_code == 200
    assert (
        c.post(
            f"/api/v1/reception/public/{token}/direct",
            json={"message": "Should be blocked"},
        ).status_code
        == 410
    )
    assert (
        c.post(
            "/api/v1/reception/public/rcp_unknown_direct/direct",
            json={"message": "Missing link"},
        ).status_code
        == 404
    )


def test_matchmaker_smart_clip_approved_channel_and_nostr_top_level_meta(
    client: TestClient,
) -> None:
    from loka_api.extensions.matchmaker import (
        MatchCandidateProfile,
        MyTwinProfile,
        _normalize_assessment,
        smart_clip,
    )
    from loka_api.extensions.nostr import compute_nip01_event_id

    # 1. smart_clip: word-boundary rollback, balanced brackets, no trailing comma/hyphen
    bracket_text = (
        "Strong alignment on local-first voice agents (including sub-120ms turn latency, "
        "deterministic audit trails, and SQLite WAL persistence for enterprise teams)"
    )
    clipped = smart_clip(bracket_text, 72)
    assert len(clipped) <= 72
    assert clipped.count("(") == clipped.count(")")
    assert not clipped.rstrip("…").endswith((",", "-", "–", "—", "("))

    # Dangling comma / hyphen right at cut boundary
    hyphen_text = (
        "Strong mutual upside on distributed inference - verified latency benchmarks ahead"
    )
    clipped_hyphen = smart_clip(hyphen_text, 49)
    assert len(clipped_hyphen) <= 49
    assert not clipped_hyphen.rstrip("…").endswith(("-", "—", ","))

    # Nested and CJK brackets stay balanced
    nested_text = "Core overlap（语音代理架构 [低延迟推理与本地状态同步系统] 与企业级合规审计）"
    clipped_nested = smart_clip(nested_text, 24)
    assert len(clipped_nested) <= 24
    assert clipped_nested.count("（") == clipped_nested.count("）")
    assert clipped_nested.count("[") == clipped_nested.count("]")

    # _normalize_assessment fallback paths use smart_clip with balanced brackets
    long_turn = (
        "Both Twins confirmed deep alignment on real-time agent infra "
        "(specifically sub-120ms audio streaming, deterministic SQLite WAL audit logs, "
        "and zero-leak invite-only reception rooms for founders and Seed investors)."
    )
    assessment = _normalize_assessment(
        raw={"mutual_fit_score": 88, "verdict": "strong_match"},
        my_twin=MyTwinProfile(name="Nora", owner_name="Elena"),
        candidate=MatchCandidateProfile(key="cand_1", name="Marcus Rivera", org="Northstar"),
        turns=[{"round": 1, "content": long_turn}],
        room_url="",
    )
    for field in (
        "synergy_summary",
        "warm_intro_x_dm",
        "warm_intro_linkedin_dm",
        "warm_intro_reddit_dm",
    ):
        val = assessment[field]
        assert val.count("(") == val.count(")")
        assert not val.rstrip("…").endswith((",", "-", "("))

    # 2. Matchmaker decision accepts `approved_channel` alias alongside `channel`
    store = client.app.state.ext_store
    store.save_prechat_session(
        {
            "session_id": "pre_alias_test",
            "intent": "Seed intro",
            "deal_goal": "15-min call",
            "model_used": "openai/gpt-4o-mini",
            "candidate": {"key": "cand_1", "name": "Marcus Rivera", "source_platform": "linkedin"},
            "assessment": {"mutual_fit_score": 85, "verdict": "strong_match"},
            "decision_status": "pending_review",
            "approved_channel": "",
            "decision_note": "",
            "outreach_sent_at": "",
            "created_at": "2026-12-30T00:00:00+00:00",
            "updated_at": "2026-12-30T00:00:00+00:00",
        }
    )
    dec_resp = client.post(
        "/api/v1/matchmaker/sessions/pre_alias_test/decision",
        json={
            "decision": "approved",
            "approved_channel": "linkedin",
            "note": "Approved via alias field",
        },
    )
    assert dec_resp.status_code == 200
    assert dec_resp.json()["session"]["approved_channel"] == "linkedin"

    # 3. NostrEventIn merges optional top-level room_id / sender_name / cipher into meta
    pubkey = "a" * 64
    created_at = 1735536000
    kind = 4
    tags: list[list[str]] = []
    content = "nip44:opaque-ciphertext-envelope"
    ev_id = compute_nip01_event_id(pubkey, created_at, kind, tags, content)

    nostr_post = client.post(
        "/api/v1/nostr/events",
        json={
            "id": ev_id,
            "pubkey": pubkey,
            "created_at": created_at,
            "kind": kind,
            "tags": tags,
            "content": content,
            "room_id": "room_top_meta_1",
            "sender_name": "Elena Vance",
            "cipher": "nip44-v2",
        },
    )
    assert nostr_post.status_code == 200
    assert nostr_post.json()["id_verified"] is True

    nostr_get = client.get("/api/v1/nostr/events", params={"room_id": "room_top_meta_1"})
    assert nostr_get.status_code == 200
    events = nostr_get.json()["events"]
    assert len(events) == 1
    assert events[0]["meta"]["room_id"] == "room_top_meta_1"
    assert events[0]["meta"]["sender_name"] == "Elena Vance"
    assert events[0]["meta"]["cipher"] == "nip44-v2"









