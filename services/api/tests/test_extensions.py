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
    monkeypatch.setenv("LOKA_CORPUS_DIR", str(tmp_path / "does-not-exist"))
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

    # 1. Send code in local dev preview mode
    send_resp = client.post("/api/v1/auth/send-code", json={"email": "Alice.Wang@Example.com"})
    assert send_resp.status_code == 200
    send_body = send_resp.json()
    assert send_body["ok"] is True
    assert send_body["email"] == "alice.wang@example.com"
    assert send_body["delivery_mode"] == "dev_preview"
    dev_code = send_body["dev_code"]
    assert len(dev_code) == 6 and dev_code.isdigit()

    # 2. Wrong code rejected while active code exists
    wrong_code = "000000" if dev_code != "000000" else "999999"
    bad_resp = client.post(
        "/api/v1/auth/verify",
        json={"email": "alice.wang@example.com", "code": wrong_code},
    )
    assert bad_resp.status_code == 400

    # 3. Valid code verifies, clears pending code, and creates user profile
    ver_resp = client.post(
        "/api/v1/auth/verify",
        json={"email": "alice.wang@example.com", "code": dev_code},
    )
    assert ver_resp.status_code == 200
    ver_body = ver_resp.json()
    assert ver_body["ok"] is True
    user = ver_body["user"]
    assert user["user_id"].startswith("usr_")
    assert user["email"] == "alice.wang@example.com"
    assert user["name"] == "Alice Wang"
    assert user["twin_name"] == ""
    assert user["onboarded"] is False
    assert user["created_at"]
    assert client.app.state.ext_store.get_auth_code("alice.wang@example.com") is None  # type: ignore[union-attr]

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
    assert b1["delivery_mode"] == "queued_relay"
    assert len(b1["invites"]) == 2

    first, second = b1["invites"]
    assert first["recipient_email"] == "perbhat.kumar@anchorhead.ai"
    assert first["email_inferred"] is True
    assert first["delivery_mode"] == "queued_relay"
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
    assert fb_body["delivery_mode"] == "queued_relay"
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

    # 1. Full snapshot return & schema contract
    all_resp = client.get("/api/v1/agents/github")
    assert all_resp.status_code == 200
    body = all_resp.json()
    assert body["ok"] is True
    assert body["total"] == 31
    assert body["count"] == 31
    assert body["counts_by_category"] == {
        "legend": 6,
        "titan": 10,
        "github_agent": 15,
    }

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
    for cat, expected in (("legend", 6), ("titan", 10), ("github_agent", 15)):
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
