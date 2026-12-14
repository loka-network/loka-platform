"""Tests for industrial People Finder engine and PeopleStore persistence."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import importlib.util
from pathlib import Path
import sys


def _load(rel: str, name: str):
    path = Path(__file__).resolve().parents[1] / "loka_twin" / rel
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_plan_verification_and_tie_breaker_ranking():
    eng = _load("people_engine.py", "loka_twin_people_engine_test")
    plan = eng.extract_plan("Find seed investors backing AI subscription apps in San Francisco")
    assert plan["kind"] == "investors"
    assert any(c["required"] for c in plan["criteria"])
    assert any(not c["required"] for c in plan["criteria"])

    # Run with offline fallback (no external keys set in test env)
    warm_res = eng.execute_people_search(plan["query"], kind="investors", criteria=plan["criteria"], ranking_pref="warm")
    assert len(warm_res["matches"]) >= 2
    assert warm_res["matches"][0].get("via")  # warm intro ranked first!
    assert all("checks" in m for m in warm_res["matches"])


def test_people_store_contacts_prefs_and_schedules():
    store_mod = _load("people_store.py", "loka_twin_people_store_test")
    store = store_mod.PeopleStore(dsn="")
    assert store.backend_name == "memory"

    assert store.get_ranking_pref("t1") == "auto"
    assert store.set_ranking_pref("t1", "warm") == "warm"
    assert store.get_ranking_pref("t1") == "warm"

    c1 = store.upsert_contact(
        "t1",
        person={"id": "p_1", "name": "Robin Patel", "org": "Northbridge"},
        goal="Seed funding",
        initial_draft="Hi Robin",
    )
    assert c1["status"] == "draft_ready"
    # Upsert same person_id deduplicates
    c1_dup = store.upsert_contact("t1", person={"id": "p_1", "name": "Robin Patel"})
    assert c1_dup["id"] == c1["id"]

    updated = store.update_contact("t1", c1["id"], take_over=True, status="waiting")
    assert updated and updated["take_over"] is True

    sched = store.create_schedule(
        "t1",
        query="Find AI investors",
        kind="investors",
        criteria=[{"id": "c1", "text": "Seed AI", "required": True}],
        ranking_pref="warm",
        cadence="daily",
        tz="Asia/Shanghai",
    )
    assert len(store.list_schedules("t1")) == 1
    # Check due_schedules in the future
    due = store.due_schedules(now=datetime.now(timezone.utc) + timedelta(days=2))
    assert any(s["id"] == sched["id"] for s in due)
    ran = store.mark_schedule_ran(sched["id"], 4)
    assert ran and ran["last_match_count"] == 4
    assert store.delete_schedule("t1", sched["id"]) is True
    assert len(store.list_schedules("t1")) == 0



def _load_outreach_mail():
    p = Path(__file__).resolve().parents[1] / "loka_twin" / "outreach_mail.py"
    spec = importlib.util.spec_from_file_location("loka_twin_outreach_mail", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_resolve_smtp_from_connected_imap(monkeypatch):
    om = _load_outreach_mail()
    for k in ("LOKA_SMTP_HOST", "LOKA_SMTP_USER", "LOKA_SMTP_PASSWORD", "LOKA_RESEND_API_KEY", "LOKA_OUTREACH_FROM"):
        monkeypatch.delenv(k, raising=False)
    cfg = om.resolve_smtp_config({"provider": "gmail", "user": "founder@gmail.com", "password": "app-pw"})
    assert cfg is not None
    assert cfg["host"] == "smtp.gmail.com"
    assert cfg["port"] == 465
    assert cfg["use_ssl"] is True
    assert cfg["from_email"] == "founder@gmail.com"

    custom = om.resolve_smtp_config({"provider": "custom", "host": "imap.company.io", "user": "a@company.io", "password": "pw"})
    assert custom is not None and custom["host"] == "smtp.company.io"


def test_send_outreach_email_mocked_smtp(monkeypatch):
    om = _load_outreach_mail()
    sent = {}

    class FakeSMTP:
        def __init__(self, host, port, timeout=None, context=None):
            sent["host"] = host
            sent["port"] = port

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def login(self, user, pw):
            sent["user"] = user

        def send_message(self, msg):
            sent["to"] = msg["To"]
            sent["subject"] = msg["Subject"]
            sent["message_id"] = msg["Message-ID"]

    monkeypatch.setattr(om.smtplib, "SMTP_SSL", FakeSMTP)
    res = om.send_outreach_email(
        "investor@fund.vc",
        "Intro from Loka",
        "Hi there, would love to connect.",
        imap_config={"provider": "gmail", "user": "me@gmail.com", "password": "secret"},
    )
    assert res["delivered"] is True
    assert res["channel"] == "smtp"
    assert sent["host"] == "smtp.gmail.com"
    assert sent["to"] == "investor@fund.vc"
    assert res["message_id"] == sent["message_id"]


def test_inbound_email_reply_matches_contact_and_drafts_followup():
    om = _load_outreach_mail()
    ps = _load("people_store.py", "loka_twin_people_store_outreach")
    store = ps.PeopleStore(None)
    c = store.upsert_contact(
        "t1",
        person={"id": "p_robin", "name": "Robin Patel", "email": "robin@northbridge.vc", "org": "Northbridge"},
        goal="Seed round",
        initial_draft="Hi Robin",
    )
    updated = om.ingest_inbound_reply(
        store,
        "t1",
        from_email="Robin@Northbridge.vc",
        subject="Re: Seed round",
        body="Happy to chat Thursday afternoon!",
        message_id="<reply-001@northbridge.vc>",
    )
    assert updated is not None
    assert updated["id"] == c["id"]
    assert updated["status"] == "needs_reply"
    assert updated["unread"] is True
    # Appended inbound contact reply + auto-generated twin draft
    assert updated["messages"][-2]["sender"] == "contact"
    assert updated["messages"][-2]["delivery_status"] == "received_email"
    assert updated["messages"][-1]["sender"] == "twin"
    assert updated["messages"][-1]["status"] == "draft"

    # Dedup: same Message-ID must not be ingested twice
    dup = om.ingest_inbound_reply(
        store,
        "t1",
        from_email="robin@northbridge.vc",
        subject="Re: Seed round",
        body="Happy to chat Thursday afternoon!",
        message_id="<reply-001@northbridge.vc>",
    )
    assert dup is None



def test_unipile_linkedin_dm_and_slug_extraction(monkeypatch):
    osoc = _load("outreach_social.py", "loka_twin_outreach_social_test")
    assert osoc.extract_linkedin_slug("https://www.linkedin.com/in/yokoli/?trk=abc") == "yokoli"
    assert osoc.extract_x_username("https://x.com/mattshumer_") == "mattshumer_"
    assert osoc.extract_x_username("@yokoli") == "yokoli"

    monkeypatch.setenv("LOKA_UNIPILE_DSN", "https://api1.unipile.com:13443")
    monkeypatch.setenv("LOKA_UNIPILE_API_KEY", "test-unipile-key")
    calls = []

    class FakeResp:
        def __init__(self, data):
            self._data = data

        def raise_for_status(self):
            return None

        def json(self):
            return self._data

    class FakeClient:
        def __init__(self, timeout=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, params=None, headers=None):
            calls.append(("GET", url))
            return FakeResp({"provider_id": "ACoAA-yokoli"})

        def post(self, url, json=None, headers=None):
            calls.append(("POST", url, json))
            return FakeResp({"chat_id": "chat_999"})

    monkeypatch.setattr(osoc.httpx, "Client", FakeClient)
    res = osoc.send_linkedin_dm_via_unipile("acc_123", "https://www.linkedin.com/in/yokoli", "Hi Yoko!")
    assert res["delivered"] is True
    assert res["channel"] == "linkedin_unipile"
    assert res["external_id"] == "chat_999"
    assert calls[0][0] == "GET" and "/users/yokoli" in calls[0][1]
    assert calls[1][0] == "POST" and calls[1][2]["attendees_ids"] == ["ACoAA-yokoli"]


def test_x_oauth_pkce_and_dm_send(monkeypatch):
    osoc = _load("outreach_social.py", "loka_twin_outreach_social_x_test")
    monkeypatch.setenv("LOKA_X_CLIENT_ID", "client_abc")
    auth = osoc.build_x_oauth_url("t1", redirect_uri="https://loka.example/callback")
    assert auth["env_configured"] is True
    assert "code_challenge_method=S256" in auth["url"]
    assert "dm.write" in auth["url"]

    class FakeResp:
        def __init__(self, data):
            self._data = data

        def raise_for_status(self):
            return None

        def json(self):
            return self._data

    class FakeClient:
        def __init__(self, timeout=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, headers=None):
            return FakeResp({"data": {"id": "44196397"}})

        def post(self, url, json=None, headers=None):
            return FakeResp({"data": {"dm_event_id": "dm_777"}})

    monkeypatch.setattr(osoc.httpx, "Client", FakeClient)
    res = osoc.send_x_dm("tok_123", "https://x.com/yokoli", "Hello on X!")
    assert res["delivered"] is True
    assert res["channel"] == "x_oauth"
    assert res["external_id"] == "dm_777"


def test_inbound_social_reply_ingestion_and_dedup():
    osoc = _load("outreach_social.py", "loka_twin_outreach_social_in_test")
    ps = _load("people_store.py", "loka_twin_people_store_soc_test")
    store = ps.PeopleStore(None)
    store.upsert_contact(
        "t1",
        person={
            "id": "p_yoko",
            "name": "Yoko Li",
            "org": "a16z",
            "platform": "LinkedIn",
            "source_url": "https://www.linkedin.com/in/yokoli",
        },
        goal="AI Infra",
        initial_draft="Hi Yoko",
    )
    updated = osoc.ingest_social_reply(
        store,
        "t1",
        platform="LinkedIn",
        sender_identifier="yokoli",
        sender_name="Yoko Li",
        text="Sounds cool — send over a quick deck!",
        external_id="uni_msg_01",
    )
    assert updated is not None
    assert updated["status"] == "needs_reply"
    assert updated["unread"] is True
    assert updated["messages"][-2]["delivery_status"] == "received_social"
    assert updated["messages"][-1]["status"] == "draft"
    # Dedup same external_id
    assert osoc.ingest_social_reply(
        store,
        "t1",
        platform="LinkedIn",
        sender_identifier="yokoli",
        sender_name="Yoko Li",
        text="Sounds cool — send over a quick deck!",
        external_id="uni_msg_01",
    ) is None



def test_cloud_browser_lifecycle_and_takeover(monkeypatch):
    cb = _load("cloud_browser.py", "loka_twin_cloud_browser_test")
    for k in ("LOKA_BROWSERBASE_API_KEY", "LOKA_BROWSERBASE_PROJECT_ID", "LOKA_STEEL_URL"):
        monkeypatch.delenv(k, raising=False)
    s = cb.start_session("t_cb", target_url="https://www.linkedin.com/in/yokoli")
    assert s["provider"] == "preview"
    assert s["status"] == "running"
    assert "yokoli" in s["current_url"]

    s2 = cb.perform_action("t_cb", "takeover_start", reason="Please sign in")
    assert s2["status"] == "needs_takeover"
    s3 = cb.perform_action("t_cb", "takeover_resume")
    assert s3["status"] == "running"
    s4 = cb.close_session("t_cb")
    assert s4["status"] == "closed"


def test_one_click_oauth_github_and_google(monkeypatch):
    co = _load("composio_oauth.py", "loka_twin_composio_oauth_test")
    monkeypatch.delenv("LOKA_COMPOSIO_API_KEY", raising=False)
    monkeypatch.setenv("LOKA_GITHUB_CLIENT_ID", "gh_cid")
    monkeypatch.setenv("LOKA_GITHUB_CLIENT_SECRET", "gh_sec")
    res = co.initiate_one_click_oauth("t1", "git", public_origin="https://loka.twin.capital")
    assert res["configured"] is True
    assert res["provider"] == "github_oauth"
    assert "github.com/login/oauth/authorize" in res["url"]

    monkeypatch.setenv("LOKA_GOOGLE_CLIENT_ID", "g_cid")
    monkeypatch.setenv("LOKA_GOOGLE_CLIENT_SECRET", "g_sec")
    gres = co.initiate_one_click_oauth("t1", "mail", public_origin="https://loka.twin.capital")
    assert gres["configured"] is True
    assert gres["provider"] == "google_oauth"
    assert "gmail.send" in gres["url"]


def test_agent_runtime_sse_multi_step_people_and_browser(monkeypatch):
    # Load package-relative modules cleanly
    import types
    pkg = types.ModuleType("loka_twin_rt_pkg")
    pkg.__path__ = [str(Path(__file__).resolve().parents[1] / "loka_twin")]
    sys.modules["loka_twin_rt_pkg"] = pkg
    cb = _load("cloud_browser.py", "loka_twin_rt_pkg.cloud_browser")
    _load("gmail_oauth.py", "loka_twin_rt_pkg.gmail_oauth")
    _load("outreach_mail.py", "loka_twin_rt_pkg.outreach_mail")
    pe = _load("people_engine.py", "loka_twin_rt_pkg.people_engine")
    ps = _load("people_store.py", "loka_twin_rt_pkg.people_store")
    ar = _load("agent_runtime.py", "loka_twin_rt_pkg.agent_runtime")

    store = ps.PeopleStore(None)
    chunks = list(
        ar.stream_agent_run(
            "t_agent",
            "帮我找 AI 种子轮投资人，并在 LinkedIn 打开主页准备发私信",
            people_store=store,
            memory_recall_fn=lambda tid, q: 4,
        )
    )
    joined = "".join(chunks)
    assert "event: step" in joined
    assert "event: workspace" in joined
    assert '"mode": "results"' in joined
    assert '"mode": "browser"' in joined
    assert "event: answer" in joined
    assert "event: done" in joined



def test_agent_runtime_native_function_calling_loop(monkeypatch):
    import types
    pkg = types.ModuleType("loka_twin_fc_pkg")
    pkg.__path__ = [str(Path(__file__).resolve().parents[1] / "loka_twin")]
    sys.modules["loka_twin_fc_pkg"] = pkg
    _load("cloud_browser.py", "loka_twin_fc_pkg.cloud_browser")
    _load("gmail_oauth.py", "loka_twin_fc_pkg.gmail_oauth")
    _load("outreach_mail.py", "loka_twin_fc_pkg.outreach_mail")
    _load("people_engine.py", "loka_twin_fc_pkg.people_engine")
    ps = _load("people_store.py", "loka_twin_fc_pkg.people_store")
    ar = _load("agent_runtime.py", "loka_twin_fc_pkg.agent_runtime")

    monkeypatch.setenv("LOKA_LLM_BASE_URL", "https://api.deepseek.com/v1")
    monkeypatch.setenv("LOKA_LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LOKA_LLM_MODEL_JUDGE", "deepseek-v4-flash")

    calls = {"n": 0}

    def fake_llm(messages, *, base, key, model):
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "search_people",
                            "arguments": '{"query": "AI seed investors", "kind": "investors"}',
                        },
                    }
                ],
            }
        return {"role": "assistant", "content": "已通过自主工具循环找到匹配的投资人，结果展示在右侧。"}

    monkeypatch.setattr(ar, "_call_llm_with_tools", fake_llm)
    store = ps.PeopleStore(None)
    joined = "".join(ar.stream_agent_run("t_fc", "帮我找 AI 种子轮投资人", people_store=store))
    assert calls["n"] == 2
    assert '"tool": "search_people"' in joined
    assert '"mode": "results"' in joined
    assert "自主工具循环" in joined
