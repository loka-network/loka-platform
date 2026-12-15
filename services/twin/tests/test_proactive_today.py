"""Unit tests for Today AI-style Proactive Engine (Morning/Evening Brief + Semantic Follow-ups)."""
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


def test_extract_followup_chinese_and_english() -> None:
    pe = _load("proactive_engine.py", "loka_twin_proactive_engine_test")
    now = datetime(2026, 12, 14, 10, 0, tzinfo=timezone.utc)

    f1 = pe.extract_followup_from_message(
        "30分钟后提醒我给张总发报价单", now_utc=now, tz_name="Asia/Shanghai"
    )
    assert f1 is not None
    assert "张总" in f1["title"]
    assert abs((f1["due_at"] - (now + timedelta(minutes=30))).total_seconds()) < 2

    f2 = pe.extract_followup_from_message(
        "明天上午提醒我看一下投资人邮件", now_utc=now, tz_name="Asia/Shanghai"
    )
    assert f2 is not None
    assert f2["due_at"] > now

    f3 = pe.extract_followup_from_message(
        "Remind me in 2 hours to review the PR", now_utc=now, tz_name="UTC"
    )
    assert f3 is not None
    assert abs((f3["due_at"] - (now + timedelta(hours=2))).total_seconds()) < 2

    assert pe.extract_followup_from_message("今天天气真不错", now_utc=now) is None


def test_proactive_store_lifecycle_and_brief() -> None:
    pe = _load("proactive_engine.py", "loka_twin_proactive_engine_test2")
    store = pe.ProactiveStore(pool=None)
    st = store.upsert_settings("twin_demo", morning_hour=8, evening_hour=22)
    assert st["morning_hour"] == 8
    assert st["evening_hour"] == 22

    past = datetime.now(timezone.utc) - timedelta(minutes=5)
    fup = store.create_followup("twin_demo", title="跟进种子轮投资人", due_at=past)
    assert len(store.due_followups()) == 1

    brief = pe.compose_daily_brief(
        "twin_demo", "morning", twin_name="阿哲", proactive_store=store
    )
    assert "晨间简报" in brief["title"]
    assert "跟进种子轮投资人" in brief["body"]

    evening = pe.compose_daily_brief(
        "twin_demo", "evening", twin_name="阿哲", proactive_store=store
    )
    assert "晚间收束" in evening["title"]

    snoozed = store.update_followup("twin_demo", fup["id"], snooze_minutes=60)
    assert snoozed is not None and snoozed["status"] == "pending"
    assert len(store.due_followups()) == 0

    closed = store.update_followup("twin_demo", fup["id"], status="done")
    assert closed is not None and closed["status"] == "done"
    assert len(store.list_followups("twin_demo")) == 0


def test_noise_email_filter() -> None:
    pe = _load("proactive_engine.py", "loka_twin_proactive_engine_test3")
    assert pe._is_noise_email("no-reply@github.com", "Security alert") is True
    assert pe._is_noise_email("Alice <alice@sequoia.com>", "Re: Seed round intro") is False


def test_cdp_viewer_html_render() -> None:
    cv = _load("cdp_viewer.py", "loka_twin_cdp_viewer_test")
    html = cv.render_viewer_html("sess_abc123")
    assert "<canvas" in html
    assert "cdp-stream" in html
    assert "sess_abc123" in html
