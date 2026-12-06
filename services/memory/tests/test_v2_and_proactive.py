"""Tests for Sea V2 (Temporal Profile P_t alignment) and Consciousness-driven Proactive Interaction."""

from __future__ import annotations

import importlib.util
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from loka_memory import InMemoryStore, Memory
from loka_memory.layers import PRIVACY_OF, profile_layer_of
from loka_memory.nodes import link, new_node
from loka_memory import rehearse


class _Clock:
    def __init__(self, start: datetime) -> None:
        self.t = start

    def __call__(self) -> datetime:
        return self.t

    def advance(self, **kw: float) -> datetime:
        self.t += timedelta(**kw)
        return self.t


class _StubEmbedder:
    """Deterministic toy embedder mapping keywords to orthogonal axes."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for s in texts:
            low = s.lower()
            out.append([
                1.0 if any(k in low for k in ("上线", "发布", "deploy", "release")) else 0.0,
                1.0 if any(k in low for k in ("风险", "安全", "audit", "security")) else 0.0,
                0.1,
            ])
        return out


class _CaptureBackend:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(self, system: str, user: str, **_kw):
        self.prompts.append(user)
        return ('{"prediction":"先跑回归测试再灰度上线","options":["直接全量"],"confidence":0.45,"basis":["b1"]}', 10, 10)


def _load_sea_api():
    path = Path(__file__).resolve().parents[2] / "twin" / "loka_twin" / "sea_api.py"
    spec = importlib.util.spec_from_file_location("sea_api_isolated", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_layers_privacy_and_profile_mapping():
    for kind in ("mood", "preference", "habit", "decisiontrait"):
        assert PRIVACY_OF[kind] == 1.0
    assert profile_layer_of("mood") == "situational_states"
    assert profile_layer_of("habit") == "long_term_dispositions"
    assert profile_layer_of("project") == "life_stage_attributes"
    assert profile_layer_of("person") == "identity_attributes"


def test_bitemporal_profile_projection_prevents_future_leakage():
    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    clock = _Clock(t0)
    mem = Memory(store=InMemoryStore(), embedder=_StubEmbedder(), clock=clock)
    tid = "twin_v2"

    # t0: write initial habit + mood + owner fact
    r1 = {"record_id": "rec_1", "said_at": t0}
    from loka_memory import behavior
    behavior.write(mem, tid, r1, {
        "kind": "habit", "label": "发布前复核", "summary": "上线前先看测试",
        "scope": "发布", "trigger": "准备发版", "response": "先跑单测再合并",
        "exception": "", "quote": "我发版前习惯先跑单测", "dimension": "behavioral_patterns",
    })
    behavior.write(mem, tid, r1, {
        "kind": "mood", "label": "有点焦虑", "summary": "临近截止",
        "scope": "", "trigger": "发版 deadline", "response": "",
        "exception": "", "quote": "快发版了有点焦虑",
    })

    # t1 (+2 days): supersede habit with new response & add a future project
    t1 = clock.advance(days=2)
    r2 = {"record_id": "rec_2", "said_at": t1}
    behavior.write(mem, tid, r2, {
        "kind": "habit", "label": "发布前复核", "summary": "上线前先灰度",
        "scope": "发布", "trigger": "准备发版", "response": "先跑单测并做 10% 灰度",
        "exception": "", "quote": "现在发版前除了单测还要先灰度", "dimension": "risk_preferences",
    })
    proj = new_node(tid, "project", "Atoshi v20.5", summary="模块级安全修复",
                    ontology_version=mem.schema.version, at=t1, origin="owner_said",
                    state="active")
    mem.store.put_node(proj)

    # Project at t0 + 1h: must see OLD habit & active mood, must NOT see t1 update or Atoshi v20.5
    p_early = mem.temporal_profile(tid, as_of=t0 + timedelta(hours=1))
    assert p_early["state_at_cutoff"]["emotion"] == "有点焦虑"
    assert p_early["state_at_cutoff"]["stress"] is not None
    rules_early = p_early["dimensions"]["behavioral_patterns"]["conditional_rules"]
    assert len(rules_early) == 1
    assert rules_early[0]["response"] == "先跑单测再合并"
    assert p_early["dimensions"]["life_goals"]["career"] is None
    # Never fabricate standardized Big Five scores
    assert all(v is None for v in p_early["dimensions"]["personality"]["big_five"].values())

    # Project at t1 + 1h: mood expired (>8h), new habit active, Atoshi v20.5 present
    p_late = mem.temporal_profile(tid, as_of=t1 + timedelta(hours=1))
    assert p_late["state_at_cutoff"]["emotion"] is None
    rules_late = p_late["dimensions"]["behavioral_patterns"]["conditional_rules"]
    assert len(rules_late) == 1
    assert rules_late[0]["response"] == "先跑单测并做 10% 灰度"
    assert "Atoshi v20.5" in (p_late["dimensions"]["life_goals"]["career"] or "")
    assert p_late["fill_stats"]["filled_count"] >= 2


def test_recall_semantic_traits_and_rehearse_uses_behavior_basis():
    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    clock = _Clock(t0)
    backend = _CaptureBackend()
    mem = Memory(store=InMemoryStore(), backend=backend, embedder=_StubEmbedder(), clock=clock)
    tid = "twin_rehearse"

    from loka_memory import behavior
    behavior.write(mem, tid, {"record_id": "r1", "said_at": t0}, {
        "kind": "decisiontrait", "label": "高风险改动保守处理", "summary": "",
        "scope": "安全审计", "trigger": "遇到核心安全风险", "response": "拆模块渐进修复，不整链迁移",
        "exception": "", "quote": "遇到安全风险我绝不整链迁移", "dimension": "risk_preferences",
    })

    # Owner recall matches via semantic embedder ("audit" -> security axis) even with English query
    res_owner = mem.recall(tid, "security audit plan", audience="owner")
    assert len(res_owner["traits"]) == 1
    assert res_owner["traits"][0]["label"] == "高风险改动保守处理"

    # Non-owner recall must never leak private behavior traits
    res_other = mem.recall(tid, "security audit plan", audience="colleague", trust=0.9)
    assert res_other["traits"] == []

    # Rehearsal basis includes decisiontrait and renders trigger -> response into the prompt
    row = mem.preview_rehearsal(tid, "要不要把整个链直接升级？", "zh")
    assert row is not None
    assert any("遇到核心安全风险 → 拆模块渐进修复" in p for p in backend.prompts)


def test_proactive_inner_thoughts_gate_and_feedback_loop():
    t0 = datetime(2026, 12, 1, 14, 0, tzinfo=UTC)  # 14:00 UTC (awake window)
    clock = _Clock(t0)
    mem = Memory(store=InMemoryStore(), clock=clock)
    tid = "twin_proactive"
    mem.store.put_state(tid, "zone", "UTC")

    # Seed two contradicting facts to trigger internal cognitive dissonance stimulus
    f1 = new_node(tid, "fact", "发版窗口周五", summary="原定周五发版",
                  ontology_version=mem.schema.version, at=t0, state="active")
    f2 = new_node(tid, "fact", "发版窗口周一", summary="临时改为周一",
                  ontology_version=mem.schema.version, at=t0, state="active")
    mem.store.put_node(f1)
    mem.store.put_node(f2)
    link(mem.store, tid, f1["node_id"], f2["node_id"], "contradicts", weight=0.9)

    # Feed one urgent external event + one low-priority event
    res = mem.perceive_stimuli(tid, events=[
        {"stimulus": "external_change", "content": "GitHub 主分支 CI 刚刚失败了",
         "urgency": 0.9, "value": 0.85, "care": 0.4, "ttl_hours": 6},
        {"stimulus": "study_insight", "content": "顺便看到一篇关于架构的小文章",
         "urgency": 0.1, "value": 0.25, "care": 0.2, "ttl_hours": 12},
    ])
    assert res["added"] >= 3  # 2 external + 1 internal contradiction
    assert len(res["proactive_reach"]) == 1  # At most 1 proactive reach per cycle
    reach_thought = res["proactive_reach"][0]
    assert "CI" in reach_thought["content"]
    assert len(res["silent"]) >= 1  # Low-priority study insight stays silent

    # Quiet hours (02:00 UTC) suppresses medium-urgency outreach
    clock.advance(hours=12)  # 02:00 UTC next day
    res_night = mem.perceive_stimuli(tid, events=[
        {"stimulus": "external_change", "content": "有个非紧急的 PR 评论",
         "urgency": 0.65, "value": 0.70, "care": 0.3, "ttl_hours": 12},
    ])
    assert res_night["gate"]["quiet_hours"] is True
    assert res_night["proactive_reach"] == []

    # Owner ignores -> consecutive_ignores increments; mute_topic writes a sea preference node
    clock.advance(hours=12)  # 14:00 UTC
    fb1 = mem.thought_feedback(tid, reach_thought["thought_id"], "ignored")
    assert fb1["policy"]["consecutive_ignores"] == 1

    # Add another thought and mute its topic
    res2 = mem.perceive_stimuli(tid, events=[
        {"stimulus": "study_insight", "content": "又发现一篇博客",
         "urgency": 0.5, "value": 0.6, "care": 0.5},
    ], commit_reach=False)
    all_live = res2["gentle_queue"] + res2["silent"] + res2["proactive_reach"]
    target_id = next(t["thought_id"] for t in all_live if t["stimulus"] == "study_insight")
    fb2 = mem.thought_feedback(tid, target_id, "mute_topic")
    assert fb2["policy"]["stimulus_multipliers"]["study_insight"] == 0.2
    prefs = mem.store.list_nodes(tid, kinds=("preference",), states=("active",))
    assert any("study_insight" in p["label"] for p in prefs)


def test_sea_api_v2_and_proactive_endpoints():
    sea_api = _load_sea_api()
    t0 = datetime(2026, 12, 1, 14, 0, tzinfo=UTC)
    mem = Memory(store=InMemoryStore(), clock=lambda: t0)
    app = FastAPI()
    app.include_router(sea_api.router(mem, lambda tid: {"twin_id": tid, "display_name": "lin"}))
    client = TestClient(app)

    r_prof = client.get("/v1/twins/twin_1/profile/temporal")
    assert r_prof.status_code == 200
    body = r_prof.json()
    assert set(body["layers"].keys()) == {
        "identity_attributes", "long_term_dispositions",
        "life_stage_attributes", "situational_states",
    }
    assert body["fill_stats"]["total_dimensions"] == 15

    r_stim = client.post("/v1/twins/twin_1/thoughts/stimulus", json={
        "events": [{"stimulus": "external_change", "content": "预编译合约测试挂了",
                    "urgency": 0.9, "value": 0.9, "care": 0.5}],
        "user_busy": False,
        "commit_reach": True,
    })
    assert r_stim.status_code == 200
    reach = r_stim.json()["proactive_reach"]
    assert len(reach) == 1
    tid_th = reach[0]["thought_id"]

    r_th = client.get("/v1/twins/twin_1/thoughts")
    assert r_th.status_code == 200
    assert r_th.json()["counts"]["surfaced"] == 1

    r_fb = client.post(f"/v1/twins/twin_1/thoughts/{tid_th}/feedback", json={"reaction": "helpful"})
    assert r_fb.status_code == 200
    assert r_fb.json()["thought"]["state"] == "acted"
    assert r_fb.json()["policy"]["consecutive_ignores"] == 0

    r_core = client.get("/v1/twins/twin_1/profile/core")
    assert r_core.status_code == 200
    assert "rendered_text" in r_core.json()


def test_extract_15dim_schema_four_timestamps_conflict_detection_and_core_memory():
    from loka_memory import extract, write

    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    clock = _Clock(t0)
    mem = Memory(store=InMemoryStore(), clock=clock)
    tid = "twin_graphiti"

    # 1. Extractor JSON schema enforces 15-dimension enum on personality items
    schema = extract.reply_schema(mem.schema)
    dim_enum = schema["properties"]["personality"]["items"]["properties"]["dimension"]["enum"]
    assert len(dim_enum) == 15
    assert "risk_preferences" in dim_enum and "behavioral_patterns" in dim_enum

    # 2. Write two facts about the same project with overlapping attribute -> auto contradicts edge
    owner = write.owner_node(mem, tid, "lin")
    proj = new_node(tid, "project", "Atoshi 链", summary="Evmos v20",
                    ontology_version=mem.schema.version, at=t0, state="active")
    mem.store.put_node(proj)
    rec1 = write.add_record(mem, tid, "Atoshi 链发版计划是周五", speaker="owner", channel="chat", said_at=t0)
    f1 = write._set_fact(mem, tid, proj, "发版时间", "周五上线",
                         quote="发版计划是周五", record=rec1, origin="owner_said", at=t0)
    assert f1 is not None and f1["attrs"]["valid_at"] == t0.isoformat()

    t1 = clock.advance(hours=2)
    rec2 = write.add_record(mem, tid, "Atoshi 链本周不发版了", speaker="owner", channel="chat", said_at=t1)
    f2 = write._set_fact(mem, tid, proj, "发版时间计划", "本周不上线",
                         quote="本周不发版了", record=rec2, origin="owner_said", at=t1)
    assert f2 is not None
    edges = [e for e in mem.store.list_edges(tid) if e["rel"] == "contradicts"]
    assert len(edges) == 1

    # 3. Same-slot update records 4 timestamps (invalid_at & expired_at on superseded node)
    t2 = clock.advance(hours=1)
    rec3 = write.add_record(mem, tid, "Atoshi 链发版时间改为下周一", speaker="owner", channel="chat", said_at=t2)
    f3 = write._set_fact(mem, tid, proj, "发版时间", "下周一上线",
                         quote="发版时间改为下周一", record=rec3, origin="owner_said", at=t2)
    old_f1 = mem.store.get_node(f1["node_id"])
    assert old_f1["attrs"]["invalid_at"] == t2.isoformat()
    assert old_f1["attrs"]["expired_at"] is not None
    assert f3["attrs"]["supersedes"] == f1["node_id"]

    # 4. Auto-detected contradicts edge triggers cognitive dissonance thought in proactive loop
    res = mem.perceive_stimuli(tid, commit_reach=False)
    all_th = res["silent"] + res["gentle_queue"] + res["proactive_reach"]
    assert any(th["stimulus"] == "memory_conflict" for th in all_th)

    # 5. Core Memory block caches rendered self-model and refreshes on demand
    cm = mem.core_memory(tid, refresh=True)
    assert cm["revision"] >= 1
    assert "Atoshi 链" in cm["rendered_text"]
    assert owner["node_id"] is not None

    # 6. Owner actively chatting resets consecutive_ignores and consumes gentle_thoughts once
    mem.store.put_state(tid, "proactive_policy", {"consecutive_ignores": 2})
    sc1 = mem.scene(tid, "Atoshi 链怎么样了")
    gentle_ids = [g["thought_id"] for g in sc1["gentle_thoughts"]]
    assert len(gentle_ids) >= 1
    mem.mark_owner_engaged(tid, consumed_thought_ids=gentle_ids)
    assert mem.thoughts(tid)["gate"]["consecutive_ignores"] == 0
    sc2 = mem.scene(tid, "继续聊")
    assert all(g["thought_id"] not in gentle_ids for g in sc2["gentle_thoughts"])

