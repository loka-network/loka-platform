"""What has to hold for the memory layer and its sea.

  * nothing enters without the owner's own words behind it, and nothing outside the ontology
    enters at all;
  * a new value for the same fact supersedes the old one and keeps it as history;
  * recall finds what was said, says how sure it is, and is not itself a mention;
  * someone other than the owner is told only what the twin is willing to tell, and a sealed
    memory never surfaces;
  * finding nothing is diagnosed, and "never learned" goes on the frontier;
  * what it read on the web is its own knowledge, and mastery only rises by passing a test;
  * a pattern needs three scenes to become a tendency, and a value needs the owner.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from loka_memory import InMemoryStore, Memory, Refused
from loka_memory.extract import check
from loka_memory.nodes import find


class Clock:
    def __init__(self) -> None:
        self.at = datetime(2026, 11, 19, 10, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.at

    def advance(self, **kw: Any) -> None:
        self.at += timedelta(**kw)


class Model:
    """Answers by the marker each prompt starts with, so each test scripts only what it needs."""

    def __init__(self) -> None:
        self.extractions: dict[str, dict[str, Any]] = {}
        self.quiz_passes = True
        self.tendencies: list[dict[str, Any]] = []
        self.types: list[dict[str, Any]] = []
        self.prediction: dict[str, Any] = {}
        self.settlement: dict[str, Any] = {"settled": False, "correct": False, "outcome": ""}
        self.calls: list[str] = []

    def complete(self, system: str, user: str) -> tuple[str, int, int] | None:
        marker = user.split("：", 1)[0]
        self.calls.append(marker)
        if marker == "整理记忆":
            for key, value in self.extractions.items():
                if key in user:
                    return json.dumps(value, ensure_ascii=False), 10, 10
            return json.dumps({"nodes": [], "facts": [], "links": []}), 10, 10
        if marker == "自测出题":
            return json.dumps({"question": "PoUW 是什么？", "key_points": ["有用计算"]},
                              ensure_ascii=False), 1, 1
        if marker == "自测作答":
            return json.dumps({"answer": "把挖矿算力用于有用计算的共识"}, ensure_ascii=False), 1, 1
        if marker == "自测判卷":
            return json.dumps({"passed": self.quiz_passes,
                               "missing": "" if self.quiz_passes else "验证方式"},
                              ensure_ascii=False), 1, 1
        if marker == "沉淀倾向":
            return json.dumps({"tendencies": self.tendencies}, ensure_ascii=False), 1, 1
        if marker == "预演":
            return json.dumps(self.prediction, ensure_ascii=False), 1, 1
        if marker == "预演结算":
            return json.dumps(self.settlement, ensure_ascii=False), 1, 1
        if marker == "发现新类型":
            return json.dumps({"types": self.types}, ensure_ascii=False), 1, 1
        if marker == "合并判断":
            return json.dumps({"same": True}), 1, 1
        return None


@pytest.fixture
def env() -> tuple[Memory, Model, Clock]:
    clock, model = Clock(), Model()
    mem = Memory(InMemoryStore(), model, embedder=None, shadow=False, clock=clock)
    return mem, model, clock


T = "twin_a"

LOKA = "我最近在做 Loka 分身项目，和业鑫一起把记忆层接进去"
LOKA_X = {
    "nodes": [{"kind": "project", "label": "Loka 分身", "summary": "AI 分身产品",
               "quote": "在做 Loka 分身项目"},
              {"kind": "person", "label": "业鑫", "summary": "同事", "quote": "和业鑫一起"}],
    "facts": [],
    "links": [{"src": "我", "rel": "works_on", "dst": "Loka 分身"},
              {"src": "业鑫", "rel": "works_on", "dst": "Loka 分身"}],
    "event": None, "judgment": None, "significance": 0.6, "emotion": 0.2,
}


def test_what_the_owner_says_enters_with_its_words_and_names_wait_for_a_second_mention(env):
    mem, model, _ = env
    model.extractions[LOKA] = LOKA_X
    out = mem.ingest(T, LOKA)
    project = find(mem.store, T, "project", "Loka 分身")
    person = find(mem.store, T, "person", "业鑫")
    assert project["state"] == "active"
    assert person["state"] == "candidate"          # one mention of a name is not knowing them
    quotes = [e["quote"] for e in mem.store.list_evidence(project["node_id"])]
    assert quotes == ["在做 Loka 分身项目"]
    assert out["record_id"] and {w["kind"] for w in out["written"]} == {"project", "person"}

    model.extractions["业鑫今天"] = {"nodes": [{"kind": "person", "label": "业鑫",
                                                "quote": "业鑫今天"}]}
    mem.ingest(T, "业鑫今天把 Agent 的接口发我了")
    assert find(mem.store, T, "person", "业鑫")["state"] == "active"


def test_words_the_owner_never_said_and_kinds_outside_the_ontology_are_refused(env):
    mem, _, _ = env
    raw = {"nodes": [{"kind": "project", "label": "Pearl", "quote": "他在研究 Pearl"},
                     {"kind": "pet", "label": "小猫", "quote": "我在做 Loka"}],
           "links": [{"src": "我", "rel": "married_to", "dst": "Loka"}]}
    result = check(mem.schema, raw, "我在做 Loka")
    assert result["nodes"] == []
    whys = {(r["what"], r["why"]) for r in result["rejected"]}
    assert ("Pearl", "no_quote") in whys and ("小猫", "not_in_ontology") in whys

    raw = {"nodes": [{"kind": "project", "label": "Loka", "quote": "我在做 Loka"}],
           "links": [{"src": "Loka", "rel": "works_on", "dst": "我"}]}
    result = check(mem.schema, raw, "我在做 Loka")
    assert result["links"] == [] and result["rejected"][0]["why"] == "not_in_ontology"


def test_a_new_value_for_a_fact_supersedes_the_old_and_keeps_it(env):
    mem, model, clock = env
    model.extractions["在 A 公司"] = {"facts": [{"subject": "我", "attribute": "公司",
                                               "value": "A 公司", "quote": "我在 A 公司上班"}]}
    model.extractions["跳到 B 公司"] = {"facts": [{"subject": "我", "attribute": "公司",
                                                 "value": "B 公司", "quote": "我跳到 B 公司了"}]}
    mem.ingest(T, "我在 A 公司上班")
    clock.advance(days=30)
    mem.ingest(T, "我跳到 B 公司了")
    facts = mem.store.list_nodes(T, kinds=("fact",))
    current = [f for f in facts if not f["superseded_by"]]
    assert len(facts) == 2 and len(current) == 1
    assert current[0]["summary"] == "B 公司" and current[0]["version"] == 2
    detail = mem.node(T, current[0]["node_id"])
    assert detail["history"][0]["label"].endswith("A 公司")


def test_an_unknown_term_goes_on_the_frontier(env):
    mem, model, _ = env
    text = "今天一直在看 PoUW 的验证怎么做"
    model.extractions[text] = {"nodes": [{"kind": "concept", "label": "PoUW",
                                          "quote": "在看 PoUW 的验证"}]}
    mem.ingest(T, text)
    frontier = mem.frontier(T)
    assert [g["label"] for g in frontier] == ["PoUW"]
    assert frontier[0]["reason"] == "unknown_term" and frontier[0]["priority"] > 0


def test_recall_finds_it_says_how_sure_it_is_and_is_not_a_mention(env):
    mem, model, _ = env
    model.extractions[LOKA] = LOKA_X
    mem.ingest(T, LOKA)
    project = find(mem.store, T, "project", "Loka 分身")
    before = project["stability"]
    found = mem.recall(T, "Loka 分身最近怎么样了？")
    assert found["chosen"][0]["label"] == "Loka 分身"
    assert found["chosen"][0]["hedge"] == "我记得"
    assert found["trace_id"] and mem.store.get_trace(found["trace_id"])["chosen"]
    assert find(mem.store, T, "project", "Loka 分身")["stability"] == before


def test_activation_spreads_to_what_is_linked(env):
    mem, model, _ = env
    model.extractions[LOKA] = LOKA_X
    mem.ingest(T, LOKA)
    mem.ingest(T, LOKA)                            # 业鑫 now active
    found = mem.recall(T, "业鑫最近在忙什么")
    labels = [c["label"] for c in found["chosen"]]
    assert labels[0] == "业鑫" and "Loka 分身" in labels


def test_a_contact_is_told_only_what_it_is_willing_to_tell_and_sealed_never_surfaces(env):
    mem, model, _ = env
    mem.seed(T, {"about": "做区块链后端的"}, name="东琪", core={"question": "要不要辞职创业"})
    value = mem.store.list_nodes(T, kinds=("value",))[0]
    mem.correct(T, value["node_id"], "confirm")
    owner_view = mem.recall(T, "辞职创业这件事怎么看")
    assert [c["kind"] for c in owner_view["chosen"]] == ["value"]
    stranger = mem.recall(T, "辞职创业这件事怎么看", audience="contact:x", trust=0.3)
    assert stranger["chosen"] == [] and stranger["withheld"][0]["why"] == "privacy"
    mem.correct(T, value["node_id"], "seal")
    assert mem.recall(T, "辞职创业这件事怎么看")["chosen"] == []


def test_finding_nothing_is_diagnosed(env):
    mem, model, clock = env
    assert mem.recall(T, "我上次说的那个方案是什么？")["diagnosis"] == "sea_empty"
    model.extractions[LOKA] = LOKA_X
    mem.ingest(T, LOKA)
    found = mem.recall(T, "EigenLayer 的再质押是什么？")
    assert found["diagnosis"] == "never_learned"
    assert found["gap"]["reason"] == "recall_empty"
    assert mem.node(T, found["gap"]["node_id"])["evidence"][0]["quote"].startswith("被问到")
    assert any(g["reason"] == "recall_empty" for g in mem.frontier(T))


def test_faded_memories_are_archived_not_deleted_and_come_back_when_mentioned(env):
    mem, model, clock = env
    text = "随口提一句，楼下新开了家咖啡店"
    model.extractions[text] = {"nodes": [{"kind": "project", "label": "咖啡店",
                                          "quote": "新开了家咖啡店"}], "significance": 0.1}
    mem.ingest(T, text)
    node = find(mem.store, T, "project", "咖啡店")
    node["s"] = 0.1
    mem.store.put_node(node)
    mem.seed(T, {}, core={"question": "要不要辞职创业"})
    clock.advance(days=400)
    mem.consolidate(T)
    assert find(mem.store, T, "project", "咖啡店")["state"] == "archived"
    assert mem.store.list_nodes(T, kinds=("value",))[0]["state"] == "candidate"  # no decay
    assert mem.recall(T, "那家咖啡店叫什么？")["diagnosis"] == "archived_woken"
    assert find(mem.store, T, "project", "咖啡店")["state"] == "dormant"


NOTES = {"title": "PoUW", "summary": "PoUW 把挖矿算力用于有用计算。",
         "points": [{"text": "Pearl 用矩阵乘法当工作量", "source": 1}],
         "sources": [{"title": "什么是 PoUW", "url": "https://example.org/pouw"}],
         "matters": "Loka 分身 可以参考验证方式", "excerpt": "PoUW 把挖矿算力用于有用计算……"}


def test_studying_a_gap_makes_its_own_knowledge_and_mastery_needs_a_pass(env):
    mem, model, _ = env
    gap = mem.ask_to_study(T, "PoUW", said="去查一下 PoUW")
    assert mem.node(T, gap["node_id"])["evidence"][0]["quote"] == "去查一下 PoUW"
    mem.begin_study(T, gap["node_id"])
    done = mem.finish_study(T, gap["node_id"], NOTES)
    concept = done["concept"]
    assert concept["about"] == "world" and concept["origin"] == "research"
    assert concept["mastery"] == 1 and done["quiz"]["passed"]
    assert done["gap"]["state"] == "closed"
    detail = mem.node(T, concept["node_id"])
    rels = {(link["rel"], link["kind"]) for link in detail["links"]}
    assert ("learned_from", "source") in rels and ("fills", "gap") in rels
    assert detail["evidence"][0]["source_url"] == "https://example.org/pouw"
    lines = mem.scene(T, "PoUW 是什么")["recall"]
    assert "我查到" in lines                        # its reading, never the owner's view

    model.quiz_passes = False
    again = mem.finish_study(T, None, NOTES, topic="PoUW")
    assert again["concept"]["mastery"] == 1        # a failed test does not raise it
    assert any(g["reason"] == "failed_quiz" for g in mem.frontier(T))

    mem.correct(T, concept["node_id"], "wrong")
    assert mem.store.get_node(concept["node_id"])["mastery"] == 0
    source = [n for n in mem.store.list_nodes(T, kinds=("source",))][0]
    assert source["attrs"]["doubtful"]


def test_a_study_that_finds_nothing_waits_and_then_asks_the_owner(env):
    mem, _, clock = env
    gap = mem.ask_to_study(T, "某个冷门协议")
    for _ in range(3):
        mem.begin_study(T, gap["node_id"])
        mem.finish_study(T, gap["node_id"], None)
        clock.advance(days=10)
    g = mem.store.get_node(gap["node_id"])
    assert g["state"] == "waiting" and g["attrs"]["ask_owner"]
    assert any(a["do"] == "ask" for a in mem.decide(T))


def test_a_pattern_needs_three_scenes_and_a_value_needs_the_owner(env):
    mem, model, clock = env
    texts = ["这次我又选了先上线再优化", "又一次决定先发版再说", "还是先把东西推出去再改"]
    for i, text in enumerate(texts):
        model.extractions[text] = {"judgment": {"label": f"先上线 {i}", "summary": "求快",
                                                "quote": text[:6]}}
        mem.ingest(T, text)
        clock.advance(days=1)
    judgments = mem.store.list_nodes(T, kinds=("judgment",))
    assert len(judgments) == 3

    model.tendencies = [{"label": "倾向先上线再优化", "ids": ["m1", "m2"]}]
    mem.consolidate(T)
    assert mem.store.list_nodes(T, kinds=("tendency",)) == []   # two scenes are not a pattern

    model.tendencies = [{"label": "倾向先上线再优化", "ids": ["m1", "m2", "m3"]}]
    mem.consolidate(T)
    tendency = mem.store.list_nodes(T, kinds=("tendency",))[0]
    assert tendency["state"] == "active" and len(tendency["attrs"]["support"]) == 3

    tendency["attrs"]["support"] += ["x1", "x2", "x3"]
    mem.store.put_node(tendency)
    clock.advance(days=61)
    mem.consolidate(T)
    value = mem.store.list_nodes(T, kinds=("value",))[0]
    assert value["state"] == "candidate" and value["attrs"]["needs_owner_confirm"]
    with pytest.raises(Refused):
        mem.correct(T, value["node_id"], "confirm", by_owner=False)
    assert mem.correct(T, value["node_id"], "confirm")["state"] == "active"


def test_the_night_merges_duplicates_and_keeps_a_snapshot(env):
    mem, model, _ = env
    model.extractions["Loka分身"] = {"nodes": [{"kind": "project", "label": "LOKA分身",
                                                "quote": "Loka分身"}]}
    model.extractions[LOKA] = LOKA_X
    mem.ingest(T, LOKA)
    a = find(mem.store, T, "project", "Loka 分身")
    twin = dict(a, node_id="n_dup", label="loka 分身 ", mentions=1)
    mem.store.put_node(twin)
    result = mem.consolidate(T)
    assert result["steps"]["merge"]["merged"] == 1
    assert len(mem.store.list_nodes(T, kinds=("project",))) == 1
    snaps = mem.snapshots(T)
    assert snaps[-1]["stats"]["nodes"] >= 1 and "by_layer" in snaps[-1]["stats"]


def test_the_heartbeat_consolidates_studies_within_budget_and_says_what_it_is_doing(env):
    mem, model, clock = env
    assert [a["do"] for a in mem.decide(T)] == ["consolidate"]
    mem.consolidate(T)
    for i in range(4):
        mem.ask_to_study(T, f"主题{i}")
    acts = mem.decide(T)
    assert [a["do"] for a in acts] == ["study"]
    for _ in range(3):
        gap_id = mem.decide(T)[0]["gap_id"]
        mem.begin_study(T, gap_id)
        mem.finish_study(T, gap_id, NOTES, examine=False)
    assert all(a["do"] != "study" for a in mem.decide(T))       # budget spent
    status = mem.status(T)
    assert status["study_today"] == {"done": 3, "budget": 3}
    assert status["activity"][0]["what"] == "rest"


def test_shadow_mode_writes_nothing_to_the_sea(env):
    _, model, clock = env
    mem = Memory(InMemoryStore(), model, embedder=None, shadow=True, clock=clock)
    model.extractions[LOKA] = LOKA_X
    out = mem.ingest(T, LOKA)
    assert out["shadow"] and mem.store.list_nodes(T) == []
    record = mem.store.get_record(out["record_id"])
    assert record["meta"]["extraction"]["nodes"][0]["label"] == "Loka 分身"


def test_registration_seeds_the_first_day(env):
    mem, _, _ = env
    made = mem.seed(T, {"about": "做区块链后端的", "current_thing": "把 PoUW 接进链里"},
                    name="东琪", core={"question": "这件事做完会被用上吗"})
    kinds = sorted(n["kind"] for n in made)
    assert kinds == ["person", "project", "value"]
    sea = mem.sea(T)
    assert all(n["evidence_count"] >= 1 for n in sea["nodes"] if n["kind"] != "person")
    assert "做区块链后端的" in mem.profile_text(T)


def test_the_owner_can_delete_for_real(env):
    mem, model, _ = env
    model.extractions[LOKA] = LOKA_X
    mem.ingest(T, LOKA)
    node = find(mem.store, T, "project", "Loka 分身")
    mem.correct(T, node["node_id"], "delete")
    assert mem.store.get_node(node["node_id"]) is None
    assert mem.store.list_evidence(node["node_id"]) == []


def test_a_greeting_still_has_what_they_are_busy_with_in_mind(env):
    """Borrowed from memory-sea: a greeting has nothing to search for, so the spotlight is
    topped up with what they brought up lately -- marked, so it is not recited."""
    mem, model, _ = env
    model.extractions[LOKA] = LOKA_X
    mem.ingest(T, LOKA)
    found = mem.recall(T, "晚上好")
    assert found["diagnosis"] == "no_match"
    filled = [c for c in found["chosen"] if c.get("filled")]
    assert [c["label"] for c in filled] == ["Loka 分身"]
    assert "最近在忙的" in mem.scene(T, "晚上好")["recall"]
    assert all(not c.get("filled") for c in mem.recall(T, "晚上好", audience="contact:x",
                                                        trust=1.0)["chosen"])


def test_recalled_lines_are_packed_whole_never_cut():
    from loka_memory.recall import render
    chosen = [{"node_id": str(i), "kind": "fact", "label": f"第{i}件事", "summary": "很长" * 40,
               "about": "owner", "q": 0.9, "hedge": "我记得", "deep": False} for i in range(5)]
    chosen.append({"node_id": "s", "kind": "fact", "label": "短的", "summary": "", "about": "owner",
                   "q": 0.9, "hedge": "我记得", "deep": False})
    text = render(chosen, limit=200)
    assert len(text) <= 200
    lines = [line for line in text.splitlines() if line.startswith("- ")]
    assert "- 我记得：短的" in lines                     # a shorter one after still fits
    assert all(line.endswith("很长") or line == "- 我记得：短的" for line in lines)


def test_pairs_of_filler_characters_do_not_count_as_words():
    from loka_memory.text import tokens
    toks = tokens("我的这个项目是不是")
    assert "我的" not in toks and "这个" not in toks and "项目" in toks


def test_the_same_thing_reworded_is_merged_without_embeddings(env):
    mem, model, _ = env
    for text, label in (("在写 Loka 分身记忆层设计", "Loka 分身记忆层设计"),
                        ("改完 Loka 分身记忆层设计稿", "Loka 分身记忆层设计稿")):
        model.extractions[text] = {"nodes": [{"kind": "project", "label": label,
                                              "quote": label}]}
        mem.ingest(T, text)
    assert len(mem.store.list_nodes(T, kinds=("project",))) == 2
    assert mem.consolidate(T)["steps"]["merge"]["merged"] == 1
    kept = mem.store.list_nodes(T, kinds=("project",))
    assert len(kept) == 1 and len(mem.store.list_evidence(kept[0]["node_id"])) == 2


def test_a_promise_surfaces_before_its_day_is_reminded_once_and_expires_after(env):
    mem, model, clock = env
    text = "答应业鑫周五前把记忆层接口文档发给他"
    model.extractions[text] = {"nodes": [
        {"kind": "promise", "label": "周五前给业鑫发接口文档", "quote": "把记忆层接口文档发给他",
         "due": "2026-11-21"},
        {"kind": "person", "label": "业鑫", "quote": "答应业鑫"}]}
    mem.ingest(T, text, zone="Asia/Shanghai")
    promise = find(mem.store, T, "promise", "周五前给业鑫发接口文档")
    assert promise["state"] == "active" and promise["attrs"]["due_at"] == "2026-11-21"
    assert any(link["kind"] == "person" for link in mem.node(T, promise["node_id"])["links"])

    # Two days out: it comes to mind whatever is said, but it is not yet time to remind.
    found = mem.recall(T, "今天天气不错")
    assert found["chosen"][0]["label"] == "周五前给业鑫发接口文档" and found["chosen"][0]["due"]
    assert "快到期的约定" in mem.scene(T, "今天天气不错")["recall"]
    assert all(a["do"] != "remind" for a in mem.decide(T))
    assert mem.recall(T, "今天天气不错", audience="contact:x", trust=1.0)["chosen"] == []

    clock.advance(days=1, hours=6)                          # within a day of it
    reminders = [a for a in mem.decide(T) if a["do"] == "remind"]
    assert [r["label"] for r in reminders] == ["周五前给业鑫发接口文档"]
    mem.mark_reminded(T, promise["node_id"])
    assert all(a["do"] != "remind" for a in mem.decide(T))  # once

    clock.advance(days=5)
    mem.consolidate(T)
    gone = mem.store.get_node(promise["node_id"])
    assert gone["state"] == "archived" and gone["attrs"]["expired"]
    assert all(not c.get("due") for c in mem.recall(T, "今天天气不错")["chosen"])


def test_a_date_the_model_wrote_in_another_shape_is_not_a_date(env):
    from loka_memory.extract import parse_due
    assert parse_due("2026-11-21") == "2026-11-21"
    assert parse_due("2026-11-21 15:00") == "2026-11-21T15:00"
    assert parse_due("周五") is None and parse_due("") is None


def test_uploaded_text_is_kept_by_default_and_cleared_only_after_a_set_window(env):
    mem, _, clock = env
    learned = [{"text": "常在深夜改代码", "quote": "凌晨两点提交", "about": "style"}]
    mem.absorb_material(T, learned, title="chat.json", excerpt="……凌晨两点提交了修复……" * 50)
    record = mem.store.list_records(T)[-1]
    assert record["channel"] == "material" and "凌晨两点" in record["text"]
    clock.advance(days=400)
    assert all(a["do"] != "purge" for a in mem.decide(T))     # kept: it can be relearned
    assert mem.purge_raw(T) == {"purged": 0}

    mem.keep_raw_hours = 24                                    # once real people use it
    clock.advance(hours=1)
    assert any(a["do"] == "purge" for a in mem.decide(T))
    assert mem.purge_raw(T) == {"purged": 1}
    record = mem.store.get_record(record["record_id"])
    assert "凌晨两点" not in record["text"] and record["meta"]["purged_at"]
    fact = find(mem.store, T, "fact", "常在深夜改代码")
    assert mem.node(T, fact["node_id"])["evidence"][0]["quote"] == "凌晨两点提交"
    assert mem.purge_raw(T) == {"purged": 0}


def test_relearning_finds_what_an_older_extractor_missed_without_counting_twice(env):
    """The reason raw records are kept: when the extractor gets better, everything already said
    is learned again, and only what is new is added."""
    mem, model, clock = env
    model.extractions[LOKA] = {"nodes": [{"kind": "project", "label": "Loka 分身",
                                          "quote": "在做 Loka 分身项目"}]}
    mem.ingest(T, LOKA)
    project = find(mem.store, T, "project", "Loka 分身")
    before = (project["mentions"], project["stability"])
    assert find(mem.store, T, "person", "业鑫") is None        # the old extractor missed him

    clock.advance(days=30)
    model.extractions[LOKA] = LOKA_X                           # a better extractor
    done = mem.relearn(T)
    assert done["records"] == 1 and done["new_nodes"] >= 1
    yexin = find(mem.store, T, "person", "业鑫")
    assert yexin is not None
    assert mem.node(T, yexin["node_id"])["evidence"][0]["record"]["said_at"].startswith(
        "2026-11-19")                                          # dated when it was said
    project = find(mem.store, T, "project", "Loka 分身")
    assert (project["mentions"], project["stability"]) == before   # not heard a second time
    assert len(mem.store.list_evidence(project["node_id"])) == 1

    again = mem.relearn(T)                                     # and again changes nothing
    assert again["new_nodes"] == 0 and again["new_evidence"] == 0
    assert len(mem.store.list_evidence(yexin["node_id"])) == 1
    assert mem.status(T)["last_relearn"]["records"] == 1


def test_relearning_never_lets_an_old_record_overwrite_a_newer_fact(env):
    mem, model, clock = env
    model.extractions["在 A 公司"] = {"facts": []}
    mem.ingest(T, "我在 A 公司上班")
    clock.advance(days=30)
    model.extractions["跳到 B 公司"] = {"facts": [{"subject": "我", "attribute": "公司",
                                                 "value": "B 公司", "quote": "我跳到 B 公司了"}]}
    mem.ingest(T, "我跳到 B 公司了")
    model.extractions["在 A 公司"] = {"facts": [{"subject": "我", "attribute": "公司",
                                               "value": "A 公司", "quote": "我在 A 公司上班"}]}
    mem.relearn(T)
    current = [f for f in mem.store.list_nodes(T, kinds=("fact",)) if not f["superseded_by"]]
    assert [f["summary"] for f in current] == ["B 公司"]


def _positions(mem):
    """Eight memories, four of them positions squeezed into facts."""
    from loka_memory.nodes import new_node
    labels = ["BTC 仓位 30%", "ETH 仓位成本 2400", "SOL 仓位加到 10%", "BTC 仓位止损 58000",
              "周会定在周一", "Loka 分身上线", "PoUW 验证", "业鑫在做 Agent"]
    out = []
    for label in labels:
        node = new_node(T, "fact", label, ontology_version=mem.schema.version, state="active",
                        origin="owner_said")
        mem.store.put_node(node)
        out.append(node)
    return out


POSITION = {"name": "Position", "label": "仓位", "hint": "持有的某个币或股票的仓位",
            "properties": [{"name": "symbol", "type": "string"},
                           {"name": "size_pct", "type": "double"},
                           {"name": "mood", "type": "feeling"}],
            "ids": ["m1", "m2", "m3", "m4"], "related_to": ["project"]}


def test_a_new_kind_is_only_a_draft_until_the_owner_accepts_it(env):
    from loka_memory.extract import check
    mem, model, _ = env
    nodes = _positions(mem)
    model.types = [{**POSITION, "name": "Project"},             # exists already
                   {**POSITION, "name": "Holding", "ids": ["m1", "m2"]},   # too few
                   POSITION]
    assert mem.discover_types(T) == {"proposed": 1, "name": "Position"}
    draft = mem.type_proposals(T)["proposals"][0]
    assert draft["status"] == "draft" and len(draft["members"]) == 4
    assert [p["name"] for p in draft["properties"]] == ["symbol", "size_pct"]   # no "feeling"
    assert draft["member_labels"][0] == "BTC 仓位 30%"
    # A draft changes nothing: no such kind yet, and the memories are still facts.
    assert not mem.schema_for(T).has_kind("position")
    assert mem.store.get_node(nodes[0]["node_id"])["kind"] == "fact"

    with pytest.raises(Refused):
        mem.decide_type(T, draft["id"], "accept", by_owner=False)
    done = mem.decide_type(T, draft["id"], "accept")
    assert done["status"] == "accepted" and done["moved"] == 4
    sea = mem.schema_for(T)
    assert sea.has_kind("position") and sea.version.endswith(f"+{T}.1")
    assert sea.allows("concerns", "position", "project")
    moved = mem.store.get_node(nodes[0]["node_id"])
    assert moved["kind"] == "position" and moved["attrs"]["previous_kind"] == "fact"
    assert mem.store.get_node(nodes[5]["node_id"])["kind"] == "fact"      # not a member
    assert next(n for n in mem.sea(T)["nodes"] if n["kind"] == "position")["layer"] == 2

    # From now on the extractor reads positions as positions.
    raw = {"nodes": [{"kind": "position", "label": "DOGE 仓位", "quote": "DOGE 仓位开了 5%"}]}
    assert check(sea, raw, "今天 DOGE 仓位开了 5%")["nodes"][0]["kind"] == "position"
    assert check(mem.schema, raw, "今天 DOGE 仓位开了 5%")["nodes"] == []  # not for others


def test_a_turned_down_kind_is_not_proposed_again(env):
    mem, model, _ = env
    _positions(mem)
    model.types = [POSITION]
    mem.discover_types(T)
    draft = mem.type_proposals(T)["proposals"][0]
    mem.decide_type(T, draft["id"], "reject")
    assert mem.discover_types(T)["proposed"] == 0
    assert not mem.schema_for(T).has_kind("position")
    with pytest.raises(Refused):
        mem.decide_type(T, draft["id"], "accept")                    # already decided


def _rehearsal_world(mem, model):
    """A tendency to lean on, a live project and a promise coming due."""
    from loka_memory.nodes import new_node
    tendency = new_node(T, "tendency", "倾向先上线再优化", ontology_version=mem.schema.version,
                        state="active", origin="inferred", q=0.6)
    mem.store.put_node(tendency)
    model.extractions[LOKA] = LOKA_X
    mem.ingest(T, LOKA, zone="Asia/Shanghai")
    text = "答应业鑫周五前把接口文档发给他"
    model.extractions[text] = {"nodes": [
        {"kind": "promise", "label": "周五前给业鑫发接口文档", "quote": "把接口文档发给他",
         "due": "2026-11-21"}]}
    mem.ingest(T, text, zone="Asia/Shanghai")
    return tendency


def test_a_rehearsal_is_a_prediction_not_a_memory_and_the_owner_grades_it(env):
    mem, model, clock = env
    tendency = _rehearsal_world(mem, model)
    model.prediction = {"prediction": "会先发一个粗版本，再慢慢补", "options": ["拖到下周"],
                        "confidence": 0.7, "basis": ["b1", "b99"]}
    assert any(a["do"] == "rehearse" for a in mem.decide(T))
    nodes_before = len(mem.store.list_nodes(T))
    assert mem.rehearse(T) == {"rehearsed": 2}
    assert mem.rehearse(T)["why"] == "done_today"                 # once a day
    assert all(a["do"] != "rehearse" for a in mem.decide(T))
    assert len(mem.store.list_nodes(T)) == nodes_before           # nothing entered the sea
    assert all("粗版本" not in c["summary"] + c["label"]
               for c in mem.recall(T, "接口文档发了吗")["chosen"])

    open_ = mem.rehearsals(T)["open"]
    assert {r["about_label"] for r in open_} == {"周五前给业鑫发接口文档", "Loka 分身"}
    first = next(r for r in open_ if r["about_label"] == "周五前给业鑫发接口文档")
    assert first["basis"] == [tendency["node_id"]]                # b99 does not exist
    mem.settle_rehearsal(T, first["rehearsal_id"], correct=True, outcome="周四晚发了初稿")
    assert mem.store.get_node(tendency["node_id"])["q"] == 0.65
    assert mem.rehearsals(T)["stats"]["accuracy"] == 1.0
    with pytest.raises(Refused):
        mem.settle_rehearsal(T, first["rehearsal_id"], correct=False)


def test_talking_about_it_settles_a_rehearsal_and_a_miss_costs_more(env):
    mem, model, clock = env
    tendency = _rehearsal_world(mem, model)
    model.prediction = {"prediction": "这周会先上线", "options": [], "confidence": 0.8,
                        "basis": ["b1"]}
    mem.rehearse(T)
    said = "Loka 分身这周决定先不上线了，等业鑫那边稳定"
    model.extractions[said] = {"nodes": [{"kind": "project", "label": "Loka 分身",
                                          "quote": "Loka 分身这周决定先不上线"}]}
    model.settlement = {"settled": True, "correct": False, "outcome": "决定先不上线"}
    out = mem.ingest(T, said, zone="Asia/Shanghai")
    assert len(out["settled"]) == 1
    settled = mem.rehearsals(T)["settled"][0]
    assert settled["settled_by"] == "conversation" and settled["correct"] is False
    assert mem.store.get_node(tendency["node_id"])["q"] == 0.5
    assert mem.rehearsals(T)["stats"] == {"settled": 1, "correct": 0, "accuracy": 0.0,
                                          "brier": 0.64}


def test_a_guess_with_nothing_behind_it_is_held_weakly_and_expires_unsettled(env):
    mem, model, clock = env
    _rehearsal_world(mem, model)
    model.prediction = {"prediction": "会按时发", "options": [], "confidence": 0.9,
                        "basis": []}
    mem.rehearse(T)
    assert all(r["confidence"] <= 0.4 for r in mem.rehearsals(T)["open"])
    clock.advance(days=12)
    mem.consolidate(T)
    summary = mem.rehearsals(T)
    assert summary["open"] == [] and summary["expired"] == 2
    assert summary["stats"]["settled"] == 0                       # expiry teaches nothing


def test_behavior_is_scoped_private_and_mood_expires(env):
    mem, model, clock = env
    said = "我今天有点烦，以后主网发布评审先给结论"
    model.extractions[said] = {"personality": [
        {"kind": "mood", "label": "有点烦", "quote": "我今天有点烦"},
        {"kind": "preference", "label": "评审顺序", "scope": "主网发布",
         "response": "先给结论", "quote": "以后主网发布评审先给结论"},
        {"kind": "habit", "label": "不存在的习惯", "response": "先检查",
         "quote": "没有说过这句话"},
    ]}
    mem.ingest(T, said)
    assert {item["kind"] for item in mem.scene(T, "主网发布")["behavior"]} == {
        "mood", "preference"
    }
    assert mem.scene(T, "主网发布", audience="contact:other", trust=1.0)["behavior"] == []
    assert [item["kind"] for item in mem.scene(T, "今天天气不错")["behavior"]] == ["mood"]
    clock.advance(hours=9)
    assert [item["kind"] for item in mem.scene(T, "主网发布")["behavior"]] == ["preference"]
    preference = find(mem.store, T, "preference", "评审顺序")
    mem.correct(T, preference["node_id"], "seal")
    assert mem.scene(T, "主网发布")["behavior"] == []
    mem.relearn(T)
    assert len(mem.store.list_nodes(T, kinds=("preference",))) == 1
