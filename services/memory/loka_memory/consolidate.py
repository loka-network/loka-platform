"""The night: merge, wire, fade, group, sink, and keep a picture of how the sea looked.

Each step is independent and reports on its own; one failing does not stop the rest, because a
night that dies at step two and never takes its snapshot is a night the growth replay cannot
show.

    merge      the same thing written twice -> one node, evidence and edges moved over
    wire       memories recalled together tonight -> their link grows stronger
    fade       decay: active -> dormant -> archived
    regions    group the sea into regions (label propagation); a region is named after its
               most connected node, so its name is always one of its own labels
    sink       patterns across >= 3 scenes -> tendency candidates (L3); stable tendencies ->
               value *proposals* (L4), which only the owner can confirm
    snapshot   counts by origin and layer, mastery, the frontier, the values held
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Any

from . import behavior
from . import kinds, promises, rehearse, retention
from .decay import decay_pass
from .embed import cosine
from .layers import FRONTIER, layer_of
from .model import BOOL, STR, arr, ask, obj
from .nodes import GAP_OPEN, add_evidence, find, link, new_node
from .store import MemoryStore, Row
from .text import clip, pair_similarity, parse_object

MERGE_SIMILARITY = 0.92
#: Character-pair overlap at which two labels of one kind are the same thing reworded. High on
#: purpose: below it, two nodes are left side by side rather than guessed into one.
MERGE_PAIRS = 0.85
TENDENCY_SCENES = 3
VALUE_AFTER_DAYS = 60
VALUE_SUPPORT = 6


def _bigrams(text: str) -> set[str]:
    clean = "".join(ch for ch in text.lower() if ch.isalnum())
    if len(clean) < 2:
        return {clean} if clean else set()
    return {clean[i:i + 2] for i in range(len(clean) - 1)}


def merge_duplicates(mem: Any, twin_id: str) -> dict[str, Any]:
    """Bucketed candidate blocking avoids O(N^2) scans while preserving exact merge semantics."""
    nodes = [n for n in mem.store.list_nodes(twin_id, states=("candidate", "active", "dormant"))
             if n["kind"] not in (*behavior.KINDS, "gap", "value") and not n.get("superseded_by")
             and not (n.get("attrs") or {}).get("is_owner")]
    merged = 0
    gone: set[str] = set()
    by_kind: dict[str, list[Row]] = defaultdict(list)
    for n in nodes:
        by_kind[n["kind"]].append(n)
    for group in by_kind.values():
        # Build bigram inverted index + embedded list for fast candidate generation
        bigram_index: dict[str, list[int]] = defaultdict(list)
        embedded_indices: list[int] = []
        for idx, n in enumerate(group):
            for bg in _bigrams(n["label"]):
                bigram_index[bg].append(idx)
            if n.get("embedding"):
                embedded_indices.append(idx)

        for i, keep in enumerate(group):
            if keep["node_id"] in gone:
                continue
            cand_indices: set[int] = set()
            for bg in _bigrams(keep["label"]):
                for j in bigram_index[bg]:
                    if j > i:
                        cand_indices.add(j)
            if keep.get("embedding"):
                for j in embedded_indices:
                    if j > i:
                        cand_indices.add(j)
            for j in sorted(cand_indices):
                other = group[j]
                if other["node_id"] in gone:
                    continue
                same = (keep["norm_label"] == other["norm_label"]
                        or pair_similarity(keep["label"], other["label"]) >= MERGE_PAIRS
                        or (cosine(keep.get("embedding"), other.get("embedding"))
                            >= MERGE_SIMILARITY and _confirm_same(mem, keep, other)))
                if same:
                    _merge(mem.store, keep, other)
                    gone.add(other["node_id"])
                    merged += 1
    return {"merged": merged}


def _confirm_same(mem: Any, a: Row, b: Row) -> bool:
    """Similar vectors are not the same thing ("Pearl" the project, "Pearl" the person). With
    a model, ask; without one, do not merge on similarity alone."""
    if mem.backend is None:
        return False
    reply = ask(
        mem.backend, "只输出 JSON。",
        f"合并判断：下面两条记忆说的是同一个东西吗？\nA：{a['label']}｜{a.get('summary')}\n"
        f"B：{b['label']}｜{b.get('summary')}\n输出：{{\"same\":true}}", obj({"same": BOOL}))
    return bool((parse_object(reply[0] if reply else None) or {}).get("same"))


def _merge(store: MemoryStore, keep: Row, other: Row) -> None:
    store.reassign_evidence(other["node_id"], keep["node_id"])
    for e in store.list_edges(keep["twin_id"]):
        if other["node_id"] not in (e["src"], e["dst"]):
            continue
        src = keep["node_id"] if e["src"] == other["node_id"] else e["src"]
        dst = keep["node_id"] if e["dst"] == other["node_id"] else e["dst"]
        store.delete_edge(e["src"], e["dst"], e["rel"])
        if src != dst:
            existing = store.get_edge(src, dst, e["rel"])
            weight = max(float(e["weight"]), float(existing["weight"]) if existing else 0)
            store.put_edge({**e, "src": src, "dst": dst, "weight": weight})
    keep["mentions"] = int(keep.get("mentions") or 0) + int(other.get("mentions") or 0)
    keep["stability"] = max(float(keep["stability"]), float(other["stability"]))
    if len(other.get("summary") or "") > len(keep.get("summary") or ""):
        keep["summary"] = other["summary"]
    if keep["state"] != "active" and other["state"] == "active":
        keep["state"] = "active"
    keep["attrs"].setdefault("merged_from", []).append(other["node_id"])
    store.put_node(keep)
    store.delete_node(other["node_id"])


def wire_coactivations(mem: Any, twin_id: str, since: datetime) -> dict[str, Any]:
    """Recalled together -> linked more strongly. Only what was chosen counts, not
    everything that flickered."""
    pairs = 0
    for trace in mem.store.list_traces(twin_id, limit=500, since=since):
        chosen = list(trace.get("chosen") or [])[:5]
        for i, a in enumerate(chosen):
            for b in chosen[i + 1:]:
                edge = mem.store.get_edge(a, b, "co_occurs") or mem.store.get_edge(
                    b, a, "co_occurs")
                if edge is None:
                    edge = link(mem.store, twin_id, a, b, "co_occurs", weight=0.1)
                edge["co_activations"] = int(edge.get("co_activations") or 0) + 1
                edge["weight"] = min(1.0, float(edge["weight"]) + 0.03)
                mem.store.put_edge(edge)
                pairs += 1
    return {"pairs": pairs}


def regions(mem: Any, twin_id: str) -> dict[str, Any]:
    """Label propagation over the live sea. Deterministic: ties go to the smaller id."""
    nodes = {n["node_id"]: n for n in mem.store.list_nodes(twin_id, states=("active",))
             if n["kind"] not in ("gap",) and not (n.get("attrs") or {}).get("is_owner")}
    adjacency: dict[str, dict[str, float]] = defaultdict(dict)
    for e in mem.store.list_edges(twin_id):
        if e["src"] in nodes and e["dst"] in nodes and float(e["weight"]) >= 0.1:
            w = float(e["weight"])
            adjacency[e["src"]][e["dst"]] = adjacency[e["src"]].get(e["dst"], 0) + w
            adjacency[e["dst"]][e["src"]] = adjacency[e["dst"]].get(e["src"], 0) + w
    label = {k: k for k in nodes}
    for _ in range(10):
        changed = False
        for node_id in sorted(nodes):
            votes: Counter[str] = Counter()
            for other, w in adjacency[node_id].items():
                votes[label[other]] += w
            if not votes:
                continue
            best = max(votes.values())
            pick = min(k for k, v in votes.items() if v == best)
            if votes.get(label[node_id], 0) < best and pick != label[node_id]:
                label[node_id] = pick
                changed = True
        if not changed:
            break
    groups: dict[str, list[str]] = defaultdict(list)
    for node_id, lab in label.items():
        groups[lab].append(node_id)
    named = 0
    for members in groups.values():
        if len(members) < 2:
            name = None
        else:
            hub = max(members, key=lambda m: (sum(adjacency[m].values()), m))
            name = nodes[hub]["label"]
            named += 1
        for m in members:
            if nodes[m].get("region") != name:
                nodes[m]["region"] = name
                mem.store.put_node(nodes[m])
    return {"regions": named}


SINK = """沉淀倾向：下面是这个人最近的一些取舍和经历（每条有编号）。
找出在至少 {n} 条**不同**记录里反复出现的同一种倾向（习惯性的反应或取舍方式）。
没有就返回空列表，不要硬凑；每个倾向必须列出支持它的编号。

{items}

输出：{{"tendencies":[{{"label":"一句话描述这个倾向","ids":["编号1","编号2","编号3"]}}]}}"""


def sink(mem: Any, twin_id: str, at: datetime) -> dict[str, Any]:
    """Episodes and judgments that keep showing the same pattern sink into a tendency."""
    since = at - timedelta(days=90)
    items = [n for n in mem.store.list_nodes(twin_id, kinds=("event", "judgment"),
                                              states=("active", "dormant"))
             if (n.get("created_at") or at) >= since]
    out = {"tendencies": 0, "value_proposals": 0}
    if len(items) >= TENDENCY_SCENES and mem.backend is not None:
        ids = {f"m{i + 1}": n for i, n in enumerate(items[-40:])}
        listing = "\n".join(f"{k}. [{n['kind']}] {n['label']}：{clip(n.get('summary') or '', 80)}"
                            for k, n in ids.items())
        prompt = SINK.format(n=TENDENCY_SCENES, items=listing)
        prompt += ("\n在同一 JSON 的 patterns 中提议有明确适用范围的 habit（反复做的步骤）"
                   "或 decisiontrait（特定条件下反复怎么选）。每条写 kind、label、scope、trigger、"
                   "response、ids。只有至少三个独立情境才提议，不能诊断或评估心理量表分数。")
        pattern_fields = {key: STR for key in ("kind", "label", "scope", "trigger", "response")}
        reply = ask(mem.backend, "只输出 JSON。", prompt, obj({
            "tendencies": arr(obj({"label": STR, "ids": arr(STR)})),
            "patterns": arr(obj({**pattern_fields, "ids": arr(STR)})),
        }))
        parsed = parse_object(reply[0] if reply else None) or {}
        for item in parsed.get("patterns") or []:
            if isinstance(item, dict):
                support = [ids[i] for i in dict.fromkeys(item.get("ids") or []) if i in ids]
                behavior.propose(mem, twin_id, item, support, at)
        for item in parsed.get("tendencies") or []:
            support = [ids[i] for i in dict.fromkeys(item.get("ids") or []) if i in ids]
            if len(support) < TENDENCY_SCENES or not item.get("label"):
                continue        # the rule, not the model, decides what counts as a pattern
            node = find(mem.store, twin_id, "tendency", str(item["label"]))
            if node is None:
                node = new_node(twin_id, "tendency", str(item["label"]),
                                ontology_version=mem.schema.version, origin="inferred",
                                state="candidate", at=at, q=0.5, s=0.6)
                node["attrs"]["support"] = []
                out["tendencies"] += 1
            have = set(node["attrs"].get("support") or [])
            for n in support:
                if n["node_id"] not in have:
                    node["attrs"]["support"] = [*node["attrs"].get("support", []),
                                                n["node_id"]]
            n_support = len(node["attrs"]["support"])
            node["q"] = round(min(0.9, 1 - 2.718 ** (-n_support / 4)), 3)
            if node["state"] == "candidate" and n_support >= TENDENCY_SCENES:
                node["state"] = "active"
                node["attrs"].setdefault("active_since", at.isoformat())
            node["updated_at"] = at
            mem.store.put_node(node)
            for n in support:
                link(mem.store, twin_id, node["node_id"], n["node_id"], "sank_from", weight=0.4)
                add_evidence(mem.store, node, level="inference",
                             quote=f"{n['label']}", record_id=None)

    # Tendencies that have held for a long time and across many scenes become value
    # *proposals*. The ontology forbids the twin from writing a value itself.
    forbidden = mem.schema.forbids("sink_to_value")
    for t in mem.store.list_nodes(twin_id, kinds=("tendency",), states=("active",)):
        since_str = (t.get("attrs") or {}).get("active_since")
        if not since_str or (t["attrs"].get("value_proposed")):
            continue
        held = at - datetime.fromisoformat(since_str)
        if held >= timedelta(days=VALUE_AFTER_DAYS) and \
                len(t["attrs"].get("support") or []) >= VALUE_SUPPORT:
            value = new_node(twin_id, "value", t["label"], ontology_version=mem.schema.version,
                             summary=t.get("summary") or "", origin="inferred",
                             state="candidate", at=at, q=t["q"], s=0.9,
                             attrs={"needs_owner_confirm": True, "privacy": 0.6,
                                    "blocked_by_norm": forbidden})
            mem.store.put_node(value)
            link(mem.store, twin_id, value["node_id"], t["node_id"], "sank_from", weight=0.6)
            t["attrs"]["value_proposed"] = value["node_id"]
            mem.store.put_node(t)
            out["value_proposals"] += 1
    return out


def stats(store: MemoryStore, twin_id: str) -> Row:
    nodes = store.list_nodes(twin_id)
    live = [n for n in nodes if n["state"] in ("active", "dormant", "candidate")]
    by_origin = Counter(n["origin"] for n in live if n["kind"] != "gap")
    by_layer = Counter(str(layer_of(n["kind"])) for n in live if n["kind"] != "gap")
    by_kind = Counter(n["kind"] for n in live)
    mastery = Counter(str(n.get("mastery") or 0) for n in live if n["kind"] == "concept")
    gap_states = Counter(n["state"] for n in nodes if n["kind"] == "gap")
    values = [{"node_id": n["node_id"], "label": n["label"], "state": n["state"]}
              for n in nodes if n["kind"] == "value"]
    return {
        "nodes": sum(1 for n in live if n["kind"] != "gap"),
        "by_origin": dict(by_origin), "by_layer": dict(by_layer), "by_kind": dict(by_kind),
        "by_state": dict(Counter(n["state"] for n in nodes if n["kind"] != "gap")),
        "mastery": dict(mastery),
        "frontier": {"open": sum(gap_states[s] for s in GAP_OPEN),
                     "closed": gap_states["closed"], "dropped": gap_states["dropped"]},
        "edges": len(store.list_edges(twin_id)),
        "values": values,
        "layers_note": {"frontier": FRONTIER},
    }


def run(mem: Any, twin_id: str, at: datetime | None = None) -> dict[str, Any]:
    """The whole night. Each step reports ok or its error; the snapshot is always taken."""
    at = at or mem.now()
    last = mem.store.get_state(twin_id, "last_consolidation")
    since = datetime.fromisoformat(last["at"]) if last else at - timedelta(days=1)
    before = stats(mem.store, twin_id)
    steps: dict[str, Any] = {}
    for name, fn in (("merge", lambda: merge_duplicates(mem, twin_id)),
                     ("wire", lambda: wire_coactivations(mem, twin_id, since)),
                     ("fade", lambda: decay_pass(mem.store, twin_id, at)),
                     ("purge", lambda: retention.purge(mem, twin_id, at)),
                     ("rehearsals", lambda: rehearse.expire(mem, twin_id, at)),
                     ("expire", lambda: promises.expire(
                         mem, twin_id, at, mem.store.get_state(twin_id, "zone"))),
                     ("sink", lambda: sink(mem, twin_id, at)),
                     ("regions", lambda: regions(mem, twin_id)),
                     ("discover", lambda: kinds.discover(mem, twin_id, at))):
        try:
            steps[name] = {"ok": True, **fn()}
        except Exception as exc:     # one step failing must not cost the night
            steps[name] = {"ok": False, "error": type(exc).__name__}
    after = stats(mem.store, twin_id)
    day = at.date().isoformat()
    mem.store.put_snapshot(twin_id, day, {**after, "steps": steps})
    change = {
        "nodes": after["nodes"] - before["nodes"],
        "gaps_closed": after["frontier"]["closed"] - before["frontier"]["closed"],
        "gaps_open": after["frontier"]["open"],
    }
    result = {"at": at.isoformat(), "day": day, "steps": steps, "change": change}
    mem.store.put_state(twin_id, "last_consolidation", result)
    return result
