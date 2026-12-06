"""Recall: what comes to mind before it speaks, and how sure it sounds about each piece.

    seeds      structure (names it recognises) + BM25 + vectors, fused by RRF
    spread     two hops along edges, halving each hop
    weigh      activation × emotion × recency × stability × access
    spotlight  the top few (capacity 5); urgent ones may jump the queue
    word       "I remember" / "I think" / "only vaguely", by how sure it is
    guard      for anyone but the owner: willing to say it? sealed never surfaces
    diagnose   found nothing -- never learned (open a gap), archived (wake it), or a miss

Recall is not a mention: nothing here makes a memory more stable. Every recall is written down
(a trace) with what it lit, what it chose and why, which is what the sea's live view replays.
"""

from __future__ import annotations

import math
from collections import Counter
from datetime import datetime
from typing import Any

from . import behavior
from . import gaps
from .decay import retention
from .embed import cosine
from .layers import PRIVACY_OF, is_deep
from .nodes import new_id
from .store import Row
from .text import clamp, clip, norm_label, tokens

CAPACITY = 5
SEEDS = 8
HOP_DECAY = 0.5
RRF_K = 60
#: A node must reach this share of the strongest activation to be chosen.
RELATIVE_FLOOR = 0.25
WILLING_FLOOR = 0.35

SURE, FAIRLY = 0.75, 0.5


def hedge(q: float) -> str:
    if q >= SURE:
        return "我记得"
    if q >= FAIRLY:
        return "大概记得"
    return "只记得一点，不太确定"


def willingness(node: Row, *, trust: float, threat: float = 0.0) -> float:
    """willingness = clamp(trust − privacy − 0.5·threat + 0.4). Knowing is not telling."""
    privacy = float((node.get("attrs") or {}).get("privacy",
                                                  PRIVACY_OF.get(node["kind"], 0.3)))
    return clamp(trust - privacy - 0.5 * threat + 0.4)


def _bm25(query: list[str], docs: dict[str, list[str]], k1: float = 1.4,
          b: float = 0.75) -> dict[str, float]:
    if not query or not docs:
        return {}
    n = len(docs)
    avg = sum(len(d) for d in docs.values()) / n or 1.0
    df: Counter[str] = Counter()
    for toks in docs.values():
        df.update(set(toks))
    scores: dict[str, float] = {}
    for node_id, toks in docs.items():
        tf = Counter(toks)
        score = 0.0
        for term in set(query):
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            score += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(toks) / avg))
        if score > 0:
            scores[node_id] = score
    return scores


def _rank(scores: dict[str, float]) -> list[str]:
    return [k for k, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)]


def _rrf(*rankings: list[str]) -> dict[str, float]:
    fused: dict[str, float] = {}
    for ranking in rankings:
        for pos, node_id in enumerate(ranking[:SEEDS * 3]):
            fused[node_id] = fused.get(node_id, 0.0) + 1.0 / (RRF_K + pos + 1)
    return fused


def recall(mem: Any, twin_id: str, query: str, *, audience: str = "owner",
           trust: float = 1.0, capacity: int = CAPACITY, write_trace: bool = True,
           open_gaps: bool = True) -> dict[str, Any]:
    at = mem.now()
    store = mem.store
    pool = [n for n in store.list_nodes(twin_id, states=("active", "dormant", "candidate"))
            if n["kind"] != "gap" and n["kind"] not in behavior.KINDS and not n.get("sealed")]
    by_id = {n["node_id"]: n for n in pool}
    q_tokens = tokens(query)
    q_norm = norm_label(query)

    # Seeds: names it recognises, words in common, and meaning (when it has vectors).
    routed = [n["node_id"] for n in pool
              if len(n["norm_label"]) >= 2 and n["norm_label"] in q_norm
              and not (n.get("attrs") or {}).get("is_owner")]
    docs = {n["node_id"]: tokens(f"{n['label']} {n.get('summary') or ''}") for n in pool}
    lexical = _rank(_bm25(q_tokens, docs))
    semantic: list[str] = []
    if mem.embedder is not None and query.strip():
        vec = mem.embedder.embed([query])
        if vec:
            sims = {n["node_id"]: cosine(vec[0], n.get("embedding")) for n in pool
                    if n.get("embedding")}
            semantic = [k for k in _rank(sims) if sims[k] >= 0.35]
    fused = _rrf(routed, lexical, semantic)
    # Dormant memories come back only on a strong match: a name, or the top of a ranking.
    for node_id in list(fused):
        node = by_id[node_id]
        if node["state"] == "dormant" and node_id not in routed[:3] and \
                node_id not in lexical[:2]:
            del fused[node_id]
        elif node["state"] == "candidate" and node_id not in routed:
            fused[node_id] *= 0.5
    seeds = dict(sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:SEEDS])
    top = max(seeds.values(), default=0.0) or 1.0
    activation = {k: v / top for k, v in seeds.items()}

    # Spread two hops. The owner's own node is a hub everything touches, so it does not pass
    # activation on; otherwise every recall would light up the whole sea through "me".
    owner_ids = {n["node_id"] for n in pool if (n.get("attrs") or {}).get("is_owner")}
    edges = store.list_edges(twin_id)
    adjacency: dict[str, list[tuple[str, float]]] = {}
    for e in edges:
        adjacency.setdefault(e["src"], []).append((e["dst"], float(e["weight"])))
        adjacency.setdefault(e["dst"], []).append((e["src"], float(e["weight"])))
    frontier = dict(activation)
    for _ in range(2):
        nxt: dict[str, float] = {}
        for node_id, act in frontier.items():
            if node_id in owner_ids:
                continue
            for other, weight in adjacency.get(node_id, []):
                if other not in by_id or by_id[other]["state"] == "dormant":
                    continue
                gain = act * HOP_DECAY * weight
                if gain > activation.get(other, 0.0) and gain > nxt.get(other, 0.0):
                    nxt[other] = gain
        for k, v in nxt.items():
            activation[k] = max(activation.get(k, 0.0), v)
        frontier = nxt

    # Weigh what lit up by what makes a memory come to mind.
    lit: list[dict[str, Any]] = []
    for node_id, act in activation.items():
        node = by_id.get(node_id)
        if node is None or node_id in owner_ids:
            continue
        emotion = 1.0 + 0.3 * float(node.get("e") or 0)
        recency = 0.6 + 0.4 * retention(node, at)
        stable = 0.7 + 0.3 * min(1.0, float(node.get("stability") or 1) / 10.0)
        access = 0.5 + 0.5 * float(node.get("access") or 1)
        score = act * emotion * recency * stable * access
        lit.append({"node_id": node_id, "kind": node["kind"], "label": node["label"],
                    "activation": round(act, 4), "score": round(score, 4),
                    "seed": node_id in seeds})
    lit.sort(key=lambda x: x["score"], reverse=True)

    # The spotlight.
    best = lit[0]["score"] if lit else 0.0
    chosen: list[dict[str, Any]] = []
    withheld: list[dict[str, Any]] = []
    urgent = [x for x in lit if (by_id[x["node_id"]].get("attrs") or {}).get("urgent")]
    for item in urgent + [x for x in lit if x not in urgent]:
        if len(chosen) >= capacity:
            break
        if item["score"] < best * RELATIVE_FLOOR and item not in urgent:
            break
        node = by_id[item["node_id"]]
        if audience != "owner":
            w = willingness(node, trust=trust)
            if w < WILLING_FLOOR:
                withheld.append({"node_id": node["node_id"], "why": "privacy",
                                 "willingness": round(w, 3)})
                continue
        if any(c["node_id"] == node["node_id"] for c in chosen):
            continue
        q = float(node.get("q") or 0.5) * (0.6 if node["state"] == "candidate" else 1.0)
        chosen.append({
            "node_id": node["node_id"], "kind": node["kind"], "label": node["label"],
            "summary": node.get("summary") or "", "about": node.get("about"),
            "origin": node.get("origin"), "q": round(q, 3), "hedge": hedge(q),
            "deep": is_deep(node["kind"]), "score": item["score"],
            "mastery": node.get("mastery"),
        })

    diagnosis = None
    gap = None
    if not chosen:
        diagnosis, gap = _diagnose(mem, twin_id, query, q_tokens, at, open_gaps=open_gaps)
    if audience == "owner":
        _surface_due(mem, twin_id, chosen, at)
    if len(chosen) < FILL_BELOW and audience == "owner":
        _fill_recent(chosen, pool, at, capacity)

    traits = behavior.guidance(mem, twin_id, query) if audience == "owner" else []
    trace_id = None
    if write_trace:
        trace_id = new_id("tr")
        store.add_trace({"trace_id": trace_id, "twin_id": twin_id, "query": clip(query, 300),
                         "audience": audience, "lit": lit[:30],
                         "chosen": [c["node_id"] for c in chosen], "diagnosis": diagnosis,
                         "ontology_version": mem.schema_for(twin_id).version})
    return {"query": query, "audience": audience, "chosen": chosen, "traits": traits,
            "lit": lit[:30], "withheld": withheld, "diagnosis": diagnosis,
            "gap": gaps.summary(gap) if gap else None, "trace_id": trace_id,
            "ontology_version": mem.schema_for(twin_id).version}


#: Fewer matches than this and the spotlight is topped up with what they talked about lately.
FILL_BELOW = 3
#: Only these kinds are "what is going on with them" -- a concept it read up on or a source
#: page is not something to bring up unprompted.
FILL_KINDS = ("project", "event", "fact", "judgment", "person")


def _surface_due(mem: Any, twin_id: str, chosen: list[dict[str, Any]], at: datetime) -> None:
    """A promise coming due comes to mind whatever was said -- the "danger jumps the queue"
    channel, for the one kind of memory that is about the future. At most two, soonest first,
    ahead of everything else."""
    from . import promises

    have = {c["node_id"] for c in chosen}
    zone = mem.store.get_state(twin_id, "zone")
    due = [p for p in promises.due(mem, twin_id, zone=zone, at=at) if p["node_id"] not in have]
    for node in reversed(due[:2]):
        chosen.insert(0, {
            "node_id": node["node_id"], "kind": "promise", "label": node["label"],
            "summary": node.get("summary") or "", "about": node.get("about"),
            "origin": node.get("origin"), "q": float(node.get("q") or 0.8), "hedge": "我记得",
            "deep": False, "score": 0.0, "mastery": None, "due": True,
            "due_at": node["attrs"].get("due_at"),
        })


def _fill_recent(chosen: list[dict[str, Any]], pool: list[Row], at: datetime,
                 capacity: int) -> None:
    """A greeting ("晚上好", "在干嘛") has nothing to search for, and a reply to it from an
    empty recall is a stranger's reply. So when little matched, it also has in mind what the
    owner brought up most recently -- marked as such, so the voice knows these were not asked
    about and should not be recited. (After memory-sea's "兜底补齐".)"""
    have = {c["node_id"] for c in chosen}
    recent = sorted(
        (n for n in pool if n["state"] == "active" and n["kind"] in FILL_KINDS
         and n["node_id"] not in have and not (n.get("attrs") or {}).get("is_owner")),
        key=lambda n: n.get("last_mentioned_at") or n.get("created_at") or at, reverse=True)
    for node in recent:
        if len(chosen) >= capacity:
            break
        q = float(node.get("q") or 0.5)
        chosen.append({
            "node_id": node["node_id"], "kind": node["kind"], "label": node["label"],
            "summary": node.get("summary") or "", "about": node.get("about"),
            "origin": node.get("origin"), "q": round(q, 3), "hedge": hedge(q),
            "deep": False, "score": 0.0, "mastery": node.get("mastery"), "filled": True,
        })


def _diagnose(mem: Any, twin_id: str, query: str, q_tokens: list[str], at: datetime, *,
              open_gaps: bool) -> tuple[str, Row | None]:
    """Why nothing came to mind. Each answer leads somewhere different."""
    if not q_tokens:
        return "empty_query", None
    archived = mem.store.list_nodes(twin_id, states=("archived",))
    docs = {n["node_id"]: tokens(f"{n['label']} {n.get('summary') or ''}") for n in archived
            if not n.get("superseded_by") and not n.get("sealed")}
    hits = _rank(_bm25(q_tokens, docs))
    if hits:
        node = mem.store.get_node(hits[0])
        if node is not None:
            # It knew this once and let it fade. Bring it back to dormant: found again, but
            # not yet strengthened -- only the owner mentioning it does that.
            node["state"] = "dormant"
            node["updated_at"] = at
            mem.store.put_node(node)
            return "archived_woken", None
    has_any = bool(mem.store.list_nodes(twin_id, states=("active",)))
    if not has_any:
        return "sea_empty", None
    if open_gaps and len(query.strip()) >= 4 and _asks_about_something(query):
        gap = gaps.open_gap(mem.store, twin_id, clip(query.strip(), 40),
                            reason="recall_empty", ontology_version=mem.schema.version,
                            at=at, quote=f"被问到却想不起来：{clip(query, 200)}")
        return "never_learned", gap
    return "no_match", None


_ASKING = ("什么", "吗", "怎么", "为什么", "哪", "谁", "多少", "是不是", "记得", "?", "？",
           "what", "how", "why", "who", "remember")


def _asks_about_something(query: str) -> bool:
    low = query.lower()
    return any(w in low for w in _ASKING)


HEAD_DUE = "快到期的约定（合适的时候提醒一句）："
HEAD_FACTS = "想起来的："
HEAD_RECENT = "TA 最近在忙的（没问到就别主动提）："
HEAD_TONE = "这个人对这类事的倾向（影响语气和取舍，不要直接复述）："


def render(chosen: list[dict[str, Any]], limit: int = 1000) -> str:
    """The recalled lines as the voice reads them: each with how sure it is, deep ones as
    tone, things it read up on marked as its own reading.

    Packed whole: a line that does not fit is skipped, never cut, and a shorter one after it
    may still go in. Half a memory is worse than none -- it reads as a complete one.
    """
    sections: dict[str, list[str]] = {HEAD_DUE: [], HEAD_FACTS: [], HEAD_RECENT: [],
                                      HEAD_TONE: []}
    for c in chosen:
        if c.get("due"):
            when = str(c.get("due_at") or "").replace("T", " ")
            sections[HEAD_DUE].append(f"- {c['label']}（{when}）")
            continue
        if c["deep"]:
            line = f"- {c['label']}" + (f"（{c['summary']}）" if c["summary"] else "")
            sections[HEAD_TONE].append(line)
            continue
        lead = "我查到" if c.get("about") == "world" else c["hedge"]
        body = c["label"] if not c["summary"] or c["summary"] in c["label"] else \
            f"{c['label']}：{c['summary']}"
        sections[HEAD_RECENT if c.get("filled") else HEAD_FACTS].append(f"- {lead}：{body}")
    used = 0
    out: list[str] = []
    for head, lines in sections.items():
        kept: list[str] = []
        for line in lines:
            cost = len(line) + 1 + (0 if kept else len(head) + 1)
            if used + cost > limit:
                continue
            used += cost
            kept.append(line)
        if kept:
            out.append(head + "\n" + "\n".join(kept))
    return "\n".join(out)
