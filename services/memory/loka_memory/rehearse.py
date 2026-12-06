"""Rehearsal: the twin predicts what the owner will do, before they do it, and keeps score.

This is how a twin finds out whether it actually knows someone. Recalling what they said is
easy to fake; predicting what they will choose next is not. So once a day it picks what is
coming up -- a promise falling due, a project they are in the middle of -- and, from their
tendencies, past choices and values, writes down what they will most likely do, how sure it
is, and which memories it reasoned from.

The iron rule (from 凌 ep7): a rehearsal is not a memory. Nothing here is ever recalled as
something the owner said or did, and an unsettled prediction changes nothing. Only the result
counts, and it counts in one place: how sure the twin is of the tendencies it leaned on --
up a little when it was right, down more when it was wrong, because a pattern that misleads
is worse than one that is merely unconfirmed.

Settled three ways:
  * by conversation: when the owner next talks about the thing it predicted, one model call
    asks whether what they said is the outcome;
  * by the owner, on the page: right or wrong;
  * not at all: three days past its date with no outcome, it expires and teaches nothing.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from . import behavior, promises
from .model import BOOL, NUM, STR, arr, ask, obj
from .store import Row
from .text import clamp, clip, parse_object, tokens

#: Rehearsals per twin per day: each one is a model call.
PER_DAY = 2
#: A project counts as "in the middle of" if the owner brought it up this recently.
PROJECT_FRESH = timedelta(days=7)
#: How far ahead a project rehearsal looks.
PROJECT_HORIZON = timedelta(days=7)
EXPIRE_AFTER = timedelta(days=3)
#: A prediction with nothing in the sea behind it is a guess and is recorded as one.
UNSUPPORTED_CAP = 0.4
UP, DOWN = 0.05, 0.10

PREDICT = """预演：根据这个人的倾向、过去的取舍和价值观，预测他在下面这件事上接下来会怎么做。
只能根据给出的材料推断，不要编；材料不够就把 confidence 写低。basis 写你依据了哪几条（编号）。

这个人：{profile}

可以依据的：
{basis}

过去确认过的同类情境回答（属于当时的选择）：
{feedback}

要预演的事：{situation}

输出：{{"prediction":"一句话：他最可能怎么做","options":["另一种可能","再一种可能"],
"confidence":0.6,"basis":["b1"]}}"""

PREDICT_SCHEMA = obj({"prediction": STR, "options": arr(STR), "confidence": NUM,
                      "basis": arr(STR)})

SETTLE = """预演结算：之前预测这个人在「{situation}」上会：{prediction}
他刚刚说：{said}

这句话说明了实际结果吗？说明了的话，预测对不对？没说明就 settled=false。
输出：{{"settled":true,"correct":true,"outcome":"一句话写实际结果"}}"""

SETTLE_SCHEMA = obj({"settled": BOOL, "correct": BOOL, "outcome": STR})


def _zone(mem: Any, twin_id: str) -> str | None:
    return mem.store.get_state(twin_id, "zone")


def _day(mem: Any, twin_id: str, at: datetime) -> str:
    return promises.local_now(at, _zone(mem, twin_id)).date().isoformat()


def situations(mem: Any, twin_id: str, at: datetime) -> list[dict[str, Any]]:
    """What is coming up that has no open rehearsal yet: promises first, then live projects."""
    open_about = {r.get("about_node") for r in mem.store.list_rehearsals(twin_id,
                                                                          states=("open",))}
    out = []
    for p in promises.due(mem, twin_id, zone=_zone(mem, twin_id), at=at):
        if p["node_id"] in open_about:
            continue
        when = promises.due_at(p)
        day = str(p["attrs"].get("due_at", "")).replace("T", " ")
        out.append({"about": p, "due_at": when,
                    "text": f"约定：{p['label']}（{day}）。他会按时做到吗？会怎么做？"})
    projects = sorted(
        (n for n in mem.store.list_nodes(twin_id, kinds=("project",), states=("active",))
         if n["node_id"] not in open_about and n.get("last_mentioned_at")
         and at - _aware(n["last_mentioned_at"], at) <= PROJECT_FRESH),
        key=lambda n: n["last_mentioned_at"], reverse=True)
    for n in projects:
        out.append({"about": n, "due_at": None,
                    "text": f"项目：{n['label']}"
                            + (f"（{clip(n['summary'], 60)}）" if n.get("summary")
                               and n["summary"] != n["label"] else "")
                            + "。接下来一周，他在这件事上最可能做什么取舍？"})
    return out


def _aware(moment: datetime, ref: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=ref.tzinfo)


def _basis(mem: Any, twin_id: str) -> dict[str, Row]:
    """What a prediction may lean on: tendencies, values, behavior traits, and recent choices."""
    at = mem.now()
    nodes = [n for n in mem.store.list_nodes(
        twin_id, kinds=("tendency", "value", "habit", "decisiontrait", "preference", "mood"),
        states=("active",)) if not n.get("superseded_by") and behavior.current(n, at)]
    nodes += mem.store.list_nodes(twin_id, kinds=("judgment",), states=("active",))[-12:]
    return {f"b{i + 1}": n for i, n in enumerate(nodes) if not n.get("sealed")}


def due_today(mem: Any, twin_id: str, at: datetime) -> bool:
    return mem.store.get_state(twin_id, "rehearsal_day") != _day(mem, twin_id, at) \
        and bool(situations(mem, twin_id, at))


def run(mem: Any, twin_id: str, at: datetime | None = None) -> dict[str, Any]:
    """Today's rehearsals. At most PER_DAY, once per local day."""
    at = at or mem.now()
    day = _day(mem, twin_id, at)
    if mem.store.get_state(twin_id, "rehearsal_day") == day:
        return {"rehearsed": 0, "why": "done_today"}
    mem.store.put_state(twin_id, "rehearsal_day", day)
    if mem.backend is None:
        return {"rehearsed": 0, "why": "no_model"}
    made = sum(_predict(mem, twin_id, item["text"], item["about"]["node_id"],
                        item["due_at"], at) is not None
               for item in situations(mem, twin_id, at)[:PER_DAY])
    return {"rehearsed": made}


def _format_basis_line(key: str, node: Row) -> str:
    labels = {
        "tendency": "倾向", "value": "价值观", "judgment": "取舍",
        "habit": "习惯", "decisiontrait": "决策特征", "preference": "偏好", "mood": "当下状态",
    }
    tag = labels.get(node["kind"], node["kind"])
    attrs = node.get("attrs") or {}
    if node["kind"] in behavior.KINDS and (attrs.get("trigger") or attrs.get("response")):
        cond = attrs.get("trigger") or attrs.get("scope") or ""
        resp = attrs.get("response") or ""
        detail = f"（{cond} → {resp}）" if cond and resp else f"：{clip(resp or cond, 60)}"
        return f"{key}. [{tag}] {node['label']}{detail}"
    return (f"{key}. [{tag}] {node['label']}"
            + (f"：{clip(node['summary'], 50)}" if node.get("summary") else ""))


def _predict(mem: Any, twin_id: str, situation: str, about_node: str | None,
             due_at: datetime | None, at: datetime, language: str = "zh") -> Row | None:
    basis = _basis(mem, twin_id)
    listing = "\n".join(_format_basis_line(key, node) for key, node in basis.items()) or "（还没有）"
    previous = feedback_context(mem, twin_id, situation)
    examples = "\n".join(
        f"{clip(item['situation'], 100)} → {item['choice']}（{clip(item['reason'], 100)}）"
        for item in previous
    ) or "（还没有）"
    profile = mem.profile_text(twin_id, limit=300) or "（还不太了解）"
    system = "Output JSON only. Write the prediction and options in English." if language == "en" \
        else "只输出 JSON。预测和选项用简体中文。"
    reply = ask(mem.backend, system, PREDICT.format(
        profile=profile, basis=listing, feedback=examples, situation=situation,
    ), PREDICT_SCHEMA)
    raw = parse_object(reply[0] if reply else None) or {}
    prediction = clip(str(raw.get("prediction") or ""), 120)
    if not prediction:
        return None
    raw_basis = raw.get("basis")
    used = list(dict.fromkeys(basis[key]["node_id"] for key in raw_basis
                              if isinstance(key, str) and key in basis)) \
        if isinstance(raw_basis, list) else []
    confidence = clamp(raw.get("confidence", 0.5), 0.05, 0.95)
    if not used:
        confidence = min(confidence, UNSUPPORTED_CAP)
    raw_options = raw.get("options")
    options = [clip(option.strip(), 80) for option in raw_options
               if isinstance(option, str) and option.strip()][:3] \
        if isinstance(raw_options, list) else []
    row = {
        "rehearsal_id": f"rh_{uuid.uuid4().hex[:10]}", "twin_id": twin_id,
        "situation": situation, "about_node": about_node, "prediction": prediction,
        "options": options, "confidence": round(confidence, 3), "basis": used,
        "due_at": due_at.replace(tzinfo=at.tzinfo) if due_at else at + PROJECT_HORIZON,
        "state": "open", "created_at": at,
    }
    mem.store.put_rehearsal(row)
    return row


REPLAY_PREFIX = "rh_replay_"
PRICE_REPLAY = {
    "zh": ("假设价格回放：价格先上涨、再回调，期间没有新信息。",
           ("上涨时买入", "等回调再买", "不入场")),
    "en": ("Hypothetical price replay: the price rose, then pulled back, with no new information.",
           ("Buy on the rise", "Buy on the pullback", "Stay out")),
}


def save_price_replay(mem: Any, twin_id: str, feedback_id: str,
                      language: str, point: int, reason: str) -> Row:
    """A fixed comparison for a hypothetical choice, outside the real prediction ledger."""
    situation, options = PRICE_REPLAY[language]
    rehearsal_id = REPLAY_PREFIX + uuid.uuid5(uuid.NAMESPACE_URL, f"loka:{twin_id}:{feedback_id}").hex
    if mem.store.get_rehearsal(rehearsal_id) is None:
        mem.store.put_rehearsal({
            "rehearsal_id": rehearsal_id, "twin_id": twin_id, "situation": situation,
            "about_node": None, "prediction": options[1], "options": list(options),
            "confidence": 0.5, "basis": [], "due_at": None, "state": "open",
            "created_at": mem.now(),
        })
    return save_feedback(mem, twin_id, rehearsal_id, feedback_id, options[point], reason)


def preview(mem: Any, twin_id: str, situation: str, language: str) -> Row | None:
    """Prepare a hypothetical decision the owner can respond to immediately."""
    at = mem.now()
    recent = [row for row in mem.store.list_rehearsals(twin_id)
              if not row["rehearsal_id"].startswith(REPLAY_PREFIX)
              and not row.get("about_node") and _day(mem, twin_id, row["created_at"]) ==
              _day(mem, twin_id, at)]
    for row in recent:
        if row["state"] == "open" and row["situation"] == situation:
            return row
    if len(recent) >= PER_DAY:
        raise ValueError("daily_limit")
    if mem.backend is None:
        return None
    return _predict(mem, twin_id, situation, None, None, at, language)


def save_feedback(mem: Any, twin_id: str, rehearsal_id: str, feedback_id: str,
                  choice: str, reason: str) -> Row:
    source = mem.store.get_rehearsal(rehearsal_id)
    if source is None or source["twin_id"] != twin_id:
        raise LookupError(rehearsal_id)
    if source["state"] == "expired":
        raise ValueError("rehearsal_expired")
    row = {"feedback_id": feedback_id, "twin_id": twin_id, "rehearsal_id": rehearsal_id,
           "choice": choice, "reason": reason, "created_at": mem.now()}
    if not mem.store.add_feedback(row):
        previous = mem.store.get_feedback(twin_id, feedback_id)
        if not (previous and previous["withdrawn_at"] is None and
                all(previous[key] == row[key] for key in ("rehearsal_id", "choice", "reason"))):
            raise ValueError("feedback_conflict")
        row = previous
    return feedback_public({**row, "situation": source["situation"],
                            "prediction": source["prediction"]})


def feedback_public(row: Row) -> Row:
    out = {key: row[key] for key in ("feedback_id", "rehearsal_id", "situation",
                                     "prediction", "choice", "reason")}
    created_at = row["created_at"].astimezone(UTC).isoformat()
    return {**out, "created_at": created_at, "source": "owner"}


def feedback_context(mem: Any, twin_id: str, query: str) -> list[Row]:
    """Only retrieve examples in scope. The model's original guess provides no evidence."""
    query_terms = set(tokens(query))
    if len(query_terms) < 2:
        return []
    rows = mem.store.list_feedback(twin_id, limit=50)
    return [{key: row[key] for key in ("feedback_id", "situation", "choice", "reason")}
            for row in rows if len(query_terms.intersection(tokens(row["situation"]))) >= 2][:3]


def settle(mem: Any, twin_id: str, rehearsal_id: str, *, correct: bool, outcome: str = "",
           by: str = "owner", at: datetime | None = None) -> Row:
    """Record the outcome, and let it move how sure the twin is of what it leaned on."""
    at = at or mem.now()
    r = mem.store.get_rehearsal(rehearsal_id)
    if r is None or r["twin_id"] != twin_id:
        raise LookupError(rehearsal_id)
    if r["rehearsal_id"].startswith(REPLAY_PREFIX):
        raise ValueError("hypothetical_replay")
    if r["state"] != "open":
        raise ValueError(f"already {r['state']}")
    r.update(state="settled", correct=bool(correct), outcome=clip(outcome, 200), settled_by=by,
             settled_at=at)
    mem.store.put_rehearsal(r)
    for node_id in r.get("basis") or []:
        node = mem.store.get_node(node_id)
        if node is None:
            continue
        key = "rehearsal_hits" if correct else "rehearsal_misses"
        node["attrs"][key] = int(node["attrs"].get(key) or 0) + 1
        if node["kind"] == "tendency":       # values are the owner's; they are not graded
            q = float(node.get("q") or 0.5)
            node["q"] = round(min(0.95, q + UP) if correct else max(0.1, q - DOWN), 3)
        node["updated_at"] = at
        mem.store.put_node(node)
    stats = mem.store.get_state(twin_id, "rehearsal_stats") or {
        "settled": 0, "correct": 0, "brier_sum": 0.0}
    stats["settled"] += 1
    stats["correct"] += int(bool(correct))
    stats["brier_sum"] += (float(r["confidence"]) - (1.0 if correct else 0.0)) ** 2
    mem.store.put_state(twin_id, "rehearsal_stats", stats)
    return r


def from_conversation(mem: Any, twin_id: str, said: str, touched: set[str]) -> list[str]:
    """When the owner talks about something it rehearsed, ask whether that was the outcome.
    One call per open rehearsal the message touched; none otherwise."""
    if not touched or mem.backend is None:
        return []
    settled = []
    for r in mem.store.list_rehearsals(twin_id, states=("open",)):
        if r.get("about_node") not in touched:
            continue
        reply = ask(mem.backend, "只输出 JSON。", SETTLE.format(
            situation=r["situation"], prediction=r["prediction"], said=clip(said, 400)),
            SETTLE_SCHEMA)
        raw = parse_object(reply[0] if reply else None) or {}
        if raw.get("settled") is True:
            settle(mem, twin_id, r["rehearsal_id"], correct=bool(raw.get("correct")),
                   outcome=str(raw.get("outcome") or said), by="conversation")
            settled.append(r["rehearsal_id"])
    return settled


def expire(mem: Any, twin_id: str, at: datetime) -> dict[str, Any]:
    n = 0
    for r in mem.store.list_rehearsals(twin_id, states=("open",)):
        due = r.get("due_at")
        if due is not None and at - _aware(due, at) >= EXPIRE_AFTER:
            r["state"] = "expired"
            mem.store.put_rehearsal(r)
            n += 1
    return {"expired": n}


def summary(mem: Any, twin_id: str) -> dict[str, Any]:
    stats = mem.store.get_state(twin_id, "rehearsal_stats") or {
        "settled": 0, "correct": 0, "brier_sum": 0.0}
    n = stats["settled"]
    rows = [r for r in mem.store.list_rehearsals(twin_id)
            if not r["rehearsal_id"].startswith(REPLAY_PREFIX)][:50]

    def public(r: Row) -> Row:
        out = dict(r)
        for key in ("due_at", "settled_at", "created_at"):
            if isinstance(out.get(key), datetime):
                out[key] = out[key].isoformat()
        about = mem.store.get_node(r["about_node"]) if r.get("about_node") else None
        out["about_label"] = about["label"] if about else None
        return out

    return {
        "open": [public(r) for r in rows if r["state"] == "open"],
        "feedback": [feedback_public(row) for row in mem.store.list_feedback(twin_id)],
        "settled": [public(r) for r in rows if r["state"] == "settled"][:20],
        "expired": sum(1 for r in rows if r["state"] == "expired"),
        "stats": {"settled": n, "correct": stats["correct"],
                  "accuracy": round(stats["correct"] / n, 3) if n else None,
                  "brier": round(stats["brier_sum"] / n, 3) if n else None},
    }
