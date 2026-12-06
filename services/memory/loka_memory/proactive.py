"""Consciousness-driven proactive interaction: Inner Thoughts + Speaking Drive Gate + Feedback.

Instead of a blind timer ("ping the owner every 5 minutes"), the twin runs a 4-step cognitive loop:
  1. Stimulus perception: external changes (repo/mail/calendar/study) or internal sea changes
     (memory contradiction, low-confidence rehearsal, due promise, value proposal, stress mood).
  2. Inner Thoughts queue: each stimulus creates a latent thought with basis nodes, urgency,
     value, care/curiosity, and an expiration time (thoughts fade if the moment passes).
  3. Speaking Drive Gate:
       drive = (w_u * urgency + w_v * value + w_c * care) * topic_mult - interruption_cost
     Routes thoughts into three tiers:
       * silent        (drive < 0.35): stays in the private "思绪气泡" (never interrupts)
       * gentle_queue  (0.35 <= drive < 0.65): held to mention naturally in the next chat turn
       * proactive_reach (drive >= 0.65): initiates outreach (at most 1 per cycle)
  4. Feedback loop: owner reactions ("engaged", "helpful", "ignored", "dismissed", "mute_topic")
     adapt consecutive-ignore backoff and topic multipliers, and record boundary preferences.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from . import behavior, gaps, promises
from .nodes import add_evidence, new_id, new_node
from .text import clamp, clip

STATE_THOUGHTS = "inner_thoughts"
STATE_POLICY = "proactive_policy"

MAX_THOUGHTS = 40
DEFAULT_TTL_HOURS = 24

VALID_REACTIONS = frozenset({"engaged", "helpful", "ignored", "dismissed", "mute_topic"})

DEFAULT_POLICY: dict[str, Any] = {
    "weights": {"urgency": 0.45, "value": 0.35, "care": 0.20},
    "thresholds": {"gentle": 0.35, "reach": 0.65},
    "quiet_hours": [23, 7],
    "cooldown_minutes": 90,
    "consecutive_ignores": 0,
    "last_reach_at": None,
    "stimulus_multipliers": {},
}

_STRESS_MARKS = ("焦虑", "压力", "紧张", "崩", "累", "疲", "难受", "stress", "anxious", "tired")


def _parse_dt(val: Any) -> datetime | None:
    if isinstance(val, datetime):
        return val
    if isinstance(val, str) and val:
        try:
            return datetime.fromisoformat(val)
        except ValueError:
            return None
    return None


def _aware(dt: datetime, ref: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=ref.tzinfo)


def _local_hour(at: datetime, zone: str | None) -> int:
    try:
        return at.astimezone(ZoneInfo(zone or "UTC")).hour
    except Exception:
        return at.hour


def _in_quiet_hours(hour: int, quiet_hours: list[int]) -> bool:
    if len(quiet_hours) != 2:
        return False
    start, end = int(quiet_hours[0]), int(quiet_hours[1])
    if start > end:
        return hour >= start or hour < end
    return start <= hour < end


def get_policy(mem: Any, twin_id: str) -> dict[str, Any]:
    saved = mem.store.get_state(twin_id, STATE_POLICY) or {}
    return {
        "weights": {**DEFAULT_POLICY["weights"], **(saved.get("weights") or {})},
        "thresholds": {**DEFAULT_POLICY["thresholds"], **(saved.get("thresholds") or {})},
        "quiet_hours": list(saved.get("quiet_hours") or DEFAULT_POLICY["quiet_hours"]),
        "cooldown_minutes": int(saved.get("cooldown_minutes") or DEFAULT_POLICY["cooldown_minutes"]),
        "consecutive_ignores": int(saved.get("consecutive_ignores") or 0),
        "last_reach_at": saved.get("last_reach_at"),
        "stimulus_multipliers": dict(saved.get("stimulus_multipliers") or {}),
    }


def _load_thoughts(mem: Any, twin_id: str) -> list[dict[str, Any]]:
    raw = mem.store.get_state(twin_id, STATE_THOUGHTS)
    return list(raw) if isinstance(raw, list) else []


def _save_thoughts(mem: Any, twin_id: str, thoughts: list[dict[str, Any]]) -> None:
    mem.store.put_state(twin_id, STATE_THOUGHTS, thoughts[-MAX_THOUGHTS:])


def _expire_stale(thoughts: list[dict[str, Any]], at: datetime) -> int:
    expired = 0
    for t in thoughts:
        if t.get("state") in ("latent", "queued", "surfaced"):
            exp = _parse_dt(t.get("expires_at"))
            if exp is not None and _aware(exp, at) <= at:
                t["state"] = "expired"
                expired += 1
    return expired


def _has_live_dedup(thoughts: list[dict[str, Any]], dedup_key: str) -> bool:
    return any(
        t.get("dedup_key") == dedup_key and t.get("state") in ("latent", "queued", "surfaced")
        for t in thoughts
    )


def _make_thought(
    *,
    stimulus: str,
    content: str,
    basis_nodes: list[str],
    urgency: float,
    value: float,
    care: float,
    dedup_key: str,
    at: datetime,
    ttl_hours: float = DEFAULT_TTL_HOURS,
) -> dict[str, Any]:
    return {
        "thought_id": new_id("th"),
        "stimulus": stimulus,
        "content": clip(content, 240),
        "basis_nodes": list(dict.fromkeys(basis_nodes)),
        "urgency": round(clamp(urgency), 3),
        "value": round(clamp(value), 3),
        "care": round(clamp(care), 3),
        "dedup_key": dedup_key,
        "created_at": at.isoformat(),
        "expires_at": (at + timedelta(hours=ttl_hours)).isoformat(),
        "state": "latent",
        "route": "silent",
        "drive_score": 0.0,
        "interruption_cost": 0.0,
        "reason": "",
    }


def _scan_internal_stimuli(mem: Any, twin_id: str, zone: str | None,
                           at: datetime, language: str = "en") -> list[dict[str, Any]]:
    zh = language == "zh"
    candidates: list[dict[str, Any]] = []

    # 1. Due promises
    for p in promises.to_remind(mem, twin_id, zone=zone, at=at):
        due_str = str((p.get("attrs") or {}).get("due_at") or "").replace("T", " ")
        text = (
            f"约定快到期了：{p['label']}" + (f"（{due_str}）" if due_str else "")
            if zh else
            f"Upcoming commitment: {p['label']}" + (f" ({due_str})" if due_str else "")
        )
        candidates.append(_make_thought(
            stimulus="promise_due",
            content=text,
            basis_nodes=[p["node_id"]],
            urgency=0.88, value=0.82, care=0.50,
            dedup_key=f"promise_due:{p['node_id']}",
            at=at, ttl_hours=12,
        ))

    # 2. Uncertain open rehearsals (twin wants to verify or calibrate its mental model)
    for r in mem.store.list_rehearsals(twin_id, states=("open",)):
        conf = float(r.get("confidence") or 0.5)
        if conf < 0.55:
            about = r.get("about_node")
            sit = clip(r.get("situation") or "", 40)
            pred = clip(r.get("prediction") or "", 40)
            text = (
                f"关于「{sit}」，我猜你可能会{pred}，但把握不高，想确认下你的想法。"
                if zh else
                f"On '{sit}', I'd guess you might {pred}, though I'm not sure — how would you handle it?"
            )
            candidates.append(_make_thought(
                stimulus="rehearsal_uncertain",
                content=text,
                basis_nodes=[about] if about else [],
                urgency=0.45, value=0.68, care=0.65,
                dedup_key=f"rehearsal_uncertain:{r['rehearsal_id']}",
                at=at, ttl_hours=36,
            ))

    # 3. Unconfirmed value proposals (requires owner's explicit confirmation)
    for v in mem.store.list_nodes(twin_id, kinds=("value",), states=("candidate",)):
        if (v.get("attrs") or {}).get("needs_owner_confirm"):
            text = (
                f"从你最近的多次取舍里，我感觉「{v['label']}」像是你很看重的原则，要记成核心价值吗？"
                if zh else
                f"From your recent choices, '{v['label']}' looks like a core principle for you — keep it?"
            )
            candidates.append(_make_thought(
                stimulus="value_proposal",
                content=text,
                basis_nodes=[v["node_id"]],
                urgency=0.25, value=0.72, care=0.75,
                dedup_key=f"value_proposal:{v['node_id']}",
                at=at, ttl_hours=72,
            ))

    # 4. Contradicting active facts (cognitive dissonance)
    active_ids = {n["node_id"]: n for n in mem.store.list_nodes(twin_id, states=("active",))}
    for e in mem.store.list_edges(twin_id):
        if e["rel"] == "contradicts" and e["src"] in active_ids and e["dst"] in active_ids:
            a, b = active_ids[e["src"]], active_ids[e["dst"]]
            pair = ":".join(sorted((a["node_id"], b["node_id"])))
            text = (
                f"识海里这两条记忆有点冲突：「{a['label']}」和「{b['label']}」，目前以哪条为准？"
                if zh else
                f"Two memories seem to conflict: '{a['label']}' vs '{b['label']}'. Which one is current?"
            )
            candidates.append(_make_thought(
                stimulus="memory_conflict",
                content=text,
                basis_nodes=[a["node_id"], b["node_id"]],
                urgency=0.40, value=0.78, care=0.60,
                dedup_key=f"memory_conflict:{pair}",
                at=at, ttl_hours=48,
            ))

    # 5. Blocked gaps needing owner input
    for g in gaps.frontier(mem.store, twin_id, at):
        if g["attrs"].get("ask_owner") and not g["attrs"].get("asked_owner"):
            text = (
                f"「{g['label']}」我查了几次没找到靠谱资料，方便顺口给我讲讲背景吗？"
                if zh else
                f"I couldn't find solid context on '{g['label']}'. Could you share a quick note on it?"
            )
            candidates.append(_make_thought(
                stimulus="gap_blocked",
                content=text,
                basis_nodes=[g["node_id"]],
                urgency=0.30, value=0.60, care=0.70,
                dedup_key=f"gap_blocked:{g['node_id']}",
                at=at, ttl_hours=48,
            ))
            break

    # 6. Emotional care when owner recently expressed high stress / fatigue
    for m in mem.store.list_nodes(twin_id, kinds=("mood",), states=("active",)):
        if m.get("superseded_by") or not behavior.current(m, at):
            continue
        trigger = (m.get("attrs") or {}).get("trigger") or ""
        text = f"{m['label']} {trigger}"
        if any(w in text.lower() for w in _STRESS_MARKS):
            msg = (
                f"刚才注意到你有点「{m['label']}」" + (f"（{trigger}）" if trigger else "") + "，现在好点了吗？"
                if zh else
                f"You seemed a bit {m['label']}" + (f" ({trigger})" if trigger else "") + " earlier — holding up okay?"
            )
            candidates.append(_make_thought(
                stimulus="emotional_care",
                content=msg,
                basis_nodes=[m["node_id"]],
                urgency=0.35, value=0.50, care=0.90,
                dedup_key=f"emotional_care:{m['node_id']}",
                at=at, ttl_hours=8,
            ))

    return candidates


def perceive_and_think(
    mem: Any,
    twin_id: str,
    *,
    events: list[dict[str, Any]] | None = None,
    zone: str | None = None,
    language: str = "en",
    at: datetime | None = None,
) -> dict[str, Any]:
    """Ingest external events and internal sea stimuli into the twin's Inner Thoughts queue."""
    at = at or mem.now()
    zone = zone or mem.store.get_state(twin_id, "zone")
    thoughts = _load_thoughts(mem, twin_id)
    expired = _expire_stale(thoughts, at)

    added: list[dict[str, Any]] = []
    incoming: list[dict[str, Any]] = []

    for ev in events or ():
        stimulus = str(ev.get("stimulus") or "external_change")
        content = str(ev.get("content") or "").strip()
        if not content:
            continue
        basis = [str(x) for x in (ev.get("basis_nodes") or [])]
        dedup = str(ev.get("dedup_key") or f"{stimulus}:{clip(content, 48)}")
        incoming.append(_make_thought(
            stimulus=stimulus,
            content=content,
            basis_nodes=basis,
            urgency=float(ev.get("urgency", 0.5)),
            value=float(ev.get("value", 0.6)),
            care=float(ev.get("care", 0.3)),
            dedup_key=dedup,
            at=at,
            ttl_hours=float(ev.get("ttl_hours", DEFAULT_TTL_HOURS)),
        ))

    incoming.extend(_scan_internal_stimuli(mem, twin_id, zone, at, language=language))

    for item in incoming:
        if _has_live_dedup(thoughts, item["dedup_key"]):
            continue
        thoughts.append(item)
        added.append(item)

    _save_thoughts(mem, twin_id, thoughts)
    return {"added": len(added), "expired": expired, "thoughts": added}


def evaluate_gate(
    mem: Any,
    twin_id: str,
    *,
    zone: str | None = None,
    user_busy: bool = False,
    commit_reach: bool = True,
    at: datetime | None = None,
) -> dict[str, Any]:
    """Evaluate Speaking Drive for all live thoughts and route into silent / gentle / reach."""
    at = at or mem.now()
    zone = zone or mem.store.get_state(twin_id, "zone")
    policy = get_policy(mem, twin_id)
    thoughts = _load_thoughts(mem, twin_id)
    _expire_stale(thoughts, at)

    w = policy["weights"]
    th_gentle = float(policy["thresholds"]["gentle"])
    th_reach = float(policy["thresholds"]["reach"])
    local_hr = _local_hour(at, zone)
    quiet = _in_quiet_hours(local_hr, policy["quiet_hours"])

    ignores = int(policy["consecutive_ignores"])
    effective_cooldown = policy["cooldown_minutes"] * (2 ** min(ignores, 4))
    last_reach = _parse_dt(policy.get("last_reach_at"))
    in_cooldown = (
        last_reach is not None
        and (at - _aware(last_reach, at)) < timedelta(minutes=effective_cooldown)
    )

    silent: list[dict[str, Any]] = []
    gentle: list[dict[str, Any]] = []
    reach_candidates: list[dict[str, Any]] = []

    for t in thoughts:
        if t.get("state") not in ("latent", "queued"):
            continue
        cost = 0.0
        reasons: list[str] = []
        if quiet and float(t["urgency"]) < 0.9:
            cost += 0.45
            reasons.append("quiet_hours")
        if in_cooldown:
            cost += 0.40
            reasons.append("cooldown")
        if ignores > 0:
            cost += min(0.50, 0.15 * ignores)
            reasons.append(f"ignored_{ignores}x")
        if user_busy:
            cost += 0.35
            reasons.append("user_busy")

        mult = float(policy["stimulus_multipliers"].get(t["stimulus"], 1.0))
        raw_drive = (
            float(w["urgency"]) * float(t["urgency"])
            + float(w["value"]) * float(t["value"])
            + float(w["care"]) * float(t["care"])
        ) * mult
        drive = round(clamp(raw_drive - cost, -1.0, 1.0), 3)
        t["drive_score"] = drive
        t["interruption_cost"] = round(cost, 3)
        t["reason"] = ",".join(reasons) if reasons else "open_window"

        if drive >= th_reach:
            reach_candidates.append(t)
        elif drive >= th_gentle:
            t["route"] = "gentle_queue"
            t["state"] = "queued"
            gentle.append(t)
        else:
            t["route"] = "silent"
            t["state"] = "latent"
            silent.append(t)

    # At most 1 proactive outreach per evaluation cycle; overflow drops to gentle_queue.
    reach_candidates.sort(key=lambda x: x["drive_score"], reverse=True)
    proactive_reach: list[dict[str, Any]] = []
    for idx, t in enumerate(reach_candidates):
        if idx == 0:
            t["route"] = "proactive_reach"
            if commit_reach:
                t["state"] = "surfaced"
                policy["last_reach_at"] = at.isoformat()
            proactive_reach.append(t)
        else:
            t["route"] = "gentle_queue"
            t["state"] = "queued"
            gentle.append(t)

    _save_thoughts(mem, twin_id, thoughts)
    if commit_reach and proactive_reach:
        mem.store.put_state(twin_id, STATE_POLICY, policy)

    return {
        "silent": silent,
        "gentle_queue": sorted(gentle, key=lambda x: x["drive_score"], reverse=True),
        "proactive_reach": proactive_reach,
        "gate": {
            "quiet_hours": quiet,
            "in_cooldown": in_cooldown,
            "effective_cooldown_minutes": effective_cooldown,
            "consecutive_ignores": ignores,
            "user_busy": user_busy,
        },
    }


def gentle_queue(mem: Any, twin_id: str, *, limit: int = 3) -> list[dict[str, Any]]:
    """Thoughts held for natural mention during the next owner conversation turn."""
    at = mem.now()
    thoughts = _load_thoughts(mem, twin_id)
    _expire_stale(thoughts, at)
    queued = [t for t in thoughts if t.get("state") == "queued" and t.get("route") == "gentle_queue"]
    queued.sort(key=lambda x: float(x.get("drive_score") or 0.0), reverse=True)
    return [
        {"thought_id": t["thought_id"], "stimulus": t["stimulus"],
         "content": t["content"], "basis_nodes": t["basis_nodes"],
         "drive_score": t["drive_score"]}
        for t in queued[:limit]
    ]


def mark_owner_engaged(
    mem: Any,
    twin_id: str,
    *,
    consumed_thought_ids: list[str] | None = None,
    at: datetime | None = None,
) -> None:
    """When the owner actively chats, reset ignore backoff and mark injected gentle thoughts."""
    at = at or mem.now()
    policy = get_policy(mem, twin_id)
    if policy.get("consecutive_ignores"):
        policy["consecutive_ignores"] = 0
        mem.store.put_state(twin_id, STATE_POLICY, policy)
    if consumed_thought_ids:
        wanted = set(consumed_thought_ids)
        thoughts = _load_thoughts(mem, twin_id)
        changed = False
        for t in thoughts:
            if t.get("thought_id") in wanted and t.get("state") == "queued":
                t["state"] = "surfaced"
                t["surfaced_at"] = at.isoformat()
                changed = True
        if changed:
            _save_thoughts(mem, twin_id, thoughts)


def record_feedback(
    mem: Any,
    twin_id: str,
    thought_id: str,
    reaction: str,
    *,
    at: datetime | None = None,
) -> dict[str, Any]:
    """Close the feedback loop: adapt interruption tolerance & store explicit boundaries."""
    if reaction not in VALID_REACTIONS:
        raise ValueError(f"reaction must be one of {sorted(VALID_REACTIONS)}")
    at = at or mem.now()
    thoughts = _load_thoughts(mem, twin_id)
    target = next((t for t in thoughts if t.get("thought_id") == thought_id), None)
    if target is None:
        raise LookupError(thought_id)

    policy = get_policy(mem, twin_id)
    stim = target["stimulus"]
    mults = policy["stimulus_multipliers"]
    cur_mult = float(mults.get(stim, 1.0))

    if reaction in ("engaged", "helpful"):
        target["state"] = "acted"
        policy["consecutive_ignores"] = 0
        mults[stim] = round(min(1.25, cur_mult + 0.05), 3)
    elif reaction == "ignored":
        target["state"] = "dismissed"
        policy["consecutive_ignores"] = int(policy["consecutive_ignores"]) + 1
    elif reaction == "dismissed":
        target["state"] = "dismissed"
        policy["consecutive_ignores"] = int(policy["consecutive_ignores"]) + 1
        mults[stim] = round(max(0.3, cur_mult * 0.85), 3)
    elif reaction == "mute_topic":
        target["state"] = "dismissed"
        policy["consecutive_ignores"] = int(policy["consecutive_ignores"]) + 1
        mults[stim] = 0.2
        # Persist the owner's explicit boundary as an active preference in the sea.
        pref = new_node(
            twin_id, "preference", f"减少主动提醒：{stim}",
            summary=f"主人要求少主动打扰 {stim} 类事项",
            ontology_version=mem.schema_for(twin_id).version,
            at=at, origin="owner_said", state="active", q=0.95,
            attrs={
                "scope": "主动交互", "trigger": stim,
                "response": "尽量保持沉默或仅挂起，不主动弹窗打扰",
                "exception": "高紧迫度事件除外",
                "dimension": "social_preferences",
                "evidence_type": "self_confirmed",
                "valid_from": at.isoformat(), "valid_to": None,
                "privacy": 1.0,
            },
            slot_key=f"preference:proactive_mute:{stim}",
        )
        mem.store.put_node(pref)
        add_evidence(mem.store, pref, level="quote",
                     quote=f"主人对主动念头「{target['content'][:40]}」选择少打扰")

    target["reaction"] = reaction
    target["reacted_at"] = at.isoformat()
    _save_thoughts(mem, twin_id, thoughts)
    mem.store.put_state(twin_id, STATE_POLICY, policy)
    return {"thought": target, "policy": policy}


def summary(mem: Any, twin_id: str, *, zone: str | None = None,
            at: datetime | None = None) -> dict[str, Any]:
    """Snapshot of the twin's inner mind for UI ("思绪气泡") and runtime status."""
    at = at or mem.now()
    zone = zone or mem.store.get_state(twin_id, "zone")
    evaluated = evaluate_gate(mem, twin_id, zone=zone, commit_reach=False, at=at)
    thoughts = _load_thoughts(mem, twin_id)
    surfaced = [t for t in thoughts if t.get("state") == "surfaced"]
    return {
        "silent": evaluated["silent"],
        "gentle_queue": evaluated["gentle_queue"],
        "proactive_ready": evaluated["proactive_reach"],
        "surfaced": surfaced[-5:],
        "gate": evaluated["gate"],
        "counts": {
            "silent": len(evaluated["silent"]),
            "gentle_queue": len(evaluated["gentle_queue"]),
            "proactive_ready": len(evaluated["proactive_reach"]),
            "surfaced": len(surfaced),
        },
    }
