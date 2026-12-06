"""Temporal Profile (P_t) projection: align the live Memory Sea with the behavioral prediction
pipeline's 4-layer + 15-dimension schema.

Enforces strict temporal cutoff (`as_of`):
  * Nodes created after `as_of` are excluded (zero future leakage).
  * Superseded nodes whose `[valid_from, valid_to)` interval covers `as_of` are reconstructed,
    allowing replay of how the person thought or felt at an earlier point in time.
  * Unverified dimensions remain `null` or `[]` -- never fabricating standardized scores.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from . import behavior
from .store import Row

#: Fixed 15-dimension skeleton matching personal_behavioral_prediction_pipeline.md (Section 5.2).
def _empty_dimensions() -> dict[str, Any]:
    return {
        "demographics": {"age": None, "sex": None, "education": None, "occupation": None},
        "personality": {
            "big_five": {
                "openness": None, "conscientiousness": None, "extraversion": None,
                "agreeableness": None, "neuroticism": None,
            },
            "impulsivity": None,
            "self_control": None,
        },
        "moral_values": {
            "integrity": None, "fairness": None, "loyalty": None,
            "responsibility": None, "rule_orientation": None,
        },
        "personal_values": {
            "freedom": None, "achievement": None, "security": None,
            "family": None, "wealth": None, "status": None,
        },
        "cognitive_style": {
            "analytical": None, "intuitive": None,
            "independent_judgment": None, "cognitive_flexibility": None,
        },
        "risk_preferences": {
            "financial": None, "career": None, "social": None, "physical": None,
        },
        "social_preferences": {"trust": None, "cooperation": None, "competition": None},
        "decision_style": {
            "decision_speed": None, "information_need": None,
            "loss_aversion": None, "time_preference": None,
        },
        "conflict_style": {
            "avoidance": None, "compromise": None, "competition": None,
            "cooperation": None, "submission": None,
        },
        "emotional_patterns": {
            "stress_sensitivity": None, "emotion_regulation": None, "coping_with_setbacks": None,
        },
        "motivations": {"intrinsic": None, "extrinsic": None, "achievement": None},
        "life_goals": {"career": None, "family": None, "financial": None},
        "socioeconomic_state": {
            "income": None, "assets": None, "debt": None, "financial_pressure": None,
        },
        "social_relationships": {"family": None, "intimate": None, "workplace": None},
        "behavioral_patterns": {"conditional_rules": []},
    }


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


def _confidence_label(q: float) -> str:
    if q >= 0.8:
        return "high"
    if q >= 0.55:
        return "medium"
    return "low"


def _evidence_type(node: Row) -> str:
    attrs = node.get("attrs") or {}
    if attrs.get("evidence_type"):
        return str(attrs["evidence_type"])
    if node.get("locked") or attrs.get("verdict") == "right" or attrs.get("confirmed_at"):
        return "self_confirmed"
    if node.get("origin") == "owner_said":
        return "explicit_statement"
    return "behavior_inferred"


def _active_at(node: Row, as_of: datetime) -> bool:
    """Whether `node` was known and valid at `as_of` (bi-temporal check)."""
    if node.get("sealed"):
        return False
    attrs = node.get("attrs") or {}
    created = _parse_dt(attrs.get("valid_from")) or _parse_dt(node.get("created_at"))
    if created is not None and _aware(created, as_of) > as_of:
        return False
    valid_to = _parse_dt(attrs.get("valid_to"))
    if valid_to is not None and _aware(valid_to, as_of) <= as_of:
        return False
    if node["kind"] == "mood":
        exp = _parse_dt(attrs.get("expires_at"))
        if exp is not None and _aware(exp, as_of) <= as_of:
            return False
    if node.get("superseded_by") and valid_to is None:
        # Legacy superseded node without explicit valid_to: only exclude if updated_at <= as_of
        upd = _parse_dt(node.get("updated_at"))
        if upd is None or _aware(upd, as_of) <= as_of:
            return False
    if node["state"] == "archived" and not node.get("superseded_by"):
        return False
    return node["state"] in ("active", "dormant", "archived")


def _entry(store: Any, node: Row, key: str, value: Any) -> dict[str, Any]:
    attrs = node.get("attrs") or {}
    quotes = [e["quote"] for e in store.list_evidence(node["node_id"]) if e.get("quote")][:3]
    valid_from = attrs.get("valid_from") or (
        node["created_at"].isoformat() if isinstance(node.get("created_at"), datetime)
        else node.get("created_at")
    )
    return {
        "key": key,
        "value": value,
        "node_id": node["node_id"],
        "kind": node["kind"],
        "evidence_type": _evidence_type(node),
        "confidence": _confidence_label(float(node.get("q") or 0.5)),
        "valid_from": valid_from,
        "valid_to": attrs.get("valid_to"),
        "evidence": quotes,
    }


def _slot_key_map(label: str) -> tuple[str, str, str] | None:
    """Map common Chinese/English owner fact attributes to (layer, dimension, subkey)."""
    low = label.lower()
    if any(w in low for w in ("职业", "职位", "岗位", "工作", "role", "occupation", "job")):
        return ("life_stage_attributes", "demographics", "occupation")
    if any(w in low for w in ("学历", "毕业", "教育", "education")):
        return ("identity_attributes", "demographics", "education")
    if any(w in low for w in ("性别", "sex", "gender")):
        return ("identity_attributes", "demographics", "sex")
    if any(w in low for w in ("年龄", "岁", "age")):
        return ("identity_attributes", "demographics", "age")
    if any(w in low for w in ("收入", "薪资", "income", "salary")):
        return ("life_stage_attributes", "socioeconomic_state", "income")
    if any(w in low for w in ("负债", "房贷", "debt")):
        return ("life_stage_attributes", "socioeconomic_state", "debt")
    if any(w in low for w in ("目标", "计划", "goal")):
        return ("life_stage_attributes", "life_goals", "career")
    return None


def project(mem: Any, twin_id: str, *, as_of: datetime | None = None) -> dict[str, Any]:
    """Project the twin's sea at `as_of` into a standard 4-layer + 15-dimension Temporal Profile."""
    cutoff = as_of or mem.now()
    nodes = [
        n for n in mem.store.list_nodes(twin_id, states=("active", "dormant", "archived"))
        if _active_at(n, cutoff)
    ]

    dimensions = _empty_dimensions()
    layers: dict[str, list[dict[str, Any]]] = {
        "identity_attributes": [],
        "long_term_dispositions": [],
        "life_stage_attributes": [],
        "situational_states": [],
    }
    state_at_cutoff: dict[str, Any] = {
        "emotion": None,
        "stress": None,
        "fatigue": None,
        "urgency": None,
        "relationship_state": None,
    }

    for node in nodes:
        kind = node["kind"]
        attrs = node.get("attrs") or {}
        label = node.get("label") or ""
        summary = node.get("summary") or label

        if kind == "person" and attrs.get("is_owner"):
            if summary:
                layers["identity_attributes"].append(
                    _entry(mem.store, node, "identity.summary", summary)
                )
        elif kind == "fact":
            mapped = _slot_key_map(f"{node.get('slot_key') or ''} {label}")
            if mapped:
                layer_name, dim_key, sub_key = mapped
                val = summary if summary and summary != label else label
                dimensions[dim_key][sub_key] = val
                layers[layer_name].append(
                    _entry(mem.store, node, f"{dim_key}.{sub_key}", val)
                )
        elif kind == "project":
            val = label + (f"（{summary}）" if summary and summary != label else "")
            if dimensions["life_goals"]["career"] is None:
                dimensions["life_goals"]["career"] = val
            layers["life_stage_attributes"].append(
                _entry(mem.store, node, "life_goals.career", val)
            )
        elif kind == "mood":
            state_at_cutoff["emotion"] = label
            trigger = attrs.get("trigger") or ""
            if any(w in f"{label} {trigger}" for w in ("焦虑", "压力", "紧张", "崩", "stress", "anxious")):
                state_at_cutoff["stress"] = f"{label}" + (f"（{trigger}）" if trigger else "")
            if any(w in f"{label} {trigger}" for w in ("累", "疲", "困", "tired", "fatigue")):
                state_at_cutoff["fatigue"] = label
            layers["situational_states"].append(
                _entry(mem.store, node, "state_at_cutoff.emotion",
                       {"mood": label, "trigger": trigger})
            )
        elif kind in ("habit", "decisiontrait", "preference"):
            cond = attrs.get("trigger") or attrs.get("scope") or label
            resp = attrs.get("response") or summary
            rule = {"condition": cond, "response": resp, "scope": attrs.get("scope") or "",
                    "exception": attrs.get("exception") or ""}
            dimensions["behavioral_patterns"]["conditional_rules"].append(rule)
            dim = attrs.get("dimension") or behavior.DEFAULT_DIMENSION.get(kind, "behavioral_patterns")
            layers["long_term_dispositions"].append(
                _entry(mem.store, node, f"{dim}.{kind}", rule)
            )
        elif kind == "tendency":
            rule = {"condition": "跨场景反复出现", "response": label}
            dimensions["behavioral_patterns"]["conditional_rules"].append(rule)
            layers["long_term_dispositions"].append(
                _entry(mem.store, node, "behavioral_patterns.tendency", label)
            )
        elif kind == "value":
            val_text = label + (f"：{summary}" if summary and summary != label else "")
            # Route moral vs personal values conservatively by keyword; keep in layers either way
            if any(w in val_text for w in ("诚信", "公平", "忠诚", "责任", "规则", "底线", "honest", "fair")):
                dimensions["moral_values"]["integrity"] = dimensions["moral_values"]["integrity"] or val_text
                key = "moral_values.core"
            else:
                dimensions["personal_values"]["achievement"] = dimensions["personal_values"]["achievement"] or val_text
                key = "personal_values.core"
            layers["long_term_dispositions"].append(_entry(mem.store, node, key, val_text))

    # Compute fill statistics across the 15 top-level dimensions
    filled_dims = []
    for dim_name, payload in dimensions.items():
        if _has_value(payload):
            filled_dims.append(dim_name)

    return {
        "person_id": twin_id,
        "cutoff": {
            "as_of": cutoff.isoformat(),
            "ontology_version": mem.schema_for(twin_id).version,
        },
        "dimensions": dimensions,
        "layers": layers,
        "state_at_cutoff": state_at_cutoff,
        "fill_stats": {
            "filled_dimensions": filled_dims,
            "filled_count": len(filled_dims),
            "total_dimensions": len(dimensions),
            "conditional_rules_count": len(dimensions["behavioral_patterns"]["conditional_rules"]),
        },
    }


def _has_value(obj: Any) -> bool:
    if obj is None:
        return False
    if isinstance(obj, list):
        return len(obj) > 0
    if isinstance(obj, dict):
        return any(_has_value(v) for v in obj.values())
    return True


STATE_CORE_MEMORY = "core_memory"


def refresh_core_memory(mem: Any, twin_id: str, *, at: datetime | None = None) -> dict[str, Any]:
    """Letta-style persistent Core Memory block: compact, high-confidence self-model cached in state."""
    cutoff = at or mem.now()
    prev = mem.store.get_state(twin_id, STATE_CORE_MEMORY) or {}
    nodes = [
        n for n in mem.store.list_nodes(twin_id, states=("active",))
        if not n.get("sealed") and not n.get("superseded_by") and behavior.current(n, cutoff)
    ]
    owner = next((n for n in nodes if (n.get("attrs") or {}).get("is_owner")), None)
    values = [n["label"] for n in nodes if n["kind"] == "value"]
    projects = [
        n["label"] + (f"（{n['summary'][:40]}）" if n.get("summary") and n["summary"] != n["label"] else "")
        for n in sorted((n for n in nodes if n["kind"] == "project"),
                        key=lambda x: (float(x.get("stability") or 0), int(x.get("mentions") or 0)),
                        reverse=True)[:4]
    ]
    tendencies = [
        n["label"] for n in sorted((n for n in nodes if n["kind"] == "tendency"),
                                   key=lambda x: float(x.get("q") or 0), reverse=True)[:4]
    ]
    rules = []
    for n in sorted((n for n in nodes if n["kind"] in ("habit", "decisiontrait", "preference")),
                    key=lambda x: float(x.get("q") or 0), reverse=True)[:6]:
        attrs = n.get("attrs") or {}
        cond = attrs.get("trigger") or attrs.get("scope") or n["label"]
        resp = attrs.get("response") or n.get("summary") or ""
        if resp:
            rules.append(f"{cond} → {resp}")
    mood_node = next((n for n in nodes if n["kind"] == "mood"), None)
    mood_expires = (mood_node.get("attrs") or {}).get("expires_at") if mood_node else None

    lines = []
    if owner and owner.get("summary"):
        lines.append(f"这个人：{owner['summary']}")
    if values:
        lines.append("TA 认定的核心价值：" + "；".join(values))
    if projects:
        lines.append("在做的事：" + "；".join(projects))
    if tendencies:
        lines.append("习惯倾向（影响语气，不要复述）：" + "；".join(tendencies))
    if rules:
        lines.append("条件行为规律：" + "；".join(rules))
    if mood_node:
        trig = (mood_node.get("attrs") or {}).get("trigger") or ""
        lines.append(f"当下状态：{mood_node['label']}" + (f"（{trig}）" if trig else ""))

    block = {
        "revision": int(prev.get("revision") or 0) + 1,
        "updated_at": cutoff.isoformat(),
        "mood_expires_at": mood_expires,
        "identity": owner.get("summary") if owner else None,
        "values": values,
        "projects": projects,
        "tendencies": tendencies,
        "conditional_rules": rules,
        "mood": mood_node["label"] if mood_node else None,
        "rendered_text": "\n".join(lines),
    }
    mem.store.put_state(twin_id, STATE_CORE_MEMORY, block)
    return block


def get_core_memory(mem: Any, twin_id: str) -> dict[str, Any]:
    """Return cached Core Memory block, refreshing lazily if absent or mood TTL expired."""
    at = mem.now()
    block = mem.store.get_state(twin_id, STATE_CORE_MEMORY)
    if not block:
        return refresh_core_memory(mem, twin_id, at=at)
    exp = _parse_dt(block.get("mood_expires_at"))
    if exp is not None and _aware(exp, at) <= at:
        return refresh_core_memory(mem, twin_id, at=at)
    return block
