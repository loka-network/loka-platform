"""May this role take this action, on these values? — the check an agent runs before acting.

``role_contract`` tells an agent what its role may do in general; this answers for one concrete
act. Three things decide it, in this order, and every one that fails is reported, not only the
first, so the agent can say everything that stands in the way at once:

1. **Whose action it is.** The role must be (a subtype of) a role the action's signature names.
2. **The guard.** A numeric precondition on the target or complement (CΩ R12 keeps it to one
   comparison), read against the values the agent supplies.
3. **The norms.** Each norm over the action whose ``when`` holds speaks: Forbidden refuses,
   Must obliges.

A condition the supplied values do not settle is *not* treated as holding or as failing. The
verdict is then ``incomplete`` and names the attributes it needs. Guessing either way would put
the checker's own assumption into a compliance answer — passing a contract whose credit score
nobody looked at is exactly what the norm exists to stop.

When a guard refuses, the other actions on the same object whose guard *does* hold for these
values are returned with who may take them. In the sales example a discount over 15% fails
``offer_discount`` and passes ``approve_discount``, so the answer carries "the sales manager
can do this" without anyone having written that sentence down.
"""

from __future__ import annotations

import operator
import re
from collections.abc import Callable, Mapping
from typing import Any

from .model import ActionType, NormStatus, Ontology

_OPS: dict[str, Callable[[float, float], bool]] = {
    ">=": operator.ge, "<=": operator.le, "==": operator.eq, ">": operator.gt, "<": operator.lt,
}
_CONDITION = re.compile(r"^\s*([A-Za-z_][\w.]*)\s*(>=|<=|==|>|<)\s*(-?\d+(?:\.\d+)?)\s*$")

ALLOWED, REFUSED, INCOMPLETE = "allowed", "refused", "incomplete"


def _key(name: str) -> str:
    return name.replace("_", "").lower()


def find_action(onto: Ontology, name: str) -> ActionType | None:
    """By its name (``OfferDiscount``) or as written in the signature (``offer_discount``)."""
    k = _key(name)
    return next((a for a in onto.actions if _key(a.name) == k or _key(a.verb) == k), None)


def evaluate(condition: str, values: Mapping[str, Any]) -> tuple[bool | None, str | None]:
    """``(holds, attribute)``; ``holds`` is None when the values do not settle it."""
    m = _CONDITION.match(condition or "")
    if not m:
        return None, None
    attribute, op, bound = m.group(1), m.group(2), float(m.group(3))
    short = attribute.rsplit(".", 1)[-1]
    value = values.get(attribute, values.get(short))
    if value is None or isinstance(value, bool):
        return None, short
    try:
        return _OPS[op](float(value), bound), short
    except (TypeError, ValueError):
        return None, short


def _ancestors(onto: Ontology, name: str) -> list[str]:
    out, seen, todo = [], set(), [name]
    while todo:
        n = todo.pop()
        if n in seen or n not in onto.entities:
            continue
        seen.add(n)
        out.append(n)
        parent = onto.entities[n].subtype_of  # one parent name, not a list
        if parent:
            todo.append(parent)
    return out


def _doers(onto: Ontology, action: ActionType) -> list[str]:
    return sorted({c.agent_must_be for c in onto.constraints if c.verb == action.verb})


def check_action(onto: Ontology, role: str, action_name: str,
                 values: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The verdict on ``role`` taking ``action_name`` with ``values``; KeyError if unknown."""
    if role not in onto.entities:
        raise KeyError(f"role {role}")
    action = find_action(onto, action_name)
    if action is None or not action.controllable:
        raise KeyError(f"action {action_name}")
    values = dict(values or {})

    reasons: list[dict[str, Any]] = []
    missing: set[str] = set()
    obligations: list[dict[str, Any]] = []

    doers = _doers(onto, action)
    if not set(doers) & set(_ancestors(onto, role)):
        reasons.append({"kind": "not_your_action", "may_be_done_by": doers,
                        "why": f"{action.name} is done by {', '.join(doers) or 'no role'}, "
                               f"not {role}"})

    guard_ok = True
    if action.guard:
        holds, attribute = evaluate(action.guard, values)
        if holds is None:
            guard_ok = False
            if attribute:
                missing.add(attribute)
        elif not holds:
            guard_ok = False
            reasons.append({"kind": "guard", "condition": action.guard,
                            "value": values.get(attribute), "why": action.effect})

    for n in onto.norms:
        if n.action != action.name:
            continue
        holds, attribute = evaluate(n.when, values) if n.when else (True, None)
        if holds is None:
            if attribute:
                missing.add(attribute)
            continue
        if not holds:
            continue
        entry = {"kind": "norm", "name": n.name, "status": n.status.value, "when": n.when,
                 "why": n.rationale, "owner": n.owner}
        if n.status is NormStatus.FORBIDDEN:
            reasons.append(entry)
        elif n.status is NormStatus.MANDATORY:
            obligations.append(entry)

    verdict = REFUSED if reasons else INCOMPLETE if missing else ALLOWED
    out: dict[str, Any] = {
        "verdict": verdict,
        "allowed": verdict == ALLOWED,
        "role": role,
        "action": action.name,
        "version": onto.version,
        "reasons": reasons,
        "needs": sorted(missing),
        "obligations": obligations,
    }
    if not guard_ok or any(r["kind"] == "not_your_action" for r in reasons):
        out["alternatives"] = _alternatives(onto, action, values)
    return out


def _alternatives(onto: Ontology, action: ActionType, values: Mapping[str, Any]) -> list[dict]:
    """Other actions on the same object that these values do pass — usually the escalation."""
    out = []
    for a in onto.actions:
        if a is action or not a.controllable or a.target != action.target or not a.guard:
            continue
        holds, _ = evaluate(a.guard, values)
        if holds:
            out.append({"action": a.name, "guard": a.guard, "may_be_done_by": _doers(onto, a),
                        "effect": a.effect})
    return out
