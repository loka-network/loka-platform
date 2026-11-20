"""One department's permissions from a sentence or a few text documents — proposed, not saved.

The skeleton generator decides which departments and roles exist. This fills one of them in:
what its roles may do (actions, each with an optional numeric condition), what they must never
do (norms), and the objects those act on. It writes only inside that department's section, as
that department, so the same ownership check that guards a hand edit guards a generated one.

Nothing here saves anything. The result is a proposal — the whole ontology with the section
replaced or extended, and the list of changes — which the department head reads and confirms
with an ordinary draft edit. A model's reading of a job description is a draft of a rule, and
a rule nobody looked at should not reach the agents that obey it.

The model answers in JSON, not YAML. It is told the grammar the loader enforces (one numeric
comparison per condition, on an attribute of the object it acts on) and, when its answer does
not load, is shown the loader's error and asked again, a bounded number of times.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import Any

import yaml
from loka_ontology import (
    ORG_OWNER,
    OntologyLoadError,
    changes,
    check_edit,
    load_ontology_str,
)
from loka_ontology.verb_syntax import to_verb_syntax

from .skeleton import SpecError, _json_object

MAX_ATTEMPTS = 3
_SNAKE = re.compile(r"^[a-z][a-z0-9_]*$")
_CAMEL = re.compile(r"^[A-Z][A-Za-z0-9]*$")
_CONDITION = re.compile(r"^\s*[a-z_][a-z0-9_]*\s*(>=|<=|==|>|<)\s*-?\d+(\.\d+)?\s*$")
_TYPES = {"string", "integer", "double", "boolean", "date", "timestamp"}
_ACTS = {"factual", "communicative", "institutional"}
_MODALS = {"forbidden": "Forbidden", "must": "Must", "may": "May"}


class Proposal(dict):
    """``yaml``, ``changes``, ``notes``, ``attempts``, ``model_answer``."""


SYSTEM_PROMPT = """You write the permissions of one department of a company, for its AI agents.

You are given the department, its roles, the objects that already exist in the company's
ontology, and what the department already has. From the user's description (and documents),
reply with ONE JSON object and nothing else:

{"objects": [
   {"name": "Quote", "attributes": [
      {"name": "quote_id", "type": "string", "doc": "报价单号"},
      {"name": "discount_pct", "type": "double", "doc": "折扣百分比"}]}],
 "actions": [
   {"name": "offer_quote", "role": "Sales", "object": "Quote", "act": "communicative",
    "condition": "discount_pct <= 15", "effect": "向客户发出报价；折扣不超过 15%"}],
 "rules": [
   {"name": "NoQuoteForBlockedCustomer", "action": "offer_quote", "kind": "forbidden",
    "when": "credit_score < 60", "why": "信用分低于 60 的客户不能报价"}]}

Rules:
- objects: things this department works on. Name: CamelCase English, singular. Attribute
  names: snake_case English. type: string | integer | double | boolean | date | timestamp.
  Reuse an existing object instead of redefining it; only list NEW objects, or new attributes
  on objects this department already owns.
- actions: what a role may do. name: snake_case English verb phrase, unique.
  role: one of THIS department's roles. object: an existing or new object.
  act: factual (changes the world: create, ship, pay), communicative (tells someone something:
  send, offer, notify) or institutional (changes a status or permission: approve, sign, hire).
  condition: "" or exactly ONE comparison "attribute op number" (op: <, <=, >, >=, ==),
  where attribute belongs to the action's object. No "and", no text values, no units.
  effect: one sentence, in the language of the description, saying what happens.
- rules: hard limits. kind: forbidden (must never be done when ...) or must (has to be done
  when ...). action: one of the actions above (or one this department already has). when: ""
  or ONE comparison on an attribute of that action's object. why: one sentence, in the
  language of the description.
- Only what the description and documents say or clearly imply. Do not invent policies.
- If something cannot be written as one numeric comparison, leave the condition empty and
  say the limit in the effect sentence instead.
"""


def propose_section(
    draft_yaml: str,
    department: str,
    description: str,
    documents: Sequence[dict[str, str]],
    complete: Callable[[str, str], str],
    *,
    mode: str = "merge",
) -> Proposal:
    """Ask the model for ``department``'s section; return the whole ontology with it applied.

    ``mode``: ``merge`` adds to and updates the section; ``replace`` clears the section's
    actions, rules and objects first (its roles stay).
    Raises SpecError when no attempt produces an ontology that loads and that the department
    may write.
    """
    base = load_ontology_str(draft_yaml)
    if department not in base.departments:
        raise KeyError(department)
    dept = base.departments[department]
    roles = [code for code, _ in dept.roles]
    user = _brief(base, department, roles, description, documents)

    feedback = ""
    last_error = ""
    answer: dict[str, Any] = {}
    for attempt in range(1, MAX_ATTEMPTS + 1):
        text = complete(SYSTEM_PROMPT, user + feedback)
        try:
            answer = _json_object(text)
            raw, notes = _apply(yaml.safe_load(draft_yaml), department, roles, answer, mode)
            candidate = yaml.safe_dump(raw, allow_unicode=True, sort_keys=False)
            new = load_ontology_str(candidate)
            refusals = check_edit(base, new, department)
            if refusals:
                raise SpecError("; ".join(refusals))
            rendered = to_verb_syntax(new)
            load_ontology_str(rendered)
        except (SpecError, OntologyLoadError, ValueError, KeyError, TypeError) as exc:
            last_error = str(exc)
            feedback = (
                f"\n\nYour previous answer was rejected:\n{last_error}\n"
                "Fix exactly that and reply with the whole JSON object again."
            )
            continue
        return Proposal(
            yaml=rendered,
            changes=[c.as_dict() for c in changes(base, new)],
            notes=notes,
            attempts=attempt,
            model_answer=answer,
        )
    raise SpecError(f"no usable answer after {MAX_ATTEMPTS} attempts; last error: {last_error}")


def _brief(onto: Any, department: str, roles: list[str], description: str,
           documents: Sequence[dict[str, str]]) -> str:
    dept = onto.departments[department]
    objects = {
        e.name: {"owner": e.owner, "attributes": [p.name for p in e.properties]}
        for e in onto.entities.values()
        if not e.subtype_of and e.name not in ("Department", "Role", "Employee")
    }
    own_actions = [
        {"name": a.name, "object": a.target, "condition": a.guard, "effect": a.effect}
        for a in onto.actions if a.owner == department
    ]
    own_rules = [
        {"name": n.name, "action": n.action, "kind": n.status.value, "when": n.when}
        for n in onto.norms if n.owner == department
    ]
    parts = [
        f"Department: {department} ({dept.name})",
        f"Its roles: {', '.join(roles)}",
        "Existing objects (owner: org = shared, else the owning department): "
        + json.dumps(objects, ensure_ascii=False),
        "This department already has actions: " + json.dumps(own_actions, ensure_ascii=False),
        "and rules: " + json.dumps(own_rules, ensure_ascii=False),
        "",
        "Description:",
        description.strip() or "(none)",
    ]
    for doc in documents:
        parts += ["", f"Document {doc.get('name') or ''}:", (doc.get("text") or "").strip()]
    return "\n".join(parts)


def _apply(raw: dict[str, Any], department: str, roles: list[str], answer: dict[str, Any],
           mode: str) -> tuple[dict[str, Any], list[str]]:
    """The model's answer written into the draft's verb-syntax dict, inside one section."""
    notes: list[str] = []
    entities: dict[str, Any] = raw.setdefault("entities", {}) or {}
    raw["entities"] = entities
    verbs: list[dict[str, Any]] = raw.setdefault("verbs", []) or []
    raw["verbs"] = verbs
    norms: list[dict[str, Any]] = raw.setdefault("norms", []) or []
    raw["norms"] = norms

    if mode == "replace":
        role_set = set(roles)
        for gone in [n for n, b in entities.items()
                     if (b or {}).get("owner") == department and n not in role_set]:
            del entities[gone]
        verbs[:] = [v for v in verbs if v.get("owner") != department or "via" in v]
        norms[:] = [n for n in norms if n.get("owner") != department]
    elif mode != "merge":
        raise SpecError(f"mode must be merge or replace, not {mode!r}")

    for obj in answer.get("objects") or []:
        name = str(obj.get("name", "")).strip()
        if not _CAMEL.match(name):
            raise SpecError(f"object name {name!r} must be CamelCase English")
        attrs = {}
        for a in obj.get("attributes") or []:
            an, at = str(a.get("name", "")).strip(), str(a.get("type", "string")).strip()
            if not _SNAKE.match(an):
                raise SpecError(f"attribute {an!r} of {name} must be snake_case English")
            if at not in _TYPES:
                raise SpecError(f"attribute {name}.{an} has type {at!r}; use one of {_TYPES}")
            attrs[an] = {"type": at, **({"doc": str(a["doc"])} if a.get("doc") else {})}
        existing = entities.get(name)
        if existing is None:
            entities[name] = {"owner": department, "has": attrs}
        elif existing.get("owner") == department:
            has = existing.setdefault("has", {}) or {}
            existing["has"] = has
            for an, spec in attrs.items():
                has.setdefault(an, spec)
        else:
            notes.append(f"{name} belongs to {existing.get('owner') or ORG_OWNER}; "
                         "used as it is, not changed")

    own_actions: set[str] = set()
    for act in answer.get("actions") or []:
        name = str(act.get("name", "")).strip()
        role = str(act.get("role", "")).strip()
        target = str(act.get("object", "")).strip()
        kind = str(act.get("act", "")).strip()
        cond = str(act.get("condition") or "").strip()
        if not _SNAKE.match(name):
            raise SpecError(f"action name {name!r} must be snake_case English")
        if role not in roles:
            raise SpecError(f"action {name}: role {role!r} is not one of {roles}")
        if target not in entities:
            raise SpecError(f"action {name}: object {target!r} does not exist; define it")
        if kind not in _ACTS:
            raise SpecError(f"action {name}: act must be one of {_ACTS}")
        if cond and not _CONDITION.match(cond):
            raise SpecError(f"action {name}: condition {cond!r} is not one numeric comparison")
        entry: dict[str, Any] = {
            "sig": f"{name}(subject: {role}, object: {target})",
            "owner": department,
            "act": kind,
        }
        if cond:
            entry["guard"] = cond
        if act.get("effect"):
            entry["effect"] = str(act["effect"])
        _replace_verb(verbs, name, entry, department)
        own_actions.add(name)

    for v in verbs:
        if v.get("owner") == department and "via" not in v:
            own_actions.add(str(v["sig"]).split("(", 1)[0].strip())

    for rule in answer.get("rules") or []:
        action = str(rule.get("action", "")).strip()
        kind = _MODALS.get(str(rule.get("kind", "")).strip().lower())
        when = str(rule.get("when") or "").strip()
        rname = str(rule.get("name", "")).strip()
        if action not in own_actions:
            raise SpecError(f"rule {rname or action}: action {action!r} is not this "
                            "department's; rules may only govern the department's own actions")
        if kind is None:
            raise SpecError(f"rule {rname or action}: kind must be forbidden or must")
        if when and not _CONDITION.match(when):
            raise SpecError(f"rule {rname or action}: when {when!r} is not one numeric "
                            "comparison")
        if not _CAMEL.match(rname):
            rname = "".join(p.capitalize() for p in re.split(r"[^A-Za-z0-9]+", rname) if p) \
                or f"{department.capitalize()}Rule{len(norms) + 1}"
        entry = {"rule": f"{kind}({action}(a, b))" + (f" when {when}" if when else ""),
                 "owner": department, "name": rname}
        if rule.get("why"):
            entry["why"] = str(rule["why"])
        norms[:] = [n for n in norms if n.get("name") != rname or n.get("owner") != department]
        norms.append(entry)

    if not norms:
        raw.pop("norms", None)
    return raw, notes


def _replace_verb(verbs: list[dict[str, Any]], name: str, entry: dict[str, Any],
                  department: str) -> None:
    for i, v in enumerate(verbs):
        if "via" in v:
            continue
        if str(v.get("sig", "")).split("(", 1)[0].strip() == name:
            if v.get("owner") != department:
                raise SpecError(f"action {name} already exists and belongs to "
                                f"{v.get('owner')}; choose another name")
            verbs[i] = entry
            return
    verbs.append(entry)
