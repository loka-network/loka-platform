"""Who may change which part of an organisation ontology, and what a role may do under it.

An organisation has one ontology. It is not copied per department or per role: departments are
sections of the one document, and every entity, relation, action and norm names the section it
belongs to (``owner``). The administrator — ``org`` — may change anything. A department head may
change only what their department owns, may not hand a part to someone else, and may not take
over a part that was someone else's.

The check compares the two ontologies the edit goes between, not the two texts. Reordering a
file, reformatting it or rewording a comment changes nothing a decision can depend on, and a
department head must not be refused for it; changing an action's subject, which in the verb
notation is written on the action but is stored as a typing constraint, changes who may act and
must be caught. Comparing loaded objects gets both right.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .model import ORG_OWNER, ActionType, NormStatus, Ontology


@dataclass(frozen=True)
class Change:
    """One part of Ω that differs between two versions of an ontology."""

    kind: str  # entity | relation | action | norm | departments | version
    name: str
    change: str  # added | removed | modified
    owner_before: str | None
    owner_after: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "change": self.change,
            "owner_before": self.owner_before,
            "owner_after": self.owner_after,
        }


def _action_print(onto: Ontology, a: ActionType) -> tuple[Any, ...]:
    """An action together with what the verb notation writes on it but Ω stores elsewhere.

    Who may perform it (the typing constraint) and its act class (the verb) are part of the
    action as a reviewer reads it. Leaving them out would let a department head change who may
    sign a contract without the change registering as an edit to the contract-signing action.
    """
    constraints = tuple(
        sorted(
            (c.agent_must_be, c.target_must_be) for c in onto.constraints if c.verb == a.verb
        )
    )
    verb = onto.verbs.get(a.verb)
    return (a, verb.verb_class if verb else None, constraints)


def _relation_print(onto: Ontology, r: Any) -> tuple[Any, ...]:
    verb = onto.verbs.get(r.name.upper())
    return (r, verb.verb_class if verb else None)


def _keyed(onto: Ontology) -> dict[tuple[str, str], tuple[Any, str | None]]:
    """Every owned part, keyed by (kind, name), with a comparable fingerprint and its owner."""
    out: dict[tuple[str, str], tuple[Any, str | None]] = {}
    for e in onto.entities.values():
        out[("entity", e.name)] = (e, e.owner)
    for r in onto.relations:
        name = f"{r.name}({r.from_type}->{r.to_type})"
        out[("relation", name)] = (_relation_print(onto, r), r.owner)
    for a in onto.actions:
        out[("action", a.name)] = (_action_print(onto, a), a.owner)
    for n in onto.norms:
        out[("norm", n.name)] = (n, n.owner)
    return out


def changes(old: Ontology, new: Ontology) -> list[Change]:
    """Every part that was added, removed or modified going from ``old`` to ``new``."""
    before, after = _keyed(old), _keyed(new)
    out: list[Change] = []
    for key in sorted(before.keys() | after.keys()):
        kind, name = key
        if key not in after:
            out.append(Change(kind, name, "removed", before[key][1], None))
        elif key not in before:
            out.append(Change(kind, name, "added", None, after[key][1]))
        elif before[key] != after[key]:
            out.append(Change(kind, name, "modified", before[key][1], after[key][1]))
    if old.departments != new.departments:
        out.append(Change("departments", "departments", "modified", ORG_OWNER, ORG_OWNER))
    if old.version != new.version:
        out.append(Change("version", "version", "modified", ORG_OWNER, ORG_OWNER))
    return out


def check_edit(old: Ontology, new: Ontology, editor: str) -> list[str]:
    """Why ``editor`` may not make this edit — empty if they may.

    ``editor`` is ``org`` for the administrator, otherwise a department code. Each refusal names
    the part and says whose it is, so a department head can see what to undo rather than being
    told only that the edit as a whole was refused.
    """
    if editor == ORG_OWNER:
        return []
    if editor not in new.departments and editor not in old.departments:
        return [f"{editor!r} is not a department of this organisation"]

    refusals: list[str] = []
    for c in changes(old, new):
        if c.kind in ("departments", "version"):
            refusals.append(
                f"{c.kind} belongs to the organisation; only the administrator may change it"
            )
            continue
        if c.change in ("removed", "modified") and c.owner_before != editor:
            refusals.append(
                f"{c.kind} {c.name} belongs to {_whose(c.owner_before)}; "
                f"{editor} may not {'remove' if c.change == 'removed' else 'change'} it"
            )
            continue
        if c.change in ("added", "modified") and c.owner_after != editor:
            refusals.append(
                f"{c.kind} {c.name} would belong to {_whose(c.owner_after)}; {editor} may only "
                f"add or keep parts owned by {editor}"
            )
    refusals += _loosened_norms(old, new, editor)
    return refusals


def _loosened_norms(old: Ontology, new: Ontology, editor: str) -> list[str]:
    """A department may tighten rules on another's action, never loosen them.

    Forbidding or obliging something on an action another section owns only adds a red line. A
    ``May`` on it is different: it reads as a permission the owner did not give, and next to the
    organisation's own ``Forbidden`` it is at best confusing and at worst read as an exception.
    """
    owner_of = {a.name: a.owner for a in new.actions}
    before = {n.name: n for n in old.norms}
    out: list[str] = []
    for n in new.norms:
        if n.owner != editor or before.get(n.name) == n:
            continue
        if n.status == NormStatus.PERMITTED and owner_of.get(n.action) != editor:
            out.append(
                f"norm {n.name} permits {n.action}, which belongs to "
                f"{_whose(owner_of.get(n.action))}; a department may only add Forbidden or Must "
                "rules to another section's actions"
            )
    return out


def _whose(owner: str | None) -> str:
    if owner is None:
        return "no one (it has no owner)"
    return "the organisation" if owner == ORG_OWNER else f"department {owner}"


def sections(onto: Ontology) -> dict[str, dict[str, list[str]]]:
    """What each owner holds — the view a department head is shown before editing."""
    out: dict[str, dict[str, list[str]]] = {
        o: {"entities": [], "relations": [], "actions": [], "norms": []}
        for o in (ORG_OWNER, *onto.departments)
    }

    def put(owner: str | None, bucket: str, name: str) -> None:
        out.setdefault(owner or ORG_OWNER, {"entities": [], "relations": [], "actions": [],
                                            "norms": []})[bucket].append(name)

    for e in onto.entities.values():
        put(e.owner, "entities", e.name)
    for r in onto.relations:
        put(r.owner, "relations", r.name)
    for a in onto.actions:
        put(a.owner, "actions", a.name)
    for n in onto.norms:
        put(n.owner, "norms", n.name)
    return out


def _ancestors(onto: Ontology, entity: str) -> list[str]:
    chain: list[str] = []
    cur: str | None = entity
    while cur is not None and cur in onto.entities and cur not in chain:
        chain.append(cur)
        cur = onto.entities[cur].subtype_of
    return chain


def role_contract(onto: Ontology, role: str) -> dict[str, Any]:
    """What a role may do under this ontology, read off it — the input an agent is built from.

    An action is available to a role when the role is (a subtype of) the action's subject. The
    norms over those actions come with it, rationale included, because an agent refused by a
    rule needs the reason to say what to do instead. Actions the role has no signature for are
    listed too: the agent must be told they exist and are not its to take, or it will try them.
    """
    if role not in onto.entities:
        raise KeyError(role)
    mine = set(_ancestors(onto, role))
    agent_of: dict[str, set[str]] = {}
    for c in onto.constraints:
        agent_of.setdefault(c.verb, set()).add(c.agent_must_be)

    allowed: list[dict[str, Any]] = []
    others: list[dict[str, Any]] = []
    for a in onto.actions:
        if not a.controllable:
            continue
        entry = {
            "action": a.name,
            "target": a.target,
            "guard": a.guard,
            "effect": a.effect,
            "owner": a.owner,
            "may_be_done_by": sorted(agent_of.get(a.verb, set())),
        }
        (allowed if agent_of.get(a.verb, set()) & mine else others).append(entry)

    names = {e["action"] for e in allowed}
    norms = [
        {
            "name": n.name,
            "action": n.action,
            "status": n.status.value,
            "when": n.when,
            "why": n.rationale,
            "owner": n.owner,
            "shared": n.owner == ORG_OWNER,
            **_handling(n.rationale or ""),
        }
        for n in onto.norms
        if n.action in names
    ]
    for e in allowed:
        e["shared"] = e["owner"] == ORG_OWNER
    dept = next(
        (d for d in onto.departments.values() if role in {r for r, _ in d.roles}), None
    )
    role_names = {r: label for d in onto.departments.values() for r, label in d.roles}

    # What each act is, in words a page can show next to it.
    for e in (*allowed, *others):
        verb = onto.verbs.get(next(a.verb for a in onto.actions if a.name == e["action"]))
        e["act"] = verb.verb_class.value if verb else None
        e["act_label"] = _ACT_LABEL.get(e["act"] or "", "")

    # The objects this role works on: what its acts are done to or about, and what its
    # department owns. Roles themselves are not objects of the work.
    role_types = set(role_names) | {"Role"}
    touched: list[str] = []
    for a in onto.actions:
        if a.name in names:
            touched += [a.target] + ([a.complement] if a.complement else [])
    if dept is not None:
        touched += [e.name for e in onto.entities.values()
                    if e.owner == dept.code and e.name not in role_types]
    objects = [
        {
            "name": name,
            "owner": onto.entities[name].owner,
            "attributes": [
                {"name": p.name, "type": p.base_type.value, "doc": p.description}
                for p in onto.entities[name].properties
            ],
        }
        for name in dict.fromkeys(touched)
        if name in onto.entities and name not in role_types
    ]

    # Who else acts on the same objects: the hand-offs around this role's work.
    mine_objects = {o["name"] for o in objects}
    collaborators = [
        {"action": e["action"], "object": e["target"], "by": e["may_be_done_by"],
         "by_names": [role_names.get(r, r) for r in e["may_be_done_by"]],
         "guard": e["guard"], "effect": e["effect"]}
        for e in others if e["target"] in mine_objects
    ]

    # An action forbidden without a condition is never the agent's to take: it is a red line
    # (whose reason says who takes it instead — ask first, or hand over), not something the
    # role "may do". Listing it under both would tell the page it is allowed and forbidden.
    always_forbidden = {n["action"] for n in norms
                        if n["status"] == NormStatus.FORBIDDEN.value and not n["when"]}
    allowed = [e for e in allowed if e["action"] not in always_forbidden]

    return {
        "role": role,
        "role_name": role_names.get(role, role),
        "department": dept.code if dept else None,
        "department_name": dept.name if dept else None,
        "head_role": dept.head if dept else None,
        "description": dept.description if dept else "",
        "version": onto.version,
        "may_do": allowed,
        "may_not_do": others,
        "norms": norms,
        "red_lines": [n for n in norms if n["status"] == NormStatus.FORBIDDEN.value],
        "obligations": [n for n in norms if n["status"] == NormStatus.MANDATORY.value],
        "objects": objects,
        "collaborators": collaborators,
    }


_ACT_LABEL = {"factual": "执行", "communicative": "沟通", "institutional": "审批"}


def _handling(why: str) -> dict[str, Any]:
    """Who takes a forbidden thing instead, read off the rule's own sentence.

    Rules are written the way the people who own them write them: "…，要先问你（可放权）",
    "…，交给你", and anything saying neither is never done. Reading the sentence keeps that
    one wording the only place the handling is stated.
    """
    if "交给你" in why:
        handling = "hand_over"
    elif "先问你" in why:
        handling = "ask_first"
    else:
        handling = "never"
    return {"handling": handling,
            "delegable": "可放权" in why and "不可放权" not in why}
