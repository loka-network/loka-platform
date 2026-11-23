"""Ontology loader: parse a YAML definition file into an Ontology object.

The YAML file carries the content; the loader is the machinery. The loaded object is
consumed by the OntologyEngine.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from .model import (
    AGENT_READER,
    ORG_OWNER,
    ActionType,
    BaseType,
    Cardinality,
    Department,
    EntityType,
    Norm,
    NormStatus,
    Ontology,
    Property,
    Relation,
    TypingConstraint,
    Verb,
    VerbClass,
)


class OntologyLoadError(ValueError):
    """Malformed ontology definition. Fail with a structured error at load time; never swallow."""


def load_ontology(path: str | Path) -> Ontology:
    """Load an ontology from a YAML file, in either notation."""
    return load_ontology_str(Path(path).read_text(encoding="utf-8"))


def load_ontology_str(text: str) -> Ontology:
    """Load an ontology from a YAML string, in either notation.

    Both are accepted because both are in circulation: drafts are now written as verb
    signatures, and the files that predate the change still load. Which one a document uses is
    read from its shape rather than declared, so a reviewer editing a draft does not have to
    keep a format marker correct as well as the content.
    """
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise OntologyLoadError("top level must be a mapping (dict)")
    if _is_verb_syntax(raw):
        from .verb_syntax import to_classic  # local: verb_syntax parses through _parse

        return _parse(to_classic(raw))
    return _parse(raw)


def _is_verb_syntax(raw: dict[str, Any]) -> bool:
    """Tell the two notations apart by shape.

    Entities are a mapping of name to body in one and a list of records in the other, which
    settles almost every document on its own. The verb list is checked too, for the case of an
    ontology with no entities at all — rare, but it should not fall to whichever branch happens
    to fail more obscurely.
    """
    entities = raw.get("entities")
    if isinstance(entities, dict):
        return True
    if isinstance(entities, list) and entities:
        return False
    verbs = raw.get("verbs")
    if isinstance(verbs, list) and verbs and isinstance(verbs[0], dict):
        return "sig" in verbs[0]
    return "predicates" in raw


def _parse(raw: dict[str, Any]) -> Ontology:
    version = str(raw.get("version", "v0"))

    entities: dict[str, EntityType] = {}
    for item in raw.get("entities", []) or []:
        name = item["type"]
        entities[name] = EntityType(
            name=name,
            subtype_of=item.get("subtype_of"),
            properties=_parse_properties(name, item.get("properties", []) or []),
            backing=item.get("backing"),
            owner=item.get("owner"),
        )

    verbs: dict[str, Verb] = {}
    for item in raw.get("verbs", []) or []:
        name = item["name"]
        try:
            vclass = VerbClass(item["class"])
        except ValueError as exc:
            raise OntologyLoadError(
                f"verb {name} has an invalid class: {item.get('class')}"
            ) from exc
        verbs[name] = Verb(name=name, verb_class=vclass)

    relations: list[Relation] = []
    for item in raw.get("relations", []) or []:
        raw_card = item.get("cardinality")
        try:
            # Absent stays absent: "the ontology did not say" is distinct from "the ontology said
            # unconstrained", and review needs to tell them apart. Enforcement reads
            # ``effective_cardinality``, which resolves the absent case to many-to-many.
            cardinality = Cardinality(raw_card) if raw_card is not None else None
        except ValueError as exc:
            raise OntologyLoadError(
                f"relation {item['name']} has invalid cardinality: {raw_card}"
            ) from exc
        relations.append(
            Relation(
                name=item["name"],
                from_type=item["from"],
                to_type=item["to"],
                cardinality=cardinality,
                via=item.get("via"),
                owner=item.get("owner"),
            )
        )

    constraints: list[TypingConstraint] = []
    for item in raw.get("constraints", []) or []:
        target = item["target_must_be"]
        target_tuple = tuple(target) if isinstance(target, list) else (target,)
        constraints.append(
            TypingConstraint(
                verb=item["verb"],
                agent_must_be=item["agent_must_be"],
                target_must_be=target_tuple,
            )
        )

    actions: list[ActionType] = []
    for item in raw.get("actions", []) or []:
        actions.append(
            ActionType(
                name=item["name"],
                verb=item["verb"],
                target=item["target"],
                guard=item.get("guard", ""),
                effect=item.get("effect", ""),
                controllable=bool(item.get("controllable", True)),
                complement=item.get("complement"),
                owner=item.get("owner"),
            )
        )

    norms: list[Norm] = []
    for item in raw.get("norms", []) or []:
        raw_status = str(item["status"])
        try:
            status = NormStatus(raw_status)
        except ValueError:
            allowed = ", ".join(sorted(s.value for s in NormStatus))
            raise OntologyLoadError(
                f"norm {item.get('name', '?')} has status {raw_status!r}; expected one of {allowed}"
            ) from None
        norms.append(
            Norm(
                name=str(item.get("name") or f"{item['action']}:{raw_status}"),
                action=str(item["action"]),
                status=status,
                when=str(item.get("when", "")),
                rationale=str(item.get("rationale", "")),
                owner=item.get("owner"),
            )
        )

    onto = Ontology(
        version=version,
        entities=entities,
        verbs=verbs,
        relations=relations,
        constraints=constraints,
        actions=actions,
        norms=norms,
        departments=_parse_departments(raw.get("departments")),
    )
    _validate_references(onto)
    return onto


_DEPT_CODE = re.compile(r"^[a-z][a-z0-9_]*$")


def _parse_departments(block: Any) -> dict[str, Department]:
    """``departments:`` — the sections of an organisation ontology, keyed by department code."""
    if not block:
        return {}
    if not isinstance(block, dict):
        raise OntologyLoadError("departments must be a mapping of department code to its details")
    out: dict[str, Department] = {}
    for code, body in block.items():
        code = str(code)
        if not _DEPT_CODE.match(code):
            raise OntologyLoadError(
                f"department code {code!r} must be lower-case letters, digits and underscores"
            )
        if code in (ORG_OWNER, AGENT_READER):
            raise OntologyLoadError(
                f"{code!r} is reserved ({ORG_OWNER!r}: what the whole organisation owns; "
                f"{AGENT_READER!r}: read-only access for agents); it cannot be a department code"
            )
        body = body or {}
        roles = body.get("roles") or {}
        if not isinstance(roles, dict):
            raise OntologyLoadError(f"department {code}: roles must map role type to its name")
        out[code] = Department(
            code=code,
            name=str(body.get("name", "")),
            head=body.get("head"),
            roles=tuple((str(k), str(v or "")) for k, v in roles.items()),
            description=str(body.get("description") or ""),
        )
    return out


def _parse_properties(entity: str, items: list[dict[str, Any]]) -> tuple[Property, ...]:
    props: list[Property] = []
    seen: set[str] = set()
    for p in items:
        pname = p["name"]
        if pname in seen:
            raise OntologyLoadError(f"entity {entity} has duplicate property {pname}")
        seen.add(pname)
        try:
            base_type = BaseType(p["type"])
        except ValueError as exc:
            raise OntologyLoadError(
                f"entity {entity} property {pname} has invalid type: {p.get('type')}"
            ) from exc
        props.append(
            Property(
                name=pname,
                base_type=base_type,
                required=bool(p.get("required", False)),
                description=p.get("description"),
            )
        )
    return tuple(props)


def _validate_references(onto: Ontology) -> None:
    """Structural integrity: every referenced type must exist; subtype chains must be acyclic."""
    for ent in onto.entities.values():
        if ent.subtype_of is not None and ent.subtype_of not in onto.entities:
            raise OntologyLoadError(
                f"entity {ent.name} has subtype_of={ent.subtype_of}, which is not defined"
            )
    for rel in onto.relations:
        for t in (rel.from_type, rel.to_type):
            if t not in onto.entities:
                raise OntologyLoadError(f"relation {rel.name} references undefined type {t}")
    for c in onto.constraints:
        if c.verb not in onto.verbs:
            raise OntologyLoadError(f"constraint references undefined verb {c.verb}")
        for t in (c.agent_must_be, *c.target_must_be):
            if t not in onto.entities:
                raise OntologyLoadError(f"constraint references undefined type {t}")
    for a in onto.actions:
        if a.verb not in onto.verbs:
            raise OntologyLoadError(f"action {a.name} references undefined verb {a.verb}")
        if a.target not in onto.entities:
            raise OntologyLoadError(f"action {a.name} references undefined target {a.target}")
        if a.complement is not None and a.complement not in onto.entities:
            raise OntologyLoadError(
                f"action {a.name} references undefined complement {a.complement}"
            )
    _check_no_cycles(onto)
    _check_override_compatibility(onto)
    _check_relation_keys(onto)
    _check_norms(onto)
    _check_conditions(onto)
    _check_owners(onto)


def _owned_items(onto: Ontology) -> list[tuple[str, str, str | None]]:
    """Every part of Ω that has an owner, as (kind, name, owner)."""
    items: list[tuple[str, str, str | None]] = []
    items += [("entity", e.name, e.owner) for e in onto.entities.values()]
    items += [("relation", r.name, r.owner) for r in onto.relations]
    items += [("action", a.name, a.owner) for a in onto.actions]
    items += [("norm", n.name, n.owner) for n in onto.norms]
    return items


def _check_owners(onto: Ontology) -> None:
    """Sections of an organisation ontology must be unambiguous (CΩ R13).

    An organisation has one ontology and each department edits its own part of it. That only
    works if every part says whose it is: an entity with no owner is one nobody may change but
    the administrator, and nobody notices that until a department head is refused an edit to it.
    So once ``departments`` is declared, every entity, relation, action and norm must name an
    owner, and the owner must be ``org`` or a declared department.

    An ontology that declares no departments is not an organisation ontology; it may leave
    owners out, and may only name ``org`` if it names any.
    """
    allowed = {ORG_OWNER, *onto.departments}
    missing: list[str] = []
    for kind, name, owner in _owned_items(onto):
        if owner is None:
            if onto.departments:
                missing.append(f"{kind} {name}")
        elif owner not in allowed:
            known = ", ".join(sorted(allowed))
            raise OntologyLoadError(
                f"{kind} {name} has owner {owner!r}, which is not a declared department "
                f"(expected one of: {known})"
            )
    if missing:
        raise OntologyLoadError(
            "every part of an organisation ontology must name its owner; these do not: "
            + ", ".join(missing)
        )
    for dept in onto.departments.values():
        role_types = [r for r, _ in dept.roles]
        if dept.head is not None and dept.head not in onto.entities:
            raise OntologyLoadError(
                f"department {dept.code} has head {dept.head}, which is not a declared entity"
            )
        if dept.head is not None and role_types and dept.head not in role_types:
            raise OntologyLoadError(
                f"department {dept.code} has head {dept.head}, which is not one of its roles"
            )
        for role in role_types:
            if role not in onto.entities:
                raise OntologyLoadError(
                    f"department {dept.code} lists role {role}, which is not a declared entity"
                )


def _check_norms(onto: Ontology) -> None:
    """A norm must govern a declared, controllable action (CΩ R9, R10).

    R9 — an undeclared action. A norm naming an action Ω does not define is a rule about nothing:
    it can never fire, so it silently grants exactly the permission it was written to withhold.
    Catching it at load time is the difference between a governed system and one that believes
    it is governed.

    R10 — an uncontrollable action. N(s, ac) is defined on the controllable half of A. Obliging
    or forbidding something nobody chose has no addressee; whoever wrote it meant something else,
    and should be told rather than have it accepted and ignored.
    """
    by_name = {a.name: a for a in onto.actions}
    for n in onto.norms:
        action = by_name.get(n.action)
        if action is None:
            raise OntologyLoadError(
                f"norm {n.name} governs action {n.action}, which is not defined"
            )
        if not action.controllable:
            raise OntologyLoadError(
                f"norm {n.name} governs {n.action}, which is uncontrollable (in Au); "
                "norms are defined on controllable actions"
            )
        # R11 — the condition must be readable *where it will be evaluated*. A norm conditioned
        # on an attribute that does not exist can never fire, which is the same failure as R9 and
        # has the same consequence: it silently permits exactly what it was written to forbid,
        # while the system goes on reporting that the rule is in force. Only a condition of the
        # recognised numeric shape is checked; anything else is already treated as unevaluable at
        # runtime, which is visible rather than silently permissive.
        #
        # The scope is the act's own participants, not the ontology at large. Checking only that
        # some entity somewhere declares the name lets through the case this rule exists for:
        # LateOrdersMustBeDisclosed governed NotifyDelay — applied to a Customer — on the
        # condition days_late >= 3, an attribute of Order. Every name resolved, the rule loaded,
        # and at runtime the obligation could never fire because a Customer has no days_late.
        _check_condition(onto, n.when, f"norm {n.name}", action)


def _check_conditions(onto: Ontology) -> None:
    """An action's guard must be readable on the entities the action is applied to (CΩ R12).

    Guards went unchecked while norms did not, and the gap was not theoretical: ShipStandard's
    sibling NotifyDelay carried ``guard: "delay_days >= 1"`` for an attribute nothing in the
    ontology declares under that name — the real one is ``days_late``. A guard that can never be
    satisfied makes its act permanently unavailable, and nothing said so: the act simply never
    appeared among the proposals, which reads exactly like "the condition did not hold today".

    A norm at least announces itself when it fails to fire, because something was expected of it.
    An act that is never proposed announces nothing.
    """
    for a in onto.actions:
        _check_condition(onto, a.guard, f"action {a.name}", a)


def _check_condition(onto: Ontology, condition: str, subject: str, action: ActionType) -> None:
    """Reject a condition naming an attribute the act's own participants do not declare."""
    attribute = _condition_attribute(condition)
    if attribute is None:
        return
    types = [action.target] + ([action.complement] if action.complement else [])
    visible = {name for t in types for name in _attributes_of(onto, t)}
    if attribute in visible:
        return

    elsewhere = sorted(
        e.name for e in onto.entities.values() if any(p.name == attribute for p in e.properties)
    )
    where = " or ".join(types)
    hint = (
        f"; {attribute!r} is declared on {', '.join(elsewhere)} — name it as the act's complement"
        if elsewhere
        else f"; no entity declares {attribute!r}"
    )
    raise OntologyLoadError(
        f"{subject} is conditioned on {attribute!r}, which {where} does not declare{hint}. "
        "The condition could never be read, so the rule could never fire"
    )


def _attributes_of(onto: Ontology, entity: str) -> set[str]:
    """Attribute names visible on a type: its own plus everything inherited along ⪯."""
    names: set[str] = set()
    seen: set[str] = set()
    cur: str | None = entity
    while cur is not None and cur in onto.entities and cur not in seen:
        seen.add(cur)
        names.update(p.name for p in onto.entities[cur].properties)
        cur = onto.entities[cur].subtype_of
    return names


_CONDITION_RE = re.compile(r"^\s*([A-Za-z_][\w.]*)\s*(?:>=|<=|==|>|<)\s*-?\d+(?:\.\d+)?\s*$")


def _condition_attribute(condition: str) -> str | None:
    """The attribute a simple numeric condition tests, else None (not of a shape we can read)."""
    m = _CONDITION_RE.match(condition or "")
    return m.group(1).rsplit(".", 1)[-1] if m else None


def _check_relation_keys(onto: Ontology) -> None:
    """A relation's ``via`` field must be declared on both types it connects (CΩ R8).

    ``via`` names the field the link is carried by, and a link is followed by matching that field
    on both sides. If either side does not declare it, a path through this relation is computable
    but not followable — the ontology would promise a route it cannot walk. Checking it at load
    time means a traversal derived from Ω is guaranteed to have the fields it needs.
    """
    def effective(entity: str) -> set[str]:
        names: set[str] = set()
        cur: str | None = entity
        while cur is not None:
            names.update(p.name for p in onto.entities[cur].properties)
            cur = onto.entities[cur].subtype_of
        return names

    for rel in onto.relations:
        if rel.via is None:
            continue  # a type-level relation; declared as not traversable
        for side in (rel.from_type, rel.to_type):
            if rel.via not in effective(side):
                raise OntologyLoadError(
                    f"relation {rel.name} is traversed via '{rel.via}', but {side} does not "
                    f"declare that property; a link field must exist on both types it connects"
                )


def _check_no_cycles(onto: Ontology) -> None:
    """Subtype chains must not contain cycles (otherwise ⪯ is not a partial order)."""
    for start in onto.entities:
        seen: set[str] = set()
        cur: str | None = start
        while cur is not None:
            if cur in seen:
                raise OntologyLoadError(f"subtype chain contains a cycle involving {cur}")
            seen.add(cur)
            cur = onto.entities[cur].subtype_of


# Which base types a subtype may narrow an inherited property to. Identity is always allowed;
# these are the additional widening→narrowing pairs that preserve substitutability (every
# INTEGER is a valid DOUBLE; every DATE is a valid TIMESTAMP), so a value of the subtype's
# type is still a legal value of the supertype's type.
_NARROWABLE_TO: dict[BaseType, frozenset[BaseType]] = {
    BaseType.DOUBLE: frozenset({BaseType.INTEGER}),
    BaseType.TIMESTAMP: frozenset({BaseType.DATE}),
}


def _check_override_compatibility(onto: Ontology) -> None:
    """A subtype redeclaring an inherited property must not break substitutability (⪯ soundness).

    If ``Sub ⪯ Super`` and both declare property ``p``, then a ``Sub`` must remain usable wherever
    a ``Super`` is expected. That fails if the override changes ``p`` to an unrelated type (e.g.
    ``double`` -> ``string``), or relaxes a required property to optional. Widening the type
    (``integer`` -> ``double``) also fails: the subtype would admit values the supertype forbids.
    Only an identical type or a sound narrowing is accepted.
    """
    for ent in onto.entities.values():
        own = {p.name: p for p in ent.properties}
        if not own:
            continue
        ancestor = ent.subtype_of
        while ancestor is not None:
            parent = onto.entities[ancestor]
            for p in parent.properties:
                sub_prop = own.get(p.name)
                if sub_prop is None:
                    continue
                allowed = _NARROWABLE_TO.get(p.base_type, frozenset())
                if sub_prop.base_type != p.base_type and sub_prop.base_type not in allowed:
                    raise OntologyLoadError(
                        f"entity {ent.name} overrides inherited property {p.name} with type "
                        f"{sub_prop.base_type} but {parent.name} declares it as {p.base_type}; "
                        f"a subtype may only repeat the type or narrow it "
                        f"(substitutability of {ent.name} for {parent.name} would break)"
                    )
                if p.required and not sub_prop.required:
                    raise OntologyLoadError(
                        f"entity {ent.name} overrides inherited property {p.name} as optional but "
                        f"{parent.name} declares it required; a subtype may not relax a "
                        f"requirement of its supertype"
                    )
            ancestor = parent.subtype_of
