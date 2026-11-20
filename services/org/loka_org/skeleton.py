"""The skeleton of an organisation ontology: departments, their roles, and who owns what.

This is the part of an organisation that exists before any department has written a word about
its own work, and the part the existing extractors cannot produce: they read a domain text for
its concepts, and "who is in which department and may edit which part" is not a concept of the
domain, it is the frame the domain is written into. So it is built here, deterministically, from
a short structured description — which a model may propose from one sentence, but which is
checked here before anything is built from it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from loka_ontology import (
    AGENT_READER,
    ORG_OWNER,
    Cardinality,
    Department,
    EntityType,
    Ontology,
    Property,
    Relation,
    load_ontology_str,
)
from loka_ontology.model import BaseType
from loka_ontology.verb_syntax import to_verb_syntax

#: Types every organisation ontology has, owned by the organisation.
BASE_TYPES = ("Department", "Role", "Employee", "OrgAdmin")

_DEPT_CODE = re.compile(r"^[a-z][a-z0-9_]*$")
_ROLE_CODE = re.compile(r"^[A-Z][A-Za-z0-9]*$")


class SpecError(ValueError):
    """The organisation description cannot be built into a skeleton; the message says why."""


@dataclass(frozen=True)
class RoleSpec:
    code: str  # entity type name, e.g. SalesManager
    name: str  # display name, e.g. 销售经理
    head: bool = False


@dataclass(frozen=True)
class DepartmentSpec:
    code: str  # e.g. sales
    name: str  # e.g. 销售部
    roles: tuple[RoleSpec, ...] = ()


@dataclass(frozen=True)
class OrgSpec:
    departments: tuple[DepartmentSpec, ...] = field(default_factory=tuple)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> OrgSpec:
        """Parse and check ``{"departments": [{"code", "name", "roles": [...]}]}``."""
        depts = raw.get("departments")
        if not isinstance(depts, list) or not depts:
            raise SpecError("an organisation needs at least one department")
        out: list[DepartmentSpec] = []
        seen_depts: set[str] = set()
        seen_roles: set[str] = set(BASE_TYPES)
        for d in depts:
            if not isinstance(d, Mapping):
                raise SpecError(f"a department must be an object, got {d!r}")
            code = str(d.get("code", "")).strip()
            if not _DEPT_CODE.match(code) or code in (ORG_OWNER, AGENT_READER):
                raise SpecError(
                    f"department code {code!r} must be lower-case letters, digits and "
                    f"underscores, and not {ORG_OWNER!r} or {AGENT_READER!r} (reserved)"
                )
            if code in seen_depts:
                raise SpecError(f"department {code} is listed twice")
            seen_depts.add(code)
            roles: list[RoleSpec] = []
            for r in d.get("roles") or []:
                rcode = str(r.get("code", "")).strip()
                if not _ROLE_CODE.match(rcode):
                    raise SpecError(
                        f"role code {rcode!r} in {code} must be CamelCase letters and digits"
                    )
                if rcode in seen_roles:
                    raise SpecError(f"role {rcode} is declared twice or clashes with a base type")
                seen_roles.add(rcode)
                roles.append(RoleSpec(rcode, str(r.get("name") or rcode), bool(r.get("head"))))
            if not roles:
                raise SpecError(f"department {code} has no roles; it needs at least its head")
            heads = [r for r in roles if r.head]
            if len(heads) > 1:
                raise SpecError(f"department {code} names more than one head")
            if not heads:  # the first role listed is taken as the head, and the response says so
                roles[0] = RoleSpec(roles[0].code, roles[0].name, True)
            out.append(DepartmentSpec(code, str(d.get("name") or code), tuple(roles)))
        return cls(tuple(out))


def _p(name: str, base: BaseType = BaseType.STRING, *, required: bool = False,
       doc: str | None = None) -> Property:
    return Property(name=name, base_type=base, required=required, description=doc)


def build_skeleton(spec: OrgSpec, *, version: str = "draft") -> Ontology:
    """The organisation's frame: base types, one role type per role, and section owners."""
    entities: dict[str, EntityType] = {
        "Department": EntityType(
            "Department",
            properties=(
                _p("dept_id", required=True, doc="部门编号"),
                _p("dept_name", doc="部门名称"),
            ),
            owner=ORG_OWNER,
        ),
        "Role": EntityType(
            "Role",
            properties=(
                _p("role_id", required=True, doc="角色编号"),
                _p("dept_id", doc="属于哪个部门"),
            ),
            owner=ORG_OWNER,
        ),
        "Employee": EntityType(
            "Employee",
            properties=(
                _p("employee_id", required=True, doc="员工编号"),
                _p("dept_id", doc="所在部门"),
                _p("role_id", doc="担任的角色"),
            ),
            owner=ORG_OWNER,
        ),
        "OrgAdmin": EntityType("OrgAdmin", subtype_of="Role", owner=ORG_OWNER),
    }
    departments: dict[str, Department] = {}
    for d in spec.departments:
        for r in d.roles:
            entities[r.code] = EntityType(r.code, subtype_of="Role", owner=d.code)
        head = next(r.code for r in d.roles if r.head)
        departments[d.code] = Department(
            code=d.code,
            name=d.name,
            head=head,
            roles=tuple((r.code, r.name) for r in d.roles),
        )
    relations = [
        Relation("works_in", "Employee", "Department", Cardinality.MANY_TO_ONE, "dept_id",
                 owner=ORG_OWNER),
        Relation("role_of", "Role", "Department", Cardinality.MANY_TO_ONE, "dept_id",
                 owner=ORG_OWNER),
    ]
    return Ontology(version=version, entities=entities, relations=relations,
                    departments=departments)


def add_tables(onto: Ontology, tables: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[str]:
    """Merge the types inferred from sample tables into the skeleton, owned by the organisation.

    A table says nothing about which department it belongs to, so its types start as the
    organisation's and the administrator hands them to departments in review. A table whose
    name collides with a skeleton type is not merged — the skeleton's meaning of ``Employee``
    is what department sections are built on — and the returned notes say which were skipped.
    """
    from loka_ontology import infer_ontology_from_tables

    inferred, _report = infer_ontology_from_tables(tables)
    notes: list[str] = []
    for name, ent in inferred.entities.items():
        if name in onto.entities:
            notes.append(f"table type {name} clashes with the skeleton and was not merged")
            continue
        onto.entities[name] = EntityType(
            ent.name, ent.subtype_of, ent.properties, ent.backing, owner=ORG_OWNER
        )
    for rel in inferred.relations:
        if rel.from_type in onto.entities and rel.to_type in onto.entities:
            onto.relations.append(
                Relation(rel.name, rel.from_type, rel.to_type, rel.cardinality, rel.via,
                         owner=ORG_OWNER)
            )
    return notes


def render(onto: Ontology) -> str:
    """The ontology as the document people edit, checked by CΩ before it is handed out."""
    text = to_verb_syntax(onto)
    load_ontology_str(text)
    return text


# ───────────────────────────── from one sentence, with a model ─────────────────────────────

SYSTEM_PROMPT = """You turn a short description of an organisation into its departments and roles.

Reply with one JSON object and nothing else:
{"departments": [
  {"code": "sales", "name": "销售部",
   "roles": [{"code": "SalesManager", "name": "销售经理", "head": true},
             {"code": "SalesRep", "name": "销售代表"}]}
]}

Rules:
- Only departments the description names or clearly implies. Do not add ones it does not.
- code of a department: lower-case English, letters/digits/underscores (sales, rnd, marketing).
- code of a role: CamelCase English (SalesManager). Role codes are unique across departments.
- name: in the language of the description.
- Exactly one role per department has "head": true — the person who runs the department.
- If the description names no roles for a department, give it a head and one ordinary role.
"""


def propose_spec(description: str, complete: Callable[[str, str], str]) -> dict[str, Any]:
    """Ask a model for the departments and roles a description names. Parsed, not trusted."""
    text = complete(SYSTEM_PROMPT, description)
    return _json_object(text)


def _json_object(text: str) -> dict[str, Any]:
    stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = stripped.find("{"), stripped.rfind("}")
    if start < 0 or end < start:
        raise SpecError(f"the model did not return a JSON object: {text[:200]!r}")
    try:
        value = json.loads(stripped[start : end + 1])
    except json.JSONDecodeError as exc:
        raise SpecError(f"the model returned malformed JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise SpecError("the model returned JSON that is not an object")
    return value
