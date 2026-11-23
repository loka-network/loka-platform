"""HTTP API of the organisation ontology service.

The flow it serves, in order:

    1. POST /v1/orgs                               create the organisation; returns the
                                                   administrator's token, once
    2. POST /v1/orgs/{org}/ontology/generate       one sentence and/or sample tables ->
                                                   a draft with departments, roles, owners
    3. POST /v1/orgs/{org}/members                 a token for each department head
    4. GET/PUT /v1/orgs/{org}/ontology/draft       each head edits their own section of the
                                                   same draft; the administrator edits anything
       POST .../ontology/sections/{dept}/propose   or: a sentence / text documents -> that
                                                   section's permissions, as a proposal the
                                                   head confirms with PUT .../draft
    5. POST /v1/orgs/{org}/ontology/publish        the administrator freezes it as a version
    6. GET /v1/orgs/{org}/ontology                 the current version, for everyone and every
       GET /v1/orgs/{org}/ontology/roles/{role}    agent; what one role may do under it
      POST /v1/orgs/{org}/ontology/check           agent; may this role do this, with these values

A new version starts with POST /v1/orgs/{org}/ontology/draft, which copies the current one.

Authentication is a bearer token per person-in-a-role: ``org`` for the administrator, else a
department code. Tokens are shown once and stored hashed.
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import uuid
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from loka_ontology import (
    AGENT_READER,
    ORG_OWNER,
    OntologyLoadError,
    changes,
    check_action,
    check_edit,
    load_ontology_str,
    role_contract,
    sections,
)
from pydantic import BaseModel, Field

from .llm import Complete, build_completer
from .role_gen import propose_section
from .skeleton import OrgSpec, SpecError, add_tables, build_skeleton, propose_spec, render
from .store import Conflict, Frozen, MemoryStore, PostgresStore, Row, Store

MIGRATIONS = Path(__file__).parent / "migrations"
_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_ORG_ID = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}$")


# ─────────────────────────────────────── requests ────────────────────────────────────────


class CreateOrg(BaseModel):
    name: str = Field(min_length=1)
    org_id: str | None = None  # chosen by the caller, else generated


class Generate(BaseModel):
    """Either ``departments`` (structured) or ``description`` (one sentence, needs a model).

    ``tables`` — sample rows per table — adds the types they imply, owned by the organisation
    until the administrator hands them to a department.
    """

    description: str | None = None
    departments: list[dict[str, Any]] | None = None
    tables: dict[str, list[dict[str, Any]]] | None = None
    replace: bool = False  # discard an existing draft instead of refusing


class EditDraft(BaseModel):
    ontology_yaml: str
    base_revision: int  # the revision the editor loaded; a stale one is refused, not merged


class Publish(BaseModel):
    version: str | None = None  # default: v1, v2, ... after the versions already published


class ClaimHead(BaseModel):
    name: str = Field(min_length=1, max_length=100)  # who the head is, as the page shows it


class Document(BaseModel):
    name: str = ""
    text: str = Field(min_length=1, max_length=200_000)


class ProposeSection(BaseModel):
    """A department's permissions from a sentence and/or plain-text documents (needs a model)."""

    description: str = ""
    documents: list[Document] = Field(default_factory=list)
    mode: str = "merge"  # merge: add to the section; replace: rewrite it (its roles stay)


class CheckAction(BaseModel):
    role: str                     # e.g. SalesRep
    action: str                   # OfferDiscount or offer_discount
    values: dict[str, Any] = Field(default_factory=dict)  # e.g. {"discount_pct": 20}
    version: str | None = None    # default: the latest published version


class AddMember(BaseModel):
    # A department code of this organisation (its head), "org" (another administrator), or
    # "agent" (a workflow or agent: reads published versions and checks acts, edits nothing).
    department: str
    label: str = ""
    # A department has one head. Issuing a second token for it is refused unless this is set,
    # which revokes the current head's token first.
    replace: bool = False  # who it is for, e.g. a name; shown in the draft's history


# ─────────────────────────────────────── app ─────────────────────────────────────────────


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _new_token() -> str:
    return "lko_" + secrets.token_urlsafe(32)


def default_store() -> Store:
    dsn = os.getenv("LOKA_ORG_DSN")
    if not dsn:
        return MemoryStore()
    store = PostgresStore(dsn)
    store.migrate(str(MIGRATIONS / "001_init.sql"))
    return store


# ── who is calling ──────────────────────────────────────────────────────────────────────
# Module level, not inside create_app: with postponed annotations FastAPI resolves these names
# in the module's namespace, and an alias local to the factory is not there.


def _caller(
    request: Request, org_id: str, authorization: Annotated[str | None, Header()] = None
) -> Row:
    store: Store = request.app.state.store
    if store.get_org(org_id) is None:
        raise HTTPException(404, f"unknown organisation: {org_id}")
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "missing bearer token")
    row = store.token(_hash(authorization.split(" ", 1)[1].strip()))
    if row is None or row["org_id"] != org_id:
        # The same answer for a wrong token and another organisation's token: telling them
        # apart would confirm to a holder of one that the other organisation exists.
        raise HTTPException(401, "invalid token for this organisation")
    return row


Caller = Annotated[Row, Depends(_caller)]


def _admin(who: Caller) -> Row:
    if who["department"] != ORG_OWNER:
        raise HTTPException(403, "only the organisation administrator may do this")
    return who


def _editor(who: Caller) -> Row:
    """Anyone who fills in the draft: the administrator or a department head, not an agent."""
    if who["department"] == AGENT_READER:
        raise HTTPException(
            403, "an agent token reads published versions and checks acts; it sees no draft"
        )
    return who


Editor = Annotated[Row, Depends(_editor)]


Admin = Annotated[Row, Depends(_admin)]


def create_app(
    store: Store | None = None,
    completer: tuple[Complete | None, str | None] | None = None,
) -> FastAPI:
    store = store if store is not None else default_store()
    complete, model = completer if completer is not None else build_completer()

    app = FastAPI(title="Loka Organisation Ontology", version="0.1.0")
    app.state.store = store
    # Front ends on another origin call this from the browser. Tokens travel in the
    # Authorization header, never in cookies, so no credentials mode is needed. Comma-separated
    # origins in LOKA_ORG_CORS_ORIGINS narrow it; unset means any origin (internal use).
    origins = [o.strip() for o in os.getenv("LOKA_ORG_CORS_ORIGINS", "*").split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"],
                       allow_headers=["*"])

    # ── helpers ─────────────────────────────────────────────────────────────────────────

    def draft_or_404(org_id: str) -> Row:
        row = store.draft(org_id)
        if row is None:
            raise HTTPException(404, "this organisation has no draft; generate one or start "
                                     "a new version from the published one")
        return row

    def view(row: Row, who: Row | None = None) -> dict[str, Any]:
        onto = load_ontology_str(row["yaml"])
        secs = sections(onto)
        out: dict[str, Any] = {
            "ontology_id": row["ontology_id"],
            "org_id": row["org_id"],
            "state": row["state"],
            "version": row["version"],
            "revision": row["revision"],
            "source": row.get("source", ""),
            "provenance": row.get("provenance") or {},
            "history": row.get("history") or [],
            "departments": {
                d.code: {"name": d.name, "head": d.head, "roles": dict(d.roles),
                         "head_person": next((t["label"] or "unnamed" for t in
                                              store.department_tokens(row["org_id"], d.code)),
                                             None)}
                for d in onto.departments.values()
            },
            "sections": secs,
            "ontology_yaml": row["yaml"],
        }
        if who is not None:
            out["you"] = {
                "department": who["department"],
                "may_edit": "everything" if who["department"] == ORG_OWNER
                else secs.get(who["department"], {}),
            }
        return out

    def departments_of(org_id: str) -> set[str]:
        codes: set[str] = set()
        for row in (store.draft(org_id), store.published(org_id)):
            if row is not None:
                codes |= set(load_ontology_str(row["yaml"]).departments)
        return codes

    # ── endpoints ───────────────────────────────────────────────────────────────────────

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "store": type(store).__name__,
            "model": model,  # None: generating from a sentence is unavailable
        }

    @app.post("/v1/orgs", status_code=201)
    def create_org(body: CreateOrg) -> dict[str, Any]:
        org_id = body.org_id or uuid.uuid4().hex[:12]
        if not _ORG_ID.match(org_id):
            raise HTTPException(400, "org_id must be lower-case letters, digits and hyphens")
        try:
            store.create_org(org_id, body.name)
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from exc
        token = _new_token()
        store.add_token(_hash(token), org_id, ORG_OWNER, "administrator")
        return {
            "org_id": org_id,
            "name": body.name,
            "admin_token": token,
            "note": "shown once; only its hash is kept",
        }

    @app.get("/v1/orgs/{org_id}/me")
    def me(org_id: str, who: Caller) -> dict[str, Any]:
        return {"org_id": org_id, "department": who["department"], "label": who["label"]}

    @app.get("/v1/orgs/{org_id}")
    def overview(org_id: str, who: Caller) -> dict[str, Any]:
        """The entry point for a front end: the organisation, its roles and who heads each.

        Read from the published version, which is what agents act on; ``pending_changes`` says
        whether a confirmed edit is waiting to be published.
        """
        org = store.get_org(org_id)
        if org is None:
            raise HTTPException(404, f"no organisation {org_id}")
        row = store.published(org_id)
        draft = store.draft(org_id)
        source = row or draft
        roles: list[dict[str, Any]] = []
        if source is not None:
            onto = load_ontology_str(source["yaml"])
            for d in onto.departments.values():
                holders = store.department_tokens(org_id, d.code)
                for code, name in d.roles:
                    card = role_contract(onto, code)
                    roles.append({
                        "role": code,
                        "role_name": name,
                        "department": d.code,
                        "department_name": d.name,
                        "head_person": (holders[0]["label"] or "unnamed") if holders else None,
                        "description": card["description"],
                        "may_do": [
                            {"action": a["action"], "act_label": a["act_label"],
                             "guard": a["guard"], "effect": a["effect"],
                             "shared": a["shared"]}
                            for a in card["may_do"]
                        ],
                        "red_lines": [
                            {"name": n["name"], "action": n["action"], "when": n["when"],
                             "why": n["why"], "shared": n["shared"],
                             "handling": n["handling"], "delegable": n["delegable"]}
                            for n in card["red_lines"]
                        ],
                        "obligations": [
                            {"name": n["name"], "when": n["when"], "why": n["why"],
                             "shared": n["shared"]}
                            for n in card["obligations"]
                        ],
                    })
        return {
            "org_id": org_id,
            "name": org["name"],
            "version": row["version"] if row else None,
            "published_at": row["published_at"] if row else None,
            "pending_changes": bool(draft and (row is None or draft["revision"] > 1)),
            "roles": roles,
        }

    @app.post("/v1/orgs/{org_id}/departments/{section}/head", status_code=201)
    def claim_head(org_id: str, section: str, body: ClaimHead, who: Caller) -> dict[str, Any]:
        """Register a role's head from the front end — only while it has none.

        The administrator or the agent token (the front end's) may call it. Once a head is
        registered only that person edits the role, so a second registration is refused here;
        handing a role to someone else stays with the administrator (POST .../members with
        replace=true).
        """
        if who["department"] not in (ORG_OWNER, AGENT_READER):
            raise HTTPException(403, "only the administrator or the agent token may register "
                                     "a head")
        row = store.published(org_id) or store.draft(org_id)
        if row is None:
            raise HTTPException(404, "this organisation has no ontology yet")
        onto = load_ontology_str(row["yaml"])
        dept = section if section in onto.departments else next(
            (d.code for d in onto.departments.values()
             if section in {r for r, _ in d.roles}), None)
        if dept is None:
            raise HTTPException(404, f"no department or role {section}")
        holders = store.department_tokens(org_id, dept)
        if holders:
            raise HTTPException(409, f"{dept} already has a head "
                                     f"({holders[0]['label'] or 'unnamed'}); ask the "
                                     "administrator to hand it over")
        token = _new_token()
        store.add_token(_hash(token), org_id, dept, body.name)
        return {"org_id": org_id, "department": dept, "head_person": body.name, "token": token,
                "note": "shown once; only its hash is kept"}

    @app.post("/v1/orgs/{org_id}/members", status_code=201)
    def add_member(org_id: str, body: AddMember, who: Admin) -> dict[str, Any]:
        if body.department not in (ORG_OWNER, AGENT_READER) \
                and body.department not in departments_of(org_id):
            raise HTTPException(
                400, f"{body.department!r} is not a department of this organisation's ontology"
            )
        revoked = 0
        if body.department not in (ORG_OWNER, AGENT_READER):
            holders = store.department_tokens(org_id, body.department)
            if holders and not body.replace:
                raise HTTPException(
                    409,
                    f"{body.department} already has a head ({holders[0]['label'] or 'unnamed'});"
                    " only they may edit it. Pass replace=true to hand it to someone else",
                )
            if holders:
                revoked = store.revoke_department(org_id, body.department)
        token = _new_token()
        store.add_token(_hash(token), org_id, body.department, body.label)
        return {
            "org_id": org_id,
            "department": body.department,
            "label": body.label,
            "token": token,
            "revoked": revoked,
            "note": "shown once; only its hash is kept",
        }

    @app.post("/v1/orgs/{org_id}/ontology/generate", status_code=201)
    def generate(org_id: str, body: Generate, who: Admin) -> dict[str, Any]:
        provenance: dict[str, Any] = {}
        if body.departments is not None:
            raw: dict[str, Any] = {"departments": body.departments}
            provenance["departments_from"] = "caller"
        elif body.description:
            if complete is None:
                raise HTTPException(
                    503,
                    "no model is configured (LOKA_LLM_BASE_URL), so a sentence cannot be "
                    "turned into departments; pass `departments` explicitly instead",
                )
            try:
                raw = propose_spec(body.description, complete)
            except SpecError as exc:
                raise HTTPException(502, f"the model's answer was unusable: {exc}") from exc
            except Exception as exc:  # noqa: BLE001 - the model being down is reported, not hidden
                raise HTTPException(502, f"the model call failed: {exc}") from exc
            provenance.update(departments_from="model", model=model,
                              description=body.description, model_answer=raw)
        else:
            raise HTTPException(400, "give `description` or `departments`")

        try:
            spec = OrgSpec.from_dict(raw)
        except SpecError as exc:
            status = 502 if provenance.get("departments_from") == "model" else 400
            raise HTTPException(status, str(exc)) from exc

        onto = build_skeleton(spec)
        notes: list[str] = []
        if body.tables:
            empty = sorted(n for n, rows in body.tables.items() if not rows)
            if empty:
                raise HTTPException(400, f"tables with no rows: {empty}")
            notes += add_tables(onto, body.tables)
            provenance["tables"] = {n: len(r) for n, r in body.tables.items()}
        assumed = [
            d.code for d, rd in zip(spec.departments, raw["departments"], strict=True)
            if not any((r or {}).get("head") for r in rd.get("roles") or [])
        ]
        if assumed:
            notes.append(
                "no head was named for " + ", ".join(assumed)
                + "; the first role listed was taken as head — check it in review"
            )
        yaml_text = render(onto)

        if body.replace:
            store.delete_draft(org_id)
        row = {
            "ontology_id": uuid.uuid4().hex[:12],
            "org_id": org_id,
            "yaml": yaml_text,
            "source": "generate",
            "provenance": provenance,
            "history": [f"generated by {who['label'] or who['department']}"],
            "based_on": None,
        }
        try:
            store.insert_draft(row)
        except Conflict as exc:
            raise HTTPException(409, f"{exc}; pass replace=true to discard it") from exc
        out = view(draft_or_404(org_id), who)
        out["notes"] = notes
        return out

    @app.get("/v1/orgs/{org_id}/ontology/draft")
    def get_draft(org_id: str, who: Editor) -> dict[str, Any]:
        return view(draft_or_404(org_id), who)

    @app.put("/v1/orgs/{org_id}/ontology/draft")
    def edit_draft(org_id: str, body: EditDraft, who: Editor) -> dict[str, Any]:
        row = draft_or_404(org_id)
        # Staleness first. Compared against a draft someone else has since saved, an edit made
        # on the older copy reads as undoing their change — and would be refused as touching
        # their section, which is the wrong reason and sends the editor looking in the wrong
        # place. The store re-checks the revision atomically when it writes.
        if body.base_revision != row["revision"]:
            raise HTTPException(
                409,
                f"the draft is at revision {row['revision']}, not {body.base_revision}; "
                "someone saved since you loaded it — reload and reapply your change",
            )
        try:
            new = load_ontology_str(body.ontology_yaml)
        except (OntologyLoadError, ValueError, KeyError, TypeError) as exc:
            raise HTTPException(400, f"CΩ rejected the ontology: {exc}") from exc
        old = load_ontology_str(row["yaml"])
        refusals = check_edit(old, new, who["department"])
        if refusals:
            raise HTTPException(
                403,
                {
                    "error": f"{who['department']} may not make this edit",
                    "refusals": refusals,
                },
            )
        diff = changes(old, new)
        if not diff and body.ontology_yaml == row["yaml"]:
            return {**view(row, who), "changes": []}
        names = ", ".join(f"{c.change} {c.kind} {c.name}" for c in diff) or "text only"
        note = f"{who['label'] or who['department']} ({who['department']}): {names}"
        try:
            saved = store.update_draft(row["ontology_id"], body.ontology_yaml,
                                       body.base_revision, note)
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except Frozen as exc:
            raise HTTPException(409, str(exc)) from exc
        return {**view(saved, who), "changes": [c.as_dict() for c in diff]}

    @app.post("/v1/orgs/{org_id}/ontology/draft", status_code=201)
    def start_next_version(org_id: str, who: Admin) -> dict[str, Any]:
        _draft_from_published(org_id, who)
        return view(draft_or_404(org_id), who)

    def _draft_from_published(org_id: str, who: Row) -> None:
        current = store.published(org_id)
        if current is None:
            raise HTTPException(404, "nothing is published yet; generate a draft instead")
        row = {
            "ontology_id": uuid.uuid4().hex[:12],
            "org_id": org_id,
            "yaml": current["yaml"],
            "source": f"revision of {current['version']}",
            "provenance": {},
            "history": [f"started from {current['version']} by "
                        f"{who['label'] or who['department']}"],
            "based_on": current["ontology_id"],
        }
        try:
            store.insert_draft(row)
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/v1/orgs/{org_id}/ontology/sections/{section}/propose")
    def propose(org_id: str, section: str, body: ProposeSection,
                who: Editor) -> dict[str, Any]:
        """A department's permissions from a sentence or documents — proposed, not saved.

        ``section`` is a department code, or one of its roles. Only that department's head or
        the administrator may ask. When nothing is in draft, the next draft is started from
        the published version. Confirm by sending ``proposal_yaml`` back with PUT .../draft
        and ``base_revision``; then the administrator publishes.
        """
        if complete is None:
            raise HTTPException(503, "no model is configured, so permissions cannot be "
                                     "generated; edit the draft directly instead")
        if not body.description.strip() and not body.documents:
            raise HTTPException(400, "give a description, documents, or both")
        if store.draft(org_id) is None:
            _draft_from_published(org_id, who)
        row = draft_or_404(org_id)
        onto = load_ontology_str(row["yaml"])
        dept = section if section in onto.departments else next(
            (d.code for d in onto.departments.values()
             if section in {r for r, _ in d.roles}), None)
        if dept is None:
            raise HTTPException(404, f"no department or role {section}")
        if who["department"] not in (ORG_OWNER, dept):
            raise HTTPException(403, f"only the head of {dept} or the administrator may "
                                     "propose its permissions")
        try:
            proposal = propose_section(
                row["yaml"], dept, body.description,
                [d.model_dump() for d in body.documents], complete, mode=body.mode,
            )
        except SpecError as exc:
            raise HTTPException(502, f"the model's answer was unusable: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - the model being down is reported, not hidden
            raise HTTPException(502, f"the model call failed: {exc}") from exc
        return {
            "department": dept,
            "base_revision": row["revision"],
            "changes": proposal["changes"],
            "notes": proposal["notes"],
            "attempts": proposal["attempts"],
            "proposal_yaml": proposal["yaml"],
            "next": "review, then PUT .../ontology/draft with ontology_yaml=proposal_yaml "
                    "and base_revision; the administrator then publishes",
        }

    @app.post("/v1/orgs/{org_id}/ontology/publish")
    def publish(org_id: str, body: Publish, who: Admin) -> dict[str, Any]:
        version = body.version or f"v{len(store.versions(org_id)) + 1}"
        if not _VERSION.match(version):
            raise HTTPException(400, "version must be letters, digits, '.', '_' or '-'")
        row = draft_or_404(org_id)
        yaml_text, n = re.subn(r"(?m)^version:.*$", f"version: {version}", row["yaml"],
                               count=1)
        if n == 0:
            yaml_text = f"version: {version}\n" + yaml_text
        load_ontology_str(yaml_text)  # unchanged but for the version; checked all the same
        try:
            saved = store.publish(row["ontology_id"], version, yaml_text,
                                  f"published as {version} by "
                                  f"{who['label'] or who['department']}")
        except (Conflict, Frozen) as exc:
            raise HTTPException(409, str(exc)) from exc
        return view(saved, who)

    @app.get("/v1/orgs/{org_id}/ontology")
    def get_published(org_id: str, who: Caller,
                      version: str | None = None) -> dict[str, Any]:
        row = store.published(org_id, version)
        if row is None:
            raise HTTPException(404, "no published version" + (f" {version}" if version else ""))
        return view(row, who)

    @app.get("/v1/orgs/{org_id}/ontology/versions")
    def list_versions(org_id: str, who: Caller) -> dict[str, Any]:
        return {
            "org_id": org_id,
            "versions": [
                {"version": r["version"], "ontology_id": r["ontology_id"],
                 "published_at": r["published_at"], "based_on": r.get("based_on")}
                for r in store.versions(org_id)
            ],
        }

    @app.get("/v1/orgs/{org_id}/ontology/roles/{role}")
    def get_role_contract(org_id: str, role: str, who: Caller,
                          version: str | None = None) -> dict[str, Any]:
        """What ``role`` may do under a *published* version — the input an agent is built from.

        Only published versions: an agent acting on a draft would act on rules no one has
        approved, and the version it cites would not exist yet.
        """
        row = store.published(org_id, version)
        if row is None:
            raise HTTPException(404, "no published version to read a role from")
        try:
            out = role_contract(load_ontology_str(row["yaml"]), role)
        except KeyError as exc:
            raise HTTPException(404, f"no role {role} in version {row['version']}") from exc
        dept = out["department"]
        holders = store.department_tokens(org_id, dept) if dept else []
        out["head_person"] = (holders[0]["label"] or "unnamed") if holders else None
        out["published_at"] = row.get("published_at")
        # This version's history, narrowed to entries about this role's department: those its
        # head made, and the administrator's that name something in its section.
        mine = {dept} | {x["action"] for x in out["norms"]} \
            | {x["action"] for x in out["may_do"]} | {o["name"] for o in out["objects"]
                                                             if o["owner"] == dept}
        out["changes"] = [h for h in row.get("history") or []
                          if dept and (f"({dept})" in h or any(n in h for n in mine))]
        return out

    @app.post("/v1/orgs/{org_id}/ontology/check")
    def check(org_id: str, body: CheckAction, who: Caller) -> dict[str, Any]:
        """Before an agent acts: may ``role`` take ``action`` with ``values``, under a published
        version. ``verdict`` is allowed / refused / incomplete; refused carries every reason and
        the alternatives that do pass, incomplete names the values it still needs."""
        row = store.published(org_id, body.version)
        if row is None:
            raise HTTPException(404, "no published version to check against")
        try:
            return check_action(load_ontology_str(row["yaml"]), body.role, body.action,
                                body.values)
        except KeyError as exc:
            raise HTTPException(404, f"no {exc.args[0]} in version {row['version']}") from exc

    return app


app = create_app()
