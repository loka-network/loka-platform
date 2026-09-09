"""Loka Platform HTTP API (FastAPI).

Minimal service surface over the foundation:
  - GET  /health   → liveness + ontology version
  - POST /compile  → a typed query q* → the compiled Scenario World Model W(q, t) as JSON

The natural-language front end (NL → q*) is in loka_grounding; /compile takes a typed query.
"""

from __future__ import annotations

import re
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from loka_compiler import CompileError, compile_wqt
from loka_schemas import TypedQuery
from pydantic import BaseModel

from .world import (
    World,
    build_roles_world,
    build_scientist_world,
    build_supply_world,
    build_world_from_env,
)

#: Which refusal a grounding failure is. The names are the binder's exception classes, so a
#: new failure mode surfaces as an unmapped name rather than being quietly folded into an
#: existing code.
_REFUSAL_CODES = {
    "UnknownTarget": "unknown_entity",
    "UnknownAttribute": "not_in_ontology",
    "EmptyProposal": "unformalizable",
    "UnknownTaskType": "unformalizable",
}


class CompileRequest(BaseModel):
    """A typed query q* posted to /compile."""

    query_id: str
    task_type: str
    targets: list[str]
    signature: str | None = None
    #: Which registered world to compile against. Omitted, the default world.
    kb_id: str | None = None


#: One line per paradigm, recorded on the draft so two extractions of one document can be told
#: apart by what was done rather than only by what came out.
_EXTRACTION_METHODS = {
    "single_shot": "text -> LLM -> ontology, one reply carrying the whole ontology",
    "staged": "text -> LLM -> ontology, four staged extractions, each citing the source",
    "relation_first": "text -> LLM -> ontology, relation vocabulary fixed before extraction",
    "head_tail": "text -> LLM -> ontology, instance triples per fragment lifted to type level",
    "cluster_first": (
        "text -> ontology, concepts clustered from the document's own noun phrases and only "
        "named by the model"
    ),
}


def _mixed_cluster_items(provenance: dict[str, Any]) -> list[dict[str, Any]]:
    """Review items for concepts named from phrases that do not obviously belong to them.

    Concept discovery names a cluster of phrases; a cluster can hold more than one kind of
    thing, and on this document one held 'shopper' alongside 'marketplace'. Whatever the naming
    step decides, the reviewer is shown a name and never sees what went into it — so a phrase
    absorbed into the wrong concept leaves no trace anywhere: not in the checklist, not in the
    grounding list, nowhere. The only way to find it is to reread the source.

    Flagged is the phrase that shares no word with the name it was filed under. 'independent
    seller' under Seller is the expected case and says nothing; 'shopper' under Marketplace is
    the question worth putting in front of someone.
    """
    concepts = (provenance.get("discovery") or {}).get("concepts") or []
    items: list[dict[str, Any]] = []
    for concept in concepts:
        name = str(concept.get("name") or "")
        if not name:
            continue
        own = set(re.findall(r"[a-z]+", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).lower()))
        unrelated = [
            term
            for term in concept.get("terms") or []
            if not own & set(re.findall(r"[a-z]+", str(term).lower()))
        ]
        if unrelated:
            items.append({
                "kind": "mixed_cluster",
                "target": name,
                "detail": (
                    f"{name} was named from phrases that include "
                    f"{', '.join(repr(t) for t in unrelated[:8])}"
                    f"{' and others' if len(unrelated) > 8 else ''}, which share no word with "
                    "it. Confirm these are the same kind of thing and not several filed under "
                    "one name — a concept absorbed here is not recorded anywhere else."
                ),
            })
    return items


class BuildKBRequest(BaseModel):
    """Domain texts posted to /build-kb (Workflow A: texts -> ontology + DATA/METHODS)."""

    texts: list[str]
    #: Override the extraction instruction. The default covers entities, their attributes,
    #: relations, verbs and the DATA/METHODS needs — not cardinality, guards or norms, which a
    #: reviewer supplies. A domain that needs a different emphasis passes its own rather than
    #: having one opinion compiled into the platform; whichever ran is recorded on the draft.
    #: Applies to the single-shot method only; the staged method has one instruction per stage.
    system_prompt: str | None = None
    #: Which extraction paradigm to run. They differ only in how relations are obtained, and
    #: all but the first cite the source text for every proposal.
    #:
    #:   single_shot     the whole ontology in one reply. Simple, and the reply is what runs out
    #:                   of budget on a domain of any size.
    #:   staged          the same questions, split into four calls so no single answer is long.
    #:   relation_first  decide the relation vocabulary in its own pass, then extract within it.
    #:   head_tail       map mentions to types, extract between mentions per fragment, lift to
    #:                   type level. A type relation exists because instances were found.
    #:   cluster_first   the concepts come from the document, not the model: its noun phrases are
    #:                   clustered and the model only names each group. Needs the [discovery]
    #:                   extra, and is offered only where that is installed.
    #:
    #: All are kept because comparing them on one document is how the difference gets shown
    #: rather than asserted, and the comparison is what chose the default.
    #:
    #: Default: cluster_first where the discovery extra is installed, else staged. Measured over
    #: three runs each on one document, it was the only route whose concept set was reproducible
    #: — 34, 34, 34, where staged returned 40, 41 and 204 — because its concepts come from
    #: clustering the document's own noun phrases rather than from the model. Reproducibility is
    #: the property being sold: an ontology someone reviewed and published should rebuild to the
    #: same ontology. It costs about fifty seconds against eight, and it proposes perhaps ten
    #: concepts that are the document's rhetoric rather than its domain — which a reviewer
    #: removes in minutes, where 204 concepts and 438 review items are not reviewed at all.
    method: str | None = None
    #: Submit the work and collect it later. An extraction takes minutes — that is the model's
    #: speed — and holding an HTTP connection open for it means clients time out, proxies close
    #: the socket, and an interrupted caller loses work that was nearly finished. With this set,
    #: a job id comes back at once and ``GET /jobs/{id}`` has the result when it is ready.
    background: bool = False


class ActRequest(BaseModel):
    """May this role perform this act, in this state?"""

    role: str
    verb: str
    object: str | None = None
    #: The attribute values the preconditions and norms are read against. Passed in rather than
    #: looked up: the caller is running the pipeline and holds the numbers, and a value this
    #: service inferred would be one the caller could not account for.
    state: dict[str, Any] = {}
    kb_id: str = "roles"


class OutputRequest(BaseModel):
    """What a role hands on, checked against the fields its contract names."""

    role: str
    payload: dict[str, Any] = {}
    citations: list[str] = []
    kb_id: str = "roles"


class FalsifyRequest(BaseModel):
    condition: str
    measurements: dict[str, Any] = {}


class ScientistCheckRequest(BaseModel):
    """One output of the evaluation contract, checked for whether it may enter a report.

    Everything the check reads arrives here. Nothing is looked up, and nothing persists — which
    is what lets the same code run inside the client's own environment, where neither the frozen
    protocol nor the molecules ever leave.
    """

    #: target_scientist | chemist | ai_expert. Exactly one: an output that cannot be attributed
    #: to a single role makes every "you may not" boundary unenforceable.
    role: str
    #: measurement | judgment. The two classes may not be merged or support each other.
    output_class: str = "measurement"
    #: The protocol string as it was handed to us, so the echo can be compared against it rather
    #: than trusted. Validation belongs to the client; comparison is all that happens here.
    calibration_version_given: str | None = None
    #: The output-level fields — role, denominator_basis, calibration_version, tier, and for a
    #: judgment, mode / falsified_if / basis.
    output: dict[str, Any] = {}
    #: The numeric records, each of which must carry all eight mandatory fields.
    measurements: list[dict[str, Any]] = []
    #: Figures read out of the supplied material. Kept in their own field precisely so nothing
    #: downstream can place one in a comparison table by accident.
    quoted_numbers: list[dict[str, Any]] = []
    #: The target's identity, to be echoed back field for field.
    target_ref: dict[str, Any] | None = None
    #: Material identifiers each claim hangs back on.
    citations: list[str] = []


class ScreenRequest(BaseModel):
    """A batch of molecules, and the gates to narrow it by.

    Both come from the caller, and the gates come with their thresholds. Nothing here is a
    default: a gate with no cut, or with a cut that does not say the frozen protocol is its
    source, is refused rather than run.
    """

    #: Per-molecule rows. Whatever metrics a gate reads must appear on the molecule; one that
    #: does not carry a gate's metric comes back undecided rather than kept.
    molecules: list[dict[str, Any]] = []
    #: {gate_id, metric, op, threshold, threshold_source, from_frozen_protocol}
    gates: list[dict[str, Any]] = []
    calibration_version_given: str | None = None
    calibration_version_echoed: str | None = None


class MaterialRequest(BaseModel):
    citations: list[str] = []


class ScientistFalsifyRequest(BaseModel):
    """A subject-qualified falsification condition, and the values to evaluate it against."""

    falsifier: dict[str, Any]
    #: Keyed by subject, each holding that subject's metrics — because the condition compares
    #: subjects, which is the whole reason the subject-less form was insufficient.
    observations: dict[str, Any] = {}


class TargetRequest(BaseModel):
    baseline: float


class ReachRequest(BaseModel):
    """Walk from the rows a filter selects to another entity type, along the declared route."""

    from_type: str
    to_type: str
    #: Equality filters on the starting type, checked against what the ontology declares for it.
    where: dict[str, Any] = {}
    limit: int = 20


class IngestRequest(BaseModel):
    """Data rows and causal claims to fill a built KB's DATA/METHODS needs."""

    data: list[dict[str, Any]] = []
    causal: list[dict[str, Any]] = []


class ProjectRequest(BaseModel):
    """A projection query (Workflow B, orders -> KB.METHODS): move a policy dial, project outcome.

    The health scenario: for ``country`` (ISO3), if health spending per capita -> ``new_spending``,
    project under-5 mortality. ``mode`` = controlled | naive | both.
    """

    country: str
    new_spending: float
    mode: str = "both"


class AskRequest(BaseModel):
    """A natural-language projection question (Workflow B, full NL): the LLM extracts the params."""

    question: str
    mode: str = "both"


# health scenario config (which panel columns are outcome / dial / controls)
_H_OUTCOME = "under5_mortality"
_H_DIAL = "health_exp_per_capita"
_H_CONTROLS = [
    "gdp_per_capita", "immunization_dpt", "sanitation_access",
    "water_access", "fertility_rate", "urban_pct",
]
_H_LOG = ["health_exp_per_capita", "gdp_per_capita"]


def _load_health_panel() -> list[dict[str, Any]] | None:
    """Load the real World Bank health panel (env override, else repo/cwd examples/)."""
    import csv
    import os

    here = os.path.dirname(__file__)
    candidates = [
        os.getenv("LOKA_HEALTH_PANEL"),
        os.path.join(here, "..", "..", "..", "examples", "health_panel.csv"),
        os.path.join(os.getcwd(), "examples", "health_panel.csv"),
    ]
    for p in candidates:
        if p and os.path.exists(p):
            with open(p) as f:
                return list(csv.DictReader(f))
    return None


def _project_health(
    panel: list[dict[str, Any]], iso: str, new_spending: float, mode: str, spec: dict[str, Any]
) -> dict[str, Any]:
    """Run the controlled-projection method for one country, using the ontology-sourced spec."""
    from .projection import controlled_projection

    outcome, dial, controls, log = spec["outcome"], spec["dial"], spec["controls"], spec["log_cols"]
    rows = [r for r in panel if r["iso3"] == iso]
    target = max(rows, key=lambda r: int(r["year"]))
    out: dict[str, Any] = {
        "country": target["country"],
        "iso3": iso,
        "year": target["year"],
        "current_spending": float(target[dial]),
        "current_under5_mortality": float(target[outcome]),
        "new_spending": new_spending,
        "panel_rows": len(panel),
        "ontology_validated": spec.get("ontology_validated", False),
    }
    if mode in ("both", "controlled"):
        out["controlled"] = controlled_projection(
            panel, outcome=outcome, dial=dial, controls=controls,
            target=target, new_dial=new_spending, log_cols=log,
            clamp_min=0.0,  # under-5 mortality cannot be negative
        )
    if mode in ("both", "naive"):
        out["naive"] = controlled_projection(
            panel, outcome=outcome, dial=dial, controls=[],
            target=target, new_dial=new_spending, log_cols=[dial],
            clamp_min=0.0,
        )
    return out


class AnswerRequest(BaseModel):
    """A natural-language question posted to /answer (the full chain)."""

    query_id: str
    question: str
    kb_id: str | None = None  # answer against a KB built via /build-kb; else the default world


class OntologyEditRequest(BaseModel):
    """A reviewer's edited ontology, submitted for CΩ validation."""

    ontology_yaml: str


class OntologyPublishRequest(BaseModel):
    """Human approval: freeze the reviewed ontology under a version decisions will cite."""

    version: str


class BuildFromDataRequest(BaseModel):
    """Tables posted to /build-kb-from-data: ``{"tables": {"Order": [...], "Seller": [...]}}``.

    One table is passed the same way as twenty. What connects tables — relations, the field each
    is traversed by, cardinality, the subtype order — exists only *between* them, so they are
    read together; a single-table call is simply the case where that part comes back empty.
    """

    tables: dict[str, list[dict[str, Any]]]
    backing: dict[str, str] | None = None  # entity type -> source table name


class ImpactRequest(BaseModel):
    """Tighten an action's guard and ask what loses eligibility, and what that reaches."""

    action: str
    new_threshold: float
    propagate_to: list[str] | None = None


class OntologyCompileRequest(BaseModel):
    """An externally-built ontology posted to /compile-ontology (→ W(q,t))."""

    ontology_id: str
    ontology_name: str = "ontology"
    entities: list[dict[str, Any]]
    relations: list[dict[str, Any]]


def create_app(world: World | None = None) -> FastAPI:
    from .speechact import KB

    app = FastAPI(title="Loka Platform API", version="0.0.1")
    app.state.world = world or build_world_from_env()
    app.state.kb_worlds = {}  # kb_id -> World, populated by /build-kb
    # The supply ontology, registered so a question can be asked of it in natural language.
    # The query path never was domain-specific — it reads the entity types off whatever engine
    # the world carries — but this ontology lived only behind its own endpoints, so nothing
    # could reach it that way. Registering it is the whole of the change; `kb_id: "supply"`
    # now goes through the same chain as any built knowledge base.
    for name, build in (
        ("supply", build_supply_world),
        ("roles", build_roles_world),
        ("scientist", build_scientist_world),
    ):
        try:
            app.state.kb_worlds[name] = build()
        except Exception as exc:  # noqa: BLE001 - a missing dataset must not stop the service
            print(f"[world] {name} world not registered: {exc}")
    app.state.kb = KB()  # KB.DATA / KB.METHODS; grows as queries are answered

    from .ontology_store import OntologyRecord, OntologyStore

    app.state.ontologies = OntologyStore()  # draft -> validated -> published lifecycle

    from .jobs import JobStore

    app.state.jobs = JobStore()  # submitted-now, collected-later work

    def _store() -> OntologyStore:
        """Typed access to the lifecycle store (app.state is untyped)."""
        store: OntologyStore = app.state.ontologies
        return store

    def _record_or_404(ontology_id: str) -> OntologyRecord:
        rec = _store().get(ontology_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"unknown ontology: {ontology_id}")
        return rec

    # Load the health ontology Ω and validate the projection method against it, so the method's
    # attributes are the ontology's attributes (the ontology is load-bearing, not decorative).
    from .scenario import load_health_ontology, method_spec

    # A method whose fields Ω does not declare must not run: that is what makes the ontology
    # load-bearing rather than descriptive, so the failure is raised, not absorbed. Only the
    # absence of an ontology altogether is tolerated — the method then reports itself as
    # unvalidated (ontology_validated: false) instead of pretending Ω authorised it.
    app.state.health_engine = load_health_ontology()
    app.state.health_method = method_spec(app.state.health_engine)

    # Governance context for the policy stage, sourced from Ω (version + action guard),
    # so the decision memo's enforced constraint is the ontology's, not a hardcoded string.
    _eng = app.state.health_engine
    app.state.health_governance = {
        "ontology_version": _eng.version if _eng else "unversioned",
        "guard": next((a.guard for a in _eng.action_types() if a.guard), "") if _eng else "",
    }

    @app.get("/health")
    def health() -> dict[str, str]:
        w: World = app.state.world
        return {
            "status": "ok",
            "ontology_version": w.engine.version,
            "backend": w.backend,
        }

    @app.post("/compile")
    def compile_endpoint(req: CompileRequest) -> dict[str, object]:
        # The model-free entry has to reach the same ontologies the other entries do. Bound to
        # the default world it could only compile against that one, so the path this document
        # describes as bypassing the model could not be used for the domain the document uses.
        w: World = app.state.world
        if req.kb_id is not None:
            w = app.state.kb_worlds.get(req.kb_id)
            if w is None:
                raise HTTPException(status_code=404, detail=f"unknown kb_id: {req.kb_id}")
        query = TypedQuery(
            query_id=req.query_id,
            task_type=req.task_type,
            targets=tuple(req.targets),
            signature=req.signature,
        )
        try:
            wqt = compile_wqt(
                w.engine, w.state, w.mission, query, scenario_id=req.query_id, causal=w.causal
            )
        except CompileError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        encoded: dict[str, Any] = jsonable_encoder(wqt)
        return encoded

    @app.post("/build-kb")
    def build_kb_endpoint(req: BuildKBRequest) -> dict[str, Any]:
        """Workflow A: domain texts -> validated ontology + DATA/METHODS needs (a KBSpec).

        Set ``background`` to submit the work and collect it from ``GET /jobs/{id}``. An
        extraction takes minutes, which is the model's speed and not something this endpoint can
        shorten; what it can do is not require a caller to hold a connection open throughout.

        Follows texts->LLM->ontology when LOKA_LLM_BUILD is set and a model is
        configured (Claude or a self-hosted vLLM, via the model gateway); otherwise the
        deterministic rule-based builder. The response's ``builder`` field says which ran.

        What produced the draft is recorded on it: the model, the prompt verbatim, and a digest
        of the input. The prompt decides which parts of Ω can be extracted at all, so a draft
        without it cannot be reproduced or argued with — two runs over one document that differ
        because the prompt or the model differed would both be filed as "built by an LLM".
        """
        import hashlib
        import os
        import uuid

        if req.background:
            # The same call, minus the flag, run on a thread. Written this way rather than as a
            # separate code path so the background result cannot drift from the inline one.
            inline = req.model_copy(update={"background": False})
            job = app.state.jobs.submit(
                "build-kb",
                lambda: build_kb_endpoint(inline),
                label=f"{req.method or 'default'}, {sum(len(t) for t in req.texts)} chars",
            )
            return job.as_dict()

        from loka_ontology import OntologyLoadError, build

        from .world import world_from_kbspec

        if not req.texts:
            raise HTTPException(status_code=400, detail="no texts provided")

        spec = None
        builder_mode = "keyword"
        provenance: dict[str, Any] = {}

        from loka_ontology import PARADIGMS

        # Resolved once, here, so the recorded provenance names the paradigm that ran rather
        # than "whatever the default was on that deployment".
        method = req.method or ("cluster_first" if "cluster_first" in PARADIGMS else "staged")

        # Checked before anything else, not inside the model branch: with no model configured a
        # misspelt method used to be accepted silently and answered by the rule-based builder,
        # so a caller comparing paradigms could collect a row for one that never ran.
        if method != "single_shot" and method not in PARADIGMS:
            known = ", ".join(["single_shot", *sorted(PARADIGMS)])
            raise HTTPException(
                status_code=400,
                detail=f"unknown method {req.method!r}; expected one of {known}",
            )

        llm_requested = os.getenv("LOKA_LLM_BUILD", "").lower() in ("1", "true", "yes")
        if llm_requested:
            # texts -> LLM -> ontology.
            try:
                from loka_ontology import LLMBuilder
                from loka_serving import llm_for, model_for

                client, model = llm_for("ontology_build"), model_for("ontology_build")
                llm_builder: Any
                if method in PARADIGMS:
                    llm_builder = PARADIGMS[method](client=client, model=model)
                else:
                    llm_builder = LLMBuilder(
                        client=client, model=model, system_prompt=req.system_prompt
                    )
                spec = build(req.texts, llm_builder)
                builder_mode = "llm"
                # Read back from the builder rather than restated here: a second copy of a
                # prompt is a copy that eventually stops matching the one that ran.
                provenance = {
                    "method": _EXTRACTION_METHODS.get(method, method),
                    "extraction": method,
                    "extraction_chosen_by": "caller" if req.method else "default",
                    "model": llm_builder.model,
                    "prompt": llm_builder.system_prompt,
                    "prompt_source": "caller" if req.system_prompt else "default",
                }
                notes = getattr(llm_builder, "notes", None)
                if notes:
                    # What this paradigm found that the others cannot report: the fixed
                    # vocabulary and what it could not express, or the instance support behind
                    # each lifted relation.
                    provenance["paradigm_notes"] = dict(notes)
                grounding = getattr(llm_builder, "grounding", None)
                if grounding is not None:
                    # Which proposals were found in the document. Reported with the draft, not
                    # only kept: an ungrounded concept is a review decision, and a reviewer who
                    # has to go looking for the list will not.
                    provenance["grounding"] = grounding.as_dict()
                    provenance["stage_calls"] = list(llm_builder.stage_calls)
            except Exception as exc:  # noqa: BLE001 - reported, never swallowed
                # Falling back here used to look like graceful degradation. It is not: the
                # rule-based builder splits prose on capitalised words, so a real domain
                # document yields "What", "Two", "First", "UnderBrazilian" as entity types. That
                # went into the lifecycle as an ordinary draft, and a reader who did not check
                # `builder` would judge the extraction on twenty-four pieces of punctuation.
                #
                # A caller who set LOKA_LLM_BUILD asked for a model. Answering with something
                # else is answering a different question, so this reports the failure and its
                # cause instead. Unset the variable to ask for the rule-based builder on purpose.
                raise HTTPException(
                    status_code=502,
                    detail={
                        "error": "the model-based build failed and no ontology was produced",
                        "cause": f"{type(exc).__name__}: {exc}",
                        "note": (
                            "LOKA_LLM_BUILD is set, so a model was requested. The rule-based "
                            "builder is not a substitute: it segments prose and would return "
                            "plausible-looking nonsense. Unset LOKA_LLM_BUILD to request it."
                        ),
                    },
                ) from exc

        if spec is None:
            try:
                spec = build(req.texts, None)
            except OntologyLoadError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            provenance = {
                # Named for what it is. It segments prose on capitalisation and produces
                # concept-shaped strings, which is enough to exercise the pipeline offline and
                # is not extraction; the name should not let a reader think otherwise.
                "method": "rule-based segmentation of the text (no model, not extraction)",
                "model": None,
                "prompt": None,
            }

        # The input is digested rather than stored: a domain document can be long and can be
        # confidential, and what a reader needs is to confirm they are looking at the same one.
        digest = hashlib.sha256("\n".join(req.texts).encode()).hexdigest()[:16]
        provenance["input_digest"] = digest
        provenance["input_texts"] = len(req.texts)
        provenance["input_chars"] = sum(len(t) for t in req.texts)

        kb_id = uuid.uuid4().hex[:12]
        app.state.kb_worlds[kb_id] = world_from_kbspec(spec)

        # The built ontology is a *proposal*: it enters the lifecycle as a draft and cannot
        # authorize an answer until a reviewer has edited it through CΩ and published it.
        rec = _store().create_draft(
            spec.ontology_yaml, source=f"builder:{builder_mode}", provenance=provenance
        )
        # A concept the document does not support is a review decision, and a reviewer who has
        # to go looking for it in a provenance field will not. It goes on the list they read.
        for name in provenance.get("grounding", {}).get("ungrounded", []):
            rec.review.insert(0, {
                "kind": "not_in_source",
                "target": name,
                "detail": (
                    f"{name} was proposed but the evidence cited for it was not found in the "
                    "document. It may be a correct generalisation the text words differently, "
                    "or it may be a concept the model supplied from elsewhere — confirm which."
                ),
            })
        for item in _mixed_cluster_items(provenance):
            rec.review.insert(0, item)
        # Terms the extraction proposed that did not qualify as entity types. On the list a
        # reviewer reads, not only in the response body: a term recorded somewhere they do not
        # look is a term that was dropped, whatever the record says.
        candidates = (spec.types or {}).get("candidate_terms") or {}
        if candidates:
            rec.review.append({
                "kind": "candidate_terms",
                "target": f"{len(candidates)} of them",
                "count": len(candidates),
                "targets": sorted(candidates),
                "detail": (
                    f"{len(candidates)} terms were extracted and are not entity types: each has "
                    "no attributes, is the subject of no verb, or both. They are kept so one "
                    "can be promoted — extraction proposes terms, and which of them a domain "
                    "has many of is not something reading prose settles."
                ),
            })
        app.state.kb_worlds[kb_id].ontology_id = rec.ontology_id

        out: dict[str, Any] = jsonable_encoder(spec)
        out["kb_id"] = kb_id  # pass to /answer to query against this built KB
        out["builder"] = builder_mode  # 'llm' or 'keyword' (rule-based)
        out["ontology_id"] = rec.ontology_id
        out["state"] = rec.state  # 'draft' — not yet able to authorize answers
        out["source"] = rec.source
        # The prompt and model that produced this, returned with it rather than only stored:
        # a caller comparing two extractions needs the difference in front of them.
        out["provenance"] = dict(rec.provenance)
        out["review"] = rec.review  # what a human must decide before this can be published
        return out

    @app.get("/jobs")
    def list_jobs() -> dict[str, Any]:
        """Every submitted job, newest first, without results."""
        return {"jobs": app.state.jobs.list()}

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        """One job. ``finished`` says whether to poll again; ``result`` is the response the
        synchronous call would have returned, and a failure carries the same detail it would."""
        job = app.state.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"unknown job: {job_id}")
        return job.as_dict()

    @app.post("/build-kb-from-data")
    def build_kb_from_data(req: BuildFromDataRequest) -> dict[str, Any]:
        """Workflow B: existing tables -> a draft ontology, with the evidence for every claim.

        Not every customer has a document describing their domain; most have tables. This reads
        sample rows and proposes an entity type per table with one typed property per column.

        One table is passed the same way as twenty, because one table is not a different problem
        — it is the case where the interesting part is empty. What connects tables (relations,
        the field each is walked by, cardinalities, the subtype order) is the part of Ω that
        makes it more than a schema, and it exists only across tables; asking for it separately
        would be two endpoints for one question.

        Those connections are decidable rather than judged: a relation is proposed because one
        column's values are contained in another table's primary key, which can be counted. The
        response carries the counts. What it cannot reach at all — verbs, constraints, actions,
        guards, norms — is listed too, because those are decisions rather than observations. A
        draft, like every other route in, with no authority over an answer until someone
        publishes it.
        """
        from loka_ontology.infer import to_yaml
        from loka_ontology.infer_tables import infer_ontology_from_tables

        if not req.tables:
            raise HTTPException(status_code=400, detail="no tables provided")
        empty = sorted(name for name, rows in req.tables.items() if not rows)
        if empty:
            raise HTTPException(status_code=400, detail=f"tables with no rows: {empty}")
        try:
            onto, report = infer_ontology_from_tables(req.tables, backing=req.backing)
        except Exception as exc:  # noqa: BLE001 - a malformed sample is a client error
            raise HTTPException(status_code=400, detail=f"could not infer: {exc}") from exc

        rec = _store().create_draft(
            to_yaml(onto), source=f"data:{','.join(sorted(req.tables))}"
        )
        out = rec.as_dict()
        out["tables_read"] = {name: len(rows) for name, rows in req.tables.items()}
        out["inference"] = report.as_dict()
        return out

    @app.get("/ontology")
    def list_ontologies() -> dict[str, Any]:
        """Every ontology in the lifecycle, with its state and (once published) its version."""
        return {"ontologies": _store().list()}

    @app.get("/ontology/{ontology_id}")
    def get_ontology(ontology_id: str) -> dict[str, Any]:
        """The ontology YAML plus the review checklist — what a human must decide about it."""
        return _record_or_404(ontology_id).as_dict()

    @app.put("/ontology/{ontology_id}")
    def edit_ontology(ontology_id: str, req: OntologyEditRequest) -> dict[str, Any]:
        """Submit a reviewer's edit. Runs CΩ; on success the ontology becomes ``validated``.

        A CΩ failure returns 400 naming the rule that rejected it, so the reviewer sees what to
        fix rather than a generic error.
        """
        from .ontology_store import OntologyStateError

        _record_or_404(ontology_id)
        try:
            rec = _store().update(ontology_id, req.ontology_yaml)
        except OntologyStateError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - CΩ rejection is a client error, not a crash
            raise HTTPException(status_code=400, detail=f"CΩ rejected the ontology: {exc}") from exc
        return rec.as_dict()

    @app.post("/ontology/{ontology_id}/publish")
    def publish_ontology(ontology_id: str, req: OntologyPublishRequest) -> dict[str, Any]:
        """Human approval. Freezes the ontology under a version that decisions may cite."""
        from .ontology_store import OntologyStateError

        _record_or_404(ontology_id)
        try:
            rec = _store().publish(ontology_id, req.version)
        except OntologyStateError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        # A world built at /build-kb holds the engine compiled from the *draft*. Leaving it there
        # would make review theatre: the gate would check the record's state while every query
        # still ran against the text the reviewer corrected. Rebind the published ontology, and
        # keep the state and evidence already ingested against it.
        from loka_ontology import OntologyEngine, load_ontology_str

        engine = OntologyEngine(load_ontology_str(rec.yaml))
        rebound = 0
        for world in app.state.kb_worlds.values():
            if getattr(world, "ontology_id", None) == ontology_id:
                world.engine = engine
                rebound += 1
        out = rec.as_dict()
        out["worlds_rebound"] = rebound
        return out

    def _panel_or_500() -> list[dict[str, Any]]:
        panel: list[dict[str, Any]] | None = app.state.__dict__.setdefault(
            "_health_panel", _load_health_panel()
        )
        if not panel:
            raise HTTPException(
                status_code=500, detail="health panel not found (set LOKA_HEALTH_PANEL)"
            )
        return panel

    @app.get("/scenario")
    def scenario_endpoint() -> dict[str, Any]:
        """Show the ontology Ω the scenario is bound to, and the ontology-validated method spec."""
        eng = app.state.health_engine
        attrs = (
            {n: str(p.base_type) for n, p in eng.properties_of("Country").items()} if eng else {}
        )
        return {
            "entity": "Country",
            "attributes": attrs,
            "method": app.state.health_method,  # includes ontology_validated: true/false
        }

    # ---- supply scenario: the relational half of Ω (R, ⪯, C) ----

    from .supply import load_supply_dataset, load_supply_ontology

    app.state.supply_engine = load_supply_ontology()
    app.state.supply_data = load_supply_dataset(app.state.supply_engine)

    def _relation_summaries(eng: Any) -> list[dict[str, Any]]:
        return [
            {
                "name": r.name, "from": r.from_type, "to": r.to_type,
                "via": r.via, "cardinality": r.cardinality,
            }
            for r in eng.relations()
        ]

    def _supply_or_503() -> Any:
        eng = app.state.supply_engine
        if eng is None:
            raise HTTPException(
                status_code=503, detail="supply ontology not found (set LOKA_SUPPLY_ONTOLOGY)"
            )
        return eng

    @app.get("/supply/scenario")
    def supply_scenario() -> dict[str, Any]:
        """The relational ontology: entities, the relations linking them, and the guarded actions.

        Where the health scenario has one entity and no relations, this one is where R, ⪯ and C
        carry weight — so it is the ontology to look at to see what Ω does beyond type-checking
        a single row.
        """
        from .supply import data_source

        eng = _supply_or_503()
        data = app.state.supply_data
        return {
            "ontology_version": eng.version,
            # Which rows these counts came from. A working answer over the wrong data looks
            # exactly like a working answer, so the source is reported rather than inferred
            # from the row counts by whoever happens to remember what the right ones are.
            "data_source": data_source(),
            "entities": {
                name: {
                    "properties": sorted(eng.properties_of(name)),
                    "subtype_of": (eng.supertypes(name) or [None])[0],
                    "rows": len(data.get(name, [])),
                }
                for name in eng.entity_types()
            },
            "relations": _relation_summaries(eng),
            # A = Au ⊎ Ac, and each action says which half it is in. Describing Ω is not the
            # same as proposing: an uncontrollable action belongs in the description of the
            # world, and is filtered out where actions are proposed.
            "actions": [
                {
                    "name": a.name,
                    "verb": a.verb,
                    "target": a.target,
                    "guard": a.guard,
                    "controllable": a.controllable,
                    "norms": [
                        {"name": n.name, "status": str(n.status), "when": n.when}
                        for n in eng.norms_for(a.name)
                    ],
                }
                for a in eng.action_types()
            ],
        }

    @app.get("/supply/route")
    def supply_route(from_type: str, to_type: str) -> dict[str, Any]:
        """The route Ω declares between two entity types — no join is written anywhere.

        Reports three distinct outcomes: a route, a route that reaches the target only by
        narrowing to a subtype (a runtime check the type system cannot make), or no route at all.
        """
        eng = _supply_or_503()
        for name in (from_type, to_type):
            if not eng.has_entity(name):
                raise HTTPException(
                    status_code=404,
                    detail=f"'{name}' is not an entity in ontology {eng.version}",
                )
        path = eng.path_between(from_type, to_type)
        narrowing = path is None and eng.needs_narrowing(from_type, to_type)
        if narrowing:
            path = eng.path_between(from_type, to_type, allow_narrowing=True)
        if path is None:
            return {
                "from": from_type, "to": to_type, "route": None,
                "reason": f"ontology {eng.version} declares no route between these types",
            }
        return {
            "from": from_type,
            "to": to_type,
            "hops": len(path),
            "route": [f"{r.name}{'>' if fwd else '<'}(via {r.via})" for r, fwd in path],
            "requires_narrowing": narrowing,
            "traversable": all(r.via for r, _ in path),
        }

    # ── the three-role contract ──────────────────────────────────────────────────────────
    def _roles_world() -> World:
        w = app.state.kb_worlds.get("roles")
        if w is None:
            raise HTTPException(
                status_code=503,
                detail="the roles ontology is not registered on this deployment",
            )
        return w

    @app.post("/act")
    def act_endpoint(req: ActRequest) -> dict[str, Any]:
        """Whether this role may perform this act, and if not, which of two reasons.

        The two are not the same and a caller acts on the difference. **Out of role** means the
        ontology has no signature in which this role fills the subject: the act is not something
        it can do badly, it is something it cannot say. **Forbidden** means the signature exists
        and a norm speaks against it in this state — a rule, which names itself and its reason.
        """
        from .actions import _deontic_status, _eval_guard

        w = _roles_world() if req.kb_id == "roles" else app.state.kb_worlds.get(req.kb_id)
        if w is None:
            raise HTTPException(status_code=404, detail=f"unknown kb_id: {req.kb_id}")
        engine = w.engine
        verb = req.verb.upper()

        action = next(
            (a for a in engine.action_types() if a.verb == verb), None
        )
        if action is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"no act named {req.verb!r} in ontology {engine.version}; "
                    f"declared: {sorted({a.verb.lower() for a in engine.action_types()})}"
                ),
            )
        target = req.object or action.target

        binding = engine.check_binding(verb, req.role, target)
        if not binding.ok:
            return {
                "act": req.verb,
                "role": req.role,
                "permitted": False,
                "code": "out_of_role",
                "reason": binding.reason,
                "ontology_version": engine.version,
            }

        guard_status = _eval_guard(action.guard, req.state)
        deontic, norm, conflict = _deontic_status(w, action.name, req.state)
        rationale = next(
            (n.rationale for n in engine.norms_for(action.name) if n.name == norm), ""
        )

        return {
            "act": req.verb,
            "role": req.role,
            "object": target,
            "permitted": deontic != "forbidden",
            "code": "forbidden" if deontic == "forbidden" else deontic,
            "deontic_status": deontic,
            "norm": norm,
            "why": rationale.strip() or None,
            "normative_conflict": list(conflict),
            "guard": action.guard or None,
            "guard_status": guard_status,
            # Never executed on this call, whatever the verdict. A permitted act is an act a
            # person may now perform; it is not one this service performed.
            "requires_confirmation": True,
            "ontology_version": engine.version,
        }

    @app.post("/output")
    def output_endpoint(req: OutputRequest) -> dict[str, Any]:
        """Whether a handoff carries every field its role's contract names.

        The field list is not in this function. It is the required attributes of that role's
        output type in the ontology, so what counts as a complete handoff is read from the
        document a reviewer reads rather than from code they would have to be shown.
        """
        from .roles import load_registry, output_entity_for, resolve_citations

        engine = _roles_world().engine
        entity = output_entity_for(req.role)
        if entity is None:
            raise HTTPException(
                status_code=404,
                detail=f"no output contract for role {req.role!r}; "
                       f"declared: {sorted(output_entity_for.__globals__['_ROLE_OUTPUT'])}",
            )

        missing = engine.validate_values(entity, req.payload, allow_unknown=False)
        citations = resolve_citations(req.citations, load_registry()) if req.citations else None

        # An unresolvable citation is refused rather than warned about: roles.md says such a
        # citation is dropped whole, and a handoff that rests on one is resting on nothing.
        bad_citation = bool(citations and citations["n_unresolved"])

        return {
            "role": req.role,
            "contract": entity,
            "accepted": not missing and not bad_citation,
            "problems": list(missing),
            "citations": citations,
            "required_by_contract": sorted(
                n for n, p in engine.properties_of(entity).items() if p.required
            ),
            "ontology_version": engine.version,
        }

    @app.post("/target-number")
    def target_number_endpoint(req: TargetRequest) -> dict[str, Any]:
        """X + (100 − X)/3 — the one derivation roles.md fixes exactly."""
        from .roles import target_number

        try:
            return target_number(req.baseline)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/falsify")
    def falsify_endpoint(req: FalsifyRequest) -> dict[str, Any]:
        """Evaluate a falsification predicate against measured values.

        Unevaluable is its own answer. A condition this cannot read is neither satisfied nor
        refuted, and reporting it as either would be deciding something the code cannot see.
        """
        from .roles import evaluate_falsifier

        return evaluate_falsifier(req.condition, req.measurements)

    # ── the evaluation role contract (ttr.md) ────────────────────────────────────────────
    def _scientist_world() -> World:
        w = app.state.kb_worlds.get("scientist")
        if w is None:
            raise HTTPException(
                status_code=503,
                detail="the scientist ontology is not registered on this deployment",
            )
        return w

    @app.get("/scientist/contract")
    def scientist_contract() -> dict[str, Any]:
        """What scientist-v1 declares — read off the ontology, not written out here.

        A caller integrating against this needs to know which acts exist, which role may perform
        each, what fields each output must carry, and which rules speak over it. Serving that
        from the ontology means the description cannot drift from what is enforced, which is the
        failure integration §〇 warns about: a declaration that no longer matches the code reads
        at acceptance time as a reproduction failure.
        """
        from . import scientist as S

        engine = _scientist_world().engine
        acts = []
        for action in engine.action_types():
            constraint = next(
                (c for c in engine.ontology.constraints if c.verb == action.verb), None
            )
            acts.append({
                "act": action.verb.lower(),
                "role_required": getattr(constraint, "agent_must_be", None),
                "object": action.target,
                "complement": action.complement,
                "norms": [
                    {
                        "name": n.name,
                        "status": str(getattr(n.status, "value", n.status)),
                        "condition": n.when or None,
                        "why": " ".join((n.rationale or "").split()),
                    }
                    for n in engine.norms_for(action.name)
                ],
            })
        return {
            "contract": S.CONTRACT,
            "ontology_version": engine.version,
            "roles": sorted(S.ROLE),
            "acts": acts,
            "required_fields": {
                entity: sorted(
                    name for name, p in engine.properties_of(entity).items() if p.required
                )
                for entity in ("Measurement", "MeasurementOutput", "JudgmentOutput", "TargetRef")
            },
            "encodings": S._ENUMS,
            "falsifier_ops": S.FALSIFIER_OPS,
        }

    @app.post("/scientist/check")
    def scientist_check(req: ScientistCheckRequest) -> dict[str, Any]:
        """Whether this output may enter a report, and where it fails if not.

        The one thing this must never do is answer "looks fine". Nearly every failure ttr.md
        names raises no error on its own: a pocket-mean-of-means carries a sample size and a
        source and is fully traceable; a number quoted out of the material passes every
        traceability check while having no n, no protocol and no tool version; a field quietly
        defaulted is indistinguishable from a measured one. So the return is a verdict with the
        failing rule named, and an unreadable condition is reported as unreadable rather than
        counted as a pass.
        """
        from . import scientist as S

        engine = _scientist_world().engine
        given = req.calibration_version_given

        output_values, rejected = S.encode({**req.output, "role": req.role})
        findings: list[dict[str, Any]] = []
        for r in rejected:
            findings.append({"kind": "unrecognised_value", **r})

        # The two conjunctions the condition language cannot express, reduced from what the
        # caller supplied rather than taken on trust.
        authorized = S.disposition_authorized(req.output)
        output_values["disposition_authorized"] = authorized["authorized"]
        output_values.setdefault(
            "calibration_echoed",
            1 if given is not None and req.output.get("calibration_version") == given else 0,
        )

        is_judgment = req.output_class == "judgment"
        entity = "JudgmentOutput" if is_judgment else "MeasurementOutput"
        act = "PublishJudgment" if is_judgment else "PublishMeasurement"
        if is_judgment:
            output_values["measurement_rows"] = len(req.measurements)

        record = S.check_record(engine, entity, output_values)
        norms = S.check_norms(engine, act, output_values)

        # Each numeric record on its own — the eight mandatory fields, and the evidence class it
        # claims. ours_measured is not accepted as stated; the four conditions are evaluated.
        measurements = []
        for raw in req.measurements:
            values, bad = S.encode(raw)
            claim = S.ours_claim_supported({**values, "calibration_version":
                                            raw.get("calibration_version",
                                                    req.output.get("calibration_version"))}, given)
            values["ours_claim_supported"] = claim["supported"]
            measurements.append({
                "measurement_id": raw.get("measurement_id"),
                "unrecognised_values": bad,
                "completeness": S.check_record(engine, "Measurement", values),
                "ours_claim": claim,
                "norms": S.check_norms(engine, "ReportNumber", values),
                "metric_value_norms": S.check_norms(engine, "ReportMetricValue", values),
            })

        quoted = [
            {
                "quote_id": q.get("quote_id"),
                "completeness": S.check_record(engine, "QuotedNumber", S.encode(q)[0]),
                "norms": S.check_norms(engine, "QuoteNumber", S.encode(q)[0]),
            }
            for q in req.quoted_numbers
        ]

        target = None
        if req.target_ref is not None:
            values, _ = S.encode(req.target_ref)
            values.setdefault(
                "target_type_warned",
                1 if values.get("target_type", 1) == 1 else int(bool(req.target_ref.get("warning")))
            )
            target = {
                "completeness": S.check_record(engine, "TargetRef", values),
                "echo_norms": S.check_norms(engine, "EchoTarget", values),
                "activity_norms": S.check_norms(engine, "ReadActivityData", values),
            }

        material = None
        if req.citations:
            material = S.resolve_material(req.citations, S.load_registry())

        def failures(block: dict[str, Any]) -> list[str]:
            return [v["norm"] for v in block.get("violations", [])]

        blocking: list[str] = list(failures(norms))
        for m in measurements:
            blocking += failures(m["norms"]) + failures(m["metric_value_norms"])
            blocking += [f"missing:{f}" for f in m["completeness"]["missing_required"]]
        for q in quoted:
            blocking += failures(q["norms"])
        if target:
            blocking += failures(target["echo_norms"]) + failures(target["activity_norms"])
        blocking += [f"missing:{f}" for f in record["missing_required"]]

        unreadable = list(norms["unreadable"])
        for m in measurements:
            unreadable += m["norms"]["unreadable"] + m["metric_value_norms"]["unreadable"]

        return {
            "contract": S.CONTRACT,
            "ontology_version": engine.version,
            "admissible": not blocking and not findings,
            "blocking": sorted(set(blocking)),
            "findings": findings,
            "output_class": req.output_class,
            "role": req.role,
            "output": {"completeness": record, "norms": norms, "disposition": authorized},
            "measurements": measurements,
            "quoted_numbers": quoted,
            "target_ref": target,
            "material": material,
            #: Conditions that could not be read. Reported rather than folded into the verdict:
            #: an unsupplied attribute is a gap in the input, not a rule that passed.
            "unreadable_conditions": unreadable,
        }

    @app.post("/scientist/falsify")
    def scientist_falsify(req: ScientistFalsifyRequest) -> dict[str, Any]:
        """Evaluate a subject-qualified falsification condition.

        The subject-less form ``<name> <op> <number>`` — which is what ``/falsify`` accepts — is
        what ttr.md §三 calls insufficient: it cannot write "these two lie within the same band",
        and that is the mechanism against a condition true by construction. Here both sides may
        name a (subject, metric) pair, and a comparative op with no stated tolerance is
        unevaluable rather than silently given a band of zero.
        """
        from . import scientist as S

        return S.evaluate_falsifier(req.falsifier, req.observations)

    @app.post("/scientist/material")
    def scientist_material(req: MaterialRequest) -> dict[str, Any]:
        """Resolve cited material, separating "not held" from "held but not shippable".

        Two answers a single boolean would merge. Where the licence keeps a paper out of this
        deployment the citation still resolves off registry metadata, and the absent full text
        comes back as a declared gap — which integration §〇 counts as a valid output, where a
        sentence written to cover it does not.
        """
        from . import scientist as S

        return S.resolve_material(req.citations, S.load_registry())

    @app.post("/scientist/screen")
    def scientist_screen(req: ScreenRequest) -> dict[str, Any]:
        """Narrow a candidate set by gate, and account for every molecule.

        ttr.md §十 admits this and refuses its neighbour: 收敛候选集 is a role's work, 收敛到结论
        is nobody's. What separates them is not how small the answer is but where the cut came
        from — so every gate states its source, and one that does not name the frozen protocol
        does not run. Refusing to screen is the correct outcome there, not a gap.

        Nothing is dropped. Every molecule comes back with a verdict, and every exclusion names
        the gate and both numbers, because a count says how many were removed and only the cut
        says whether removing them was right.
        """
        from . import screening

        result = screening.screen(
            req.molecules,
            req.gates,
            calibration_version_given=req.calibration_version_given,
            calibration_version_echoed=req.calibration_version_echoed,
        )
        result["contract"] = "scientist-v1"
        result["ontology_version"] = _scientist_world().engine.version
        result["gate_ops"] = screening.GATE_OPS
        return result

    @app.get("/scientist/capability")
    def scientist_capability() -> dict[str, Any]:
        """The capability declaration, cross-checked against what the contract actually enforces.

        Integration §〇 makes this the one thing that must happen before any work, and warns that
        a declaration which drifts from the code is read at acceptance as a reproduction failure.
        So it is not served as prose: each item claiming full support names the act or field that
        backs it, and an item claiming support with nothing behind it is reported as unbacked.
        """
        from .capability import declaration

        return declaration(_scientist_world().engine)

    @app.post("/supply/reach")
    def supply_reach(req: ReachRequest) -> dict[str, Any]:
        """Walk the route Ω declares, from the rows a filter selects, and return what is reached.

        The cross-table question, answered without a join. ``/supply/route`` says which way to
        go; this goes. The route is derived from the declared verbs and walked with the fields
        they declare, so changing the ontology changes both — and no key is written here.

        The capability existed and was reachable only from inside the impact endpoint, which
        meant that over HTTP the question could not be asked at all. A filter on the starting
        type is included because the interesting form of the question always has one: not every
        product a seller sells, but every bulky one sold by a seller in this state.
        """
        eng = _supply_or_503()
        for name in (req.from_type, req.to_type):
            if not eng.has_entity(name):
                raise HTTPException(
                    status_code=404,
                    detail=f"'{name}' is not an entity in ontology {eng.version}",
                )
        # The filter is checked against what Ω declares for the starting type, for the same
        # reason a query is: a filter on an attribute that does not exist would select nothing
        # and read as an empty answer rather than as a question that could not be asked.
        declared = set(eng.properties_of(req.from_type))
        unknown = sorted(set(req.where) - declared)
        if unknown:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"{unknown} not declared by {req.from_type} in ontology {eng.version}; "
                    f"declared: {sorted(declared)}"
                ),
            )

        from loka_ontology.traverse import reach

        dataset = load_supply_dataset(eng)
        start = [
            row
            for row in dataset.get(req.from_type, [])
            if all(str(row.get(k)) == str(v) for k, v in req.where.items())
        ]
        out = reach(
            eng, dataset, from_type=req.from_type, to_type=req.to_type, start=start
        )
        rows = out.get("rows") or []
        return {
            "ontology_version": eng.version,
            "from": {"type": req.from_type, "where": req.where, "matched": len(start)},
            "to": req.to_type,
            "hops": out.get("hops"),
            "route": out.get("route"),
            "reason": out.get("reason"),
            "reached": len(rows),
            "rows": rows[: req.limit],
            "truncated": len(rows) > req.limit,
        }

    @app.post("/supply/impact")
    def supply_impact(req: ImpactRequest) -> dict[str, Any]:
        """Tighten a guard declared in Ω; report what loses eligibility and what that reaches.

        Every part of the answer comes from the ontology: the rule is an action's guard, the
        attribute it names must be declared on the action's target, subtypes are included via ⪯,
        and the consequence is followed along the declared relations by their declared link
        fields. Nothing here is a rule written in application code.
        """
        from .supply import impact_of_tightening

        eng = _supply_or_503()
        out: dict[str, Any] = impact_of_tightening(
            eng, app.state.supply_data,
            action_name=req.action, new_threshold=req.new_threshold,
            propagate_to=req.propagate_to,
        )
        if "error" in out:
            raise HTTPException(status_code=400, detail=out)
        return out

    @app.get("/kb")
    def kb_endpoint() -> dict[str, Any]:
        """Show KB.DATA (facts, growing as queries are answered) and KB.METHODS.

        ``data`` is the actual world only — observed facts, each with its provenance.
        ``all_facts`` additionally includes counterfactual worlds produced by ``orders`` acts,
        which are kept separate so a projection can never be read back as an observation.
        """
        kb = app.state.kb
        return {
            "data": kb.facts(),                          # actual world
            "all_facts": kb.facts(all_scenarios=True),   # + counterfactual worlds
            "methods": [
                {"name": m.name, "in_types": list(m.in_types), "out_type": m.out_type}
                for m in kb.methods.values()
            ],
        }

    @app.get("/methods")
    def methods_endpoint() -> dict[str, Any]:
        """What the system can compute — the other half of the knowledge base.

        A query is dispatched to KB.DATA or KB.METHODS, and one that names a method the KB does
        not hold is refused. ``GET /kb`` shows the facts; without this, the method half was only
        discoverable by asking for something and being told no.

        ``dispatch`` methods are those the typed-query path applies. ``registered`` are those the
        speech-act KB holds in this process; a method appears there once a request has caused it
        to be registered, so an empty list means none has been needed yet, not that none exists.
        """
        from .methods import method_catalog

        kb = app.state.kb
        return {
            "dispatch": method_catalog(),
            "registered": [
                {"name": m.name, "in_types": list(m.in_types), "out_type": m.out_type}
                for m in kb.methods.values()
            ],
        }

    @app.post("/project")
    def project_endpoint(req: ProjectRequest) -> dict[str, Any]:
        """Workflow B / KB.METHODS: project mortality when a country changes health spending."""
        panel = _panel_or_500()
        iso = req.country.upper()
        if not any(r["iso3"] == iso for r in panel):
            raise HTTPException(status_code=404, detail=f"unknown country: {req.country}")
        return _project_health(panel, iso, req.new_spending, req.mode, app.state.health_method)

    @app.post("/ask")
    def ask_endpoint(req: AskRequest) -> dict[str, Any]:
        """Full Workflow B: NL question -> LLM extracts {country, new_spending} -> project.

        If the question can't be grounded to the ontology (unknown country / no spending level),
        the system answers with an ``informs(li, sp, "don't know")`` act rather
        than guessing. This is the ontology doing its job: the system knows its own limits.
        """
        from .nl_project import as_spending, formalize_query, resolve_country
        from .scenario import ENTITY

        panel = _panel_or_500()
        spec = app.state.health_method
        engine = app.state.health_engine

        # Ω is the authority on which predicates exist. Both the LLM prompt and the validation
        # gate below are generated from it, so swapping the ontology swaps both.
        if engine is not None and engine.has_entity(ENTITY):
            omega_attrs = sorted(engine.properties_of(ENTITY))
            omega_version: str | None = engine.version
        else:
            omega_attrs = sorted({spec["outcome"], spec["dial"], *spec["controls"]})
            omega_version = None

        try:
            from loka_serving import llm_for, model_for

            proposal = formalize_query(
                req.question,
                llm_for("projection"),
                model_for("projection"),
                attributes=omega_attrs,
                entity=ENTITY,
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=503,
                detail=f"NL parsing needs an LLM (set OPENAI_*/ANTHROPIC_* + provider): {exc}",
            ) from exc

        from .speechact import (
            LISTENER,
            SPEAKER,
            Asks,
            Informs,
            Method,
            Orders,
            Provenance,
            dispatch,
        )

        outcome, dial = spec["outcome"], spec["dial"]
        kb = app.state.kb

        iso = resolve_country(panel, proposal.get("country"))
        spending = as_spending(proposal.get("new_spending"))
        attribute = proposal.get("attribute")

        def _dont_know(reason: str, code: str) -> dict[str, Any]:
            # informs(li, sp, "don't know") — the query could not be grounded in Ω / KB.
            return {
                "question": req.question,
                "answer": "don't know",
                "reason": reason,
                "reason_code": code,
                "ontology_version": omega_version,
                "formalized_query": proposal,
                "speech_act": {"act": "unformalizable", "query": None,
                               "response": Informs(LISTENER, SPEAKER, "don't know").render()},
            }

        if iso is None:
            return _dont_know(
                "the question named no country present in the panel", "unknown_entity"
            )

        # KB.METHODS: register the projection method m once (m[in,out] under5_mortality).
        if not kb.has_method("project_under5_mortality"):
            def _m(iso: str, new_spending: float) -> dict[str, Any]:
                res = _project_health(panel, iso, new_spending, "both", spec)
                return {"value": res.get("controlled", {}).get("projected_outcome"), "detail": res}

            kb.register_method(Method(
                name="project_under5_mortality",
                in_types=("Country", dial), out_type=outcome, fn=_m,
            ))

        # asks branch: a pure lookup of a current DATA attribute.
        if proposal.get("intent") == "ask" and spending is None:
            if not isinstance(attribute, str) or attribute not in omega_attrs:
                return _dont_know(
                    f"'{attribute}' is not a property of {ENTITY} in ontology "
                    f"{omega_version or '(none loaded)'}",
                    "not_in_ontology",
                )

            # Seed observed facts only now — a refused query must not mutate the KB.
            target = max((r for r in panel if r["iso3"] == iso), key=lambda r: int(r["year"]))
            vintage = str(target.get("year", ""))
            for attr in omega_attrs:
                if attr not in target:
                    continue
                try:
                    observed = float(target[attr])
                except (TypeError, ValueError):
                    continue
                kb.add_fact(
                    iso, attr, observed,
                    provenance=Provenance(
                        kind="observed", source="worldbank:WDI", vintage=vintage
                    ),
                )

            q_ask = Asks(SPEAKER, LISTENER, var_type=ENTITY, entity_id=iso, predicate=attribute)
            informs = dispatch(q_ask, kb)  # retrieve(d from KB.DATA), actual world only
            if not isinstance(informs.content, dict):
                return _dont_know(
                    f"'{attribute}' is declared in Ω but no observed value exists for {iso}",
                    "no_data",
                )
            content = informs.content
            return {
                "question": req.question,
                "answer": content.get("value"),
                "ontology_version": omega_version,
                "formalized_query": {"country": iso, "attribute": attribute},
                "retrieved": content,
                "speech_act": {
                    "act": "asks", "query": q_ask.render(), "response": informs.render(),
                },
            }

        # orders branch: change the dial, apply the projection method.
        if spending is None:
            return _dont_know(
                "no property to look up and no spending level to project", "unformalizable"
            )

        # q = orders(sp, li, m[in,out] P(x, m(x))) — apply the method, informs back, add P to KB.
        q = Orders(
            SPEAKER, LISTENER, method="project_under5_mortality",
            in_types=("Country", dial), out_type=outcome,
            entity_id=iso, predicate=outcome, args={"iso": iso, "new_spending": spending},
        )
        informs = dispatch(q, kb)  # applies m, writes the projected P back into KB.DATA

        result = informs.content["detail"] if isinstance(informs.content, dict) else {}
        result["question"] = req.question
        result["ontology_version"] = omega_version
        result["formalized_query"] = {"country": iso, "new_spending": spending}
        result["speech_act"] = {"act": "orders", "query": q.render(), "response": informs.render()}

        # the decision half: run the method result through Simulation -> Policy -> Decision memo.
        proj = result.get("controlled")
        if isinstance(proj, dict) and "projected_outcome" in proj:
            from .health_policy import evaluate_and_decide

            gov = app.state.health_governance
            rh = evaluate_and_decide(
                proj, iso=iso, ontology_version=gov["ontology_version"],
                guard=gov["guard"], method_name="project_under5_mortality",
            )
            result["scenarios"] = rh["scenarios"]
            result["decision"] = rh["decision"]
        return result

    @app.post("/kb/{kb_id}/ingest")
    def ingest_endpoint(kb_id: str, req: IngestRequest) -> dict[str, Any]:
        """Fill a built KB with data rows and causal claims, so /answer returns substance."""
        from .ingest import ingest_causal, ingest_data

        w = app.state.kb_worlds.get(kb_id)
        if w is None:
            raise HTTPException(status_code=404, detail=f"unknown kb_id: {kb_id}")
        stored, rejected = ingest_data(w, req.data)
        return {
            "kb_id": kb_id,
            "data_ingested": stored,
            # Values Ω's declared types do not admit, with the reason. Reported rather than
            # dropped: a caller that sent 40 rows and had 3 refused needs to know which.
            "data_rejected": rejected,
            "causal_ingested": ingest_causal(w, req.causal),
        }

    @app.post("/answer")
    def answer_endpoint(req: AnswerRequest) -> dict[str, Any]:
        """Full chain: NL question -> grounding -> W(q,t) -> simulation -> policy -> Response.

        Stages 2/3 are real; 4/5 are stubs (see the ``stages`` field of the response).
        """
        from .orchestrator import answer

        w: World = app.state.world
        if req.kb_id is not None:
            w = app.state.kb_worlds.get(req.kb_id)
            if w is None:
                raise HTTPException(status_code=404, detail=f"unknown kb_id: {req.kb_id}")

            # Only a published ontology may authorize an answer. A builder's proposal — however
            # well-formed — has not been reviewed, so it cannot stand behind a result.
            oid = getattr(w, "ontology_id", None)
            rec = _store().get(oid) if oid else None
            if rec is not None and rec.state != "published":
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"ontology {oid} is '{rec.state}', not 'published': a generated ontology "
                        f"must pass CΩ and be approved before it can authorize an answer. "
                        f"{len(rec.review)} review item(s) outstanding — "
                        f"GET /ontology/{oid}, PUT the reviewed YAML, then POST .../publish."
                    ),
                )
        def _no_data(result: dict[str, Any]) -> dict[str, Any]:
            """An attribute the ontology declares, for which the store holds nothing.

            Returned as a refusal rather than an empty result. `facts: {}` is the shape of an
            answer, and reads as one — a caller cannot tell it from a question whose answer
            happens to be nothing, and the two call for different actions.
            """
            retrieval = result.get("retrieval") or {}
            asked = (result.get("formalized_query") or {}).get("attributes") or []
            if retrieval.get("kind") != "data" or retrieval.get("facts") or not asked:
                return result
            targets = (result.get("formalized_query") or {}).get("targets") or []
            return {
                **result,
                "answer": "don't know",
                "reason": (
                    f"{sorted(asked)} is declared by {targets} in ontology "
                    f"{getattr(w.engine, 'version', '?')}, and the knowledge base holds no "
                    "value for it"
                ),
                "reason_code": "no_data",
            }

        try:
            from loka_grounding import GroundingError
        except Exception:  # noqa: BLE001 - grounding is optional; without it nothing raises these
            GroundingError = ()  # type: ignore[assignment]

        try:
            return _no_data(answer(w, req.question, query_id=req.query_id))
        except CompileError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except GroundingError as exc:
            # A refusal, and it carries which kind. A question naming an entity this ontology
            # does not describe and one naming an attribute it does not declare are different
            # failures with different remedies, and a caller acts on the difference — so they
            # are not collapsed into a 400 with a message to parse.
            return {
                "query_id": req.query_id,
                "question": req.question,
                "answer": "don't know",
                "reason": str(exc),
                "reason_code": _REFUSAL_CODES.get(type(exc).__name__, "unformalizable"),
                "ontology_version": getattr(w.engine, "version", None),
                "speech_act": {
                    "act": "unformalizable",
                    "query": None,
                    "response": 'informs(loka, user, "don\'t know")',
                },
            }

    @app.post("/compile-ontology")
    def compile_ontology_endpoint(req: OntologyCompileRequest) -> dict[str, Any]:
        """Compile an externally-authored ontology into W(q,t) — used by Loka-OntoPrompt."""
        from .ontology_compile import compile_wqt_from_ontology

        if not req.entities:
            raise HTTPException(status_code=400, detail="ontology has no entities")
        try:
            return compile_wqt_from_ontology(
                req.entities,
                req.relations,
                ontology_id=req.ontology_id,
                ontology_name=req.ontology_name,
            )
        except CompileError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
